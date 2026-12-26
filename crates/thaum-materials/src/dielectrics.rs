//! Wideband causal dielectric dispersion models with Kramers–Kronig verification.
//!
//! This module implements the Djordjevic–Sarkar wideband causal dielectric model in the standard
//! `e^{+jωt}` passive engineering convention (`ε_r(ω) = ε_r'(ω) − j ε_r''(ω)` with `ε_r'' >= 0`).

use core::f64::consts::{FRAC_2_PI, TAU};

use thaum::f64::{
    Conductivity, Frequency, Permittivity, Velocity, constants::codata2022, constants::si2019,
    farad_per_meter, gigahertz, hertz, kilohertz, meter_per_second, siemens_per_meter, terahertz,
};
use thaum::{Complex, Elementary};

use crate::{MaterialError, ensure_finite};

/// Log-frequency integration half-window `[-U_MAX, U_MAX]` used in [`DjordjevicSarkarDielectric::kramers_kronig_real`].
const KK_LOG_WINDOW: f64 = 28.0;

/// Minimum supported quadrature step count for Kramers–Kronig Hilbert integration.
const MIN_KK_STEPS: usize = 16;

/// Complex relative permittivity `ε_r(ω) = ε_r'(ω) − j ε_r''(ω)` in the `e^{+jωt}` passive
/// engineering convention.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ComplexRelativePermittivity {
    /// Real relative permittivity `ε_r' >= 1.0`.
    pub real: f64,
    /// Passive dielectric loss component `ε_r'' >= 0.0` (stored with positive sign so
    /// `ε_r = real − j · imag`).
    pub imag: f64,
}

impl ComplexRelativePermittivity {
    /// Construct a complex relative permittivity from `ε_r'` (`real`) and `ε_r''` (`imag`).
    #[must_use]
    #[inline]
    pub const fn new(real: f64, imag: f64) -> Self {
        Self { real, imag }
    }

    /// Dielectric loss tangent `tan δ = ε_r'' / ε_r'`.
    #[must_use]
    #[inline]
    pub fn loss_tangent(&self) -> f64 {
        self.imag / self.real
    }

    /// Complex scalar representation `Complex::new(real, -imag)` in the `e^{+jωt}` passive
    /// convention.
    #[inline]
    pub const fn complex(&self) -> Complex<f64> {
        Complex::new(self.real, -self.imag)
    }

    /// Return whether both components are finite and satisfy passive dielectric bounds
    /// (`real >= 1.0` and `imag >= 0.0`).
    #[must_use]
    #[inline]
    pub fn is_passive(&self) -> bool {
        self.real.is_finite() && self.imag.is_finite() && self.real >= 1.0 && self.imag >= 0.0
    }
}

/// Wideband causal Djordjevic–Sarkar dielectric dispersion model.
///
/// Models complex relative permittivity in the `e^{+jωt}` passive convention as:
/// ```text
/// ε_r(f) = ε_∞ + (Δε / ln(f_high / f_low)) · ln((f_high + j f) / (f_low + j f))
/// ```
/// with real part
/// ```text
/// ε_r'(f) = ε_∞ + (Δε / (2 ln(f_high / f_low))) · ln((f_high² + f²) / (f_low² + f²))
/// ```
/// and passive loss part
/// ```text
/// ε_r''(f) = (Δε / ln(f_high / f_low)) · (atan(f / f_low) − atan(f / f_high)).
/// ```
///
/// Whenever `ε_∞ >= 1.0`, `Δε >= 0.0`, and `0 < f_low < f_high`, the response is analytic in the
/// entire lower half of the complex frequency plane (equivalently the right half of the Laplace
/// `s`-plane), strictly passive (`ε_r''(f) >= 0`), and obeys exact Kramers–Kronig causality.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "DjordjevicSarkarRaw"))]
pub struct DjordjevicSarkarDielectric {
    eps_inf: f64,
    delta_eps: f64,
    f_low: Frequency,
    f_high: Frequency,
}

#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
struct DjordjevicSarkarRaw {
    eps_inf: f64,
    delta_eps: f64,
    f_low: Frequency,
    f_high: Frequency,
}

#[cfg(feature = "serde")]
impl TryFrom<DjordjevicSarkarRaw> for DjordjevicSarkarDielectric {
    type Error = MaterialError;

    fn try_from(raw: DjordjevicSarkarRaw) -> Result<Self, Self::Error> {
        Self::from_raw(raw.eps_inf, raw.delta_eps, raw.f_low, raw.f_high)
    }
}

impl DjordjevicSarkarDielectric {
    /// Fit an exact Djordjevic–Sarkar dielectric matching `(eps_r_ref, tan_delta_ref)` at `f_ref`
    /// across the causal transition band `[f_low, f_high]`.
    ///
    /// Solves the closed-form pair `(delta_eps, eps_inf)` to machine precision and rejects
    /// non-causal parameterizations where Kramers–Kronig dispersion would force `eps_inf < 1.0`.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`MaterialError::NonFiniteParameter`] if `eps_r_ref` or `tan_delta_ref` is non-finite,
    /// - [`MaterialError::InvalidFrequencyRange`] if `f_low` or `f_high` is non-finite,
    ///   non-positive, or `f_low >= f_high`,
    /// - [`MaterialError::InvalidFrequency`] if `f_ref` is non-finite or not strictly positive,
    /// - [`MaterialError::NonCausalModel`] if `eps_r_ref < 1.0`, `tan_delta_ref < 0.0`, or the
    ///   fitted high-frequency asymptote violates `eps_inf >= 1.0`.
    pub fn from_reference(
        eps_r_ref: f64,
        tan_delta_ref: f64,
        f_ref: Frequency,
        f_low: Frequency,
        f_high: Frequency,
    ) -> Result<Self, MaterialError> {
        ensure_finite(eps_r_ref, "eps_r_ref")?;
        ensure_finite(tan_delta_ref, "tan_delta_ref")?;

        let (f_low_hz, f_high_hz) = validate_frequency_range(f_low, f_high)?;
        let f_ref_hz = validate_frequency(f_ref)?;

        if eps_r_ref < 1.0 || tan_delta_ref < 0.0 {
            return Err(MaterialError::NonCausalModel);
        }

        let ln_span = Elementary::ln(f_high_hz / f_low_hz);
        let imag_kernel = atan_difference(f_ref_hz, f_low_hz, f_high_hz) / ln_span;
        let real_kernel = log_magnitude_sq_ratio(f_ref_hz, f_low_hz, f_high_hz) / (2.0 * ln_span);

        if imag_kernel <= 0.0 || !imag_kernel.is_finite() || !real_kernel.is_finite() {
            return Err(MaterialError::NonCausalModel);
        }

        let eps_imag_ref = eps_r_ref * tan_delta_ref;
        let delta_eps = eps_imag_ref / imag_kernel;
        let eps_inf = eps_r_ref - delta_eps * real_kernel;

        Self::from_raw(eps_inf, delta_eps, f_low, f_high)
    }

    /// Construct a Djordjevic–Sarkar dielectric directly from its raw causal parameters.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`MaterialError::NonFiniteParameter`] if `eps_inf` or `delta_eps` is non-finite,
    /// - [`MaterialError::InvalidFrequencyRange`] if `f_low` or `f_high` is non-finite,
    ///   non-positive, or `f_low >= f_high`,
    /// - [`MaterialError::NonCausalModel`] if `eps_inf < 1.0` or `delta_eps < 0.0`.
    pub fn from_raw(
        eps_inf: f64,
        delta_eps: f64,
        f_low: Frequency,
        f_high: Frequency,
    ) -> Result<Self, MaterialError> {
        ensure_finite(eps_inf, "eps_inf")?;
        ensure_finite(delta_eps, "delta_eps")?;
        validate_frequency_range(f_low, f_high)?;

        if eps_inf < 1.0 || delta_eps < 0.0 {
            return Err(MaterialError::NonCausalModel);
        }

        Ok(Self {
            eps_inf,
            delta_eps,
            f_low,
            f_high,
        })
    }

    /// High-frequency asymptotic relative permittivity `ε_∞ >= 1.0`.
    #[must_use]
    #[inline]
    pub const fn eps_inf(&self) -> f64 {
        self.eps_inf
    }

    /// Total static-to-optical dispersion step `Δε = ε_r'(0) − ε_∞ >= 0.0`.
    #[must_use]
    #[inline]
    pub const fn delta_eps(&self) -> f64 {
        self.delta_eps
    }

    /// Lower corner frequency `f_low` of the constant-loss-tangent plateau.
    #[must_use]
    #[inline]
    pub const fn f_low(&self) -> Frequency {
        self.f_low
    }

    /// Upper corner frequency `f_high` of the constant-loss-tangent plateau.
    #[must_use]
    #[inline]
    pub const fn f_high(&self) -> Frequency {
        self.f_high
    }

    /// Foundry silicon dioxide (`SiO₂`) ILD preset (`ε_r = 3.9`, `tan δ = 5×10⁻⁴` at `10 GHz`).
    #[must_use]
    pub fn sio2() -> Self {
        Self::from_reference(
            3.9,
            0.0005,
            10.0 * gigahertz,
            10.0 * kilohertz,
            1.0 * terahertz,
        )
        .expect("calibrated SiO2 preset satisfies causality")
    }

    /// Porous low-k BEOL inter-layer dielectric preset (`ε_r = 2.7`, `tan δ = 2×10⁻³` at `10 GHz`).
    #[must_use]
    pub fn low_k_ild() -> Self {
        Self::from_reference(
            2.7,
            0.002,
            10.0 * gigahertz,
            10.0 * kilohertz,
            1.0 * terahertz,
        )
        .expect("calibrated low-k ILD preset satisfies causality")
    }

    /// Silicon nitride (`Si₃N₄`) passivation / MIM dielectric preset (`ε_r = 7.0`,
    /// `tan δ = 1×10⁻³` at `10 GHz`).
    #[must_use]
    pub fn silicon_nitride() -> Self {
        Self::from_reference(
            7.0,
            0.001,
            10.0 * gigahertz,
            10.0 * kilohertz,
            1.0 * terahertz,
        )
        .expect("calibrated Si3N4 preset satisfies causality")
    }

    /// Standard FR-4 epoxy-glass PCB laminate preset (`ε_r = 4.3`, `tan δ = 0.02` at `1 GHz`).
    #[must_use]
    pub fn fr4() -> Self {
        Self::from_reference(
            4.3,
            0.02,
            1.0 * gigahertz,
            10.0 * kilohertz,
            1.0 * terahertz,
        )
        .expect("calibrated FR-4 preset satisfies causality")
    }

    /// Rogers RO4350B hydrocarbon-ceramic RF laminate preset (`ε_r = 3.48`, `tan δ = 0.0037` at
    /// `10 GHz`).
    #[must_use]
    pub fn rogers_ro4350b() -> Self {
        Self::from_reference(
            3.48,
            0.0037,
            10.0 * gigahertz,
            10.0 * kilohertz,
            1.0 * terahertz,
        )
        .expect("calibrated RO4350B preset satisfies causality")
    }

    /// Panasonic Megtron 6 low-loss high-speed laminate preset (`ε_r = 3.4`, `tan δ = 0.004` at
    /// `10 GHz`).
    #[must_use]
    pub fn megtron6() -> Self {
        Self::from_reference(
            3.4,
            0.004,
            10.0 * gigahertz,
            10.0 * kilohertz,
            1.0 * terahertz,
        )
        .expect("calibrated Megtron 6 preset satisfies causality")
    }

    /// Evaluate the complex relative permittivity `ε_r(f) = ε_r'(f) − j ε_r''(f)` at `freq`.
    ///
    /// # Errors
    ///
    /// Returns [`MaterialError::InvalidFrequency`] if `freq` is non-finite or not strictly
    /// positive.
    pub fn relative_permittivity(
        &self,
        freq: Frequency,
    ) -> Result<ComplexRelativePermittivity, MaterialError> {
        let f_hz = validate_frequency(freq)?;
        let f_low_hz = self.f_low.in_unit(hertz);
        let f_high_hz = self.f_high.in_unit(hertz);
        let ln_span = Elementary::ln(f_high_hz / f_low_hz);

        let real = self.eps_inf
            + self.delta_eps * log_magnitude_sq_ratio(f_hz, f_low_hz, f_high_hz) / (2.0 * ln_span);
        let imag = self.delta_eps * atan_difference(f_hz, f_low_hz, f_high_hz) / ln_span;

        Ok(ComplexRelativePermittivity::new(real, imag))
    }

    /// Evaluate the real absolute permittivity `ε'(f) = ε₀ · ε_r'(f)`.
    ///
    /// # Errors
    ///
    /// Returns [`MaterialError::InvalidFrequency`] if `freq` is non-finite or not strictly
    /// positive.
    pub fn permittivity_real(&self, freq: Frequency) -> Result<Permittivity, MaterialError> {
        let eps = self.relative_permittivity(freq)?;
        let eps0 = codata2022::vacuum_permittivity.in_unit(farad_per_meter);

        Ok((eps0 * eps.real) * farad_per_meter)
    }

    /// Evaluate the dielectric loss tangent `tan δ(f) = ε_r''(f) / ε_r'(f)`.
    ///
    /// # Errors
    ///
    /// Returns [`MaterialError::InvalidFrequency`] if `freq` is non-finite or not strictly
    /// positive.
    pub fn loss_tangent(&self, freq: Frequency) -> Result<f64, MaterialError> {
        Ok(self.relative_permittivity(freq)?.loss_tangent())
    }

    /// Evaluate the effective AC dielectric loss conductivity `σ_eff(f) = 2π f ε₀ ε_r''(f)`.
    ///
    /// # Errors
    ///
    /// Returns [`MaterialError::InvalidFrequency`] if `freq` is non-finite or not strictly
    /// positive, or [`MaterialError::NumericalOverflow`] if the conductivity overflows.
    pub fn effective_conductivity(&self, freq: Frequency) -> Result<Conductivity, MaterialError> {
        let f_hz = validate_frequency(freq)?;
        let eps = self.relative_permittivity(freq)?;
        let eps0 = codata2022::vacuum_permittivity.in_unit(farad_per_meter);

        let sigma = TAU * f_hz * eps0 * eps.imag;
        if !sigma.is_finite() {
            return Err(MaterialError::NumericalOverflow);
        }

        Ok(sigma * siemens_per_meter)
    }

    /// Evaluate the TEM phase velocity `v_p(f) = c₀ / √(ε_r'(f))`.
    ///
    /// # Errors
    ///
    /// Returns [`MaterialError::InvalidFrequency`] if `freq` is non-finite or not strictly
    /// positive.
    pub fn phase_velocity(&self, freq: Frequency) -> Result<Velocity, MaterialError> {
        let eps = self.relative_permittivity(freq)?;
        let c0 = si2019::speed_of_light.in_unit(meter_per_second);

        Ok((c0 / Elementary::sqrt(eps.real)) * meter_per_second)
    }

    /// Reconstruct `ε_r'(f)` from `ε_r''(f')` via the subtracted Cauchy principal-value
    /// Kramers–Kronig Hilbert integral:
    /// ```text
    /// ε_r'(ω) = ε_∞ + (2 / π) ∫_0^∞ (ω' ε''(ω') − ω ε''(ω)) / (ω'² − ω²) dω'
    /// ```
    /// evaluated using the log-frequency substitution `ω' = ω exp(u)` over `u ∈ [-28, 28]` with
    /// `quadrature_steps` composite trapezoidal intervals.
    ///
    /// # Errors
    ///
    /// Returns [`MaterialError::InvalidFrequency`] if `freq` is non-finite or not strictly
    /// positive, or [`MaterialError::InvalidParameter`] if `quadrature_steps < 16`.
    pub fn kramers_kronig_real(
        &self,
        freq: Frequency,
        quadrature_steps: usize,
    ) -> Result<f64, MaterialError> {
        let f_hz = validate_frequency(freq)?;

        if quadrature_steps < MIN_KK_STEPS {
            return Err(MaterialError::InvalidParameter {
                name: "quadrature_steps",
            });
        }

        let f_low_hz = self.f_low.in_unit(hertz);
        let f_high_hz = self.f_high.in_unit(hertz);
        let scale = self.delta_eps / Elementary::ln(f_high_hz / f_low_hz);

        let eps_im_0 = scale * atan_difference(f_hz, f_low_hz, f_high_hz);
        let f_deps_im_df = scale * log_freq_imag_derivative(f_hz, f_low_hz, f_high_hz);
        let limit_at_zero = f64::midpoint(eps_im_0, f_deps_im_df);

        let step = (2.0 * KK_LOG_WINDOW) / (quadrature_steps as f64);
        let mut integral = 0.0;

        for idx in 0..=quadrature_steps {
            let u = -KK_LOG_WINDOW + (idx as f64) * step;
            let weight = if idx == 0 || idx == quadrature_steps {
                0.5
            } else {
                1.0
            };

            let integrand = if u.abs() < 1.0e-7 {
                limit_at_zero
            } else if u > 0.0 {
                let exp_neg_u = Elementary::exp(-u);
                let denom = -Elementary::exp_m1(-2.0 * u);
                let f_prime = f_hz * Elementary::exp(u);
                let eps_im_p = scale * atan_difference(f_prime, f_low_hz, f_high_hz);

                (eps_im_p - exp_neg_u * eps_im_0) / denom
            } else {
                let v = -u;
                let exp_neg_v = Elementary::exp(-v);
                let denom = -Elementary::exp_m1(-2.0 * v);
                let f_prime = f_hz * exp_neg_v;
                let eps_im_p = scale * atan_difference(f_prime, f_low_hz, f_high_hz);

                exp_neg_v * (eps_im_0 - exp_neg_v * eps_im_p) / denom
            };

            integral += weight * integrand;
        }

        Ok(self.eps_inf + FRAC_2_PI * step * integral)
    }
}

fn validate_frequency(freq: Frequency) -> Result<f64, MaterialError> {
    let f_hz = freq.in_unit(hertz);
    if !f_hz.is_finite() || f_hz <= 0.0 {
        return Err(MaterialError::InvalidFrequency);
    }

    Ok(f_hz)
}

fn validate_frequency_range(
    f_low: Frequency,
    f_high: Frequency,
) -> Result<(f64, f64), MaterialError> {
    let f_low_hz = f_low.in_unit(hertz);
    let f_high_hz = f_high.in_unit(hertz);

    if !f_low_hz.is_finite() || !f_high_hz.is_finite() || f_low_hz <= 0.0 || f_high_hz <= f_low_hz {
        return Err(MaterialError::InvalidFrequencyRange);
    }

    Ok((f_low_hz, f_high_hz))
}

/// Overflow- and cancellation-free evaluation of `ln((f_high² + f²) / (f_low² + f²))`.
fn log_magnitude_sq_ratio(f: f64, f_low: f64, f_high: f64) -> f64 {
    if f >= f_high {
        let rh = f_high / f;
        let rl = f_low / f;

        Elementary::ln_1p(((rh - rl) * (rh + rl)) / (1.0 + rl * rl))
    } else if f <= f_low {
        let th = f / f_high;
        let tl = f / f_low;

        2.0 * Elementary::ln(f_high / f_low) + Elementary::ln_1p(th * th)
            - Elementary::ln_1p(tl * tl)
    } else {
        let th = f / f_high;
        let tl = f_low / f;

        2.0 * Elementary::ln(f_high / f) + Elementary::ln_1p(th * th) - Elementary::ln_1p(tl * tl)
    }
}

/// Overflow- and cancellation-free evaluation of `atan(f / f_low) - atan(f / f_high)`.
fn atan_difference(f: f64, f_low: f64, f_high: f64) -> f64 {
    let root_ratio = Elementary::sqrt(f_high / f_low);
    let f_geom = f_low * root_ratio;
    let span_ratio = root_ratio - 1.0 / root_ratio;

    let t = if f <= f_geom { f / f_geom } else { f_geom / f };

    Elementary::atan((t * span_ratio) / (1.0 + t * t))
}

/// Exact dimensionless logarithmic derivative `f · d/df [atan(f / f_low) - atan(f / f_high)]`.
fn log_freq_imag_derivative(f: f64, f_low: f64, f_high: f64) -> f64 {
    let term = |corner: f64| {
        let t = if f <= corner { f / corner } else { corner / f };

        t / (1.0 + t * t)
    };

    term(f_low) - term(f_high)
}
