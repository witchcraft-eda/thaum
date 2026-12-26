//! Temperature- and frequency-dependent metallic conductor and surface-roughness laws.
//!
//! This module implements:
//! - [`ConductorModel`]: a Bloch–Grüneisen-inspired Matthiessen + residual resistivity ratio
//!   (RRR) model for DC resistivity, electrical conductivity, electromagnetic skin depth, and
//!   smooth surface impedance.
//! - [`SurfaceRoughnessModel`]: Hammerstad–Jensen empirical RMS roughness, single-tier Huray
//!   snowball roughness, and fixed-capacity multi-tier Huray distributions (`no_std`, zero heap
//!   allocation) with causal inductive excess reactance.

use core::f64::consts::{FRAC_2_PI, PI};

use thaum::f64::{
    Area, Conductivity, Frequency, Length, Resistance, Resistivity, Temperature, celsius,
    constants::codata2022, hertz, meter, micrometer, ohm, ohm_meter, siemens_per_meter,
    square_meter,
};
use thaum::{Complex, Elementary, Float};

use crate::{MaterialError, ensure_non_negative, ensure_positive};

/// Maximum number of snowball tiers stored in a stack-allocated
/// [`SurfaceRoughnessModel::HurayDistribution`].
pub const MAX_HURAY_TIERS: usize = 4;

/// Temperature-dependent bulk metallic conductor model combining Matthiessen's rule with a
/// cryogenic residual resistivity ratio (RRR) floor.
///
/// The DC resistivity is modeled as
/// `ρ(T) = ρ_res + (ρ_ref − ρ_res) · f_ph(T / T_ref)`,
/// where `ρ_res = ρ_ref / rrr` and `f_ph(x)` is a strictly increasing, smooth
/// Bloch–Grüneisen-inspired phonon law satisfying:
/// - `f_ph(0) = 0` (exact cryogenic residual floor as `T → 0 K`),
/// - `f_ph(1) = 1` (exact reference resistivity `ρ(T_ref) == ρ_ref`),
/// - `(1 / ρ_ref) · dρ/dT |_{T_ref} = tcr_alpha` (exact room-temperature TCR slope),
/// - `f_ph(x) ∝ x⁵` at cryogenic temperatures and linear phonon growth at elevated temperatures.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "ConductorModelRaw"))]
pub struct ConductorModel {
    rho_ref: Resistivity,
    t_ref: Temperature,
    tcr_alpha: f64,
    rrr: f64,
    mu_r: f64,
}

#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
struct ConductorModelRaw {
    rho_ref: Resistivity,
    t_ref: Temperature,
    tcr_alpha: f64,
    rrr: f64,
    mu_r: f64,
}

#[cfg(feature = "serde")]
impl TryFrom<ConductorModelRaw> for ConductorModel {
    type Error = MaterialError;

    fn try_from(raw: ConductorModelRaw) -> Result<Self, Self::Error> {
        Self::new(raw.rho_ref, raw.t_ref, raw.tcr_alpha, raw.rrr, raw.mu_r)
    }
}

impl ConductorModel {
    /// Construct a validated metallic conductor model.
    ///
    /// - `rho_ref`: DC resistivity at `t_ref` (must be finite and strictly positive).
    /// - `t_ref`: reference thermodynamic temperature (must be finite and strictly positive).
    /// - `tcr_alpha`: relative temperature coefficient of resistivity at `t_ref` in `K⁻¹` (must
    ///   be finite and non-negative).
    /// - `rrr`: residual resistivity ratio `ρ(t_ref) / ρ(0 K)` (must be finite, `>= 1.0`, and
    ///   strictly `> 1.0` whenever `tcr_alpha > 0.0`).
    /// - `mu_r`: relative magnetic permeability `μ_r` (must be finite and strictly positive).
    ///
    /// # Errors
    ///
    /// Returns [`MaterialError::NonFiniteParameter`] if any parameter is non-finite,
    /// [`MaterialError::InvalidTemperature`] if `t_ref <= 0 K` or is non-finite, or
    /// [`MaterialError::InvalidParameter`] if `rho_ref <= 0`, `tcr_alpha < 0`, `rrr` violates the
    /// physical RRR constraint, or `mu_r <= 0`.
    pub fn new(
        rho_ref: Resistivity,
        t_ref: Temperature,
        tcr_alpha: f64,
        rrr: f64,
        mu_r: f64,
    ) -> Result<Self, MaterialError> {
        ensure_positive(rho_ref.in_unit(ohm_meter), "rho_ref")?;

        let t_ref_k = t_ref.as_kelvin();
        if !t_ref_k.is_finite() || t_ref_k <= 0.0 {
            return Err(MaterialError::InvalidTemperature);
        }

        let alpha = ensure_non_negative(tcr_alpha, "tcr_alpha")?;
        let rrr_val = ensure_positive(rrr, "rrr")?;
        let mu_r_val = ensure_positive(mu_r, "mu_r")?;

        if rrr_val < 1.0 || (alpha > 0.0 && rrr_val <= 1.0) {
            return Err(MaterialError::InvalidParameter { name: "rrr" });
        }

        Ok(Self {
            rho_ref,
            t_ref,
            tcr_alpha: alpha,
            rrr: rrr_val,
            mu_r: mu_r_val,
        })
    }

    /// Reference DC resistivity `ρ_ref` at [`Self::t_ref`].
    #[must_use]
    #[inline]
    pub const fn rho_ref(&self) -> Resistivity {
        self.rho_ref
    }

    /// Reference thermodynamic temperature `T_ref`.
    #[must_use]
    #[inline]
    pub const fn t_ref(&self) -> Temperature {
        self.t_ref
    }

    /// Relative temperature coefficient of resistivity `α` in `K⁻¹` at [`Self::t_ref`].
    #[must_use]
    #[inline]
    pub const fn tcr_alpha(&self) -> f64 {
        self.tcr_alpha
    }

    /// Residual resistivity ratio `RRR = ρ(T_ref) / ρ(0 K)`.
    #[must_use]
    #[inline]
    pub const fn rrr(&self) -> f64 {
        self.rrr
    }

    /// Relative magnetic permeability `μ_r`.
    #[must_use]
    #[inline]
    pub const fn relative_permeability(&self) -> f64 {
        self.mu_r
    }

    /// Cryogenic residual resistivity floor `ρ_res = ρ_ref / RRR`.
    #[must_use]
    #[inline]
    pub fn residual_resistivity(&self) -> Resistivity {
        (self.rho_ref.in_unit(ohm_meter) / self.rrr) * ohm_meter
    }

    /// Calibrated pure annealed copper preset (`ρ_ref = 1.678×10⁻⁸ Ω·m` at `20 °C`,
    /// `α = 3.93×10⁻³ K⁻¹`, `RRR = 100`, `μ_r = 1`).
    ///
    /// At `20 °C` (`293.15 K`), the skin depth at `1 GHz` is `2.062 µm`; at `300 K`, the bulk
    /// resistivity is `1.723×10⁻⁸ Ω·m` (matching NIST Matula data within `0.15%`).
    #[must_use]
    pub fn copper() -> Self {
        Self {
            rho_ref: 1.678e-8 * ohm_meter,
            t_ref: celsius.at(20.0),
            tcr_alpha: 0.00393,
            rrr: 100.0,
            mu_r: 1.0,
        }
    }

    /// Calibrated copper preset with a custom residual resistivity ratio `rrr`.
    ///
    /// # Errors
    ///
    /// Returns [`MaterialError::NonFiniteParameter`] if `rrr` is non-finite, or
    /// [`MaterialError::InvalidParameter`] if `rrr <= 1.0`.
    pub fn copper_with_rrr(rrr: f64) -> Result<Self, MaterialError> {
        let base = Self::copper();

        Self::new(base.rho_ref, base.t_ref, base.tcr_alpha, rrr, base.mu_r)
    }

    /// Calibrated pure aluminum preset (`ρ_ref = 2.65×10⁻⁸ Ω·m` at `20 °C`,
    /// `α = 4.29×10⁻³ K⁻¹`, `RRR = 50`, `μ_r = 1`).
    #[must_use]
    pub fn aluminum() -> Self {
        Self {
            rho_ref: 2.65e-8 * ohm_meter,
            t_ref: celsius.at(20.0),
            tcr_alpha: 0.00429,
            rrr: 50.0,
            mu_r: 1.0,
        }
    }

    /// Calibrated tungsten preset (`ρ_ref = 5.28×10⁻⁸ Ω·m` at `20 °C`,
    /// `α = 4.50×10⁻³ K⁻¹`, `RRR = 30`, `μ_r = 1`).
    #[must_use]
    pub fn tungsten() -> Self {
        Self {
            rho_ref: 5.28e-8 * ohm_meter,
            t_ref: celsius.at(20.0),
            tcr_alpha: 0.0045,
            rrr: 30.0,
            mu_r: 1.0,
        }
    }

    /// Calibrated pure gold preset (`ρ_ref = 2.214×10⁻⁸ Ω·m` at `20 °C`,
    /// `α = 3.715×10⁻³ K⁻¹`, `RRR = 100`, `μ_r = 1`).
    #[must_use]
    pub fn gold() -> Self {
        Self {
            rho_ref: 2.214e-8 * ohm_meter,
            t_ref: celsius.at(20.0),
            tcr_alpha: 0.003715,
            rrr: 100.0,
            mu_r: 1.0,
        }
    }

    /// Calibrated pure silver preset (`ρ_ref = 1.587×10⁻⁸ Ω·m` at `20 °C`,
    /// `α = 3.80×10⁻³ K⁻¹`, `RRR = 100`, `μ_r = 1`).
    #[must_use]
    pub fn silver() -> Self {
        Self {
            rho_ref: 1.587e-8 * ohm_meter,
            t_ref: celsius.at(20.0),
            tcr_alpha: 0.0038,
            rrr: 100.0,
            mu_r: 1.0,
        }
    }

    /// Evaluate the DC electrical resistivity `ρ(T)` using the Matthiessen + RRR law.
    ///
    /// # Errors
    ///
    /// Returns [`MaterialError::InvalidTemperature`] if `temp` is non-finite or below `0 K`, or
    /// [`MaterialError::NumericalOverflow`] if the evaluated resistivity is non-finite.
    pub fn resistivity(&self, temp: Temperature) -> Result<Resistivity, MaterialError> {
        let t_k = temp.as_kelvin();
        if !t_k.is_finite() || t_k < 0.0 {
            return Err(MaterialError::InvalidTemperature);
        }

        let t_ref_k = self.t_ref.as_kelvin();
        if t_k == t_ref_k || self.tcr_alpha == 0.0 {
            return Ok(self.rho_ref);
        }

        let rho_ref_si = self.rho_ref.in_unit(ohm_meter);
        let rho_res_si = rho_ref_si / self.rrr;
        if t_k == 0.0 {
            return Ok(rho_res_si * ohm_meter);
        }

        let x = t_k / t_ref_k;
        let phonon_fraction = 1.0 - 1.0 / self.rrr;
        let slope = (self.tcr_alpha * t_ref_k) / phonon_fraction;

        // Smooth Bloch–Grüneisen-inspired phonon factor:
        // f(x) = x^p / ((1 - w) + w * x^q), with p - q = high_t_exp and f'(1) = slope.
        let low_t_exp = if slope < 4.0 { 5.0 } else { slope + 1.0 };
        let high_t_exp = if slope > 1.0 { 1.0 } else { 0.5 * slope };
        let q = low_t_exp - high_t_exp;
        let weight = (low_t_exp - slope) / q;

        let f_phonon = if x <= 1.0 {
            let x_q = Elementary::powf(x, q);
            let x_p = x_q * Elementary::powf(x, high_t_exp);

            x_p / ((1.0 - weight) + weight * x_q)
        } else {
            let x_neg_q = Elementary::powf(x, -q);
            let x_high = Elementary::powf(x, high_t_exp);

            x_high / ((1.0 - weight) * x_neg_q + weight)
        };

        let rho_si = rho_res_si + (rho_ref_si - rho_res_si) * f_phonon;
        if !rho_si.is_finite() || rho_si <= 0.0 {
            return Err(MaterialError::NumericalOverflow);
        }

        Ok(rho_si * ohm_meter)
    }

    /// Evaluate the DC electrical conductivity `σ(T) = 1 / ρ(T)`.
    ///
    /// # Errors
    ///
    /// Returns [`MaterialError::InvalidTemperature`] if `temp` is non-finite or below `0 K`, or
    /// [`MaterialError::NumericalOverflow`] if the conductivity overflows.
    pub fn conductivity(&self, temp: Temperature) -> Result<Conductivity, MaterialError> {
        let rho_si = self.resistivity(temp)?.in_unit(ohm_meter);
        let sigma_si = 1.0 / rho_si;
        if !sigma_si.is_finite() {
            return Err(MaterialError::NumericalOverflow);
        }

        Ok(sigma_si * siemens_per_meter)
    }

    /// Evaluate the electromagnetic skin depth `δ(f, T) = √(ρ(T) / (π f μ₀ μ_r))`.
    ///
    /// # Errors
    ///
    /// Returns [`MaterialError::InvalidFrequency`] if `freq` is non-finite or not strictly
    /// positive, [`MaterialError::InvalidTemperature`] if `temp` is non-finite or below `0 K`, or
    /// [`MaterialError::NumericalOverflow`] if the result is non-finite.
    pub fn skin_depth(&self, freq: Frequency, temp: Temperature) -> Result<Length, MaterialError> {
        let f_hz = freq.in_unit(hertz);
        if !f_hz.is_finite() || f_hz <= 0.0 {
            return Err(MaterialError::InvalidFrequency);
        }

        let rho_si = self.resistivity(temp)?.in_unit(ohm_meter);
        let mu0 = codata2022::vacuum_permeability.in_unit(thaum::f64::henry_per_meter);
        let denom = PI * f_hz * mu0 * self.mu_r;
        let delta_m = Elementary::sqrt(rho_si / denom);
        if !delta_m.is_finite() || delta_m <= 0.0 {
            return Err(MaterialError::NumericalOverflow);
        }

        Ok(delta_m * meter)
    }

    /// Evaluate the smooth good-conductor surface impedance `Z_s0 = (1 + j) R_s0` where
    /// `R_s0 = ρ(T) / δ(f, T) = √(π f μ₀ μ_r ρ(T))` in `Ω/□`.
    ///
    /// # Errors
    ///
    /// Returns [`MaterialError::InvalidFrequency`] if `freq` is non-finite or not strictly
    /// positive, [`MaterialError::InvalidTemperature`] if `temp` is non-finite or below `0 K`, or
    /// [`MaterialError::NumericalOverflow`] if the result is non-finite.
    pub fn smooth_surface_impedance(
        &self,
        freq: Frequency,
        temp: Temperature,
    ) -> Result<SurfaceImpedance, MaterialError> {
        let f_hz = freq.in_unit(hertz);
        if !f_hz.is_finite() || f_hz <= 0.0 {
            return Err(MaterialError::InvalidFrequency);
        }

        let rho_si = self.resistivity(temp)?.in_unit(ohm_meter);
        let mu0 = codata2022::vacuum_permeability.in_unit(thaum::f64::henry_per_meter);
        let rs_ohm = Elementary::sqrt(PI * f_hz * mu0 * self.mu_r * rho_si);
        if !rs_ohm.is_finite() {
            return Err(MaterialError::NumericalOverflow);
        }

        let rs = rs_ohm * ohm;

        Ok(SurfaceImpedance::new(rs, rs))
    }
}

/// Complex surface impedance `Z_s = R_s + j X_s` of a planar conductor in ohms per square (`Ω/□`).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SurfaceImpedance {
    /// Real surface resistance `R_s` (`Ω/□`).
    pub resistance: Resistance,
    /// Inductive surface reactance `X_s` (`Ω/□`).
    pub reactance: Resistance,
}

impl SurfaceImpedance {
    /// Construct a surface impedance from its real resistance and reactive components.
    #[must_use]
    #[inline]
    pub const fn new(resistance: Resistance, reactance: Resistance) -> Self {
        Self {
            resistance,
            reactance,
        }
    }

    /// Euclidean magnitude `|Z_s| = √(R_s² + X_s²)` in `Ω/□`.
    #[must_use]
    #[inline]
    pub fn magnitude(&self) -> Resistance {
        Float::hypot(self.resistance.in_unit(ohm), self.reactance.in_unit(ohm)) * ohm
    }

    /// Complex scalar representation `R_s + j X_s` in ohms per square.
    #[inline]
    pub fn complex_ohms(&self) -> Complex<f64> {
        Complex::new(self.resistance.in_unit(ohm), self.reactance.in_unit(ohm))
    }
}

/// A single snowball size tier in a multi-tier Huray surface roughness distribution.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HurayTier {
    /// Mean metallic snowball sphere radius `a`.
    pub snowball_radius: Length,
    /// Dimensionless snowball surface-area ratio `N · 4π a² / A_flat >= 0`.
    pub area_ratio: f64,
}

impl HurayTier {
    /// Construct a validated Huray snowball tier.
    ///
    /// # Errors
    ///
    /// Returns [`MaterialError::NonFiniteParameter`] if either parameter is non-finite, or
    /// [`MaterialError::InvalidParameter`] if `snowball_radius <= 0` or `area_ratio < 0`.
    pub fn new(snowball_radius: Length, area_ratio: f64) -> Result<Self, MaterialError> {
        ensure_positive(snowball_radius.in_unit(meter), "snowball_radius")?;
        let ratio = ensure_non_negative(area_ratio, "area_ratio")?;

        Ok(Self {
            snowball_radius,
            area_ratio: ratio,
        })
    }

    /// Construct a Huray snowball tier from a sphere count `count`, sphere radius `snowball_radius`,
    /// and reference flat tile area `flat_area`, setting `area_ratio = count · 4π a² / A_flat`.
    ///
    /// # Errors
    ///
    /// Returns [`MaterialError::NonFiniteParameter`] if any input is non-finite,
    /// [`MaterialError::InvalidParameter`] if `count < 0`, `snowball_radius <= 0`, or
    /// `flat_area <= 0`, or [`MaterialError::NumericalOverflow`] if `area_ratio` overflows.
    pub fn from_count_and_flat_area(
        count: f64,
        snowball_radius: Length,
        flat_area: Area,
    ) -> Result<Self, MaterialError> {
        let n = ensure_non_negative(count, "count")?;
        let a_m = ensure_positive(snowball_radius.in_unit(meter), "snowball_radius")?;
        let flat_m2 = ensure_positive(flat_area.in_unit(square_meter), "flat_area")?;

        let area_ratio = n * 4.0 * PI * a_m * a_m / flat_m2;
        if !area_ratio.is_finite() {
            return Err(MaterialError::NumericalOverflow);
        }

        Self::new(snowball_radius, area_ratio)
    }

    #[inline]
    fn placeholder() -> Self {
        Self {
            snowball_radius: 1.0 * micrometer,
            area_ratio: 0.0,
        }
    }
}

/// Conductor surface-roughness loss and causal reactance model.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SurfaceRoughnessModel {
    /// Ideally smooth conductor (`K_SR = 1`, zero excess roughness reactance).
    Smooth,
    /// Empirical Hammerstad–Jensen RMS surface roughness model:
    /// `K_SR(δ) = 1 + (2 / π) · atan(1.4 · (R_q / δ)²)`.
    HammerstadJensen {
        /// Root-mean-square surface roughness height `R_q`.
        rq: Length,
    },
    /// Single-tier Huray snowball physical surface-roughness model:
    /// `K_SR(δ) = 1 + (3 / 2) · area_ratio / (1 + δ/a + (1/2)(δ/a)²)`.
    HuraySnowball {
        /// Snowball sphere radius `a`.
        snowball_radius: Length,
        /// Dimensionless snowball surface-area ratio `N · 4π a² / A_flat >= 0`.
        area_ratio: f64,
    },
    /// Stack-allocated multi-tier Huray snowball distribution supporting up to
    /// [`MAX_HURAY_TIERS`] size tiers in pure `#![no_std]`.
    HurayDistribution {
        /// Fixed-capacity backing storage for tiers (`tiers[..len]` are active).
        tiers: [HurayTier; MAX_HURAY_TIERS],
        /// Number of active tiers (`0..=MAX_HURAY_TIERS`).
        len: usize,
    },
}

impl SurfaceRoughnessModel {
    /// Construct a validated Hammerstad–Jensen roughness model.
    ///
    /// # Errors
    ///
    /// Returns [`MaterialError::NonFiniteParameter`] if `rq` is non-finite, or
    /// [`MaterialError::InvalidParameter`] if `rq < 0`.
    pub fn hammerstad_jensen(rq: Length) -> Result<Self, MaterialError> {
        ensure_non_negative(rq.in_unit(meter), "rq")?;

        Ok(Self::HammerstadJensen { rq })
    }

    /// Construct a validated single-tier Huray snowball roughness model.
    ///
    /// # Errors
    ///
    /// Returns [`MaterialError::NonFiniteParameter`] if either parameter is non-finite, or
    /// [`MaterialError::InvalidParameter`] if `snowball_radius <= 0` or `area_ratio < 0`.
    pub fn huray_snowball(snowball_radius: Length, area_ratio: f64) -> Result<Self, MaterialError> {
        let tier = HurayTier::new(snowball_radius, area_ratio)?;

        Ok(Self::HuraySnowball {
            snowball_radius: tier.snowball_radius,
            area_ratio: tier.area_ratio,
        })
    }

    /// Construct a validated stack-allocated multi-tier Huray snowball distribution.
    ///
    /// # Errors
    ///
    /// Returns [`MaterialError::TooManyHurayTiers`] if `tiers.len() > MAX_HURAY_TIERS`, or
    /// validates each tier via [`HurayTier::new`].
    pub fn huray_distribution(tiers: &[HurayTier]) -> Result<Self, MaterialError> {
        if tiers.len() > MAX_HURAY_TIERS {
            return Err(MaterialError::TooManyHurayTiers {
                count: tiers.len(),
                max: MAX_HURAY_TIERS,
            });
        }

        let mut storage = [HurayTier::placeholder(); MAX_HURAY_TIERS];
        for (idx, tier) in tiers.iter().copied().enumerate() {
            let validated = HurayTier::new(tier.snowball_radius, tier.area_ratio)?;
            storage[idx] = validated;
        }

        Ok(Self::HurayDistribution {
            tiers: storage,
            len: tiers.len(),
        })
    }

    /// Evaluate the dimensionless resistive surface-roughness correction factor `K_SR(δ) >= 1`.
    ///
    /// # Errors
    ///
    /// Returns [`MaterialError::NonFiniteParameter`] or [`MaterialError::InvalidParameter`] if
    /// `skin_depth` or any roughness parameter is invalid, or [`MaterialError::TooManyHurayTiers`]
    /// if a manually constructed `HurayDistribution` has `len > MAX_HURAY_TIERS`.
    pub fn roughness_factor(&self, skin_depth: Length) -> Result<f64, MaterialError> {
        let (k_r, _k_x) = self.roughness_factors(skin_depth)?;

        Ok(k_r)
    }

    /// Evaluate the complex rough surface impedance `Z_s(f, T) = R_s + j X_s` in `Ω/□`.
    ///
    /// Scales the smooth surface resistance `R_s0` by `K_SR(δ)` and includes causal inductive
    /// roughness excess reactance:
    /// - For [`Self::Smooth`]: `R_s = X_s = R_s0`.
    /// - For [`Self::HuraySnowball`] and [`Self::HurayDistribution`]: uses the exact positive-real
    ///   analytic Huray transfer function `Z_s(s) = √(s μ ρ) · (1 + ∑ (3/2) r_i w_i / (1 + w_i))`
    ///   with `w_i = a_i √(s μ / ρ)`, whose real part reproduces `K_SR(δ) R_s0` identically and
    ///   whose imaginary part is `R_s0 · (1 + ∑ (3/2) r_i (1 + δ/a_i) / (1 + δ/a_i + ½(δ/a_i)²))`.
    /// - For [`Self::HammerstadJensen`]: uses Bode's causal log-derivative excess reactance
    ///   `X_s = R_s0 · (K_SR + 2ξ / (1 + ξ²))` where `ξ = 1.4 (R_q / δ)²`, recovering `X_s = R_s`
    ///   in both low- and high-frequency asymptotes while keeping `X_s > R_s` across the
    ///   transition band.
    ///
    /// # Errors
    ///
    /// Returns errors from [`ConductorModel::skin_depth`],
    /// [`ConductorModel::smooth_surface_impedance`], or [`Self::roughness_factor`].
    pub fn surface_impedance(
        &self,
        conductor: &ConductorModel,
        freq: Frequency,
        temp: Temperature,
    ) -> Result<SurfaceImpedance, MaterialError> {
        let delta = conductor.skin_depth(freq, temp)?;
        let smooth = conductor.smooth_surface_impedance(freq, temp)?;
        let (k_r, k_x) = self.roughness_factors(delta)?;

        let rs0_ohm = smooth.resistance.in_unit(ohm);
        let rs_ohm = k_r * rs0_ohm;
        let xs_ohm = k_x * rs0_ohm;
        if !rs_ohm.is_finite() || !xs_ohm.is_finite() {
            return Err(MaterialError::NumericalOverflow);
        }

        Ok(SurfaceImpedance::new(rs_ohm * ohm, xs_ohm * ohm))
    }

    fn roughness_factors(&self, skin_depth: Length) -> Result<(f64, f64), MaterialError> {
        let delta_m = ensure_positive(skin_depth.in_unit(meter), "skin_depth")?;

        match *self {
            Self::Smooth => Ok((1.0, 1.0)),
            Self::HammerstadJensen { rq } => {
                let rq_m = ensure_non_negative(rq.in_unit(meter), "rq")?;
                let ratio = rq_m / delta_m;
                let xi = 1.4 * ratio * ratio;

                let k_r = 1.0 + FRAC_2_PI * Elementary::atan(xi);
                let excess_x = if xi.is_infinite() {
                    0.0
                } else {
                    (2.0 * xi) / (1.0 + xi * xi)
                };

                Ok((k_r, k_r + excess_x))
            }
            Self::HuraySnowball {
                snowball_radius,
                area_ratio,
            } => {
                let tier = HurayTier::new(snowball_radius, area_ratio)?;
                let (dk_r, dk_x) = huray_tier_increments(tier, delta_m);

                Ok((1.0 + dk_r, 1.0 + dk_x))
            }
            Self::HurayDistribution { tiers, len } => {
                if len > MAX_HURAY_TIERS {
                    return Err(MaterialError::TooManyHurayTiers {
                        count: len,
                        max: MAX_HURAY_TIERS,
                    });
                }

                let mut k_r = 1.0;
                let mut k_x = 1.0;

                for tier in tiers.iter().take(len).copied() {
                    let validated = HurayTier::new(tier.snowball_radius, tier.area_ratio)?;
                    let (dk_r, dk_x) = huray_tier_increments(validated, delta_m);
                    k_r += dk_r;
                    k_x += dk_x;
                }

                Ok((k_r, k_x))
            }
        }
    }
}

fn huray_tier_increments(tier: HurayTier, delta_m: f64) -> (f64, f64) {
    let a_m = tier.snowball_radius.in_unit(meter);
    let u = delta_m / a_m;
    let coeff = 1.5 * tier.area_ratio;

    if u > 1.0e8 {
        // Avoid overflow in u^2 while keeping exact 1/u and 1/u^2 asymptotes.
        let inv_u = a_m / delta_m;
        let denom = 0.5 + inv_u * (1.0 + inv_u);
        let dk_r = coeff * (inv_u * inv_u) / denom;
        let dk_x = coeff * inv_u * (1.0 + inv_u) / denom;

        return (dk_r, dk_x);
    }

    let denom = 1.0 + u + 0.5 * u * u;
    let dk_r = coeff / denom;
    let dk_x = coeff * (1.0 + u) / denom;

    (dk_r, dk_x)
}
