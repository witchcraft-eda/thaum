//! Temperature-dependent semiconductor thermal conductivity and Varshni bandgap laws.
//!
//! Covers bulk silicon, germanium, relaxed `Si_{1-x}Ge_x` alloys (with alloy thermal resistivity
//! bowing and X/L-valley bandgap crossover), wurtzite GaN, 4H-SiC, and GaAs.

use thaum::Elementary;
use thaum::f64::{Energy, Temperature, ThermalConductivity, electronvolt, watt_per_meter_kelvin};

use crate::{MaterialError, ensure_finite, ensure_non_negative, ensure_positive};

/// Nominal reference temperature (`300 K`) for the power-law thermal conductivity model.
const THERMAL_REF_KELVIN: f64 = 300.0;

/// Thermal resistivity alloy bowing coefficient `W_bow` (`m·K/W`) for `Si_{1-x}Ge_x`
/// (Dismukes et al. 1964; yields `κ(Si_{0.5}Ge_{0.5}) ≈ 8.95 W/(m·K)` at `300 K`).
const SIGE_THERMAL_BOWING_M_K_PER_W: f64 = 0.40;

/// Power-law semiconductor lattice thermal conductivity model:
/// `κ(T) = κ_300 · (T / 300 K)^(-γ)`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "SemiconductorThermalRaw"))]
pub struct SemiconductorThermalModel {
    kappa_300: ThermalConductivity,
    exponent: f64,
}

#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
struct SemiconductorThermalRaw {
    kappa_300: ThermalConductivity,
    exponent: f64,
}

#[cfg(feature = "serde")]
impl TryFrom<SemiconductorThermalRaw> for SemiconductorThermalModel {
    type Error = MaterialError;

    fn try_from(raw: SemiconductorThermalRaw) -> Result<Self, Self::Error> {
        Self::new(raw.kappa_300, raw.exponent)
    }
}

impl SemiconductorThermalModel {
    /// Construct a validated power-law semiconductor thermal conductivity model.
    ///
    /// # Errors
    ///
    /// Returns [`MaterialError::NonFiniteParameter`] if either parameter is non-finite, or
    /// [`MaterialError::InvalidParameter`] if `kappa_300 <= 0`.
    pub fn new(kappa_300: ThermalConductivity, exponent: f64) -> Result<Self, MaterialError> {
        ensure_positive(kappa_300.in_unit(watt_per_meter_kelvin), "kappa_300")?;
        let gamma = ensure_finite(exponent, "exponent")?;

        Ok(Self {
            kappa_300,
            exponent: gamma,
        })
    }

    /// Thermal conductivity at the `300 K` reference temperature.
    #[must_use]
    #[inline]
    pub const fn kappa_300(&self) -> ThermalConductivity {
        self.kappa_300
    }

    /// Dimensionless power-law temperature exponent `γ`.
    #[must_use]
    #[inline]
    pub const fn exponent(&self) -> f64 {
        self.exponent
    }

    /// Crystalline silicon preset (`κ_300 = 148 W/(m·K)`, `γ = 1.30`).
    #[must_use]
    pub fn silicon() -> Self {
        Self {
            kappa_300: 148.0 * watt_per_meter_kelvin,
            exponent: 1.30,
        }
    }

    /// Crystalline germanium preset (`κ_300 = 60 W/(m·K)`, `γ = 1.25`).
    #[must_use]
    pub fn germanium() -> Self {
        Self {
            kappa_300: 60.0 * watt_per_meter_kelvin,
            exponent: 1.25,
        }
    }

    /// Relaxed `Si_{1-x}Ge_x` alloy preset with mass-disorder thermal resistivity bowing:
    /// `1 / κ(x) = (1 - x) / κ_Si + x / κ_Ge + W_bow · x (1 - x)`.
    ///
    /// Recovers exact [`Self::silicon`] at `ge_fraction = 0.0` and exact [`Self::germanium`] at
    /// `ge_fraction = 1.0`, while exhibiting the strong mid-alloy thermal conductivity dip
    /// (`κ(Si_{0.5}Ge_{0.5}) ≈ 8.95 W/(m·K)` at `300 K`).
    ///
    /// # Errors
    ///
    /// Returns [`MaterialError::InvalidAlloyFraction`] if `ge_fraction` is non-finite or outside
    /// `[0.0, 1.0]`.
    pub fn sige(ge_fraction: f64) -> Result<Self, MaterialError> {
        let x = validate_alloy_fraction(ge_fraction)?;

        let si = Self::silicon();
        let ge = Self::germanium();

        let w_si = (1.0 - x) / si.kappa_300.in_unit(watt_per_meter_kelvin);
        let w_ge = x / ge.kappa_300.in_unit(watt_per_meter_kelvin);
        let w_alloy = SIGE_THERMAL_BOWING_M_K_PER_W * x * (1.0 - x);
        let w_total = w_si + w_ge + w_alloy;

        let kappa_300 = (1.0 / w_total) * watt_per_meter_kelvin;
        let exponent = (w_si * si.exponent + w_ge * ge.exponent) / w_total;

        Ok(Self {
            kappa_300,
            exponent,
        })
    }

    /// Bulk wurtzite gallium nitride (`GaN`) preset (`κ_300 = 230 W/(m·K)`, `γ = 1.43`,
    /// Mion et al. 2006).
    #[must_use]
    pub fn gan() -> Self {
        Self {
            kappa_300: 230.0 * watt_per_meter_kelvin,
            exponent: 1.43,
        }
    }

    /// Bulk 4H silicon carbide (`4H-SiC`) preset (`κ_300 = 370 W/(m·K)`, `γ = 1.49`).
    #[must_use]
    pub fn sic_4h() -> Self {
        Self {
            kappa_300: 370.0 * watt_per_meter_kelvin,
            exponent: 1.49,
        }
    }

    /// Bulk gallium arsenide (`GaAs`) preset (`κ_300 = 46 W/(m·K)`, `γ = 1.25`).
    #[must_use]
    pub fn gaas() -> Self {
        Self {
            kappa_300: 46.0 * watt_per_meter_kelvin,
            exponent: 1.25,
        }
    }

    /// Evaluate the thermal conductivity `κ(T)` at `temp`.
    ///
    /// # Errors
    ///
    /// Returns [`MaterialError::InvalidTemperature`] if `temp` is non-finite or `<= 0 K`, or
    /// [`MaterialError::NumericalOverflow`] if the result overflows.
    pub fn thermal_conductivity(
        &self,
        temp: Temperature,
    ) -> Result<ThermalConductivity, MaterialError> {
        let t_k = temp.as_kelvin();
        if !t_k.is_finite() || t_k <= 0.0 {
            return Err(MaterialError::InvalidTemperature);
        }

        if t_k == THERMAL_REF_KELVIN {
            return Ok(self.kappa_300);
        }

        let kappa_ref = self.kappa_300.in_unit(watt_per_meter_kelvin);
        let value = kappa_ref * Elementary::powf(t_k / THERMAL_REF_KELVIN, -self.exponent);
        if !value.is_finite() || value <= 0.0 {
            return Err(MaterialError::NumericalOverflow);
        }

        Ok(value * watt_per_meter_kelvin)
    }
}

/// Empirical Varshni temperature-dependent semiconductor bandgap model:
/// `E_g(T) = E_g(0) − α T² / (T + β)`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "VarshniBandgapRaw"))]
pub struct VarshniBandgapModel {
    eg0_ev: f64,
    alpha_ev_per_k: f64,
    beta_k: f64,
}

#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
struct VarshniBandgapRaw {
    eg0_ev: f64,
    alpha_ev_per_k: f64,
    beta_k: f64,
}

#[cfg(feature = "serde")]
impl TryFrom<VarshniBandgapRaw> for VarshniBandgapModel {
    type Error = MaterialError;

    fn try_from(raw: VarshniBandgapRaw) -> Result<Self, Self::Error> {
        Self::new(raw.eg0_ev, raw.alpha_ev_per_k, raw.beta_k)
    }
}

impl VarshniBandgapModel {
    /// Construct a validated Varshni bandgap model from `(E_g(0) [eV], α [eV/K], β [K])`.
    ///
    /// # Errors
    ///
    /// Returns [`MaterialError::NonFiniteParameter`] if any parameter is non-finite, or
    /// [`MaterialError::InvalidParameter`] if `eg0_ev <= 0`, `alpha_ev_per_k < 0`, or
    /// `beta_k <= 0`.
    pub fn new(eg0_ev: f64, alpha_ev_per_k: f64, beta_k: f64) -> Result<Self, MaterialError> {
        let eg0 = ensure_positive(eg0_ev, "eg0_ev")?;
        let alpha = ensure_non_negative(alpha_ev_per_k, "alpha_ev_per_k")?;
        let beta = ensure_positive(beta_k, "beta_k")?;

        Ok(Self {
            eg0_ev: eg0,
            alpha_ev_per_k: alpha,
            beta_k: beta,
        })
    }

    /// Zero-kelvin bandgap `E_g(0)` in electronvolts.
    #[must_use]
    #[inline]
    pub const fn eg0_ev(&self) -> f64 {
        self.eg0_ev
    }

    /// Varshni `α` parameter in `eV/K`.
    #[must_use]
    #[inline]
    pub const fn alpha_ev_per_k(&self) -> f64 {
        self.alpha_ev_per_k
    }

    /// Varshni `β` Debye-scale temperature parameter in `K`.
    #[must_use]
    #[inline]
    pub const fn beta_k(&self) -> f64 {
        self.beta_k
    }

    /// Silicon Varshni preset (`E_g(0) = 1.166 eV`, `α = 4.73×10⁻⁴ eV/K`, `β = 636 K`;
    /// `E_g(300 K) ≈ 1.1205 eV`).
    #[must_use]
    pub fn silicon() -> Self {
        Self {
            eg0_ev: 1.166,
            alpha_ev_per_k: 4.73e-4,
            beta_k: 636.0,
        }
    }

    /// Germanium Varshni preset (`E_g(0) = 0.7437 eV`, `α = 4.774×10⁻⁴ eV/K`, `β = 235 K`;
    /// `E_g(300 K) ≈ 0.6634 eV`).
    #[must_use]
    pub fn germanium() -> Self {
        Self {
            eg0_ev: 0.7437,
            alpha_ev_per_k: 4.774e-4,
            beta_k: 235.0,
        }
    }

    /// Relaxed `Si_{1-x}Ge_x` alloy Varshni preset capturing the Si-like X-valley to Ge-like
    /// L-valley conduction-band crossover near `x ≈ 0.85` (Weber & Alonso 1989).
    ///
    /// # Errors
    ///
    /// Returns [`MaterialError::InvalidAlloyFraction`] if `ge_fraction` is non-finite or outside
    /// `[0.0, 1.0]`.
    pub fn sige(ge_fraction: f64) -> Result<Self, MaterialError> {
        let x = validate_alloy_fraction(ge_fraction)?;

        let si = Self::silicon();
        let ge = Self::germanium();

        let eg0_x_valley = si.eg0_ev - 0.43 * x + 0.206 * x * x;
        let eg0_l_valley = ge.eg0_ev + 1.37 * (1.0 - x);
        let eg0_ev = if eg0_x_valley < eg0_l_valley {
            eg0_x_valley
        } else {
            eg0_l_valley
        };

        let alpha_ev_per_k = (1.0 - x) * si.alpha_ev_per_k + x * ge.alpha_ev_per_k;
        let beta_k = (1.0 - x) * si.beta_k + x * ge.beta_k;

        Ok(Self {
            eg0_ev,
            alpha_ev_per_k,
            beta_k,
        })
    }

    /// Wurtzite gallium nitride (`GaN`) Varshni preset (`E_g(0) = 3.510 eV`,
    /// `α = 9.09×10⁻⁴ eV/K`, `β = 830 K`; `E_g(300 K) ≈ 3.438 eV`, Vurgaftman & Meyer 2003).
    #[must_use]
    pub fn gan() -> Self {
        Self {
            eg0_ev: 3.510,
            alpha_ev_per_k: 9.09e-4,
            beta_k: 830.0,
        }
    }

    /// 4H silicon carbide (`4H-SiC`) Varshni preset (`E_g(0) = 3.265 eV`,
    /// `α = 6.50×10⁻⁴ eV/K`, `β = 1300 K`; `E_g(300 K) ≈ 3.228 eV`).
    #[must_use]
    pub fn sic_4h() -> Self {
        Self {
            eg0_ev: 3.265,
            alpha_ev_per_k: 6.5e-4,
            beta_k: 1300.0,
        }
    }

    /// Gallium arsenide (`GaAs`) Varshni preset (`E_g(0) = 1.519 eV`,
    /// `α = 5.405×10⁻⁴ eV/K`, `β = 204 K`; `E_g(300 K) ≈ 1.4225 eV`).
    #[must_use]
    pub fn gaas() -> Self {
        Self {
            eg0_ev: 1.519,
            alpha_ev_per_k: 5.405e-4,
            beta_k: 204.0,
        }
    }

    /// Evaluate the bandgap `E_g(T)` in electronvolts (`eV`).
    ///
    /// # Errors
    ///
    /// Returns [`MaterialError::InvalidTemperature`] if `temp` is non-finite or below `0 K`.
    pub fn bandgap_ev(&self, temp: Temperature) -> Result<f64, MaterialError> {
        let t_k = temp.as_kelvin();
        if !t_k.is_finite() || t_k < 0.0 {
            return Err(MaterialError::InvalidTemperature);
        }

        Ok(self.eg0_ev - (self.alpha_ev_per_k * t_k * t_k) / (t_k + self.beta_k))
    }

    /// Evaluate the bandgap `E_g(T)` as a typed SI [`Energy`] quantity.
    ///
    /// # Errors
    ///
    /// Returns [`MaterialError::InvalidTemperature`] if `temp` is non-finite or below `0 K`.
    pub fn bandgap(&self, temp: Temperature) -> Result<Energy, MaterialError> {
        Ok(self.bandgap_ev(temp)? * electronvolt)
    }

    /// Evaluate the exact analytical temperature derivative `dE_g / dT` in `eV/K`:
    /// `dE_g/dT = −α · T (T + 2β) / (T + β)²`.
    ///
    /// # Errors
    ///
    /// Returns [`MaterialError::InvalidTemperature`] if `temp` is non-finite or below `0 K`.
    pub fn temperature_derivative_ev_per_kelvin(
        &self,
        temp: Temperature,
    ) -> Result<f64, MaterialError> {
        let t_k = temp.as_kelvin();
        if !t_k.is_finite() || t_k < 0.0 {
            return Err(MaterialError::InvalidTemperature);
        }

        let denom = t_k + self.beta_k;

        Ok(-self.alpha_ev_per_k * t_k * (t_k + 2.0 * self.beta_k) / (denom * denom))
    }
}

/// Bundled semiconductor electro-thermal material combining thermal conductivity and bandgap laws.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SemiconductorMaterial {
    /// Temperature-dependent lattice thermal conductivity model.
    pub thermal: SemiconductorThermalModel,
    /// Temperature-dependent Varshni bandgap model.
    pub bandgap: VarshniBandgapModel,
}

impl SemiconductorMaterial {
    /// Bundle a thermal conductivity model and a Varshni bandgap model.
    #[must_use]
    #[inline]
    pub const fn new(thermal: SemiconductorThermalModel, bandgap: VarshniBandgapModel) -> Self {
        Self { thermal, bandgap }
    }

    /// Bulk silicon (`Si`) material preset.
    #[must_use]
    pub fn silicon() -> Self {
        Self::new(
            SemiconductorThermalModel::silicon(),
            VarshniBandgapModel::silicon(),
        )
    }

    /// Bulk germanium (`Ge`) material preset.
    #[must_use]
    pub fn germanium() -> Self {
        Self::new(
            SemiconductorThermalModel::germanium(),
            VarshniBandgapModel::germanium(),
        )
    }

    /// Relaxed `Si_{1-x}Ge_x` alloy material preset.
    ///
    /// # Errors
    ///
    /// Returns [`MaterialError::InvalidAlloyFraction`] if `ge_fraction` is non-finite or outside
    /// `[0.0, 1.0]`.
    pub fn sige(ge_fraction: f64) -> Result<Self, MaterialError> {
        let thermal = SemiconductorThermalModel::sige(ge_fraction)?;
        let bandgap = VarshniBandgapModel::sige(ge_fraction)?;

        Ok(Self::new(thermal, bandgap))
    }

    /// Wurtzite gallium nitride (`GaN`) material preset.
    #[must_use]
    pub fn gan() -> Self {
        Self::new(SemiconductorThermalModel::gan(), VarshniBandgapModel::gan())
    }

    /// Bulk 4H silicon carbide (`4H-SiC`) material preset.
    #[must_use]
    pub fn sic_4h() -> Self {
        Self::new(
            SemiconductorThermalModel::sic_4h(),
            VarshniBandgapModel::sic_4h(),
        )
    }

    /// Bulk gallium arsenide (`GaAs`) material preset.
    #[must_use]
    pub fn gaas() -> Self {
        Self::new(
            SemiconductorThermalModel::gaas(),
            VarshniBandgapModel::gaas(),
        )
    }

    /// Evaluate the thermal conductivity `κ(T)` at `temp`.
    ///
    /// # Errors
    ///
    /// Forwards errors from [`SemiconductorThermalModel::thermal_conductivity`].
    pub fn thermal_conductivity(
        &self,
        temp: Temperature,
    ) -> Result<ThermalConductivity, MaterialError> {
        self.thermal.thermal_conductivity(temp)
    }

    /// Evaluate the bandgap `E_g(T)` as a typed SI [`Energy`].
    ///
    /// # Errors
    ///
    /// Forwards errors from [`VarshniBandgapModel::bandgap`].
    pub fn bandgap(&self, temp: Temperature) -> Result<Energy, MaterialError> {
        self.bandgap.bandgap(temp)
    }

    /// Evaluate the bandgap `E_g(T)` in electronvolts (`eV`).
    ///
    /// # Errors
    ///
    /// Forwards errors from [`VarshniBandgapModel::bandgap_ev`].
    pub fn bandgap_ev(&self, temp: Temperature) -> Result<f64, MaterialError> {
        self.bandgap.bandgap_ev(temp)
    }
}

fn validate_alloy_fraction(ge_fraction: f64) -> Result<f64, MaterialError> {
    if !ge_fraction.is_finite() || !(0.0..=1.0).contains(&ge_fraction) {
        return Err(MaterialError::InvalidAlloyFraction {
            fraction: ge_fraction,
        });
    }

    Ok(ge_fraction)
}
