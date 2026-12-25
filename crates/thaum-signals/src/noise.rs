//! Strongly-typed analog/RF noise spectral density quantities (`V/√Hz`, `A/√Hz`, `V²/Hz`, `A²/Hz`).
//!
//! Amplitude spectral densities include a factor of `1/√Hz`, which requires
//! a fractional exponent in the SI dimensions.
//! Wrapping them in dedicated `#[repr(transparent)]` value types prevents confusing
//! `V/√Hz`, `V²/Hz`, and `V` while providing zero-overhead Ohm's law, transconductance
//! noise scaling, Johnson-Nyquist thermal noise, shot noise, uncorrelated RSS summation,
//! and bandwidth integration.

#[cfg(feature = "alloc")]
use alloc::{format, string::String};
use broomstick_core::{Elementary, Float};
use core::fmt;
use core::ops::{Add, AddAssign, Div, Mul, Sub, SubAssign};
#[cfg(feature = "alloc")]
use core::str::FromStr;
#[cfg(feature = "alloc")]
use thaum::ParseQuantityError;
use thaum::f64::{
    Current, ElectricalConductance, Frequency, Resistance, Temperature, Voltage, ampere,
    constants::si2019, coulomb, hertz, joule, ohm, siemens, volt,
};
use thaum::{FloatClassification, Zero};

/// Invalid physical inputs for noise-density calculations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum NoiseError {
    /// A named physical input (identified by the payload label) was negative or non-finite.
    #[error("expected finite nonnegative {0}")]
    Invalid(&'static str),
    /// Resistance was zero, negative, or non-finite in a thermal noise calculation.
    #[error("thermal noise requires finite positive resistance")]
    InvalidResistance,
    /// Noise calculation overflowed the finite `f64` range.
    #[error("noise calculation overflowed")]
    Overflow,
}

fn nonnegative(label: &'static str, value: f64) -> Result<f64, NoiseError> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(NoiseError::Invalid(label))
    }
}

/// Voltage noise amplitude spectral density in canonical SI units (`V/√Hz`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct VoltageNoiseDensity(f64);

/// Current noise amplitude spectral density in canonical SI units (`A/√Hz`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct CurrentNoiseDensity(f64);

/// Voltage power spectral density in canonical SI units (`V²/Hz`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct VoltagePsd(f64);

/// Current power spectral density in canonical SI units (`A²/Hz`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct CurrentPsd(f64);

// Retain the finite negative-input clamp without turning NaNs or -inf into silence.
fn noise_sqrt(value: f64) -> f64 {
    if value.is_finite() {
        Elementary::sqrt(value.max(0.0))
    } else {
        Elementary::sqrt(value)
    }
}

macro_rules! impl_noise_traits {
    ($ty:ident) => {
        impl FloatClassification for $ty {
            #[inline]
            fn is_finite(&self) -> bool {
                self.0.is_finite()
            }

            #[inline]
            fn is_nan(&self) -> bool {
                self.0.is_nan()
            }

            #[inline]
            fn is_infinite(&self) -> bool {
                self.0.is_infinite()
            }
        }

        impl broomstick_core::Coordinate for $ty {
            type Repr = f64;

            #[inline]
            fn into_scalar(self) -> f64 {
                self.0
            }

            #[inline]
            fn from_scalar(value: f64) -> Self {
                Self(value)
            }
        }

        impl thaum::Coordinate for $ty {
            type Scalar = f64;
        }
    };
}

macro_rules! impl_psd_zero {
    ($ty:ident) => {
        impl Zero for $ty {
            const ZERO: Self = Self(0.0);

            #[inline]
            fn is_zero(&self) -> bool {
                self.0 == 0.0
            }
        }
    };
}

impl_noise_traits!(VoltageNoiseDensity);
impl_noise_traits!(CurrentNoiseDensity);
impl_noise_traits!(VoltagePsd);
impl_noise_traits!(CurrentPsd);
impl_psd_zero!(VoltagePsd);
impl_psd_zero!(CurrentPsd);

impl VoltageNoiseDensity {
    /// Checked constructor rejecting negative or non-finite amplitude spectral density.
    ///
    /// # Errors
    ///
    /// Returns [`NoiseError::Invalid`] if `v_per_rthz` is negative or non-finite.
    pub fn try_from_v_per_rthz(v_per_rthz: f64) -> Result<Self, NoiseError> {
        nonnegative("amplitude spectral density", v_per_rthz).map(Self)
    }

    /// Take the square root of a finite nonnegative power spectral density.
    ///
    /// # Errors
    ///
    /// Returns [`NoiseError::Invalid`] if `psd` is negative or non-finite.
    pub fn try_from_psd_v2_per_hz(psd: f64) -> Result<Self, NoiseError> {
        Ok(Self(Elementary::sqrt(nonnegative(
            "power spectral density",
            psd,
        )?)))
    }

    /// Reject negative absolute temperature and invalid resistance.
    ///
    /// # Errors
    ///
    /// Returns [`NoiseError::Invalid`] if `t` is negative or non-finite in kelvin,
    /// [`NoiseError::InvalidResistance`] if `r` is not finite and strictly positive,
    /// or [`NoiseError::Overflow`] if the resulting density is not finite.
    pub fn try_thermal_johnson(r: Resistance, t: Temperature) -> Result<Self, NoiseError> {
        nonnegative("absolute temperature", t.as_kelvin())?;
        if !r.is_finite() || r.in_unit(ohm) <= 0.0 {
            return Err(NoiseError::InvalidResistance);
        }
        let noise = Self::thermal_johnson(r, t);
        noise
            .is_finite()
            .then_some(noise)
            .ok_or(NoiseError::Overflow)
    }

    /// Reject invalid input instead of clamping negative bandwidth to zero.
    ///
    /// # Errors
    ///
    /// Returns [`NoiseError::Invalid`] if `self` or `bandwidth` is negative or non-finite,
    /// or [`NoiseError::Overflow`] if the integrated voltage is not finite.
    pub fn try_integrated_rms(self, bandwidth: Frequency) -> Result<Voltage, NoiseError> {
        nonnegative("amplitude spectral density", self.0)?;
        nonnegative("bandwidth", bandwidth.in_unit(hertz))?;
        let value = self.integrated_rms(bandwidth);
        value
            .is_finite()
            .then_some(value)
            .ok_or(NoiseError::Overflow)
    }

    /// Zero voltage noise density (`0 V/√Hz`).
    pub const ZERO: Self = Self(0.0);

    /// Construct from volts per square-root hertz (`V/√Hz`).
    #[inline]
    pub const fn from_v_per_rthz(v_per_rthz: f64) -> Self {
        Self(v_per_rthz)
    }

    /// Construct from an `f32` value in `V/√Hz`, widening to `f64`.
    #[inline]
    pub const fn from_f32_v_per_rthz(v_per_rthz: f32) -> Self {
        Self(v_per_rthz as f64)
    }

    /// Construct from millivolts per square-root hertz (`mV/√Hz`).
    #[inline]
    pub fn from_mv_per_rthz(mv_per_rthz: f64) -> Self {
        Self(mv_per_rthz / 1e3)
    }

    /// Construct from microvolts per square-root hertz (`µV/√Hz`).
    #[inline]
    pub fn from_uv_per_rthz(uv_per_rthz: f64) -> Self {
        Self(uv_per_rthz / 1e6)
    }

    /// Construct from nanovolts per square-root hertz (`nV/√Hz`).
    #[inline]
    pub fn from_nv_per_rthz(nv_per_rthz: f64) -> Self {
        Self(nv_per_rthz / 1e9)
    }

    /// Construct from picovolts per square-root hertz (`pV/√Hz`).
    #[inline]
    pub fn from_pv_per_rthz(pv_per_rthz: f64) -> Self {
        Self(pv_per_rthz / 1e12)
    }

    /// Take the square root of a typed [`VoltagePsd`].
    #[inline]
    pub fn from_psd(psd: VoltagePsd) -> Self {
        Self::from_psd_v2_per_hz(psd.0)
    }

    /// Take the square root of a voltage power spectral density in `V²/Hz`.
    #[inline]
    pub fn from_psd_v2_per_hz(v2_per_hz: f64) -> Self {
        Self(noise_sqrt(v2_per_hz))
    }

    /// Johnson–Nyquist voltage noise density `√(4 k_B T R)` in `V/√Hz`.
    #[inline]
    pub fn thermal_johnson(r: Resistance, t: Temperature) -> Self {
        let kbt_j = (si2019::boltzmann_constant * t).in_unit(joule);
        let r_ohm = r.in_unit(ohm);
        Self(noise_sqrt(4.0 * kbt_j * r_ohm))
    }

    /// Return the noise density in `V/√Hz`.
    #[inline]
    pub const fn v_per_rthz(self) -> f64 {
        self.0
    }

    /// Return the noise density in `V/√Hz`, narrowed to `f32`.
    #[inline]
    pub const fn to_f32_v_per_rthz(self) -> f32 {
        self.0 as f32
    }

    /// Return the noise density in `mV/√Hz`.
    #[inline]
    pub fn mv_per_rthz(self) -> f64 {
        self.0 * 1e3
    }

    /// Return the noise density in `µV/√Hz`.
    #[inline]
    pub fn uv_per_rthz(self) -> f64 {
        self.0 * 1e6
    }

    /// Return the noise density in `nV/√Hz`.
    #[inline]
    pub fn nv_per_rthz(self) -> f64 {
        self.0 * 1e9
    }

    /// Return the noise density in `pV/√Hz`.
    #[inline]
    pub fn pv_per_rthz(self) -> f64 {
        self.0 * 1e12
    }

    /// Voltage power spectral density `S_v = vₙ²` as a typed [`VoltagePsd`].
    #[inline]
    pub fn psd(self) -> VoltagePsd {
        VoltagePsd(self.0 * self.0)
    }

    /// Voltage power spectral density `S_v = vₙ²` in `V²/Hz`.
    #[inline]
    pub fn psd_v2_per_hz(self) -> f64 {
        self.0 * self.0
    }

    /// Combine two uncorrelated voltage noise densities as `√(v₁² + v₂²)`.
    #[inline]
    pub fn rss(self, other: Self) -> Self {
        Self(Float::hypot(self.0, other.0))
    }

    /// RMS voltage `v_rms = vₙ √B` over equivalent noise bandwidth `B`.
    /// Finite negative bandwidth is clamped to zero. See [`Self::try_integrated_rms`].
    #[inline]
    pub fn integrated_rms(self, bandwidth: Frequency) -> Voltage {
        (self.0 * noise_sqrt(bandwidth.in_unit(hertz))) * volt
    }

    /// Return `true` if the underlying value is neither infinite nor `NaN`.
    #[inline]
    pub fn is_finite(self) -> bool {
        self.0.is_finite()
    }

    /// Return the minimum of `self` and `other`, following [`f64::min`] semantics.
    #[inline]
    pub fn min(self, other: Self) -> Self {
        Self(self.0.min(other.0))
    }

    /// Return the maximum of `self` and `other`, following [`f64::max`] semantics.
    #[inline]
    pub fn max(self, other: Self) -> Self {
        Self(self.0.max(other.0))
    }

    /// Format as an auto-prefixed ASCII wire string (e.g. `"8.5 nV/rtHz"`, `"0 V/rtHz"`).
    ///
    /// # Errors
    ///
    /// Returns an error message if `self` is not finite.
    #[cfg(feature = "alloc")]
    pub fn to_prefixed_string(self) -> Result<String, &'static str> {
        thaum::format_ascii_prefixed(self.0, "V/rtHz")
    }
}

impl CurrentNoiseDensity {
    /// Checked constructor rejecting negative or non-finite amplitude spectral density.
    ///
    /// # Errors
    ///
    /// Returns [`NoiseError::Invalid`] if `a_per_rthz` is negative or non-finite.
    pub fn try_from_a_per_rthz(a_per_rthz: f64) -> Result<Self, NoiseError> {
        nonnegative("amplitude spectral density", a_per_rthz).map(Self)
    }

    /// Take the square root of a finite nonnegative power spectral density.
    ///
    /// # Errors
    ///
    /// Returns [`NoiseError::Invalid`] if `psd` is negative or non-finite.
    pub fn try_from_psd_a2_per_hz(psd: f64) -> Result<Self, NoiseError> {
        Ok(Self(Elementary::sqrt(nonnegative(
            "power spectral density",
            psd,
        )?)))
    }

    /// Checked shot noise `√(2 q |I_DC|)` rejecting non-finite currents or overflow.
    ///
    /// # Errors
    ///
    /// Returns [`NoiseError::Invalid`] if `dc_current` is not finite,
    /// or [`NoiseError::Overflow`] if the resulting density is not finite.
    pub fn try_shot_noise(dc_current: Current) -> Result<Self, NoiseError> {
        let i_a = dc_current.in_unit(ampere);
        if !i_a.is_finite() {
            return Err(NoiseError::Invalid("DC current"));
        }
        let noise = Self::shot_noise(dc_current);
        noise
            .is_finite()
            .then_some(noise)
            .ok_or(NoiseError::Overflow)
    }

    /// Reject negative absolute temperature and invalid resistance.
    ///
    /// # Errors
    ///
    /// Returns [`NoiseError::Invalid`] if `t` is negative or non-finite in kelvin,
    /// [`NoiseError::InvalidResistance`] if `r` is not finite and strictly positive,
    /// or [`NoiseError::Overflow`] if the resulting density is not finite.
    pub fn try_thermal_johnson(r: Resistance, t: Temperature) -> Result<Self, NoiseError> {
        nonnegative("absolute temperature", t.as_kelvin())?;
        if !r.is_finite() || r.in_unit(ohm) <= 0.0 {
            return Err(NoiseError::InvalidResistance);
        }
        let noise = Self::thermal_johnson(r, t);
        noise
            .is_finite()
            .then_some(noise)
            .ok_or(NoiseError::Overflow)
    }

    /// Reject invalid input instead of clamping negative bandwidth to zero.
    ///
    /// # Errors
    ///
    /// Returns [`NoiseError::Invalid`] if `self` or `bandwidth` is negative or non-finite,
    /// or [`NoiseError::Overflow`] if the integrated current is not finite.
    pub fn try_integrated_rms(self, bandwidth: Frequency) -> Result<Current, NoiseError> {
        nonnegative("amplitude spectral density", self.0)?;
        nonnegative("bandwidth", bandwidth.in_unit(hertz))?;
        let value = self.integrated_rms(bandwidth);
        value
            .is_finite()
            .then_some(value)
            .ok_or(NoiseError::Overflow)
    }

    /// Zero current noise density (`0 A/√Hz`).
    pub const ZERO: Self = Self(0.0);

    /// Construct from amperes per square-root hertz (`A/√Hz`).
    #[inline]
    pub const fn from_a_per_rthz(a_per_rthz: f64) -> Self {
        Self(a_per_rthz)
    }

    /// Construct from an `f32` value in `A/√Hz`, widening to `f64`.
    #[inline]
    pub const fn from_f32_a_per_rthz(a_per_rthz: f32) -> Self {
        Self(a_per_rthz as f64)
    }

    /// Construct from milliamperes per square-root hertz (`mA/√Hz`).
    #[inline]
    pub fn from_ma_per_rthz(ma_per_rthz: f64) -> Self {
        Self(ma_per_rthz / 1e3)
    }

    /// Construct from microamperes per square-root hertz (`µA/√Hz`).
    #[inline]
    pub fn from_ua_per_rthz(ua_per_rthz: f64) -> Self {
        Self(ua_per_rthz / 1e6)
    }

    /// Construct from nanoamperes per square-root hertz (`nA/√Hz`).
    #[inline]
    pub fn from_na_per_rthz(na_per_rthz: f64) -> Self {
        Self(na_per_rthz / 1e9)
    }

    /// Construct from picoamperes per square-root hertz (`pA/√Hz`).
    #[inline]
    pub fn from_pa_per_rthz(pa_per_rthz: f64) -> Self {
        Self(pa_per_rthz / 1e12)
    }

    /// Construct from femtoamperes per square-root hertz (`fA/√Hz`).
    #[inline]
    pub fn from_fa_per_rthz(fa_per_rthz: f64) -> Self {
        Self(fa_per_rthz / 1e15)
    }

    /// Take the square root of a typed [`CurrentPsd`].
    #[inline]
    pub fn from_psd(psd: CurrentPsd) -> Self {
        Self::from_psd_a2_per_hz(psd.0)
    }

    /// Take the square root of a current power spectral density in `A²/Hz`.
    #[inline]
    pub fn from_psd_a2_per_hz(a2_per_hz: f64) -> Self {
        Self(noise_sqrt(a2_per_hz))
    }

    /// Shot noise current density `√(2 q |I_DC|)` in `A/√Hz`, where `q` is the elementary charge.
    #[inline]
    pub fn shot_noise(dc_current: Current) -> Self {
        let q_c = si2019::elementary_charge.in_unit(coulomb);
        let i_a = dc_current.in_unit(ampere).abs();
        Self(Elementary::sqrt(2.0 * q_c * i_a))
    }

    /// Johnson–Nyquist current noise density `√(4 k_B T / R)` in `A/√Hz`.
    #[inline]
    pub fn thermal_johnson(r: Resistance, t: Temperature) -> Self {
        let kbt_j = (si2019::boltzmann_constant * t).in_unit(joule);
        let r_ohm = r.in_unit(ohm);
        Self(noise_sqrt(4.0 * kbt_j / r_ohm))
    }

    /// Return the noise density in `A/√Hz`.
    #[inline]
    pub const fn a_per_rthz(self) -> f64 {
        self.0
    }

    /// Return the noise density in `A/√Hz`, narrowed to `f32`.
    #[inline]
    pub const fn to_f32_a_per_rthz(self) -> f32 {
        self.0 as f32
    }

    /// Return the noise density in `mA/√Hz`.
    #[inline]
    pub fn ma_per_rthz(self) -> f64 {
        self.0 * 1e3
    }

    /// Return the noise density in `µA/√Hz`.
    #[inline]
    pub fn ua_per_rthz(self) -> f64 {
        self.0 * 1e6
    }

    /// Return the noise density in `nA/√Hz`.
    #[inline]
    pub fn na_per_rthz(self) -> f64 {
        self.0 * 1e9
    }

    /// Return the noise density in `pA/√Hz`.
    #[inline]
    pub fn pa_per_rthz(self) -> f64 {
        self.0 * 1e12
    }

    /// Return the noise density in `fA/√Hz`.
    #[inline]
    pub fn fa_per_rthz(self) -> f64 {
        self.0 * 1e15
    }

    /// Current power spectral density `S_i = iₙ²` as a typed [`CurrentPsd`].
    #[inline]
    pub fn psd(self) -> CurrentPsd {
        CurrentPsd(self.0 * self.0)
    }

    /// Current power spectral density `S_i = iₙ²` in `A²/Hz`.
    #[inline]
    pub fn psd_a2_per_hz(self) -> f64 {
        self.0 * self.0
    }

    /// Combine two uncorrelated current noise densities as `√(i₁² + i₂²)`.
    #[inline]
    pub fn rss(self, other: Self) -> Self {
        Self(Float::hypot(self.0, other.0))
    }

    /// RMS current `i_rms = iₙ √B` over equivalent noise bandwidth `B`.
    /// Finite negative bandwidth is clamped to zero. See [`Self::try_integrated_rms`].
    #[inline]
    pub fn integrated_rms(self, bandwidth: Frequency) -> Current {
        (self.0 * noise_sqrt(bandwidth.in_unit(hertz))) * ampere
    }

    /// Return `true` if the underlying value is neither infinite nor `NaN`.
    #[inline]
    pub fn is_finite(self) -> bool {
        self.0.is_finite()
    }

    /// Return the minimum of `self` and `other`, following [`f64::min`] semantics.
    #[inline]
    pub fn min(self, other: Self) -> Self {
        Self(self.0.min(other.0))
    }

    /// Return the maximum of `self` and `other`, following [`f64::max`] semantics.
    #[inline]
    pub fn max(self, other: Self) -> Self {
        Self(self.0.max(other.0))
    }

    /// Format as an auto-prefixed ASCII wire string (e.g. `"1.2 pA/rtHz"`, `"0 A/rtHz"`).
    ///
    /// # Errors
    ///
    /// Returns an error message if `self` is not finite.
    #[cfg(feature = "alloc")]
    pub fn to_prefixed_string(self) -> Result<String, &'static str> {
        thaum::format_ascii_prefixed(self.0, "A/rtHz")
    }
}

impl VoltagePsd {
    /// Zero voltage power spectral density (`0 V²/Hz`).
    pub const ZERO: Self = Self(0.0);

    /// Construct from volts squared per hertz (`V²/Hz`).
    #[inline]
    pub const fn from_v2_per_hz(v2_per_hz: f64) -> Self {
        Self(v2_per_hz)
    }

    /// Checked constructor rejecting negative or non-finite power spectral density.
    ///
    /// # Errors
    ///
    /// Returns [`NoiseError::Invalid`] if `v2_per_hz` is negative or non-finite.
    pub fn try_from_v2_per_hz(v2_per_hz: f64) -> Result<Self, NoiseError> {
        nonnegative("power spectral density", v2_per_hz).map(Self)
    }

    /// Return the power spectral density in `V²/Hz`.
    #[inline]
    pub const fn v2_per_hz(self) -> f64 {
        self.0
    }

    /// Take the square root to obtain [`VoltageNoiseDensity`] (`V/√Hz`), clamping finite negative values to zero.
    #[inline]
    pub fn sqrt(self) -> VoltageNoiseDensity {
        VoltageNoiseDensity::from_psd_v2_per_hz(self.0)
    }

    /// Checked square root to [`VoltageNoiseDensity`], rejecting negative or non-finite values.
    ///
    /// # Errors
    ///
    /// Returns [`NoiseError::Invalid`] if `self` is negative or non-finite.
    pub fn try_sqrt(self) -> Result<VoltageNoiseDensity, NoiseError> {
        VoltageNoiseDensity::try_from_psd_v2_per_hz(self.0)
    }

    /// Integrated voltage variance `S_v * B` in `V²`.
    #[inline]
    pub fn integrated_variance_v2(self, bandwidth: Frequency) -> f64 {
        self.0 * bandwidth.in_unit(hertz)
    }

    /// RMS voltage `√(S_v * B)` over equivalent noise bandwidth `B`.
    #[inline]
    pub fn integrated_rms(self, bandwidth: Frequency) -> Voltage {
        noise_sqrt(self.0 * bandwidth.in_unit(hertz)) * volt
    }

    /// Checked RMS voltage `√(S_v * B)` over equivalent noise bandwidth `B`.
    ///
    /// # Errors
    ///
    /// Returns [`NoiseError::Invalid`] if `self` or `bandwidth` is negative or non-finite,
    /// or [`NoiseError::Overflow`] if the integrated voltage is not finite.
    pub fn try_integrated_rms(self, bandwidth: Frequency) -> Result<Voltage, NoiseError> {
        nonnegative("power spectral density", self.0)?;
        nonnegative("bandwidth", bandwidth.in_unit(hertz))?;
        let out = self.integrated_rms(bandwidth);
        out.is_finite().then_some(out).ok_or(NoiseError::Overflow)
    }

    /// Return `true` if the underlying value is neither infinite nor `NaN`.
    #[inline]
    pub fn is_finite(self) -> bool {
        self.0.is_finite()
    }
}

impl CurrentPsd {
    /// Zero current power spectral density (`0 A²/Hz`).
    pub const ZERO: Self = Self(0.0);

    /// Construct from amperes squared per hertz (`A²/Hz`).
    #[inline]
    pub const fn from_a2_per_hz(a2_per_hz: f64) -> Self {
        Self(a2_per_hz)
    }

    /// Checked constructor rejecting negative or non-finite power spectral density.
    ///
    /// # Errors
    ///
    /// Returns [`NoiseError::Invalid`] if `a2_per_hz` is negative or non-finite.
    pub fn try_from_a2_per_hz(a2_per_hz: f64) -> Result<Self, NoiseError> {
        nonnegative("power spectral density", a2_per_hz).map(Self)
    }

    /// Return the power spectral density in `A²/Hz`.
    #[inline]
    pub const fn a2_per_hz(self) -> f64 {
        self.0
    }

    /// Take the square root to obtain [`CurrentNoiseDensity`] (`A/√Hz`), clamping finite negative values to zero.
    #[inline]
    pub fn sqrt(self) -> CurrentNoiseDensity {
        CurrentNoiseDensity::from_psd_a2_per_hz(self.0)
    }

    /// Checked square root to [`CurrentNoiseDensity`], rejecting negative or non-finite values.
    ///
    /// # Errors
    ///
    /// Returns [`NoiseError::Invalid`] if `self` is negative or non-finite.
    pub fn try_sqrt(self) -> Result<CurrentNoiseDensity, NoiseError> {
        CurrentNoiseDensity::try_from_psd_a2_per_hz(self.0)
    }

    /// Integrated current variance `S_i * B` in `A²`.
    #[inline]
    pub fn integrated_variance_a2(self, bandwidth: Frequency) -> f64 {
        self.0 * bandwidth.in_unit(hertz)
    }

    /// RMS current `√(S_i * B)` over equivalent noise bandwidth `B`.
    #[inline]
    pub fn integrated_rms(self, bandwidth: Frequency) -> Current {
        noise_sqrt(self.0 * bandwidth.in_unit(hertz)) * ampere
    }

    /// Checked RMS current `√(S_i * B)` over equivalent noise bandwidth `B`.
    ///
    /// # Errors
    ///
    /// Returns [`NoiseError::Invalid`] if `self` or `bandwidth` is negative or non-finite,
    /// or [`NoiseError::Overflow`] if the integrated current is not finite.
    pub fn try_integrated_rms(self, bandwidth: Frequency) -> Result<Current, NoiseError> {
        nonnegative("power spectral density", self.0)?;
        nonnegative("bandwidth", bandwidth.in_unit(hertz))?;
        let out = self.integrated_rms(bandwidth);
        out.is_finite().then_some(out).ok_or(NoiseError::Overflow)
    }

    /// Return `true` if the underlying value is neither infinite nor `NaN`.
    #[inline]
    pub fn is_finite(self) -> bool {
        self.0.is_finite()
    }
}

macro_rules! impl_psd_ops {
    ($ty:ident) => {
        impl Add for $ty {
            type Output = Self;
            #[inline]
            fn add(self, rhs: Self) -> Self {
                Self(self.0 + rhs.0)
            }
        }
        impl Sub for $ty {
            type Output = Self;
            #[inline]
            fn sub(self, rhs: Self) -> Self {
                Self(self.0 - rhs.0)
            }
        }
        impl AddAssign for $ty {
            #[inline]
            fn add_assign(&mut self, rhs: Self) {
                self.0 += rhs.0;
            }
        }
        impl SubAssign for $ty {
            #[inline]
            fn sub_assign(&mut self, rhs: Self) {
                self.0 -= rhs.0;
            }
        }
        impl Mul<f64> for $ty {
            type Output = Self;
            #[inline]
            fn mul(self, rhs: f64) -> Self {
                Self(self.0 * rhs)
            }
        }
        impl Mul<$ty> for f64 {
            type Output = $ty;
            #[inline]
            fn mul(self, rhs: $ty) -> $ty {
                $ty(self * rhs.0)
            }
        }
        impl Div<f64> for $ty {
            type Output = Self;
            #[inline]
            fn div(self, rhs: f64) -> Self {
                Self(self.0 / rhs)
            }
        }
    };
}

impl_psd_ops!(VoltagePsd);
impl_psd_ops!(CurrentPsd);

/// Ohm's law for noise spectral densities: `(A/√Hz) * Ω = V/√Hz`.
impl Mul<Resistance> for CurrentNoiseDensity {
    type Output = VoltageNoiseDensity;

    #[inline]
    fn mul(self, rhs: Resistance) -> VoltageNoiseDensity {
        VoltageNoiseDensity(self.0 * rhs.in_unit(ohm).abs())
    }
}

/// Ohm's law for noise spectral densities: `Ω * (A/√Hz) = V/√Hz`.
impl Mul<CurrentNoiseDensity> for Resistance {
    type Output = VoltageNoiseDensity;

    #[inline]
    fn mul(self, rhs: CurrentNoiseDensity) -> VoltageNoiseDensity {
        VoltageNoiseDensity(self.in_unit(ohm).abs() * rhs.0)
    }
}

/// Ohm's law for noise spectral densities: `(V/√Hz) / Ω = A/√Hz`.
impl Div<Resistance> for VoltageNoiseDensity {
    type Output = CurrentNoiseDensity;

    #[inline]
    fn div(self, rhs: Resistance) -> CurrentNoiseDensity {
        CurrentNoiseDensity(self.0 / rhs.in_unit(ohm).abs())
    }
}

/// Transconductance noise scaling: `(V/√Hz) * S = A/√Hz`.
impl Mul<ElectricalConductance> for VoltageNoiseDensity {
    type Output = CurrentNoiseDensity;

    #[inline]
    fn mul(self, rhs: ElectricalConductance) -> CurrentNoiseDensity {
        CurrentNoiseDensity(self.0 * rhs.in_unit(siemens).abs())
    }
}

/// Transconductance noise scaling: `S * (V/√Hz) = A/√Hz`.
impl Mul<VoltageNoiseDensity> for ElectricalConductance {
    type Output = CurrentNoiseDensity;

    #[inline]
    fn mul(self, rhs: VoltageNoiseDensity) -> CurrentNoiseDensity {
        CurrentNoiseDensity(self.in_unit(siemens).abs() * rhs.0)
    }
}

/// Input-referred voltage noise from current noise and transconductance: `(A/√Hz) / S = V/√Hz`.
impl Div<ElectricalConductance> for CurrentNoiseDensity {
    type Output = VoltageNoiseDensity;

    #[inline]
    fn div(self, rhs: ElectricalConductance) -> VoltageNoiseDensity {
        VoltageNoiseDensity(self.0 / rhs.in_unit(siemens).abs())
    }
}

/// Optimal noise-matching source resistance `R_opt = vₙ / iₙ`.
impl Div<CurrentNoiseDensity> for VoltageNoiseDensity {
    type Output = Resistance;

    #[inline]
    fn div(self, rhs: CurrentNoiseDensity) -> Resistance {
        (self.0 / rhs.0) * ohm
    }
}

macro_rules! impl_noise_gain_ops {
    ($ty:ident) => {
        impl Mul<f64> for $ty {
            type Output = Self;

            #[inline]
            fn mul(self, gain: f64) -> Self {
                Self(self.0 * gain.abs())
            }
        }

        impl Mul<$ty> for f64 {
            type Output = $ty;

            #[inline]
            fn mul(self, rhs: $ty) -> $ty {
                $ty(self.abs() * rhs.0)
            }
        }

        impl Div<f64> for $ty {
            type Output = Self;

            #[inline]
            fn div(self, gain: f64) -> Self {
                Self(self.0 / gain.abs())
            }
        }
    };
}

macro_rules! impl_noise_display {
    ($ty:ident, $unit:literal) => {
        impl fmt::Display for $ty {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                fmt::Display::fmt(&thaum::format::normalize_zero(self.0), f)?;
                f.write_str(" ")?;
                f.write_str($unit)
            }
        }
    };
}

impl_noise_gain_ops!(VoltageNoiseDensity);
impl_noise_gain_ops!(CurrentNoiseDensity);

impl_noise_display!(VoltageNoiseDensity, "V/√Hz");
impl_noise_display!(CurrentNoiseDensity, "A/√Hz");
impl_noise_display!(VoltagePsd, "V^2/Hz");
impl_noise_display!(CurrentPsd, "A^2/Hz");

fn matches_compact_ascii_case(text: &str, expected_lower: &str) -> bool {
    let mut actual = text.chars().filter(|c| !c.is_whitespace());
    for expected in expected_lower.chars() {
        match actual.next() {
            Some(ch) if ch.to_ascii_lowercase() == expected => {}
            _ => return false,
        }
    }

    actual.next().is_none()
}

/// Parse the same spectral units for scalars and series. Whitespace around
/// the slash is allowed, but `m A` is a product and `Pa` means pascal.
#[doc(hidden)]
pub fn spectral_unit(unit: &str) -> Option<(&'static str, Option<thaum::SiPrefix>)> {
    let (lhs, rhs) = unit.split_once('/')?;
    let mut chars = lhs.trim().chars();
    let symbol = match chars.next_back()? {
        'A' => "A/rtHz",
        'V' => "V/rtHz",
        _ => return None,
    };
    let prefix = match chars.as_str() {
        "" => None,
        "K" => Some(thaum::SiPrefix::Kilo), // Legacy spelling on noise inputs.
        prefix => Some(thaum::SiPrefix::from_symbol(prefix)?),
    };
    let valid_denominator = ["√hz", "rthz", "sqrt(hz)", "hz^0.5", "hz^(1/2)"]
        .into_iter()
        .any(|expected| matches_compact_ascii_case(rhs, expected));
    valid_denominator.then_some((symbol, prefix))
}

/// Parse power spectral density units (`V^2/Hz`, `nV^2/Hz`, `A^2/Hz`, `pA²/Hz`, etc.).
/// Note that a prefix on `V^2` scales quadratically: `1 nV^2/Hz = (1e-9 V)^2 / Hz = 1e-18 V^2/Hz`.
#[doc(hidden)]
pub fn psd_unit(unit: &str) -> Option<(&'static str, Option<thaum::SiPrefix>)> {
    let (lhs, rhs) = unit.split_once('/')?;
    if !matches_compact_ascii_case(rhs, "hz") {
        return None;
    }
    let lhs_trimmed = lhs.trim();
    let base = lhs_trimmed
        .strip_suffix("^2")
        .or_else(|| lhs_trimmed.strip_suffix('²'))?;
    let mut chars = base.chars();
    let symbol = match chars.next_back()? {
        'V' => "V^2/Hz",
        'A' => "A^2/Hz",
        _ => return None,
    };
    let prefix = match chars.as_str() {
        "" => None,
        prefix => Some(thaum::SiPrefix::from_symbol(prefix)?),
    };
    Some((symbol, prefix))
}

#[cfg(feature = "alloc")]
fn parse_spectral_density(
    text: &str,
    base_symbol: &str,
    expected_label: &str,
) -> Result<f64, ParseQuantityError> {
    let (v, unit) = thaum::parsing::split_quantity(text)?;
    if v < 0.0 {
        return Err(ParseQuantityError::new(format!(
            "{expected_label} cannot be negative"
        )));
    }
    let (_, prefix) = spectral_unit(unit)
        .filter(|(symbol, _)| *symbol == base_symbol)
        .ok_or_else(|| {
            ParseQuantityError::new(format!("expected {expected_label}, found units '{unit}'"))
        })?;
    let si = prefix.map_or(v, |prefix| prefix.to_base(v));
    if !si.is_finite() || (v != 0.0 && si == 0.0) {
        return Err(ParseQuantityError::new(
            "quantity is outside the representable range",
        ));
    }
    Ok(si)
}

#[cfg(feature = "alloc")]
fn parse_psd(
    text: &str,
    base_symbol: &str,
    expected_label: &str,
) -> Result<f64, ParseQuantityError> {
    let (v, unit) = thaum::parsing::split_quantity(text)?;
    if v < 0.0 {
        return Err(ParseQuantityError::new(format!(
            "{expected_label} cannot be negative"
        )));
    }
    let (_, prefix) = psd_unit(unit)
        .filter(|(symbol, _)| *symbol == base_symbol)
        .ok_or_else(|| {
            ParseQuantityError::new(format!("expected {expected_label}, found units '{unit}'"))
        })?;
    let si = match prefix {
        None => v,
        Some(p) => {
            let factor = p.factor();
            v * (factor * factor)
        }
    };
    if !si.is_finite() || (v != 0.0 && si == 0.0) {
        return Err(ParseQuantityError::new(
            "quantity is outside the representable range",
        ));
    }
    Ok(si)
}

#[cfg(feature = "alloc")]
macro_rules! impl_noise_from_str {
    ($ty:ident, $parser:ident, $symbol:literal, $label:literal) => {
        impl FromStr for $ty {
            type Err = ParseQuantityError;

            fn from_str(text: &str) -> Result<Self, Self::Err> {
                $parser(text, $symbol, $label).map(Self)
            }
        }
    };
}

#[cfg(feature = "alloc")]
impl_noise_from_str!(
    VoltageNoiseDensity,
    parse_spectral_density,
    "V/rtHz",
    "voltage noise density (V/rtHz)"
);
#[cfg(feature = "alloc")]
impl_noise_from_str!(
    CurrentNoiseDensity,
    parse_spectral_density,
    "A/rtHz",
    "current noise density (A/rtHz)"
);
#[cfg(feature = "alloc")]
impl_noise_from_str!(
    VoltagePsd,
    parse_psd,
    "V^2/Hz",
    "voltage power spectral density (V^2/Hz)"
);
#[cfg(feature = "alloc")]
impl_noise_from_str!(
    CurrentPsd,
    parse_psd,
    "A^2/Hz",
    "current power spectral density (A^2/Hz)"
);

#[cfg(feature = "serde")]
macro_rules! impl_noise_density_serde {
    ($ty:ident, $label:literal) => {
        impl serde::Serialize for $ty {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                let formatted = self
                    .to_prefixed_string()
                    .map_err(serde::ser::Error::custom)?;
                serializer.serialize_str(&formatted)
            }
        }

        impl<'de> serde::Deserialize<'de> for $ty {
            fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                thaum::serde_prefixed::deserialize_quantity(deserializer, $label)
            }
        }
    };
}

#[cfg(feature = "serde")]
macro_rules! impl_noise_psd_serde {
    ($ty:ident, $err_label:literal, $label:literal) => {
        impl serde::Serialize for $ty {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                if !self.0.is_finite() {
                    return Err(serde::ser::Error::custom(concat!(
                        "cannot serialize a non-finite ",
                        $err_label,
                        " value"
                    )));
                }
                serializer.collect_str(self)
            }
        }

        impl<'de> serde::Deserialize<'de> for $ty {
            fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                thaum::serde_prefixed::deserialize_quantity(deserializer, $label)
            }
        }
    };
}

#[cfg(feature = "serde")]
impl_noise_density_serde!(VoltageNoiseDensity, "voltage noise density (V/rtHz)");
#[cfg(feature = "serde")]
impl_noise_density_serde!(CurrentNoiseDensity, "current noise density (A/rtHz)");
#[cfg(feature = "serde")]
impl_noise_psd_serde!(
    VoltagePsd,
    "voltage PSD",
    "voltage power spectral density (V^2/Hz)"
);
#[cfg(feature = "serde")]
impl_noise_psd_serde!(
    CurrentPsd,
    "current PSD",
    "current power spectral density (A^2/Hz)"
);
