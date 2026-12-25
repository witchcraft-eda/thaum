//! Strongly-typed logarithmic level, ratio, and octave/decade quantities.
//!
//! Prevents silently mixing relative decibel gains/attenuations (`dB`), absolute
//! power levels (`dBm`, `dBW`), voltage levels (`dBV`, `dBuV`, `dBu`), digital
//! full-scale levels (`dBFS`), impedance levels (`dBΩ`), carrier-relative levels
//! (`dBc`), spectral densities (`dBc/Hz`, `dBm/Hz`), roll-off slopes (`dB/dec`),
//! noise figures (`NF`), nepers (`Np`), octaves/decades, and linear quantities.

use std::fmt;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};
use std::str::FromStr;
use thaum::f64::{
    Frequency, Power, Resistance, Temperature, TemperatureDifference, Voltage, delta_kelvin, hertz,
    ohm, volt, watt,
};
use thaum::format::normalize_zero;
use thaum::{
    FloatClassification, LocalValue, ParseQuantityError, Tolerance, ToleranceValue, UncertainValue,
    Zero,
};

/// Reference RMS voltage for `0 dBu` (`1 mW` dissipated in `600 Ω`, i.e. `√0.6 V`).
const DBU_REF_VOLT: f64 = 0.774_596_669_241_483_4;
/// `20 / ln(10)`: decibels per neper.
const DB_PER_NEPER: f64 = 20.0 / std::f64::consts::LN_10;
/// `log2(10)`: octaves per decade.
const OCTAVES_PER_DECADE: f64 = std::f64::consts::LOG2_10;

/// Invalid inputs or range failures in checked logarithmic conversions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum LogError {
    #[error("logarithmic conversion requires a finite positive input")]
    NonPositiveInput,
    #[error("logarithmic value must be finite")]
    NonFinite,
    #[error("logarithmic conversion overflowed or underflowed the representable range")]
    Overflow,
    #[error("impedance must be finite and strictly positive")]
    InvalidImpedance,
    #[error("noise factor must be finite and at least 1.0")]
    InvalidNoiseFactor,
}

fn checked_log10_scaled(scale: f64, positive: f64) -> Result<f64, LogError> {
    if !positive.is_finite() || positive <= 0.0 {
        return Err(LogError::NonPositiveInput);
    }
    let out = scale * positive.log10();
    out.is_finite().then_some(out).ok_or(LogError::Overflow)
}

fn checked_pow10(exponent: f64) -> Result<f64, LogError> {
    if !exponent.is_finite() {
        return Err(LogError::NonFinite);
    }
    let out = 10.0_f64.powf(exponent);
    if !out.is_finite() || out == 0.0 {
        return Err(LogError::Overflow);
    }
    Ok(out)
}

fn log10_power_sum(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    if !hi.is_finite() {
        return hi;
    }
    if lo == f64::NEG_INFINITY {
        return hi;
    }
    let diff = (lo - hi) / 10.0;
    hi + (10.0 / std::f64::consts::LN_10) * 10.0_f64.powf(diff).ln_1p()
}

fn log10_power_sum_slice(values: &[f64]) -> f64 {
    if values.is_empty() {
        return f64::NEG_INFINITY;
    }
    let mut hi = f64::NEG_INFINITY;
    for &v in values {
        if v.is_nan() {
            return f64::NAN;
        }
        if v > hi {
            hi = v;
        }
    }
    if !hi.is_finite() {
        return hi;
    }
    let mut sum = 0.0_f64;
    for &v in values {
        if v == f64::NEG_INFINITY {
            continue;
        }
        sum += 10.0_f64.powf((v - hi) / 10.0);
    }
    hi + 10.0 * sum.log10()
}

/// A relative logarithmic ratio in decibels (`dB`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct Decibel(f64);

/// An absolute power level referenced to `1 mW` (`dBm`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct Dbm(f64);

/// An absolute power level referenced to `1 W` (`dBW`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct Dbw(f64);

/// An absolute RMS voltage level referenced to `1 V` (`dBV`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct Dbv(f64);

/// An absolute RMS voltage level referenced to `1 µV` (`dBuV`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct Dbuv(f64);

/// An absolute RMS voltage level referenced to `√0.6 V ≈ 0.7746 V` (`dBu`, 1 mW into 600 Ω).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct Dbu(f64);

/// A digital signal level relative to full scale (`dBFS`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct Dbfs(f64);

/// An impedance or transimpedance magnitude referenced to `1 Ω` (`dBΩ` / `dBohm`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct DbOhm(f64);

/// A carrier-relative logarithmic level (`dBc`), e.g. harmonic spurs (`HD2`, `HD3`) or `SFDR`.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct Dbc(f64);

/// Single-sideband phase-noise spectral density (`dBc/Hz`) or VCO figure of merit.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct DbcPerHz(f64);

/// Absolute power spectral density (`dBm/Hz`), e.g. thermal noise floor `-174 dBm/Hz`.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct DbmPerHz(f64);

/// Filter roll-off or gain slope in decibels per decade (`dB/dec`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct DbPerDecade(f64);

/// Receiver or amplifier noise figure (`NF = 10 log10(F)` in `dB`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct NoiseFigure(f64);

/// Natural-logarithm amplitude ratio in nepers (`Np`, `1 Np = 20 / ln(10) dB`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct Neper(f64);

/// Base-2 logarithmic frequency interval in octaves (`oct`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct Octave(f64);

/// Base-10 logarithmic frequency interval in decades (`dec`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct Decade(f64);

macro_rules! impl_common_log_value {
    ($ty:ident, $unit:literal, $serde_label:literal) => {
        impl $ty {
            pub const ZERO: Self = Self(0.0);

            #[inline]
            pub const fn new(value: f64) -> Self {
                Self(value)
            }

            #[inline]
            pub const fn from_f32(value: f32) -> Self {
                Self(value as f64)
            }

            #[inline]
            pub const fn value(self) -> f64 {
                self.0
            }

            #[inline]
            pub const fn to_f32(self) -> f32 {
                self.0 as f32
            }

            #[inline]
            pub fn is_finite(self) -> bool {
                self.0.is_finite()
            }

            #[inline]
            pub fn is_nan(self) -> bool {
                self.0.is_nan()
            }

            #[inline]
            pub fn is_infinite(self) -> bool {
                self.0.is_infinite()
            }

            #[inline]
            pub fn min(self, other: Self) -> Self {
                Self(self.0.min(other.0))
            }

            #[inline]
            pub fn max(self, other: Self) -> Self {
                Self(self.0.max(other.0))
            }

            #[inline]
            pub fn clamp(self, min: Self, max: Self) -> Self {
                Self(self.0.clamp(min.0, max.0))
            }
        }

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

        impl fmt::Display for $ty {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                fmt::Display::fmt(&normalize_zero(self.0), f)?;
                f.write_str(" ")?;
                f.write_str($unit)
            }
        }

        #[cfg(feature = "serde")]
        impl serde::Serialize for $ty {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                if !self.0.is_finite() {
                    return Err(serde::ser::Error::custom(concat!(
                        "cannot serialize a non-finite ",
                        $serde_label,
                        " value"
                    )));
                }
                serializer.collect_str(self)
            }
        }

        #[cfg(feature = "serde")]
        impl<'de> serde::Deserialize<'de> for $ty {
            fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                thaum::serde_prefixed::deserialize_quantity(deserializer, $serde_label)
            }
        }
    };
}

macro_rules! impl_linear_log_type {
    ($ty:ident, $unit:literal, $serde_label:literal) => {
        impl_common_log_value!($ty, $unit, $serde_label);

        impl $ty {
            #[inline]
            pub fn abs(self) -> Self {
                Self(self.0.abs())
            }
        }

        impl Zero for $ty {
            const ZERO: Self = Self(0.0);

            #[inline]
            fn is_zero(&self) -> bool {
                self.0 == 0.0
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

        impl Neg for $ty {
            type Output = Self;
            #[inline]
            fn neg(self) -> Self {
                Self(-self.0)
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

        impl MulAssign<f64> for $ty {
            #[inline]
            fn mul_assign(&mut self, rhs: f64) {
                self.0 *= rhs;
            }
        }

        impl Div<f64> for $ty {
            type Output = Self;
            #[inline]
            fn div(self, rhs: f64) -> Self {
                Self(self.0 / rhs)
            }
        }

        impl DivAssign<f64> for $ty {
            #[inline]
            fn div_assign(&mut self, rhs: f64) {
                self.0 /= rhs;
            }
        }

        impl Div for $ty {
            type Output = f64;
            #[inline]
            fn div(self, rhs: Self) -> f64 {
                self.0 / rhs.0
            }
        }
    };
}

macro_rules! impl_referenced_db_type {
    ($ty:ident, $unit:literal, $serde_label:literal) => {
        impl_common_log_value!($ty, $unit, $serde_label);

        impl $ty {
            #[inline]
            pub fn is_close(self, other: Self, tolerance: Tolerance<Decibel>) -> bool {
                tolerance.is_close(self, other)
            }
        }

        impl LocalValue for $ty {
            type Scalar = f64;
            type Difference = Decibel;

            #[inline]
            fn nominal_si_f64(self) -> f64 {
                self.0
            }

            #[inline]
            fn try_from_nominal_si_f64(si: f64) -> Option<Self> {
                si.is_finite().then_some(Self(si))
            }
        }

        impl UncertainValue for $ty {
            #[inline]
            fn from_nominal_si_f64(si: f64) -> Self {
                Self(si)
            }
        }

        impl ToleranceValue<Decibel> for $ty {
            fn tolerance_error(self, expected: Self, absolute: Decibel, relative: f64) -> f64 {
                Decibel(self.0).tolerance_error(Decibel(expected.0), absolute, relative)
            }
        }

        impl Sub for $ty {
            type Output = Decibel;
            #[inline]
            fn sub(self, rhs: Self) -> Decibel {
                Decibel(self.0 - rhs.0)
            }
        }

        impl Add<Decibel> for $ty {
            type Output = Self;
            #[inline]
            fn add(self, rhs: Decibel) -> Self {
                Self(self.0 + rhs.0)
            }
        }

        impl Sub<Decibel> for $ty {
            type Output = Self;
            #[inline]
            fn sub(self, rhs: Decibel) -> Self {
                Self(self.0 - rhs.0)
            }
        }

        impl AddAssign<Decibel> for $ty {
            #[inline]
            fn add_assign(&mut self, rhs: Decibel) {
                self.0 += rhs.0;
            }
        }

        impl SubAssign<Decibel> for $ty {
            #[inline]
            fn sub_assign(&mut self, rhs: Decibel) {
                self.0 -= rhs.0;
            }
        }
    };
}

impl_linear_log_type!(Decibel, "dB", "decibel");
impl_linear_log_type!(DbPerDecade, "dB/dec", "decibels per decade");
impl_linear_log_type!(Neper, "Np", "neper");
impl_linear_log_type!(Octave, "oct", "octave");
impl_linear_log_type!(Decade, "dec", "decade");

impl_referenced_db_type!(Dbm, "dBm", "power level (dBm)");
impl_referenced_db_type!(Dbw, "dBW", "power level (dBW)");
impl_referenced_db_type!(Dbv, "dBV", "voltage level (dBV)");
impl_referenced_db_type!(Dbuv, "dBuV", "voltage level (dBuV)");
impl_referenced_db_type!(Dbu, "dBu", "voltage level (dBu)");
impl_referenced_db_type!(Dbfs, "dBFS", "full-scale level (dBFS)");
impl_referenced_db_type!(DbOhm, "dBohm", "impedance level (dBohm)");
impl_referenced_db_type!(Dbc, "dBc", "carrier-relative level (dBc)");
impl_referenced_db_type!(DbcPerHz, "dBc/Hz", "phase noise spectral density (dBc/Hz)");
impl_referenced_db_type!(DbmPerHz, "dBm/Hz", "power spectral density (dBm/Hz)");
impl_referenced_db_type!(NoiseFigure, "dB", "noise figure (dB)");

impl Decibel {
    /// Construct from a linear amplitude/voltage/current ratio: `20 * log10(|ratio|)`.
    #[inline]
    pub fn from_amplitude_ratio(ratio: f64) -> Self {
        Self(20.0 * ratio.abs().log10())
    }

    /// Checked amplitude ratio conversion rejecting non-positive or non-finite inputs.
    #[inline]
    pub fn try_from_amplitude_ratio(ratio: f64) -> Result<Self, LogError> {
        checked_log10_scaled(20.0, ratio).map(Self)
    }

    /// Construct from a linear power ratio: `10 * log10(ratio)`.
    #[inline]
    pub fn from_power_ratio(ratio: f64) -> Self {
        Self(10.0 * ratio.log10())
    }

    /// Checked power ratio conversion rejecting non-positive or non-finite inputs.
    #[inline]
    pub fn try_from_power_ratio(ratio: f64) -> Result<Self, LogError> {
        checked_log10_scaled(10.0, ratio).map(Self)
    }

    /// Convert back to a linear amplitude ratio: `10^(dB / 20)`.
    #[inline]
    pub fn to_amplitude_ratio(self) -> f64 {
        10.0_f64.powf(self.0 / 20.0)
    }

    /// Checked conversion to a finite, non-underflowing linear amplitude ratio.
    #[inline]
    pub fn try_to_amplitude_ratio(self) -> Result<f64, LogError> {
        checked_pow10(self.0 / 20.0)
    }

    /// Convert back to a linear power ratio: `10^(dB / 10)`.
    #[inline]
    pub fn to_power_ratio(self) -> f64 {
        10.0_f64.powf(self.0 / 10.0)
    }

    /// Checked conversion to a finite, non-underflowing linear power ratio.
    #[inline]
    pub fn try_to_power_ratio(self) -> Result<f64, LogError> {
        checked_pow10(self.0 / 10.0)
    }

    /// Convert from [`Neper`] (`1 Np = 20 / ln(10) dB`).
    #[inline]
    pub fn from_neper(np: Neper) -> Self {
        Self(np.0 * DB_PER_NEPER)
    }

    /// Convert to [`Neper`].
    #[inline]
    pub fn to_neper(self) -> Neper {
        Neper(self.0 / DB_PER_NEPER)
    }

    /// Magnitude in decibels of a complex transfer/reflection coefficient (`20 * log10(|z|)`).
    #[cfg(feature = "linear")]
    #[inline]
    pub fn from_complex_amplitude(z: thaum::Complex<f64>) -> Self {
        Self(20.0 * z.norm().log10())
    }

    /// Checked magnitude in decibels of a nonzero finite complex amplitude.
    #[cfg(feature = "linear")]
    #[inline]
    pub fn try_from_complex_amplitude(z: thaum::Complex<f64>) -> Result<Self, LogError> {
        if !z.re.is_finite() || !z.im.is_finite() {
            return Err(LogError::NonFinite);
        }
        Self::try_from_amplitude_ratio(z.norm())
    }
}

impl Dbm {
    /// Convert a physical [`Power`] to `dBm`: `10 * log10(P / 1 mW)`.
    #[inline]
    pub fn from_power(power: Power) -> Self {
        Self(10.0 * power.in_unit(watt).log10() + 30.0)
    }

    /// Checked conversion from a finite positive [`Power`] to `dBm`.
    #[inline]
    pub fn try_from_power(power: Power) -> Result<Self, LogError> {
        let p = power.in_unit(watt);
        let dbw = checked_log10_scaled(10.0, p)?;
        let out = dbw + 30.0;
        out.is_finite()
            .then_some(Self(out))
            .ok_or(LogError::Overflow)
    }

    /// Convert `dBm` to a physical [`Power`]: `10^(dBm / 10) * 1 mW`.
    #[inline]
    pub fn to_power(self) -> Power {
        10.0_f64.powf((self.0 - 30.0) / 10.0) * watt
    }

    /// Checked conversion from `dBm` to a finite, nonzero [`Power`].
    #[inline]
    pub fn try_to_power(self) -> Result<Power, LogError> {
        checked_pow10((self.0 - 30.0) / 10.0).map(|w| w * watt)
    }

    /// Convert from [`Dbw`] (`0 dBW = 30 dBm`).
    #[inline]
    pub fn from_dbw(dbw: Dbw) -> Self {
        Self(dbw.0 + 30.0)
    }

    /// Convert to [`Dbw`] (`0 dBm = -30 dBW`).
    #[inline]
    pub fn to_dbw(self) -> Dbw {
        Dbw(self.0 - 30.0)
    }

    /// Convert an RMS [`Voltage`] across `impedance` to `dBm` (`P = V_rms² / R`).
    #[inline]
    pub fn from_rms_voltage(v_rms: Voltage, impedance: Resistance) -> Self {
        let v = v_rms.in_unit(volt).abs();
        let r = impedance.in_unit(ohm);
        Self(20.0 * v.log10() - 10.0 * r.log10() + 30.0)
    }

    /// Checked RMS [`Voltage`] and load [`Resistance`] to `dBm`.
    #[inline]
    pub fn try_from_rms_voltage(v_rms: Voltage, impedance: Resistance) -> Result<Self, LogError> {
        let r = impedance.in_unit(ohm);
        if !r.is_finite() || r <= 0.0 {
            return Err(LogError::InvalidImpedance);
        }
        let v = v_rms.in_unit(volt).abs();
        let dbv = checked_log10_scaled(20.0, v)?;
        let out = dbv - 10.0 * r.log10() + 30.0;
        out.is_finite()
            .then_some(Self(out))
            .ok_or(LogError::Overflow)
    }

    /// Convert `dBm` into the equivalent RMS [`Voltage`] across `impedance` (`V_rms = √(P R)`).
    #[inline]
    pub fn to_rms_voltage(self, impedance: Resistance) -> Voltage {
        let r = impedance.in_unit(ohm);
        (10.0_f64.powf((self.0 - 30.0) / 20.0) * r.sqrt()) * volt
    }

    /// Checked conversion to RMS [`Voltage`] across positive `impedance`.
    #[inline]
    pub fn try_to_rms_voltage(self, impedance: Resistance) -> Result<Voltage, LogError> {
        let r = impedance.in_unit(ohm);
        if !r.is_finite() || r <= 0.0 {
            return Err(LogError::InvalidImpedance);
        }
        let root_p = checked_pow10((self.0 - 30.0) / 20.0)?;
        let v = root_p * r.sqrt();
        if !v.is_finite() || v == 0.0 {
            return Err(LogError::Overflow);
        }
        Ok(v * volt)
    }

    /// Uncorrelated power sum `10 log10(10^(a/10) + 10^(b/10))` without overflow.
    #[inline]
    pub fn power_sum(self, other: Self) -> Self {
        Self(log10_power_sum(self.0, other.0))
    }

    /// Uncorrelated power sum over a slice of `dBm` levels without overflow.
    /// Returns `-∞ dBm` for an empty slice.
    pub fn power_sum_slice(levels: &[Self]) -> Self {
        // SAFETY-free: map via iterator into a tiny helper without unsafe casts.
        if levels.is_empty() {
            return Self(f64::NEG_INFINITY);
        }
        let raw: Vec<f64> = levels.iter().map(|l| l.0).collect();
        Self(log10_power_sum_slice(&raw))
    }
}

impl From<Dbw> for Dbm {
    #[inline]
    fn from(value: Dbw) -> Self {
        Self::from_dbw(value)
    }
}

impl From<Dbm> for Dbw {
    #[inline]
    fn from(value: Dbm) -> Self {
        value.to_dbw()
    }
}

impl Dbw {
    /// Convert a physical [`Power`] to `dBW`: `10 * log10(P / 1 W)`.
    #[inline]
    pub fn from_power(power: Power) -> Self {
        Self(10.0 * power.in_unit(watt).log10())
    }

    /// Checked conversion from a finite positive [`Power`] to `dBW`.
    #[inline]
    pub fn try_from_power(power: Power) -> Result<Self, LogError> {
        checked_log10_scaled(10.0, power.in_unit(watt)).map(Self)
    }

    /// Convert `dBW` to a physical [`Power`]: `10^(dBW / 10) * 1 W`.
    #[inline]
    pub fn to_power(self) -> Power {
        10.0_f64.powf(self.0 / 10.0) * watt
    }

    /// Checked conversion from `dBW` to a finite, nonzero [`Power`].
    #[inline]
    pub fn try_to_power(self) -> Result<Power, LogError> {
        checked_pow10(self.0 / 10.0).map(|w| w * watt)
    }

    #[inline]
    pub fn from_dbm(dbm: Dbm) -> Self {
        dbm.to_dbw()
    }

    #[inline]
    pub fn to_dbm(self) -> Dbm {
        Dbm::from_dbw(self)
    }

    /// Uncorrelated power sum `10 log10(10^(a/10) + 10^(b/10))` without overflow.
    #[inline]
    pub fn power_sum(self, other: Self) -> Self {
        Self(log10_power_sum(self.0, other.0))
    }
}

impl Dbv {
    /// Convert an RMS [`Voltage`] to `dBV`: `20 * log10(|V| / 1 V)`.
    #[inline]
    pub fn from_voltage(v: Voltage) -> Self {
        Self(20.0 * v.in_unit(volt).abs().log10())
    }

    /// Checked conversion from a finite nonzero [`Voltage`] to `dBV`.
    #[inline]
    pub fn try_from_voltage(v: Voltage) -> Result<Self, LogError> {
        checked_log10_scaled(20.0, v.in_unit(volt).abs()).map(Self)
    }

    /// Convert `dBV` to an RMS [`Voltage`]: `10^(dBV / 20) * 1 V`.
    #[inline]
    pub fn to_voltage(self) -> Voltage {
        10.0_f64.powf(self.0 / 20.0) * volt
    }

    /// Checked conversion from `dBV` to a finite nonzero [`Voltage`].
    #[inline]
    pub fn try_to_voltage(self) -> Result<Voltage, LogError> {
        checked_pow10(self.0 / 20.0).map(|v| v * volt)
    }

    #[inline]
    pub fn from_dbuv(dbuv: Dbuv) -> Self {
        Self(dbuv.0 - 120.0)
    }

    #[inline]
    pub fn to_dbuv(self) -> Dbuv {
        Dbuv(self.0 + 120.0)
    }

    #[inline]
    pub fn from_dbu(dbu: Dbu) -> Self {
        Self(dbu.0 + 20.0 * DBU_REF_VOLT.log10())
    }

    #[inline]
    pub fn to_dbu(self) -> Dbu {
        Dbu(self.0 - 20.0 * DBU_REF_VOLT.log10())
    }

    /// Convert `dBV` across `impedance` into `dBm`.
    #[inline]
    pub fn to_dbm(self, impedance: Resistance) -> Dbm {
        Dbm(self.0 - 10.0 * impedance.in_unit(ohm).log10() + 30.0)
    }

    /// Convert `dBm` across `impedance` into `dBV`.
    #[inline]
    pub fn from_dbm(dbm: Dbm, impedance: Resistance) -> Self {
        Self(dbm.0 + 10.0 * impedance.in_unit(ohm).log10() - 30.0)
    }

    /// Magnitude in `dBV` of a complex phasor [`Voltage`].
    #[cfg(feature = "linear")]
    #[inline]
    pub fn from_complex_voltage(z: thaum::Complex<Voltage>) -> Self {
        let mag = z.re.in_unit(volt).hypot(z.im.in_unit(volt));
        Self(20.0 * mag.log10())
    }
}

impl From<Dbuv> for Dbv {
    #[inline]
    fn from(value: Dbuv) -> Self {
        Self::from_dbuv(value)
    }
}

impl From<Dbv> for Dbuv {
    #[inline]
    fn from(value: Dbv) -> Self {
        value.to_dbuv()
    }
}

impl From<Dbu> for Dbv {
    #[inline]
    fn from(value: Dbu) -> Self {
        Self::from_dbu(value)
    }
}

impl From<Dbv> for Dbu {
    #[inline]
    fn from(value: Dbv) -> Self {
        value.to_dbu()
    }
}

impl Dbuv {
    /// Convert an RMS [`Voltage`] to `dBuV`: `20 * log10(|V| / 1 µV)`.
    #[inline]
    pub fn from_voltage(v: Voltage) -> Self {
        Self(20.0 * v.in_unit(volt).abs().log10() + 120.0)
    }

    #[inline]
    pub fn try_from_voltage(v: Voltage) -> Result<Self, LogError> {
        Dbv::try_from_voltage(v).map(Dbv::to_dbuv)
    }

    /// Convert `dBuV` to an RMS [`Voltage`]: `10^((dBuV - 120) / 20) * 1 V`.
    #[inline]
    pub fn to_voltage(self) -> Voltage {
        10.0_f64.powf((self.0 - 120.0) / 20.0) * volt
    }

    #[inline]
    pub fn try_to_voltage(self) -> Result<Voltage, LogError> {
        checked_pow10((self.0 - 120.0) / 20.0).map(|v| v * volt)
    }

    #[inline]
    pub fn from_dbv(dbv: Dbv) -> Self {
        dbv.to_dbuv()
    }

    #[inline]
    pub fn to_dbv(self) -> Dbv {
        Dbv::from_dbuv(self)
    }
}

impl Dbu {
    /// Convert an RMS [`Voltage`] to `dBu`: `20 * log10(|V| / √0.6 V)`.
    #[inline]
    pub fn from_voltage(v: Voltage) -> Self {
        Self(20.0 * (v.in_unit(volt).abs() / DBU_REF_VOLT).log10())
    }

    #[inline]
    pub fn try_from_voltage(v: Voltage) -> Result<Self, LogError> {
        checked_log10_scaled(20.0, v.in_unit(volt).abs() / DBU_REF_VOLT).map(Self)
    }

    /// Convert `dBu` to an RMS [`Voltage`].
    #[inline]
    pub fn to_voltage(self) -> Voltage {
        (10.0_f64.powf(self.0 / 20.0) * DBU_REF_VOLT) * volt
    }

    #[inline]
    pub fn try_to_voltage(self) -> Result<Voltage, LogError> {
        let v = checked_pow10(self.0 / 20.0)? * DBU_REF_VOLT;
        if !v.is_finite() || v == 0.0 {
            return Err(LogError::Overflow);
        }
        Ok(v * volt)
    }

    #[inline]
    pub fn from_dbv(dbv: Dbv) -> Self {
        dbv.to_dbu()
    }

    #[inline]
    pub fn to_dbv(self) -> Dbv {
        Dbv::from_dbu(self)
    }
}

impl Dbfs {
    /// Construct from a linear full-scale amplitude ratio: `20 * log10(|ratio|)`.
    #[inline]
    pub fn from_amplitude_ratio(ratio: f64) -> Self {
        Self(20.0 * ratio.abs().log10())
    }

    #[inline]
    pub fn try_from_amplitude_ratio(ratio: f64) -> Result<Self, LogError> {
        checked_log10_scaled(20.0, ratio).map(Self)
    }

    /// Construct from a linear full-scale power ratio: `10 * log10(ratio)`.
    #[inline]
    pub fn from_power_ratio(ratio: f64) -> Self {
        Self(10.0 * ratio.log10())
    }

    #[inline]
    pub fn try_from_power_ratio(ratio: f64) -> Result<Self, LogError> {
        checked_log10_scaled(10.0, ratio).map(Self)
    }

    #[inline]
    pub fn to_amplitude_ratio(self) -> f64 {
        10.0_f64.powf(self.0 / 20.0)
    }

    #[inline]
    pub fn try_to_amplitude_ratio(self) -> Result<f64, LogError> {
        checked_pow10(self.0 / 20.0)
    }

    #[inline]
    pub fn to_power_ratio(self) -> f64 {
        10.0_f64.powf(self.0 / 10.0)
    }

    #[inline]
    pub fn try_to_power_ratio(self) -> Result<f64, LogError> {
        checked_pow10(self.0 / 10.0)
    }

    #[inline]
    pub fn abs(self) -> Self {
        Self(self.0.abs())
    }
}

impl DbOhm {
    /// Convert a [`Resistance`] (or transimpedance magnitude) to `dBΩ`: `20 * log10(|R| / 1 Ω)`.
    #[inline]
    pub fn from_resistance(r: Resistance) -> Self {
        Self(20.0 * r.in_unit(ohm).abs().log10())
    }

    #[inline]
    pub fn try_from_resistance(r: Resistance) -> Result<Self, LogError> {
        checked_log10_scaled(20.0, r.in_unit(ohm)).map(Self)
    }

    /// Convert `dBΩ` to [`Resistance`]: `10^(dBΩ / 20) * 1 Ω`.
    #[inline]
    pub fn to_resistance(self) -> Resistance {
        10.0_f64.powf(self.0 / 20.0) * ohm
    }

    #[inline]
    pub fn try_to_resistance(self) -> Result<Resistance, LogError> {
        checked_pow10(self.0 / 20.0).map(|r| r * ohm)
    }

    /// Magnitude in `dBΩ` of a complex impedance.
    #[cfg(feature = "linear")]
    #[inline]
    pub fn from_complex_impedance(z: thaum::Complex<Resistance>) -> Self {
        let mag = z.re.in_unit(ohm).hypot(z.im.in_unit(ohm));
        Self(20.0 * mag.log10())
    }
}

impl Dbc {
    /// Construct from a linear amplitude ratio relative to carrier: `20 * log10(|V_spur / V_carrier|)`.
    #[inline]
    pub fn from_amplitude_ratio(ratio: f64) -> Self {
        Self(20.0 * ratio.abs().log10())
    }

    #[inline]
    pub fn try_from_amplitude_ratio(ratio: f64) -> Result<Self, LogError> {
        checked_log10_scaled(20.0, ratio).map(Self)
    }

    /// Construct from a linear power ratio relative to carrier: `10 * log10(P_spur / P_carrier)`.
    #[inline]
    pub fn from_power_ratio(ratio: f64) -> Self {
        Self(10.0 * ratio.log10())
    }

    #[inline]
    pub fn try_from_power_ratio(ratio: f64) -> Result<Self, LogError> {
        checked_log10_scaled(10.0, ratio).map(Self)
    }

    /// Convert back to a linear amplitude ratio relative to carrier: `10^(dBc / 20)`.
    #[inline]
    pub fn to_amplitude_ratio(self) -> f64 {
        10.0_f64.powf(self.0 / 20.0)
    }

    #[inline]
    pub fn try_to_amplitude_ratio(self) -> Result<f64, LogError> {
        checked_pow10(self.0 / 20.0)
    }

    /// Convert back to a linear power ratio relative to carrier: `10^(dBc / 10)`.
    #[inline]
    pub fn to_power_ratio(self) -> f64 {
        10.0_f64.powf(self.0 / 10.0)
    }

    #[inline]
    pub fn try_to_power_ratio(self) -> Result<f64, LogError> {
        checked_pow10(self.0 / 10.0)
    }

    #[inline]
    pub fn abs(self) -> Self {
        Self(self.0.abs())
    }
}

impl DbcPerHz {
    /// Construct from a linear SSB noise-to-carrier power density (1/Hz): `10 * log10(L_lin)`.
    #[inline]
    pub fn from_power_ratio_per_hz(ratio_per_hz: f64) -> Self {
        Self(10.0 * ratio_per_hz.log10())
    }

    #[inline]
    pub fn try_from_power_ratio_per_hz(ratio_per_hz: f64) -> Result<Self, LogError> {
        checked_log10_scaled(10.0, ratio_per_hz).map(Self)
    }

    /// Convert back to a linear SSB noise-to-carrier power density (1/Hz): `10^(L / 10)`.
    #[inline]
    pub fn to_power_ratio_per_hz(self) -> f64 {
        10.0_f64.powf(self.0 / 10.0)
    }

    #[inline]
    pub fn try_to_power_ratio_per_hz(self) -> Result<f64, LogError> {
        checked_pow10(self.0 / 10.0)
    }
}

impl DbmPerHz {
    /// Construct from linear power spectral density in `W/Hz`: `10 * log10(S_W_per_Hz) + 30`.
    #[inline]
    pub fn from_w_per_hz(w_per_hz: f64) -> Self {
        Self(10.0 * w_per_hz.log10() + 30.0)
    }

    #[inline]
    pub fn try_from_w_per_hz(w_per_hz: f64) -> Result<Self, LogError> {
        let out = checked_log10_scaled(10.0, w_per_hz)? + 30.0;
        out.is_finite()
            .then_some(Self(out))
            .ok_or(LogError::Overflow)
    }

    /// Convert to linear power spectral density in `W/Hz`.
    #[inline]
    pub fn to_w_per_hz(self) -> f64 {
        10.0_f64.powf((self.0 - 30.0) / 10.0)
    }

    #[inline]
    pub fn try_to_w_per_hz(self) -> Result<f64, LogError> {
        checked_pow10((self.0 - 30.0) / 10.0)
    }

    /// Integrate a flat PSD over equivalent noise bandwidth `B`: `PSD + 10 * log10(B)`.
    #[inline]
    pub fn integrated_power(self, bandwidth: Frequency) -> Dbm {
        Dbm(self.0 + 10.0 * bandwidth.in_unit(hertz).log10())
    }

    /// Checked integration of a flat PSD over positive bandwidth `B`.
    #[inline]
    pub fn try_integrated_power(self, bandwidth: Frequency) -> Result<Dbm, LogError> {
        if !self.0.is_finite() {
            return Err(LogError::NonFinite);
        }
        let bw_db = checked_log10_scaled(10.0, bandwidth.in_unit(hertz))?;
        let out = self.0 + bw_db;
        out.is_finite()
            .then_some(Dbm(out))
            .ok_or(LogError::Overflow)
    }
}

impl DbPerDecade {
    /// Convert a slope expressed in `dB/octave` to `dB/decade`.
    #[inline]
    pub fn from_db_per_octave(db_per_oct: f64) -> Self {
        Self(db_per_oct * OCTAVES_PER_DECADE)
    }

    /// Convert to `dB/octave`.
    #[inline]
    pub fn to_db_per_octave(self) -> f64 {
        self.0 / OCTAVES_PER_DECADE
    }
}

impl Mul<Decade> for DbPerDecade {
    type Output = Decibel;
    #[inline]
    fn mul(self, rhs: Decade) -> Decibel {
        Decibel(self.0 * rhs.0)
    }
}

impl Mul<DbPerDecade> for Decade {
    type Output = Decibel;
    #[inline]
    fn mul(self, rhs: DbPerDecade) -> Decibel {
        Decibel(self.0 * rhs.0)
    }
}

impl Mul<Octave> for DbPerDecade {
    type Output = Decibel;
    #[inline]
    fn mul(self, rhs: Octave) -> Decibel {
        Decibel(self.to_db_per_octave() * rhs.0)
    }
}

impl Mul<DbPerDecade> for Octave {
    type Output = Decibel;
    #[inline]
    fn mul(self, rhs: DbPerDecade) -> Decibel {
        Decibel(self.0 * rhs.to_db_per_octave())
    }
}

impl NoiseFigure {
    /// Construct from linear noise factor `F` (`NF = 10 log10(F)`).
    #[inline]
    pub fn from_noise_factor(factor: f64) -> Self {
        Self(10.0 * factor.log10())
    }

    /// Checked construction from linear noise factor `F >= 1.0`.
    #[inline]
    pub fn try_from_noise_factor(factor: f64) -> Result<Self, LogError> {
        if !factor.is_finite() || factor < 1.0 {
            return Err(LogError::InvalidNoiseFactor);
        }
        Ok(Self(10.0 * factor.log10()))
    }

    /// Linear noise factor `F = 10^(NF / 10)`.
    #[inline]
    pub fn to_noise_factor(self) -> f64 {
        10.0_f64.powf(self.0 / 10.0)
    }

    /// Equivalent input noise temperature `T_e = T_0 (F - 1)` at reference temperature `t0` (typically 290 K).
    #[inline]
    pub fn to_noise_temperature(self, t0: Temperature) -> TemperatureDifference {
        (t0.as_kelvin() * (self.to_noise_factor() - 1.0)) * delta_kelvin
    }

    /// Noise figure from equivalent input noise temperature `T_e` at reference `t0`.
    #[inline]
    pub fn from_noise_temperature(t_e: TemperatureDifference, t0: Temperature) -> Self {
        Self::from_noise_factor(1.0 + t_e.in_unit(delta_kelvin) / t0.as_kelvin())
    }

    /// Friis cascade formula `F_tot = F_1 + (F_2 - 1)/G_1 + (F_3 - 1)/(G_1 G_2) + ...`
    /// where each stage is `(noise_figure, available_power_gain_db)`.
    pub fn friis_cascade(stages: &[(NoiseFigure, Decibel)]) -> Result<Self, LogError> {
        if stages.is_empty() {
            return Ok(Self::ZERO);
        }
        let mut f_total = stages[0].0.to_noise_factor();
        if !f_total.is_finite() || f_total < 1.0 {
            return Err(LogError::InvalidNoiseFactor);
        }
        let mut cum_gain = stages[0].1.try_to_power_ratio()?;
        for &(nf, gain) in &stages[1..] {
            let fi = nf.to_noise_factor();
            if !fi.is_finite() || fi < 1.0 {
                return Err(LogError::InvalidNoiseFactor);
            }
            f_total += (fi - 1.0) / cum_gain;
            if !f_total.is_finite() {
                return Err(LogError::Overflow);
            }
            cum_gain *= gain.try_to_power_ratio()?;
            if !cum_gain.is_finite() || cum_gain == 0.0 {
                return Err(LogError::Overflow);
            }
        }
        Self::try_from_noise_factor(f_total)
    }
}

impl Neper {
    /// Construct from linear amplitude ratio: `ln(|ratio|)`.
    #[inline]
    pub fn from_amplitude_ratio(ratio: f64) -> Self {
        Self(ratio.abs().ln())
    }

    #[inline]
    pub fn try_from_amplitude_ratio(ratio: f64) -> Result<Self, LogError> {
        if !ratio.is_finite() || ratio <= 0.0 {
            return Err(LogError::NonPositiveInput);
        }
        Ok(Self(ratio.ln()))
    }

    /// Construct from linear power ratio: `0.5 * ln(ratio)`.
    #[inline]
    pub fn from_power_ratio(ratio: f64) -> Self {
        Self(0.5 * ratio.ln())
    }

    #[inline]
    pub fn to_amplitude_ratio(self) -> f64 {
        self.0.exp()
    }

    #[inline]
    pub fn to_power_ratio(self) -> f64 {
        (2.0 * self.0).exp()
    }

    #[inline]
    pub fn from_decibel(db: Decibel) -> Self {
        db.to_neper()
    }

    #[inline]
    pub fn to_decibel(self) -> Decibel {
        Decibel::from_neper(self)
    }
}

impl From<Decibel> for Neper {
    #[inline]
    fn from(value: Decibel) -> Self {
        value.to_neper()
    }
}

impl From<Neper> for Decibel {
    #[inline]
    fn from(value: Neper) -> Self {
        value.to_decibel()
    }
}

impl Octave {
    /// Number of octaves between frequencies `f1` and `f2`: `log2(f2 / f1)`.
    #[inline]
    pub fn from_frequencies(f1: Frequency, f2: Frequency) -> Self {
        Self((f2.in_unit(hertz) / f1.in_unit(hertz)).log2())
    }

    #[inline]
    pub fn from_frequency_ratio(ratio: f64) -> Self {
        Self(ratio.log2())
    }

    #[inline]
    pub fn try_from_frequency_ratio(ratio: f64) -> Result<Self, LogError> {
        if !ratio.is_finite() || ratio <= 0.0 {
            return Err(LogError::NonPositiveInput);
        }
        Ok(Self(ratio.log2()))
    }

    #[inline]
    pub fn to_frequency_ratio(self) -> f64 {
        self.0.exp2()
    }

    #[inline]
    pub fn to_decades(self) -> Decade {
        Decade(self.0 / OCTAVES_PER_DECADE)
    }
}

impl Decade {
    /// Number of decades between frequencies `f1` and `f2`: `log10(f2 / f1)`.
    #[inline]
    pub fn from_frequencies(f1: Frequency, f2: Frequency) -> Self {
        Self((f2.in_unit(hertz) / f1.in_unit(hertz)).log10())
    }

    #[inline]
    pub fn from_frequency_ratio(ratio: f64) -> Self {
        Self(ratio.log10())
    }

    #[inline]
    pub fn try_from_frequency_ratio(ratio: f64) -> Result<Self, LogError> {
        checked_log10_scaled(1.0, ratio).map(Self)
    }

    #[inline]
    pub fn to_frequency_ratio(self) -> f64 {
        10.0_f64.powf(self.0)
    }

    #[inline]
    pub fn to_octaves(self) -> Octave {
        Octave(self.0 * OCTAVES_PER_DECADE)
    }
}

impl From<Octave> for Decade {
    #[inline]
    fn from(value: Octave) -> Self {
        value.to_decades()
    }
}

impl From<Decade> for Octave {
    #[inline]
    fn from(value: Decade) -> Self {
        value.to_octaves()
    }
}

impl FromStr for Decibel {
    type Err = ParseQuantityError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let (v, unit) = thaum::parsing::split_quantity(text)?;
        if !unit.eq_ignore_ascii_case("db") {
            return Err(ParseQuantityError::new(format!(
                "expected decibel (dB), found units '{unit}'"
            )));
        }
        Ok(Self(v))
    }
}

impl FromStr for Dbm {
    type Err = ParseQuantityError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let (v, unit) = thaum::parsing::split_quantity(text)?;
        let offset = if unit.eq_ignore_ascii_case("dbm") {
            0.0
        } else if unit.eq_ignore_ascii_case("dbw") {
            30.0
        } else {
            return Err(ParseQuantityError::new(format!(
                "expected power level (dBm), found units '{unit}'"
            )));
        };
        let out = v + offset;
        if !out.is_finite() {
            return Err(ParseQuantityError::new(
                "quantity is outside the representable range",
            ));
        }
        Ok(Self(out))
    }
}

impl FromStr for Dbw {
    type Err = ParseQuantityError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let (v, unit) = thaum::parsing::split_quantity(text)?;
        let offset = if unit.eq_ignore_ascii_case("dbw") {
            0.0
        } else if unit.eq_ignore_ascii_case("dbm") {
            -30.0
        } else {
            return Err(ParseQuantityError::new(format!(
                "expected power level (dBW), found units '{unit}'"
            )));
        };
        let out = v + offset;
        if !out.is_finite() {
            return Err(ParseQuantityError::new(
                "quantity is outside the representable range",
            ));
        }
        Ok(Self(out))
    }
}

impl FromStr for Dbv {
    type Err = ParseQuantityError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let (v, unit) = thaum::parsing::split_quantity(text)?;
        let normalized: String = unit
            .chars()
            .map(|c| match c {
                'µ' | 'μ' => 'u',
                other => other,
            })
            .collect();
        let offset = if normalized.eq_ignore_ascii_case("dbv") {
            0.0
        } else if normalized.eq_ignore_ascii_case("dbuv") {
            -120.0
        } else {
            return Err(ParseQuantityError::new(format!(
                "expected voltage level (dBV), found units '{unit}'"
            )));
        };
        let out = v + offset;
        if !out.is_finite() {
            return Err(ParseQuantityError::new(
                "quantity is outside the representable range",
            ));
        }
        Ok(Self(out))
    }
}

impl FromStr for Dbuv {
    type Err = ParseQuantityError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let (v, unit) = thaum::parsing::split_quantity(text)?;
        let normalized: String = unit
            .chars()
            .map(|c| match c {
                'µ' | 'μ' => 'u',
                other => other,
            })
            .collect();
        let offset = if normalized.eq_ignore_ascii_case("dbuv") {
            0.0
        } else if normalized.eq_ignore_ascii_case("dbv") {
            120.0
        } else {
            return Err(ParseQuantityError::new(format!(
                "expected voltage level (dBuV), found units '{unit}'"
            )));
        };
        let out = v + offset;
        if !out.is_finite() {
            return Err(ParseQuantityError::new(
                "quantity is outside the representable range",
            ));
        }
        Ok(Self(out))
    }
}

impl FromStr for Dbu {
    type Err = ParseQuantityError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let (v, unit) = thaum::parsing::split_quantity(text)?;
        if !unit.eq_ignore_ascii_case("dbu") {
            return Err(ParseQuantityError::new(format!(
                "expected voltage level (dBu), found units '{unit}'"
            )));
        }
        Ok(Self(v))
    }
}

impl FromStr for Dbfs {
    type Err = ParseQuantityError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let (v, unit) = thaum::parsing::split_quantity(text)?;
        if !unit.eq_ignore_ascii_case("dbfs") {
            return Err(ParseQuantityError::new(format!(
                "expected full-scale level (dBFS), found units '{unit}'"
            )));
        }
        Ok(Self(v))
    }
}

impl FromStr for DbOhm {
    type Err = ParseQuantityError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let (v, unit) = thaum::parsing::split_quantity(text)?;
        let normalized = unit.replace(['Ω', 'Ω', 'ω'], "ohm");
        if !normalized.eq_ignore_ascii_case("dbohm") {
            return Err(ParseQuantityError::new(format!(
                "expected impedance level (dBohm), found units '{unit}'"
            )));
        }
        Ok(Self(v))
    }
}

impl FromStr for Dbc {
    type Err = ParseQuantityError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let (v, unit) = thaum::parsing::split_quantity(text)?;
        if !unit.eq_ignore_ascii_case("dbc") {
            return Err(ParseQuantityError::new(format!(
                "expected carrier-relative level (dBc), found units '{unit}'"
            )));
        }
        Ok(Self(v))
    }
}

impl FromStr for DbcPerHz {
    type Err = ParseQuantityError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let (v, unit) = thaum::parsing::split_quantity(text)?;
        let compact: String = unit.chars().filter(|c| !c.is_whitespace()).collect();
        if !compact.eq_ignore_ascii_case("dbc/hz") {
            return Err(ParseQuantityError::new(format!(
                "expected phase noise spectral density (dBc/Hz), found units '{unit}'"
            )));
        }
        Ok(Self(v))
    }
}

impl FromStr for DbmPerHz {
    type Err = ParseQuantityError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let (v, unit) = thaum::parsing::split_quantity(text)?;
        let compact: String = unit.chars().filter(|c| !c.is_whitespace()).collect();
        if !compact.eq_ignore_ascii_case("dbm/hz") {
            return Err(ParseQuantityError::new(format!(
                "expected power spectral density (dBm/Hz), found units '{unit}'"
            )));
        }
        Ok(Self(v))
    }
}

impl FromStr for DbPerDecade {
    type Err = ParseQuantityError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let (v, unit) = thaum::parsing::split_quantity(text)?;
        let compact: String = unit.chars().filter(|c| !c.is_whitespace()).collect();
        let lo = compact.to_ascii_lowercase();
        match lo.as_str() {
            "db/dec" | "db/decade" => Ok(Self(v)),
            "db/oct" | "db/octave" => {
                let scaled = v * OCTAVES_PER_DECADE;
                if !scaled.is_finite() {
                    return Err(ParseQuantityError::new(
                        "quantity is outside the representable range",
                    ));
                }
                Ok(Self(scaled))
            }
            _ => Err(ParseQuantityError::new(format!(
                "expected roll-off slope (dB/dec or dB/oct), found units '{unit}'"
            ))),
        }
    }
}

impl FromStr for NoiseFigure {
    type Err = ParseQuantityError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let (v, unit) = thaum::parsing::split_quantity(text)?;
        if !unit.eq_ignore_ascii_case("db") {
            return Err(ParseQuantityError::new(format!(
                "expected noise figure (dB), found units '{unit}'"
            )));
        }
        Ok(Self(v))
    }
}

impl FromStr for Neper {
    type Err = ParseQuantityError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let (v, unit) = thaum::parsing::split_quantity(text)?;
        if unit.eq_ignore_ascii_case("np") || unit.eq_ignore_ascii_case("neper") {
            Ok(Self(v))
        } else {
            Err(ParseQuantityError::new(format!(
                "expected neper (Np), found units '{unit}'"
            )))
        }
    }
}

impl FromStr for Octave {
    type Err = ParseQuantityError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let (v, unit) = thaum::parsing::split_quantity(text)?;
        let lo = unit.to_ascii_lowercase();
        if matches!(lo.as_str(), "oct" | "octave" | "octaves") {
            Ok(Self(v))
        } else {
            Err(ParseQuantityError::new(format!(
                "expected octave (oct), found units '{unit}'"
            )))
        }
    }
}

impl FromStr for Decade {
    type Err = ParseQuantityError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let (v, unit) = thaum::parsing::split_quantity(text)?;
        let lo = unit.to_ascii_lowercase();
        if matches!(lo.as_str(), "dec" | "decade" | "decades") {
            Ok(Self(v))
        } else {
            Err(ParseQuantityError::new(format!(
                "expected decade (dec), found units '{unit}'"
            )))
        }
    }
}
