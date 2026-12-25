//! Strongly-typed logarithmic level, ratio, and octave/decade quantities.
//!
//! Prevents silently mixing relative decibel gains/attenuations (`dB`), absolute
//! power levels (`dBm`, `dBW`), voltage levels (`dBV`, `dBuV`, `dBu`), digital
//! full-scale levels (`dBFS`), impedance levels (`dBΩ`), carrier-relative levels
//! (`dBc`), spectral densities (`dBc/Hz`, `dBm/Hz`), roll-off slopes (`dB/dec`),
//! noise figures (`NF`), nepers (`Np`), octaves/decades, and linear quantities.

use broomstick_core::Elementary;
use core::fmt;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};
use thaum::f64::{
    Frequency, Power, Resistance, Temperature, TemperatureDifference, Voltage, delta_kelvin, hertz,
    ohm, volt, watt,
};
use thaum::format::normalize_zero;
use thaum::{FloatClassification, LocalValue, Tolerance, ToleranceValue, UncertainValue, Zero};

/// Reference RMS voltage for `0 dBu` (`1 mW` dissipated in `600 Ω`, i.e. `√0.6 V`).
const DBU_REF_VOLT: f64 = 0.774_596_669_241_483_4;
/// `20 / ln(10)`: decibels per neper.
const DB_PER_NEPER: f64 = 20.0 / core::f64::consts::LN_10;
/// `log2(10)`: octaves per decade.
const OCTAVES_PER_DECADE: f64 = core::f64::consts::LOG2_10;

/// Invalid inputs or range failures in checked logarithmic conversions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum LogError {
    /// Input was zero, negative, or non-finite where a finite positive value is required.
    #[error("logarithmic conversion requires a finite positive input")]
    NonPositiveInput,
    /// Logarithmic value or input was `NaN` or infinite.
    #[error("logarithmic value must be finite")]
    NonFinite,
    /// Conversion result overflowed or underflowed the finite nonzero `f64` range.
    #[error("logarithmic conversion overflowed or underflowed the representable range")]
    Overflow,
    /// Reference or load impedance was zero, negative, or non-finite.
    #[error("impedance must be finite and strictly positive")]
    InvalidImpedance,
    /// Linear noise factor was non-finite or strictly less than `1.0`.
    #[error("noise factor must be finite and at least 1.0")]
    InvalidNoiseFactor,
}

fn checked_log10_scaled(scale: f64, positive: f64) -> Result<f64, LogError> {
    if !positive.is_finite() || positive <= 0.0 {
        return Err(LogError::NonPositiveInput);
    }

    let out = scale * Elementary::log10(positive);
    out.is_finite().then_some(out).ok_or(LogError::Overflow)
}

fn checked_pow10(exponent: f64) -> Result<f64, LogError> {
    if !exponent.is_finite() {
        return Err(LogError::NonFinite);
    }

    let out = Elementary::powf(10.0_f64, exponent);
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
    hi + (10.0 / core::f64::consts::LN_10) * Elementary::ln_1p(Elementary::powf(10.0_f64, diff))
}

fn log10_power_sum_slice<T>(values: &[T], get: impl Fn(&T) -> f64) -> f64 {
    if values.is_empty() {
        return f64::NEG_INFINITY;
    }

    let mut hi = f64::NEG_INFINITY;
    for item in values {
        let v = get(item);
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
    for item in values {
        let v = get(item);
        if v == f64::NEG_INFINITY {
            continue;
        }
        sum += Elementary::powf(10.0_f64, (v - hi) / 10.0);
    }

    hi + 10.0 * Elementary::log10(sum)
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
            #[doc = concat!("Zero value (`0 ", $unit, "`).")]
            pub const ZERO: Self = Self(0.0);

            #[doc = concat!("Construct from a raw `f64` value in `", $unit, "`.")]
            #[must_use]
            #[inline]
            pub const fn new(value: f64) -> Self {
                Self(value)
            }

            #[doc = concat!("Construct from an `f32` value in `", $unit, "`, widening to `f64`.")]
            #[must_use]
            #[inline]
            pub const fn from_f32(value: f32) -> Self {
                Self(value as f64)
            }

            #[doc = concat!("Return the underlying numeric value in `", $unit, "`.")]
            #[must_use]
            #[inline]
            pub const fn value(self) -> f64 {
                self.0
            }

            #[doc = concat!("Return the underlying numeric value in `", $unit, "`, narrowed to `f32`.")]
            #[must_use]
            #[inline]
            pub const fn to_f32(self) -> f32 {
                self.0 as f32
            }

            /// Return `true` if the underlying value is neither infinite nor `NaN`.
            #[must_use]
            #[inline]
            pub fn is_finite(self) -> bool {
                self.0.is_finite()
            }

            /// Return `true` if the underlying value is `NaN`.
            #[must_use]
            #[inline]
            pub fn is_nan(self) -> bool {
                self.0.is_nan()
            }

            /// Return `true` if the underlying value is positive or negative infinity.
            #[must_use]
            #[inline]
            pub fn is_infinite(self) -> bool {
                self.0.is_infinite()
            }

            /// Return the minimum of `self` and `other`, following [`f64::min`] semantics.
            #[must_use]
            #[inline]
            pub fn min(self, other: Self) -> Self {
                Self(self.0.min(other.0))
            }

            /// Return the maximum of `self` and `other`, following [`f64::max`] semantics.
            #[must_use]
            #[inline]
            pub fn max(self, other: Self) -> Self {
                Self(self.0.max(other.0))
            }

            /// Restrict `self` to the inclusive range `[min, max]`, following [`f64::clamp`] semantics.
            #[must_use]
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
            /// Return the absolute value of `self`.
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
            /// Return `true` if `self` and `other` agree within `tolerance`.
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

mod levels;
#[cfg(feature = "alloc")]
mod parse;
