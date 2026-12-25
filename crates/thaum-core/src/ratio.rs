//! Engineering ratios expressed in percent, parts per million, and parts per billion.

#[cfg(feature = "alloc")]
use crate::ParseQuantityError;
use crate::format::normalize_zero;
use crate::{
    Accumulable, FloatClassification, LinearKind, Number, Quantity, SumAlgorithm, Tolerance,
    ToleranceValue, Zero, kinds,
};
#[cfg(feature = "alloc")]
use alloc::format;
use broomstick_core::Magnitude;
use core::fmt;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};
#[cfg(feature = "alloc")]
use core::str::FromStr;

/// A percentage value (`%`), stored directly in percent units (`4.5` means `4.5 %`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct Percent(f64);

/// Parts per million (`ppm`), stored directly in ppm units (`12.0` means `12 ppm`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct Ppm(f64);

/// Parts per billion (`ppb`), stored directly in ppb units (`25.0` means `25 ppb`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct Ppb(f64);

macro_rules! impl_ratio_type {
    ($ty:ident, $scale:expr, $unit:literal, $doc_name:literal) => {
        impl $ty {
            /// Zero value.
            pub const ZERO: Self = Self(0.0);

            #[doc = concat!("Construct from a value already expressed in ", $doc_name, " (`", $unit, "`).")]
            #[inline]
            pub const fn new(value: f64) -> Self {
                Self(value)
            }

            #[doc = concat!("Return the numeric value expressed in ", $doc_name, " (`", $unit, "`).")]
            #[inline]
            pub const fn value(self) -> f64 {
                self.0
            }

            #[doc = concat!("Convert a dimensionless fraction (where `1.0` is unity) into ", $doc_name, ".")]
            #[inline]
            pub fn from_fraction(fraction: f64) -> Self {
                Self(fraction * $scale)
            }

            /// Convert to a dimensionless fraction (where `1.0` is unity).
            #[inline]
            pub fn to_fraction(self) -> f64 {
                self.0 / $scale
            }

            /// Return `true` if the value is neither infinite nor `NaN`.
            #[inline]
            pub fn is_finite(self) -> bool {
                self.0.is_finite()
            }

            /// Return `true` if the value is `NaN`.
            #[inline]
            pub fn is_nan(self) -> bool {
                self.0.is_nan()
            }

            /// Return `true` if the value is positive or negative infinity.
            #[inline]
            pub fn is_infinite(self) -> bool {
                self.0.is_infinite()
            }

            /// Absolute value.
            #[inline]
            pub fn abs(self) -> Self {
                Self(Magnitude::abs(self.0))
            }

            /// Return the minimum of `self` and `other`.
            #[inline]
            pub fn min(self, other: Self) -> Self {
                Self(self.0.min(other.0))
            }

            /// Return the maximum of `self` and `other`.
            #[inline]
            pub fn max(self, other: Self) -> Self {
                Self(self.0.max(other.0))
            }

            /// Return `true` if `self` and `other` agree within `tolerance`.
            #[inline]
            pub fn is_close(self, other: Self, tolerance: Tolerance<crate::f64::Ratio>) -> bool {
                tolerance.is_close(self, other)
            }
        }

        impl Zero for $ty {
            const ZERO: Self = Self(0.0);

            #[inline]
            fn is_zero(&self) -> bool {
                self.0 == 0.0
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

        impl ToleranceValue<crate::f64::Ratio> for $ty {
            fn tolerance_error(
                self,
                expected: Self,
                absolute: crate::f64::Ratio,
                relative: f64,
            ) -> f64 {
                crate::tolerance::scaled_error(
                    self.to_fraction(),
                    expected.to_fraction(),
                    absolute.0,
                    relative,
                )
            }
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
            type Output = Number<f64>;
            #[inline]
            fn div(self, rhs: Self) -> Number<f64> {
                Number::from_inner(self.0 / rhs.0)
            }
        }

        impl<K: LinearKind> Mul<Quantity<K, f64>> for $ty {
            type Output = Quantity<K, f64>;
            #[inline]
            fn mul(self, rhs: Quantity<K, f64>) -> Quantity<K, f64> {
                Quantity::from_repr(rhs.0 * self.to_fraction())
            }
        }

        impl<K: LinearKind> Mul<$ty> for Quantity<K, f64> {
            type Output = Quantity<K, f64>;
            #[inline]
            fn mul(self, rhs: $ty) -> Quantity<K, f64> {
                Quantity::from_repr(self.0 * rhs.to_fraction())
            }
        }

        impl From<$ty> for Quantity<kinds::Ratio, f64> {
            #[inline]
            fn from(value: $ty) -> Self {
                Quantity::from_repr(value.to_fraction())
            }
        }

        impl From<Quantity<kinds::Ratio, f64>> for $ty {
            #[inline]
            fn from(value: Quantity<kinds::Ratio, f64>) -> Self {
                Self::from_fraction(value.0)
            }
        }

        impl Accumulable for $ty {
            type Total = Self;
            type State<A: SumAlgorithm> = A::State<f64>;

            fn start<A: SumAlgorithm>() -> Self::State<A> {
                A::start::<f64>()
            }

            fn accumulate<A: SumAlgorithm>(&self, state: &mut Self::State<A>) {
                A::add::<f64>(state, self.0);
            }

            fn merge<A: SumAlgorithm>(state: &mut Self::State<A>, other: Self::State<A>) {
                A::merge::<f64>(state, other);
            }

            fn finish<A: SumAlgorithm>(state: Self::State<A>) -> Self {
                Self(A::total::<f64>(state))
            }
        }

        crate::accumulation::default_sum!([] $ty);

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
                        $doc_name,
                        " value"
                    )));
                }
                serializer.collect_str(self)
            }
        }

        #[cfg(feature = "serde")]
        impl<'de> serde::Deserialize<'de> for $ty {
            fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                crate::serde_support::deserialize(deserializer, $doc_name)
            }
        }
    };
}

impl_ratio_type!(Percent, 100.0, "%", "percentage");
impl_ratio_type!(Ppm, 1e6, "ppm", "parts per million");
impl_ratio_type!(Ppb, 1e9, "ppb", "parts per billion");

impl From<Percent> for Ppm {
    #[inline]
    fn from(value: Percent) -> Self {
        Self(value.0 * 1e4)
    }
}

impl From<Percent> for Ppb {
    #[inline]
    fn from(value: Percent) -> Self {
        Self(value.0 * 1e7)
    }
}

impl From<Ppm> for Percent {
    #[inline]
    fn from(value: Ppm) -> Self {
        Self(value.0 / 1e4)
    }
}

impl From<Ppm> for Ppb {
    #[inline]
    fn from(value: Ppm) -> Self {
        Self(value.0 * 1e3)
    }
}

impl From<Ppb> for Ppm {
    #[inline]
    fn from(value: Ppb) -> Self {
        Self(value.0 / 1e3)
    }
}

impl From<Ppb> for Percent {
    #[inline]
    fn from(value: Ppb) -> Self {
        Self(value.0 / 1e7)
    }
}

#[cfg(feature = "alloc")]
impl FromStr for Percent {
    type Err = ParseQuantityError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let (v, unit) = crate::parsing::split_quantity(text)?;
        if unit != "%" && !unit.eq_ignore_ascii_case("pct") {
            return Err(ParseQuantityError::new(format!(
                "expected percentage (%), found units '{unit}'"
            )));
        }
        Ok(Self(v))
    }
}

#[cfg(feature = "alloc")]
impl FromStr for Ppm {
    type Err = ParseQuantityError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let (v, unit) = crate::parsing::split_quantity(text)?;
        if unit.eq_ignore_ascii_case("ppm") {
            Ok(Self(v))
        } else if unit.eq_ignore_ascii_case("ppb") {
            let scaled = v / 1e3;
            if v != 0.0 && scaled == 0.0 {
                return Err(ParseQuantityError::new(
                    "quantity is outside the representable range",
                ));
            }
            Ok(Self(scaled))
        } else {
            Err(ParseQuantityError::new(format!(
                "expected parts per million (ppm), found units '{unit}'"
            )))
        }
    }
}

#[cfg(feature = "alloc")]
impl FromStr for Ppb {
    type Err = ParseQuantityError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let (v, unit) = crate::parsing::split_quantity(text)?;
        if unit.eq_ignore_ascii_case("ppb") {
            Ok(Self(v))
        } else if unit.eq_ignore_ascii_case("ppm") {
            let scaled = v * 1e3;
            if !scaled.is_finite() {
                return Err(ParseQuantityError::new(
                    "quantity is outside the representable range",
                ));
            }
            Ok(Self(scaled))
        } else {
            Err(ParseQuantityError::new(format!(
                "expected parts per billion (ppb), found units '{unit}'"
            )))
        }
    }
}
