//! Dimensionless values whose representation follows the selected quantity family.

use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use crate::{Coordinate, RealScalar};
use broomstick_core::{Elementary, Float, Magnitude};
/// Implementation hook for lifting a fixed SI value into a representation.
#[doc(hidden)]
pub trait ConstantRepresentation: Copy {
    fn constant_from_si(value: f64) -> Self;
}

impl<V: Coordinate> ConstantRepresentation for V
where
    V::Scalar: RealScalar,
{
    #[inline(always)]
    fn constant_from_si(value: f64) -> Self {
        V::from_si(V::Scalar::from_f64(value))
    }
}

use crate::{One, Zero};

/// A dimensionless number, backed by an ordinary float or a differentiable value.
///
/// Primitive coefficients use `f64`, giving unsuffixed literals a single inferred
/// type. They adopt this number's precision before arithmetic and comparisons. Thus
/// an `f64` coefficient combined with `Number<f32>` is rounded to `f32`; two
/// numbers with different representations cannot be combined implicitly.
/// Use [`Self::into_inner`] at an explicit boundary to primitive arithmetic.
///
/// ```
/// # extern crate thaum_core as thaum;
/// use thaum::f32::*;
/// let stretch = (15.0 * centimeter) / (10.0 * centimeter);
/// let correction = 1.0 + stretch * stretch;
/// assert_eq!(correction.into_inner(), 3.25_f32);
/// ```
///
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::Number;
/// let _ = Number::from(1.0_f32) + Number::from(2.0_f64);
/// ```
///
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::f64::*;
/// let _ = 1.0 + 2.0 * meter;
/// ```
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct Number<R>(pub(crate) R);

impl<R> Number<R> {
    /// Wrap a backing scalar or differentiable value as a dimensionless [`Number`].
    #[inline(always)]
    pub const fn from_inner(value: R) -> Self {
        Self(value)
    }

    /// Extract the backing representation. For a differentiated number this
    /// returns the complete dual, including its tangent.
    #[inline(always)]
    pub fn into_inner(self) -> R {
        self.0
    }
}

impl<R: Zero> Number<R> {
    /// Additive identity (`0`).
    pub const ZERO: Self = <Self as Zero>::ZERO;
}

impl<R: One + PartialEq> Number<R> {
    /// Multiplicative identity (`1`).
    pub const ONE: Self = <Self as One>::ONE;
}

impl<R: Zero> Zero for Number<R> {
    const ZERO: Self = Self(R::ZERO);

    fn is_zero(&self) -> bool {
        self.0.is_zero()
    }
}

impl<R: One + PartialEq> One for Number<R> {
    const ONE: Self = Self(R::ONE);

    fn is_one(&self) -> bool {
        self.0.is_one()
    }
}

// nalgebra needs both identities to initialize a dimensionless matrix.
#[cfg(feature = "num-traits")]
impl<R: Zero> num_traits::Zero for Number<R> {
    fn zero() -> Self {
        Self::ZERO
    }
    fn is_zero(&self) -> bool {
        Zero::is_zero(self)
    }
}

#[cfg(feature = "num-traits")]
impl<R: One + PartialEq> num_traits::One for Number<R> {
    fn one() -> Self {
        Self::ONE
    }
    fn is_one(&self) -> bool {
        One::is_one(self)
    }
}

/// Arithmetic needed to interpret a primitive coefficient in a number family.
#[doc(hidden)]
pub trait NumberRepresentation:
    Copy
    + ConstantRepresentation
    + PartialEq
    + Zero
    + One
    + Sub<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
}

impl<R> NumberRepresentation for R where
    R: Copy
        + ConstantRepresentation
        + PartialEq
        + Zero
        + One
        + Sub<Output = R>
        + Div<Output = R>
        + Neg<Output = R>
{
}

macro_rules! arithmetic {
    ($trait:ident, $method:ident, $assign:ident, $assign_method:ident, $op:tt) => {
        impl<R: $trait<Output = R>> $trait for Number<R> {
            type Output = Self;

            #[inline(always)]
            fn $method(self, rhs: Self) -> Self {
                Self(self.0 $op rhs.0)
            }
        }

        impl<R: Copy + $trait<Output = R>> $assign for Number<R> {
            #[inline(always)]
            fn $assign_method(&mut self, rhs: Self) {
                *self = *self $op rhs;
            }
        }

        impl<R: NumberRepresentation> $trait<f64> for Number<R> {
            type Output = Self;

            #[inline(always)]
            fn $method(self, rhs: f64) -> Self {
                Self(self.0 $op R::constant_from_si(rhs))
            }
        }

        impl<R: NumberRepresentation> $trait<Number<R>> for f64 {
            type Output = Number<R>;

            #[inline(always)]
            fn $method(self, rhs: Number<R>) -> Self::Output {
                Number(R::constant_from_si(self) $op rhs.0)
            }
        }

        impl<R: NumberRepresentation> $assign<f64> for Number<R> {
            #[inline(always)]
            fn $assign_method(&mut self, rhs: f64) {
                *self = *self $op rhs;
            }
        }
    };
}

arithmetic!(Add, add, AddAssign, add_assign, +);
arithmetic!(Sub, sub, SubAssign, sub_assign, -);
arithmetic!(Mul, mul, MulAssign, mul_assign, *);
arithmetic!(Div, div, DivAssign, div_assign, /);

impl<R: Neg<Output = R>> Neg for Number<R> {
    type Output = Self;

    #[inline(always)]
    fn neg(self) -> Self {
        Self(-self.0)
    }
}

impl<R: NumberRepresentation + PartialEq> PartialEq<f64> for Number<R> {
    fn eq(&self, rhs: &f64) -> bool {
        self.0 == R::constant_from_si(*rhs)
    }
}

impl<R: NumberRepresentation + PartialOrd> PartialOrd<f64> for Number<R> {
    fn partial_cmp(&self, rhs: &f64) -> Option<core::cmp::Ordering> {
        self.0.partial_cmp(&R::constant_from_si(*rhs))
    }
}

impl<R: NumberRepresentation + PartialEq> PartialEq<Number<R>> for f64 {
    fn eq(&self, rhs: &Number<R>) -> bool {
        rhs == self
    }
}

impl<R: NumberRepresentation + PartialOrd> PartialOrd<Number<R>> for f64 {
    fn partial_cmp(&self, rhs: &Number<R>) -> Option<core::cmp::Ordering> {
        R::constant_from_si(*self).partial_cmp(&rhs.0)
    }
}

macro_rules! formatting {
    ($trait:ident) => {
        impl<R: core::fmt::$trait> core::fmt::$trait for Number<R> {
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                core::fmt::$trait::fmt(&self.0, f)
            }
        }
    };
}
formatting!(Display);
formatting!(LowerExp);
formatting!(UpperExp);

impl<R: crate::Accumulable<Total = R>> crate::Accumulable for Number<R> {
    type Total = Self;
    type State<A: crate::SumAlgorithm> = R::State<A>;

    fn start<A: crate::SumAlgorithm>() -> Self::State<A> {
        R::start::<A>()
    }

    fn accumulate<A: crate::SumAlgorithm>(&self, state: &mut Self::State<A>) {
        self.0.accumulate::<A>(state);
    }

    fn merge<A: crate::SumAlgorithm>(state: &mut Self::State<A>, other: Self::State<A>) {
        R::merge::<A>(state, other);
    }

    fn finish<A: crate::SumAlgorithm>(state: Self::State<A>) -> Self {
        Self(R::finish::<A>(state))
    }
}

crate::accumulation::default_sum!([R: crate::Accumulable<Total = R>] Number<R>);

impl<R: One + PartialEq> core::iter::Product for Number<R> {
    fn product<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::one(), |a, b| a * b)
    }
}

impl<'a, R: One + PartialEq + Copy + 'a> core::iter::Product<&'a Self> for Number<R> {
    fn product<I: Iterator<Item = &'a Self>>(iter: I) -> Self {
        iter.copied().product()
    }
}

macro_rules! ordinary {
    ($scalar:ty, $bits:ty) => {
        #[cfg(feature = "model")]
        crate::__scalar_space!(Number<$scalar>, $scalar);

        impl From<$scalar> for Number<$scalar> {
            #[inline(always)]
            fn from(value: $scalar) -> Self {
                Self(value)
            }
        }

        impl From<Number<$scalar>> for $scalar {
            #[inline(always)]
            fn from(value: Number<$scalar>) -> Self {
                value.0
            }
        }

        impl broomstick_core::Coordinate for Number<$scalar> {
            type Repr = $scalar;
            #[inline(always)]
            fn into_scalar(self) -> $scalar {
                self.0
            }
            #[inline(always)]
            fn from_scalar(value: $scalar) -> Self {
                Self(value)
            }
        }

        impl crate::Coordinate for Number<$scalar> {
            type Scalar = $scalar;

            #[inline(always)]
            fn raw_coordinate_slice(
                values: &[Self],
            ) -> Option<crate::physical_quantity::RawSampleSlice<'_>> {
                crate::physical_quantity::number_sample_slice(values)
            }
        }

        impl crate::FloatClassification for Number<$scalar> {
            fn is_finite(&self) -> bool {
                self.0.is_finite()
            }
            fn is_nan(&self) -> bool {
                self.0.is_nan()
            }
            fn is_infinite(&self) -> bool {
                self.0.is_infinite()
            }
        }

        impl Number<$scalar> {
            /// Raw transmutation to the underlying IEEE-754 bit pattern.
            #[inline]
            pub const fn to_bits(self) -> $bits {
                self.0.to_bits()
            }
            /// Raw transmutation from an IEEE-754 bit pattern.
            #[inline]
            pub const fn from_bits(bits: $bits) -> Self {
                Self(<$scalar>::from_bits(bits))
            }
            /// Return `true` if `self` and `other` have identical IEEE-754 bit patterns.
            #[inline]
            pub const fn bits_eq(self, other: Self) -> bool {
                self.0.to_bits() == other.0.to_bits()
            }
            /// Absolute value.
            #[inline]
            pub fn abs(self) -> Self {
                Self(Magnitude::abs(self.0))
            }
            /// Sign of the number (`1.0`, `-1.0`, or `NaN`).
            #[inline]
            pub fn signum(self) -> Self {
                Self(Float::signum(self.0))
            }
            /// Return the minimum of `self` and `other`.
            #[inline]
            pub fn min(self, other: Self) -> Self {
                Self(Float::min(self.0, other.0))
            }
            /// Return the maximum of `self` and `other`.
            #[inline]
            pub fn max(self, other: Self) -> Self {
                Self(Float::max(self.0, other.0))
            }
            /// Restrict `self` to the inclusive range `[lower, upper]`.
            #[inline]
            pub fn clamp(self, lower: Self, upper: Self) -> Self {
                Self(Float::clamp(self.0, lower.0, upper.0))
            }
            /// Restrict `self` to `[lower, upper]`, returning `None` if `lower > upper` or unordered.
            #[inline]
            pub fn try_clamp(self, lower: Self, upper: Self) -> Option<Self> {
                if lower <= upper {
                    Some(Self(Float::clamp(self.0, lower.0, upper.0)))
                } else {
                    None
                }
            }
            /// Largest integer less than or equal to `self`.
            #[inline]
            pub fn floor(self) -> Self {
                Self(Float::floor(self.0))
            }
            /// Smallest integer greater than or equal to `self`.
            #[inline]
            pub fn ceil(self) -> Self {
                Self(Float::ceil(self.0))
            }
            /// Nearest integer, rounding half-way cases away from zero.
            #[inline]
            pub fn round(self) -> Self {
                Self(Float::round(self.0))
            }
            /// Integer part of `self`, discarding the fractional part.
            #[inline]
            pub fn trunc(self) -> Self {
                Self(Float::trunc(self.0))
            }
            /// Fractional part of `self`.
            #[inline]
            pub fn fract(self) -> Self {
                Self(Float::fract(self.0))
            }
            /// Multiplicative inverse (`1 / self`).
            #[inline]
            pub fn recip(self) -> Self {
                Self(Elementary::recip(self.0))
            }
            /// Euclidean distance `sqrt(self^2 + other^2)` without undue overflow or underflow.
            #[inline]
            pub fn hypot(self, other: Self) -> Self {
                Self(Float::hypot(self.0, other.0))
            }
            /// Square root.
            #[inline]
            pub fn sqrt(self) -> Self {
                Self(Elementary::sqrt(self.0))
            }
            /// Cube root.
            #[inline]
            pub fn cbrt(self) -> Self {
                Self(Elementary::cbrt(self.0))
            }
            /// Natural exponential (`e^self`).
            #[inline]
            pub fn exp(self) -> Self {
                Self(Elementary::exp(self.0))
            }
            /// Base-2 exponential (`2^self`).
            #[inline]
            pub fn exp2(self) -> Self {
                Self(Elementary::exp2(self.0))
            }
            /// Accurate `e^self - 1` for values near zero.
            #[inline]
            pub fn exp_m1(self) -> Self {
                Self(Elementary::exp_m1(self.0))
            }
            /// Natural logarithm.
            #[inline]
            pub fn ln(self) -> Self {
                Self(Elementary::ln(self.0))
            }
            /// Accurate `ln(1 + self)` for values near zero.
            #[inline]
            pub fn ln_1p(self) -> Self {
                Self(Elementary::ln_1p(self.0))
            }
            /// Base-2 logarithm.
            #[inline]
            pub fn log2(self) -> Self {
                Self(Elementary::log2(self.0))
            }
            /// Base-10 logarithm.
            #[inline]
            pub fn log10(self) -> Self {
                Self(Elementary::log10(self.0))
            }
            /// Raise `self` to an integer power.
            #[inline]
            pub fn powi(self, exponent: i32) -> Self {
                Self(Elementary::powi(self.0, exponent))
            }
            /// Raise `self` to a floating-point power.
            #[inline]
            pub fn powf(self, exponent: Self) -> Self {
                Self(Elementary::powf(self.0, exponent.0))
            }
            /// Sine (argument in radians).
            #[inline]
            pub fn sin(self) -> Self {
                Self(Elementary::sin(self.0))
            }
            /// Cosine (argument in radians).
            #[inline]
            pub fn cos(self) -> Self {
                Self(Elementary::cos(self.0))
            }
            /// Tangent (argument in radians).
            #[inline]
            pub fn tan(self) -> Self {
                Self(Elementary::tan(self.0))
            }
            /// Arcsine, returning radians in `[-pi/2, pi/2]`.
            #[inline]
            pub fn asin(self) -> Self {
                Self(Elementary::asin(self.0))
            }
            /// Arccosine, returning radians in `[0, pi]`.
            #[inline]
            pub fn acos(self) -> Self {
                Self(Elementary::acos(self.0))
            }
            /// Arctangent, returning radians in `[-pi/2, pi/2]`.
            #[inline]
            pub fn atan(self) -> Self {
                Self(Elementary::atan(self.0))
            }
            /// Four-quadrant arctangent of `self` (`y`) and `x`, returning radians in `[-pi, pi]`.
            #[inline]
            pub fn atan2(self, x: Self) -> Self {
                Self(Float::atan2(self.0, x.0))
            }
            /// Hyperbolic sine.
            #[inline]
            pub fn sinh(self) -> Self {
                Self(Elementary::sinh(self.0))
            }
            /// Hyperbolic cosine.
            #[inline]
            pub fn cosh(self) -> Self {
                Self(Elementary::cosh(self.0))
            }
            /// Hyperbolic tangent.
            #[inline]
            pub fn tanh(self) -> Self {
                Self(Elementary::tanh(self.0))
            }
            /// Inverse hyperbolic sine.
            #[inline]
            pub fn asinh(self) -> Self {
                Self(Elementary::asinh(self.0))
            }
            /// Inverse hyperbolic cosine.
            #[inline]
            pub fn acosh(self) -> Self {
                Self(Elementary::acosh(self.0))
            }
            /// Inverse hyperbolic tangent.
            #[inline]
            pub fn atanh(self) -> Self {
                Self(Elementary::atanh(self.0))
            }
            /// Return `true` if `self` is neither infinite nor `NaN`.
            #[inline]
            pub fn is_finite(self) -> bool {
                self.0.is_finite()
            }
            /// Return `true` if `self` is `NaN`.
            #[inline]
            pub fn is_nan(self) -> bool {
                self.0.is_nan()
            }
            /// Return `true` if `self` is positive or negative infinity.
            #[inline]
            pub fn is_infinite(self) -> bool {
                self.0.is_infinite()
            }
            /// Return `true` if `self` is strictly greater than zero.
            #[inline]
            pub fn is_positive(self) -> bool {
                self.0 > 0.0
            }
            /// Return `true` if `self` is greater than or equal to zero.
            #[inline]
            pub fn is_non_negative(self) -> bool {
                self.0 >= 0.0
            }
            /// Return `true` if `self` is strictly less than zero.
            #[inline]
            pub fn is_negative(self) -> bool {
                self.0 < 0.0
            }
        }

        #[cfg(feature = "serde")]
        impl serde::Serialize for Number<$scalar> {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                if !self.0.is_finite() {
                    return Err(serde::ser::Error::custom(
                        "cannot serialize a non-finite number",
                    ));
                }
                serde::Serialize::serialize(&self.0, serializer)
            }
        }

        #[cfg(feature = "serde")]
        impl<'de> serde::Deserialize<'de> for Number<$scalar> {
            fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                let value = <$scalar as serde::Deserialize>::deserialize(deserializer)?;
                if !value.is_finite() {
                    return Err(serde::de::Error::custom(
                        "cannot deserialize a non-finite number",
                    ));
                }
                Ok(Self(value))
            }
        }
    };
}
ordinary!(f32, u32);
ordinary!(f64, u64);

#[cfg(feature = "linear")]
impl<R: Copy> crate::VectorFactor for Number<R> {}
#[cfg(feature = "linear")]
impl<R: Copy> broomstick_complex::ComplexFactor for Number<R> {}
