//! Owned first-order directional duals with distinct value and tangent kinds.
//!
//! Arithmetic retains registered physical kinds. Unsupported operations fail to
//! compile; there is no implicit conversion to a primitive scalar. Explicit
//! access to `value` detaches derivatives and is the caller's responsibility.
//!
//! An angular direction cannot silently become a length direction:
//! ```compile_fail
//! # extern crate thaum_core as thaum;
//! use thaum::differentiation::{Dual, Trig};
//! use thaum::f64::*;
//! let radius = Dual::new(2.0 * meter, 0.1 * meter / second);
//! let angle = Dual::new(30.0 * degree, 0.2 * meter / second);
//! let (_, cos) = angle.sin_cos();
//! let _ = radius * cos;
//! ```
//!
//! An opaque f64 callback cannot consume a dual without an explicit escape:
//! ```compile_fail
//! # extern crate thaum_core as thaum;
//! use thaum::differentiation::Dual;
//! fn opaque(x: f64) -> f64 { x * x }
//! let _ = opaque(Dual::new(2.0, 1.0));
//! ```
use crate::{
    Accumulable, Arithmetic, Coordinate, Elementary, Magnitude, One, RealScalar, SumAlgorithm,
    Unit, Zero,
};
use core::ops::{Add, Div, Mul, Neg, Sub};

use super::{
    AbsoluteTemperature, CheckedBranch, DifferentiationError as Error, DualResult, RealFunctions,
    SquareRoot, Trig,
};

/// An ordinary value and its directional derivative, with independent physical kinds.
#[derive(Clone, Copy, Debug)]
pub struct Dual<V, D> {
    /// Primal value.
    pub value: V,
    /// First-order directional derivative (tangent).
    pub tangent: D,
}

impl<V: Copy, D: Copy> crate::VectorFactor for Dual<V, D> {}
impl<V: Copy, D: Copy> broomstick_complex::ComplexFactor for Dual<V, D> {}

impl<V, D> Dual<V, D> {
    /// Construct a dual number from a primal `value` and directional `tangent`.
    pub fn new(value: V, tangent: D) -> Self {
        Self { value, tangent }
    }

    /// Compare both primal value and tangent for equality (unlike `PartialEq`, which compares primal values only).
    #[inline]
    pub fn exact_eq(&self, other: &Self) -> bool
    where
        V: PartialEq,
        D: PartialEq,
    {
        self.value == other.value && self.tangent == other.tangent
    }
}

impl<F> From<broomstick_differentiation::Dual<F>> for Dual<F, F> {
    #[inline]
    fn from(dual: broomstick_differentiation::Dual<F>) -> Self {
        Self::new(dual.value, dual.tangent)
    }
}

impl<F> From<Dual<F, F>> for broomstick_differentiation::Dual<F> {
    #[inline]
    fn from(dual: Dual<F, F>) -> Self {
        Self::new(dual.value, dual.tangent)
    }
}

impl<K: crate::LinearKind, F> From<crate::Quantity<K, broomstick_differentiation::Dual<F>>>
    for Dual<crate::Quantity<K, F>, crate::Quantity<K, F>>
{
    #[inline]
    fn from(q: crate::Quantity<K, broomstick_differentiation::Dual<F>>) -> Self {
        Self::new(
            crate::Quantity::from_repr(q.0.value),
            crate::Quantity::from_repr(q.0.tangent),
        )
    }
}

impl<K: crate::LinearKind, F> From<Dual<crate::Quantity<K, F>, crate::Quantity<K, F>>>
    for crate::Quantity<K, broomstick_differentiation::Dual<F>>
{
    #[inline]
    fn from(dual: Dual<crate::Quantity<K, F>, crate::Quantity<K, F>>) -> Self {
        crate::Quantity::from_repr(broomstick_differentiation::Dual::new(
            dual.value.0,
            dual.tangent.0,
        ))
    }
}

impl<V: Zero, D: Zero> Zero for Dual<V, D> {
    const ZERO: Self = Self {
        value: V::ZERO,
        tangent: D::ZERO,
    };

    fn is_zero(&self) -> bool {
        self.value.is_zero() && self.tangent.is_zero()
    }
}

impl<V: One + PartialEq, D: Zero> One for Dual<V, D>
where
    Self: Mul<Output = Self>,
{
    const ONE: Self = Self {
        value: V::ONE,
        tangent: D::ZERO,
    };

    fn is_one(&self) -> bool {
        self.value.is_one() && self.tangent.is_zero()
    }
}

pub use crate::LocalValue as DifferentiableValue;

impl<V: DifferentiableValue> Dual<V, V::Difference> {
    /// Lift a fixed physical value with a zero perturbation. For a time
    /// direction use `new(value, zero_rate)` instead.
    pub fn constant(value: V) -> Self {
        Self::new(
            value,
            V::Difference::from_si(<V::Difference as Coordinate>::Scalar::zero()),
        )
    }
}

impl<V, D, W, E> Add<Dual<W, E>> for Dual<V, D>
where
    V: Add<W>,
    D: Add<E>,
{
    type Output = Dual<V::Output, D::Output>;

    fn add(self, rhs: Dual<W, E>) -> Self::Output {
        Dual::new(self.value + rhs.value, self.tangent + rhs.tangent)
    }
}

impl<V, D, W, E> Sub<Dual<W, E>> for Dual<V, D>
where
    V: Sub<W>,
    D: Sub<E>,
{
    type Output = Dual<V::Output, D::Output>;

    fn sub(self, rhs: Dual<W, E>) -> Self::Output {
        Dual::new(self.value - rhs.value, self.tangent - rhs.tangent)
    }
}

impl<V: Neg, D: Neg> Neg for Dual<V, D> {
    type Output = Dual<V::Output, D::Output>;

    fn neg(self) -> Self::Output {
        Dual::new(-self.value, -self.tangent)
    }
}

// Keep the usual product/quotient rules in the hot path. Recover a
// finite derivative when the individual terms overflow before cancellation.
#[cold]
fn recover_tangent<Q: Coordinate>(ordinary: Q, [x, dx, y, dy]: [f64; 4], quotient: bool) -> Q {
    use broomstick_core::scaled::{Scaled, product_sum};

    if ![x, dx, y, dy].into_iter().all(f64::is_finite) || (quotient && y == 0.0) {
        return ordinary;
    }

    let (mantissa, exponent) = product_sum(dx, y, if quotient { -x } else { x }, dy);
    let mut result = Scaled::normalized(mantissa, exponent);
    if quotient {
        let denominator = Scaled::new(y);
        result = result.quotient(denominator.product(denominator));
    }

    Q::from_si(Q::Scalar::from_f64(result.rounded()))
}

impl<V, D, W, E> Mul<Dual<W, E>> for Dual<V, D>
where
    V: Coordinate + Mul<W> + Mul<E>,
    W: Coordinate,
    D: Coordinate + Mul<W>,
    E: Coordinate,
    <D as Mul<W>>::Output: Add<<V as Mul<E>>::Output>,
    <<D as Mul<W>>::Output as Add<<V as Mul<E>>::Output>>::Output: Coordinate,
    <V as Mul<W>>::Output:
        DualResult<<<D as Mul<W>>::Output as Add<<V as Mul<E>>::Output>>::Output>,
{
    type Output = <<V as Mul<W>>::Output as DualResult<
        <<D as Mul<W>>::Output as Add<<V as Mul<E>>::Output>>::Output,
    >>::Output;

    #[allow(clippy::suspicious_arithmetic_impl)] // The product rule is a sum.
    fn mul(self, rhs: Dual<W, E>) -> Self::Output {
        let value = self.value * rhs.value;
        let tangent = self.tangent * rhs.value + self.value * rhs.tangent;
        if tangent.into_si().is_finite() {
            return value.with_tangent(tangent);
        }

        value.with_tangent(recover_tangent(
            tangent,
            [
                self.value.into_si().to_f64(),
                self.tangent.into_si().to_f64(),
                rhs.value.into_si().to_f64(),
                rhs.tangent.into_si().to_f64(),
            ],
            false,
        ))
    }
}

macro_rules! angle_rule {
    ($precision:ident, $scalar:ty) => {
        impl<D> Trig for Dual<crate::$precision::Angle, D>
        where
            D: Copy + Div<Unit<crate::$precision::Angle>>,
            D::Output: super::NumberTangent,
            <D::Output as super::NumberTangent>::Inner:
                Copy + Mul<$scalar, Output = <D::Output as super::NumberTangent>::Inner>,
        {
            type Output = crate::Number<Dual<$scalar, <D::Output as super::NumberTangent>::Inner>>;

            fn sin_cos(self) -> (Self::Output, Self::Output) {
                let (sin, cos) = self.value.sin_cos();
                let (sin, cos) = (sin.into_inner(), cos.into_inner());
                let per_radian = super::NumberTangent::number_tangent(
                    self.tangent / crate::$precision::radian.erase(),
                );

                (
                    crate::Number::from_inner(Dual::new(sin, per_radian * cos)),
                    crate::Number::from_inner(Dual::new(cos, per_radian * -sin)),
                )
            }
        }
    };
}

angle_rule!(f64, f64);
angle_rule!(f32, f32);

impl<V, D, W, E> Div<Dual<W, E>> for Dual<V, D>
where
    V: Coordinate + Div<W>,
    W: Coordinate,
    D: Coordinate + Div<W>,
    E: Coordinate + Div<W>,
    V::Output: Copy + Mul<E::Output, Output = D::Output> + DualResult<D::Output>,
    D::Output: Coordinate + Sub<Output = D::Output>,
{
    type Output = <V::Output as DualResult<D::Output>>::Output;

    #[allow(clippy::suspicious_arithmetic_impl)]
    fn div(self, rhs: Dual<W, E>) -> Self::Output {
        let value = self.value / rhs.value;
        let tangent = self.tangent / rhs.value - value * (rhs.tangent / rhs.value);
        if tangent.into_si().is_finite() {
            return value.with_tangent(tangent);
        }

        value.with_tangent(recover_tangent(
            tangent,
            [
                self.value.into_si().to_f64(),
                self.tangent.into_si().to_f64(),
                rhs.value.into_si().to_f64(),
                rhs.tangent.into_si().to_f64(),
            ],
            true,
        ))
    }
}

/// Comparisons select branches using only the primal value. Equality at a
/// branch boundary is not evidence of differentiability. Use checked operations
/// below when the mathematical operation is abs, min, max, or clamp.
impl<V: PartialEq, D> PartialEq for Dual<V, D> {
    fn eq(&self, rhs: &Self) -> bool {
        self.value == rhs.value
    }
}

impl<V: PartialOrd, D> PartialOrd for Dual<V, D> {
    fn partial_cmp(&self, rhs: &Self) -> Option<core::cmp::Ordering> {
        self.value.partial_cmp(&rhs.value)
    }
}

impl<V: Coordinate, D: Coordinate<Scalar = V::Scalar>> CheckedBranch for Dual<V, D> {
    fn try_abs(self) -> Result<Self, Error> {
        let (x, d) = (self.value.into_si(), self.tangent.into_si());
        super::finite(&[x, d])?;
        let value = self.value.try_abs()?;
        if x == V::Scalar::zero() {
            return Err(Error::Nondifferentiable);
        }
        Ok(Self::new(
            value,
            D::from_si(if x < V::Scalar::zero() { -d } else { d }),
        ))
    }
    fn try_min(self, other: Self) -> Result<Self, Error> {
        super::finite(&[self.tangent.into_si(), other.tangent.into_si()])?;
        self.value.try_min(other.value)?;
        if self.value.into_si() == other.value.into_si() {
            return Err(Error::Nondifferentiable);
        }
        Ok(if self.value.into_si() < other.value.into_si() {
            self
        } else {
            other
        })
    }
    fn try_max(self, other: Self) -> Result<Self, Error> {
        super::finite(&[self.tangent.into_si(), other.tangent.into_si()])?;
        self.value.try_max(other.value)?;
        if self.value.into_si() == other.value.into_si() {
            return Err(Error::Nondifferentiable);
        }
        Ok(if self.value.into_si() > other.value.into_si() {
            self
        } else {
            other
        })
    }
    fn try_clamp(self, lower: Self, upper: Self) -> Result<Self, Error> {
        super::finite(&[
            self.tangent.into_si(),
            lower.tangent.into_si(),
            upper.tangent.into_si(),
        ])?;
        self.value.try_clamp(lower.value, upper.value)?;
        let (x, lo, hi) = (
            self.value.into_si(),
            lower.value.into_si(),
            upper.value.into_si(),
        );
        if lo == hi || x == lo || x == hi {
            return Err(Error::Nondifferentiable);
        }
        Ok(if self.value.into_si() < lower.value.into_si() {
            lower
        } else if self.value.into_si() > upper.value.into_si() {
            upper
        } else {
            self
        })
    }
}

macro_rules! real_functions {
    ($scalar:ty) => {
        impl SquareRoot for Dual<$scalar, $scalar> {
            type Output = Self;
            fn try_sqrt(self) -> Result<Self, Error> {
                super::finite(&[self.tangent])?;
                let root = self.value.try_sqrt()?;
                if root == 0.0 {
                    return Err(Error::Nondifferentiable);
                }
                let tangent = self.tangent / (2.0 * root);
                super::finite(&[root, tangent])?;
                Ok(Self::new(root, tangent))
            }
        }
        impl RealFunctions for Dual<$scalar, $scalar> {
            fn try_exp(self) -> Result<Self, Error> {
                super::finite(&[self.tangent])?;
                let value = self.value.try_exp()?;
                let tangent = crate::scaled::exp_product(
                    self.value,
                    self.tangent,
                    <$scalar as Elementary>::exp,
                );
                super::finite(&[tangent])?;
                Ok(Self::new(value, tangent))
            }
            fn try_exp2(self) -> Result<Self, Error> {
                super::finite(&[self.tangent])?;
                let value = self.value.try_exp2()?;
                let ln2 = <$scalar as broomstick_core::Float>::LN_2;
                let tangent = crate::scaled::exp_product(
                    self.value * ln2,
                    self.tangent * ln2,
                    <$scalar as Elementary>::exp,
                );
                super::finite(&[tangent])?;
                Ok(Self::new(value, tangent))
            }
            fn try_exp_m1(self) -> Result<Self, Error> {
                super::finite(&[self.tangent])?;
                let value = self.value.try_exp_m1()?;
                let tangent = crate::scaled::exp_product(
                    self.value,
                    self.tangent,
                    <$scalar as Elementary>::exp,
                );
                super::finite(&[tangent])?;
                Ok(Self::new(value, tangent))
            }
            fn try_ln(self) -> Result<Self, Error> {
                super::finite(&[self.tangent])?;
                let value = self.value.try_ln()?;
                let tangent = self.tangent / self.value;
                super::finite(&[tangent])?;
                Ok(Self::new(value, tangent))
            }
            fn try_ln_1p(self) -> Result<Self, Error> {
                super::finite(&[self.tangent])?;
                let value = self.value.try_ln_1p()?;
                let tangent = self.tangent / (1.0 + self.value);
                super::finite(&[tangent])?;
                Ok(Self::new(value, tangent))
            }
            fn try_log2(self) -> Result<Self, Error> {
                super::finite(&[self.tangent])?;
                let value = self.value.try_log2()?;
                let ln2 = <$scalar as broomstick_core::Float>::LN_2;
                let tangent = (self.tangent / self.value) / ln2;
                super::finite(&[tangent])?;
                Ok(Self::new(value, tangent))
            }
            fn try_log10(self) -> Result<Self, Error> {
                super::finite(&[self.tangent])?;
                let value = self.value.try_log10()?;
                let ln10 = <$scalar as broomstick_core::Float>::LN_10;
                let tangent = (self.tangent / self.value) / ln10;
                super::finite(&[tangent])?;
                Ok(Self::new(value, tangent))
            }
            fn try_cbrt(self) -> Result<Self, Error> {
                super::finite(&[self.tangent])?;
                let root = self.value.try_cbrt()?;
                if self.value == 0.0 {
                    return Err(Error::Nondifferentiable);
                }
                let tangent = self.tangent / (3.0 * root * root);
                super::finite(&[tangent])?;
                Ok(Self::new(root, tangent))
            }
            fn try_powi(self, exponent: i32) -> Result<Self, Error> {
                super::finite(&[self.value, self.tangent])?;
                if exponent == 0 {
                    return Ok(Self::new(1.0, 0.0));
                }
                if exponent == 1 {
                    return Ok(self);
                }
                let value = self.value.try_powi(exponent)?;
                let mut tangent = (exponent as $scalar)
                    * broomstick_core::Elementary::powi(self.value, exponent - 1)
                    * self.tangent;
                if !tangent.is_finite() && self.value != 0.0 {
                    use broomstick_core::scaled::Scaled;
                    let base = Scaled::new(f64::from(self.value));
                    let mut p = Scaled::new(1.0_f64);
                    let mut k = (i64::from(exponent) - 1).unsigned_abs();
                    let mut b = base;
                    while k > 0 {
                        if k & 1 == 1 {
                            p = p.product(b);
                        }
                        k >>= 1;
                        if k > 0 {
                            b = b.product(b);
                        }
                    }
                    let power = if exponent > 0 {
                        p
                    } else {
                        Scaled::new(1.0_f64).quotient(p)
                    };
                    tangent = Scaled::new(f64::from(exponent))
                        .product(power)
                        .product(Scaled::new(f64::from(self.tangent)))
                        .rounded() as $scalar;
                }
                super::finite(&[tangent])?;
                Ok(Self::new(value, tangent))
            }
            fn try_powf(self, exponent: Self) -> Result<Self, Error> {
                super::finite(&[self.value, self.tangent, exponent.value, exponent.tangent])?;
                let value = self.value.try_powf(exponent.value)?;
                if self.value == 0.0 {
                    if exponent.tangent != 0.0 || exponent.value < 1.0 {
                        return Err(Error::Nondifferentiable);
                    }
                    let tangent = if exponent.value == 1.0 {
                        self.tangent
                    } else {
                        0.0
                    };
                    return Ok(Self::new(value, tangent));
                }
                let base_term = if self.tangent == 0.0 {
                    0.0
                } else {
                    exponent.value
                        * Elementary::powf(self.value, exponent.value - 1.0)
                        * self.tangent
                };
                let exp_term = if exponent.tangent == 0.0 {
                    0.0
                } else {
                    value * Elementary::ln(self.value) * exponent.tangent
                };
                let tangent = base_term + exp_term;
                super::finite(&[tangent])?;
                Ok(Self::new(value, tangent))
            }
            fn try_sin(self) -> Result<Self, Error> {
                super::finite(&[self.value, self.tangent])?;
                let (s, c) = Elementary::sin_cos(self.value);
                let tangent = c * self.tangent;
                super::finite(&[tangent])?;
                Ok(Self::new(s, tangent))
            }
            fn try_cos(self) -> Result<Self, Error> {
                super::finite(&[self.value, self.tangent])?;
                let (s, c) = Elementary::sin_cos(self.value);
                let tangent = -s * self.tangent;
                super::finite(&[tangent])?;
                Ok(Self::new(c, tangent))
            }
            fn try_tan(self) -> Result<Self, Error> {
                super::finite(&[self.value, self.tangent])?;
                let value = self.value.try_tan()?;
                let c = Elementary::cos(self.value);
                if c == 0.0 {
                    return Err(Error::OutsideDomain);
                }
                let tangent = (self.tangent / c) / c;
                super::finite(&[tangent])?;
                Ok(Self::new(value, tangent))
            }
            fn try_asin(self) -> Result<Self, Error> {
                super::finite(&[self.tangent])?;
                let value = self.value.try_asin()?;
                if Magnitude::abs(self.value) == 1.0 {
                    return Err(Error::Nondifferentiable);
                }
                let denom = Elementary::sqrt((1.0 - self.value) * (1.0 + self.value));
                let tangent = self.tangent / denom;
                super::finite(&[tangent])?;
                Ok(Self::new(value, tangent))
            }
            fn try_acos(self) -> Result<Self, Error> {
                super::finite(&[self.tangent])?;
                let value = self.value.try_acos()?;
                if Magnitude::abs(self.value) == 1.0 {
                    return Err(Error::Nondifferentiable);
                }
                let denom = Elementary::sqrt((1.0 - self.value) * (1.0 + self.value));
                let tangent = -self.tangent / denom;
                super::finite(&[tangent])?;
                Ok(Self::new(value, tangent))
            }
            fn try_atan(self) -> Result<Self, Error> {
                super::finite(&[self.value, self.tangent])?;
                let value = Elementary::atan(self.value);
                let sq = self.value * self.value;
                let tangent = if sq.is_finite() {
                    self.tangent / (1.0 + sq)
                } else {
                    (self.tangent / self.value) / self.value
                };
                super::finite(&[tangent])?;
                Ok(Self::new(value, tangent))
            }
            fn try_sinh(self) -> Result<Self, Error> {
                super::finite(&[self.tangent])?;
                let value = self.value.try_sinh()?;
                let tangent = Elementary::cosh(self.value) * self.tangent;
                super::finite(&[tangent])?;
                Ok(Self::new(value, tangent))
            }
            fn try_cosh(self) -> Result<Self, Error> {
                super::finite(&[self.tangent])?;
                let value = self.value.try_cosh()?;
                let tangent = Elementary::sinh(self.value) * self.tangent;
                super::finite(&[tangent])?;
                Ok(Self::new(value, tangent))
            }
            fn try_tanh(self) -> Result<Self, Error> {
                super::finite(&[self.value, self.tangent])?;
                let value = Elementary::tanh(self.value);
                let c = Elementary::cosh(self.value);
                let tangent = if c.is_finite() {
                    (self.tangent / c) / c
                } else {
                    0.0
                };
                super::finite(&[tangent])?;
                Ok(Self::new(value, tangent))
            }
            fn try_asinh(self) -> Result<Self, Error> {
                super::finite(&[self.value, self.tangent])?;
                let value = Elementary::asinh(self.value);
                let tangent = self.tangent / broomstick_core::Float::hypot(self.value, 1.0);
                super::finite(&[tangent])?;
                Ok(Self::new(value, tangent))
            }
            fn try_acosh(self) -> Result<Self, Error> {
                super::finite(&[self.tangent])?;
                let value = self.value.try_acosh()?;
                if self.value == 1.0 {
                    return Err(Error::Nondifferentiable);
                }
                let denom = Elementary::sqrt(self.value - 1.0) * Elementary::sqrt(self.value + 1.0);
                let tangent = self.tangent / denom;
                super::finite(&[tangent])?;
                Ok(Self::new(value, tangent))
            }
            fn try_atanh(self) -> Result<Self, Error> {
                super::finite(&[self.tangent])?;
                let value = self.value.try_atanh()?;
                let denom = (1.0 - self.value) * (1.0 + self.value);
                let tangent = self.tangent / denom;
                super::finite(&[tangent])?;
                Ok(Self::new(value, tangent))
            }
        }
    };
}
real_functions!(f32);
real_functions!(f64);

impl<V: Coordinate> Dual<V, V> {
    /// Fused value operation with a first-order product rule. This overload is
    /// for perturbations of the same kinds as the values. Both the value and
    /// tangent use the selected scalar's fused multiply-add where supported.
    pub fn mul_add<W, O>(self, multiplier: Dual<W, W>, addend: Dual<O, O>) -> Dual<O, O>
    where
        V: Mul<W, Output = O>,
        W: Coordinate<Scalar = V::Scalar>,
        O: Coordinate<Scalar = V::Scalar>,
    {
        let value = Arithmetic::mul_add(
            self.value.into_si(),
            multiplier.value.into_si(),
            addend.value.into_si(),
        );
        let tangent = Arithmetic::mul_add(
            self.tangent.into_si(),
            multiplier.value.into_si(),
            Arithmetic::mul_add(
                self.value.into_si(),
                multiplier.tangent.into_si(),
                addend.tangent.into_si(),
            ),
        );
        Dual::new(O::from_si(value), O::from_si(tangent))
    }
}

macro_rules! temperature {
    ($precision:ident, $scalar:ty) => {
        impl crate::family::ConstantRepresentation
            for Dual<crate::$precision::Temperature, crate::$precision::TemperatureDifference>
        {
            fn constant_from_si(value: f64) -> Self {
                Self::constant(crate::$precision::kelvin.at(value as $scalar))
            }
        }

        impl AbsoluteTemperature
            for Dual<crate::$precision::Temperature, crate::$precision::TemperatureDifference>
        {
            type FourthPower = Dual<
                crate::$precision::TemperatureFourthPower,
                crate::$precision::TemperatureFourthPower,
            >;
            fn fourth_power(self) -> Self::FourthPower {
                let k = self.value.in_unit(crate::$precision::kelvin);
                let dt = self.tangent.into_si();
                let naive = 4.0 * k * k * k * dt;
                let tangent = if naive.is_finite() || !k.is_finite() || !dt.is_finite() {
                    naive
                } else {
                    use broomstick_core::scaled::Scaled;
                    let sk = Scaled::new(f64::from(k));
                    let sdt = Scaled::new(f64::from(dt));
                    Scaled::new(4.0_f64)
                        .product(sk)
                        .product(sk)
                        .product(sk)
                        .product(sdt)
                        .rounded() as $scalar
                };
                Dual::new(
                    self.value.fourth_power(),
                    crate::$precision::TemperatureFourthPower::from_si(tangent),
                )
            }
        }
    };
}
temperature!(f32, f32);
temperature!(f64, f64);

// Generic thermodynamic products and quotients on Dual<Quantity<K, F>, Quantity<K, F>>
// with Dual<Temperature<F>, Quantity<TemperatureDifference, F>>.
impl<K, F> Mul<Dual<crate::Temperature<F>, crate::Quantity<crate::kinds::TemperatureDifference, F>>>
    for Dual<crate::Quantity<K, F>, crate::Quantity<K, F>>
where
    K: crate::quantity::ThermodynamicMulKind + crate::LinearKind,
    F: RealScalar,
{
    type Output = Dual<crate::Quantity<K::Output, F>, crate::Quantity<K::Output, F>>;

    fn mul(
        self,
        rhs: Dual<crate::Temperature<F>, crate::Quantity<crate::kinds::TemperatureDifference, F>>,
    ) -> Self::Output {
        let value = crate::Quantity::from_repr(self.value.0 * rhs.value.0);
        let tangent =
            crate::Quantity::from_repr(self.tangent.0 * rhs.value.0 + self.value.0 * rhs.tangent.0);
        if tangent.is_finite() {
            return Dual::new(value, tangent);
        }
        Dual::new(
            value,
            recover_tangent(
                tangent,
                [
                    self.value.0.to_f64(),
                    self.tangent.0.to_f64(),
                    rhs.value.0.to_f64(),
                    rhs.tangent.0.to_f64(),
                ],
                false,
            ),
        )
    }
}

impl<K, F> Mul<Dual<crate::Quantity<K, F>, crate::Quantity<K, F>>>
    for Dual<crate::Temperature<F>, crate::Quantity<crate::kinds::TemperatureDifference, F>>
where
    K: crate::quantity::ThermodynamicMulKind + crate::LinearKind,
    F: RealScalar,
{
    type Output = Dual<crate::Quantity<K::Output, F>, crate::Quantity<K::Output, F>>;

    fn mul(self, rhs: Dual<crate::Quantity<K, F>, crate::Quantity<K, F>>) -> Self::Output {
        rhs * self
    }
}

impl<K, F> Div<Dual<crate::Temperature<F>, crate::Quantity<crate::kinds::TemperatureDifference, F>>>
    for Dual<crate::Quantity<K, F>, crate::Quantity<K, F>>
where
    K: crate::quantity::ThermodynamicDivKind + crate::LinearKind,
    F: RealScalar,
{
    type Output = Dual<crate::Quantity<K::Output, F>, crate::Quantity<K::Output, F>>;

    fn div(
        self,
        rhs: Dual<crate::Temperature<F>, crate::Quantity<crate::kinds::TemperatureDifference, F>>,
    ) -> Self::Output {
        let value = crate::Quantity::from_repr(self.value.0 / rhs.value.0);
        let relative_change = rhs.tangent.0 / rhs.value.0;
        let tangent =
            crate::Quantity::from_repr(self.tangent.0 / rhs.value.0 - value.0 * relative_change);
        if tangent.is_finite() {
            return Dual::new(value, tangent);
        }
        Dual::new(
            value,
            recover_tangent(
                tangent,
                [
                    self.value.0.to_f64(),
                    self.tangent.0.to_f64(),
                    rhs.value.0.to_f64(),
                    rhs.tangent.0.to_f64(),
                ],
                true,
            ),
        )
    }
}

impl<F: RealScalar>
    Mul<Dual<crate::Quantity<crate::kinds::Ratio, F>, crate::Quantity<crate::kinds::Ratio, F>>>
    for Dual<crate::Temperature<F>, crate::Quantity<crate::kinds::TemperatureDifference, F>>
{
    type Output = Self;

    fn mul(
        self,
        rhs: Dual<crate::Quantity<crate::kinds::Ratio, F>, crate::Quantity<crate::kinds::Ratio, F>>,
    ) -> Self::Output {
        let t = self.value.0;
        Self::new(
            crate::Temperature::from_kelvin(t * rhs.value.0),
            crate::Quantity::from_repr(self.tangent.0 * rhs.value.0 + t * rhs.tangent.0),
        )
    }
}

impl<F: RealScalar>
    Mul<Dual<crate::Temperature<F>, crate::Quantity<crate::kinds::TemperatureDifference, F>>>
    for Dual<crate::Quantity<crate::kinds::Ratio, F>, crate::Quantity<crate::kinds::Ratio, F>>
{
    type Output =
        Dual<crate::Temperature<F>, crate::Quantity<crate::kinds::TemperatureDifference, F>>;

    fn mul(
        self,
        rhs: Dual<crate::Temperature<F>, crate::Quantity<crate::kinds::TemperatureDifference, F>>,
    ) -> Self::Output {
        rhs * self
    }
}

impl<F: RealScalar>
    Div<Dual<crate::Quantity<crate::kinds::Ratio, F>, crate::Quantity<crate::kinds::Ratio, F>>>
    for Dual<crate::Temperature<F>, crate::Quantity<crate::kinds::TemperatureDifference, F>>
{
    type Output = Self;

    fn div(
        self,
        rhs: Dual<crate::Quantity<crate::kinds::Ratio, F>, crate::Quantity<crate::kinds::Ratio, F>>,
    ) -> Self::Output {
        let value = self.value.0 / rhs.value.0;
        let tangent = self.tangent.0 / rhs.value.0 - value * (rhs.tangent.0 / rhs.value.0);
        Self::new(
            crate::Temperature::from_kelvin(value),
            crate::Quantity::from_repr(tangent),
        )
    }
}

macro_rules! scale_temperature {
    ($precision:ident, $scalar:ty) => {
        impl Mul<Dual<$scalar, $scalar>>
            for Dual<crate::$precision::Temperature, crate::$precision::TemperatureDifference>
        {
            type Output = Self;
            #[allow(clippy::suspicious_arithmetic_impl)]
            fn mul(self, rhs: Dual<$scalar, $scalar>) -> Self {
                let t = self.value.in_unit(crate::$precision::kelvin);
                Self::new(
                    self.value * rhs.value,
                    crate::$precision::TemperatureDifference::from_si(
                        self.tangent.into_si() * rhs.value + t * rhs.tangent,
                    ),
                )
            }
        }
        impl Mul<Dual<crate::$precision::Temperature, crate::$precision::TemperatureDifference>>
            for Dual<$scalar, $scalar>
        {
            type Output =
                Dual<crate::$precision::Temperature, crate::$precision::TemperatureDifference>;
            fn mul(self, rhs: Self::Output) -> Self::Output {
                rhs * self
            }
        }
    };
}
scale_temperature!(f32, f32);
scale_temperature!(f64, f64);

impl<V: Accumulable<Total = V>, D: Accumulable<Total = D>> Accumulable for Dual<V, D> {
    type Total = Self;
    type State<A: SumAlgorithm> = (V::State<A>, D::State<A>);

    fn start<A: SumAlgorithm>() -> Self::State<A> {
        (V::start::<A>(), D::start::<A>())
    }

    fn accumulate<A: SumAlgorithm>(&self, state: &mut Self::State<A>) {
        self.value.accumulate::<A>(&mut state.0);
        self.tangent.accumulate::<A>(&mut state.1);
    }

    fn merge<A: SumAlgorithm>(state: &mut Self::State<A>, other: Self::State<A>) {
        V::merge::<A>(&mut state.0, other.0);
        D::merge::<A>(&mut state.1, other.1);
    }

    fn finish<A: SumAlgorithm>(state: Self::State<A>) -> Self {
        let value = V::finish::<A>(state.0);
        let tangent = D::finish::<A>(state.1);
        Self::new(value, tangent)
    }
}

crate::accumulation::default_sum!([V: Accumulable<Total = V>, D: Accumulable<Total = D>] Dual<V, D>);
