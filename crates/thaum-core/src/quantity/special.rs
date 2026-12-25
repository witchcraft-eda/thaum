//! Elementary functions and explicit nominal conversions on specific quantity kinds.

use broomstick_core::{Elementary, Float};

use crate::quantity::{Quantity, kinds};
use crate::{Coordinate, Number, RealScalar};

impl<R> From<Quantity<kinds::ForceLengthProduct, R>> for Quantity<kinds::Energy, R> {
    #[inline]
    fn from(value: Quantity<kinds::ForceLengthProduct, R>) -> Self {
        Self::from_repr(value.0)
    }
}

impl<R> From<Quantity<kinds::ForceLengthProduct, R>> for Quantity<kinds::Torque, R> {
    #[inline]
    fn from(value: Quantity<kinds::ForceLengthProduct, R>) -> Self {
        Self::from_repr(value.0)
    }
}

impl Quantity<kinds::Angle, f64> {
    /// Two complete turns (`4π` radians).
    pub const TWO_TURNS: Self = Self::from_repr(2.0 * core::f64::consts::TAU);
}

impl Quantity<kinds::Angle, f32> {
    /// Two complete turns (`4π` radians).
    pub const TWO_TURNS: Self = Self::from_repr((2.0 * core::f64::consts::TAU) as f32);
}

impl<F: RealScalar> Quantity<kinds::Angle, F> {
    /// Half a turn (`π` radians or `180°`).
    pub const PI: Self = Self::from_repr(F::PI);

    /// One full turn (`2π` radians or `360°`).
    pub const TAU: Self = Self::from_repr(F::TAU);

    /// Sine of this angle.
    #[inline]
    pub fn sin(self) -> Number<F> {
        Number::from_inner(Elementary::sin(self.0))
    }

    /// Cosine of this angle.
    #[inline]
    pub fn cos(self) -> Number<F> {
        Number::from_inner(Elementary::cos(self.0))
    }

    /// Tangent of this angle.
    #[inline]
    pub fn tan(self) -> Number<F> {
        Number::from_inner(Elementary::tan(self.0))
    }

    /// Simultaneous sine and cosine `(sin(self), cos(self))` of this angle.
    #[inline]
    pub fn sin_cos(self) -> (Number<F>, Number<F>) {
        let (sin, cos) = Elementary::sin_cos(self.0);
        (Number::from_inner(sin), Number::from_inner(cos))
    }

    /// Principal inverse sine in `[-π/2, π/2]`.
    #[inline]
    pub fn asin(value: F) -> Self {
        Self::from_repr(Elementary::asin(value))
    }

    /// Principal inverse cosine in `[0, π]`.
    #[inline]
    pub fn acos(value: F) -> Self {
        Self::from_repr(Elementary::acos(value))
    }

    /// Principal inverse tangent in `(-π/2, π/2)`.
    #[inline]
    pub fn atan(value: F) -> Self {
        Self::from_repr(Elementary::atan(value))
    }

    /// Four-quadrant inverse tangent of two compatible quantities or scalars `(y, x)`.
    #[inline]
    pub fn atan2<Q: Coordinate<Scalar = F>>(y: Q, x: Q) -> Self {
        Self::from_repr(Float::atan2(y.into_si(), x.into_si()))
    }

    /// Euclidean remainder `self mod rhs` in `[0, rhs)` for positive `rhs`.
    #[inline]
    pub fn rem_euclid(self, rhs: Self) -> Self {
        Self::from_repr(Float::rem_euclid(self.0, rhs.0))
    }

    /// Wrap this angle into the principal interval `[-π, π)`.
    #[inline]
    pub fn wrap_pi(self) -> Self {
        Self::from_repr(Float::rem_euclid(self.0 + F::PI, F::TAU) - F::PI)
    }
}

impl<F: RealScalar> Quantity<kinds::InverseTime, F> {
    /// Convert ordinary frequency `f` (Hz) to angular frequency `ω = 2πf` (rad/s).
    #[inline]
    pub fn to_angular(self) -> Quantity<kinds::AngularVelocity, F> {
        Quantity::from_repr(self.0 * F::TAU)
    }
}

impl<F: RealScalar> Quantity<kinds::AngularVelocity, F> {
    /// Convert angular frequency `ω` (rad/s) to ordinary frequency `f = ω / (2π)` (Hz).
    #[inline]
    pub fn to_frequency(self) -> Quantity<kinds::InverseTime, F> {
        Quantity::from_repr(self.0 / F::TAU)
    }
}

#[cfg(feature = "model")]
impl<F: RealScalar, R: crate::RateSpace<Time = Quantity<kinds::Time, F>, Scalar = F>>
    crate::RateFactor<R> for Quantity<kinds::Time, F>
{
    type Output = R::State;

    fn apply(self, rate: R) -> Self::Output {
        rate.integrated(self)
    }
}
