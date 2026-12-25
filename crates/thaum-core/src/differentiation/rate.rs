//! Fallback time rates for kinds and named spaces without a dedicated rate name.

use crate::{Accumulable, SumAlgorithm};
use core::ops::{Add, Div, Mul, Neg, Sub};

use crate::{Coordinate, QuantitySpace, TimeDerivative};

/// A physical change per SI second. Named rate kinds are preferred where the
/// quantity registry provides them; this wrapper also supports whole spaces.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub struct PerSecond<S>(pub(crate) S);

/// Representation operations used by fallback rates in ordinary and AD families.
#[doc(hidden)]
pub trait RateRepresentation: TimeDerivative + Copy {
    fn divide_by_time(self, duration: Self::Time) -> Self;
    fn multiply_by_time(self, duration: Self::Time) -> Self;
}

impl<S: QuantitySpace + TimeDerivative + Copy> RateRepresentation for S
where
    S::Time: Coordinate<Scalar = S::Scalar>,
{
    fn divide_by_time(self, duration: Self::Time) -> Self {
        let mut values = self.into_coordinates();
        let duration = duration.into_si();
        for value in values.as_mut() {
            *value /= duration;
        }
        Self::from_coordinates(values)
    }

    fn multiply_by_time(self, duration: Self::Time) -> Self {
        let mut values = self.into_coordinates();
        let duration = duration.into_si();
        for value in values.as_mut() {
            *value *= duration;
        }
        Self::from_coordinates(values)
    }
}

#[cfg(feature = "autodiff")]
impl<V> RateRepresentation for super::Dual<V, V>
where
    V: Coordinate + TimeDerivative,
    V::Time: Coordinate<Scalar = V::Scalar>,
    Self: TimeDerivative<Time = super::Dual<V::Time, V::Time>>,
{
    fn divide_by_time(self, duration: Self::Time) -> Self {
        let t = duration.value.into_si();
        let value = self.value.into_si() / t;
        let tangent = self.tangent.into_si() / t - value * (duration.tangent.into_si() / t);
        Self::new(V::from_si(value), V::from_si(tangent))
    }

    fn multiply_by_time(self, duration: Self::Time) -> Self {
        let t = duration.value.into_si();
        Self::new(
            V::from_si(self.value.into_si() * t),
            V::from_si(
                self.tangent.into_si() * t + self.value.into_si() * duration.tangent.into_si(),
            ),
        )
    }
}

impl<S: RateRepresentation> PerSecond<S> {
    /// Express a change over a duration in the selected working representation.
    /// Differentiable durations retain their contribution to the derivative.
    pub fn over(change: S, duration: S::Time) -> Self {
        Self(change.divide_by_time(duration))
    }

    /// Integrate this constant rate over `duration` to obtain the resulting change.
    pub fn integrated(self, duration: S::Time) -> S {
        self.0.multiply_by_time(duration)
    }
}

impl<S: Coordinate> broomstick_core::Coordinate for PerSecond<S> {
    type Repr = S::Scalar;
    fn into_scalar(self) -> Self::Repr {
        self.0.into_si()
    }
    fn from_scalar(value: Self::Repr) -> Self {
        Self(S::from_si(value))
    }
}

impl<S: Coordinate> Coordinate for PerSecond<S> {
    type Scalar = S::Scalar;
}

impl<S: QuantitySpace> QuantitySpace for PerSecond<S> {
    type Scalar = S::Scalar;
    type Array<T: Copy> = S::Array<T>;
    const DIMENSION: usize = S::DIMENSION;
    fn splat<T: Copy>(value: T) -> Self::Array<T> {
        S::splat(value)
    }

    fn into_coordinates(self) -> Self::Array<Self::Scalar> {
        self.0.into_coordinates()
    }

    fn from_coordinates(values: Self::Array<Self::Scalar>) -> Self {
        Self(S::from_coordinates(values))
    }
}

impl<S: TimeDerivative> TimeDerivative for PerSecond<S> {
    type Rate = PerSecond<Self>;
    type Time = S::Time;
}

#[cfg(feature = "autodiff")]
impl<S: super::DifferentiableSpace> super::DifferentiableSpace for PerSecond<S> {
    type Seeded = PerSecond<S::Seeded>;
    fn seed(self, direction: Self) -> Self::Seeded {
        PerSecond(self.0.seed(direction.0))
    }
}

#[cfg(feature = "autodiff")]
impl<S: super::SeededSpace> super::SeededSpace for PerSecond<S> {
    type Values = PerSecond<S::Values>;
    fn split(self) -> (Self::Values, Self::Values) {
        let (value, tangent) = self.0.split();
        (PerSecond(value), PerSecond(tangent))
    }
}

impl<Q: crate::QuantityFamily, S: crate::family::FamilyConstant<Q>> crate::family::FamilyConstant<Q>
    for PerSecond<S>
{
    type Output = PerSecond<S::Output>;
    fn lift(self) -> Self::Output {
        PerSecond(Q::constant(self.0))
    }
}

impl<S: crate::family::OrdinaryFamily> crate::family::OrdinaryFamily for PerSecond<S> {
    type Family = S::Family;
}

macro_rules! arithmetic {
    ($trait:ident, $method:ident, $op:tt) => {
        impl<S: $trait<Output = S>> $trait for PerSecond<S> {
            type Output = Self;
            fn $method(self, rhs: Self) -> Self { Self(self.0 $op rhs.0) }
        }
    };
}
arithmetic!(Add, add, +);
arithmetic!(Sub, sub, -);

impl<S: crate::Zero> crate::Zero for PerSecond<S> {
    const ZERO: Self = Self(S::ZERO);
    fn is_zero(&self) -> bool {
        self.0.is_zero()
    }
}

impl<S: Neg<Output = S>> Neg for PerSecond<S> {
    type Output = Self;
    fn neg(self) -> Self {
        Self(-self.0)
    }
}

impl<S: Copy + Add<Output = S>> core::ops::AddAssign for PerSecond<S> {
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}
impl<S: Copy + Sub<Output = S>> core::ops::SubAssign for PerSecond<S> {
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

macro_rules! precision {
    ($precision:ident, $scalar:ty) => {
        #[cfg(feature = "autodiff")]
        impl RateRepresentation for crate::Number<super::Dual<$scalar, $scalar>> {
            fn divide_by_time(self, duration: Self::Time) -> Self {
                self / crate::Number::from_inner(super::Dual::new(
                    duration.value.into_si(),
                    duration.tangent.into_si(),
                ))
            }

            fn multiply_by_time(self, duration: Self::Time) -> Self {
                self * crate::Number::from_inner(super::Dual::new(
                    duration.value.into_si(),
                    duration.tangent.into_si(),
                ))
            }
        }
        impl<S: QuantitySpace<Scalar = $scalar>> Mul<$scalar> for PerSecond<S> {
            type Output = Self;
            fn mul(self, factor: $scalar) -> Self {
                let mut values = self.into_coordinates();
                for value in values.as_mut() {
                    *value *= factor;
                }
                Self::from_coordinates(values)
            }
        }
        impl<S: QuantitySpace<Scalar = $scalar>> Mul<PerSecond<S>> for $scalar {
            type Output = PerSecond<S>;
            fn mul(self, rate: PerSecond<S>) -> Self::Output {
                rate * self
            }
        }
        impl<S: QuantitySpace<Scalar = $scalar>> Div<$scalar> for PerSecond<S> {
            type Output = Self;
            fn div(self, divisor: $scalar) -> Self {
                let mut values = self.into_coordinates();
                for value in values.as_mut() {
                    *value /= divisor;
                }
                Self::from_coordinates(values)
            }
        }
        impl<S> Mul<crate::$precision::Time> for PerSecond<S>
        where
            S: QuantitySpace<Scalar = $scalar>
                + Copy
                + TimeDerivative<Time = crate::$precision::Time>,
        {
            type Output = S;
            fn mul(self, duration: crate::$precision::Time) -> S {
                self.integrated(duration)
            }
        }
        impl<S> Mul<PerSecond<S>> for crate::$precision::Time
        where
            S: QuantitySpace<Scalar = $scalar> + Copy + TimeDerivative<Time = Self>,
        {
            type Output = S;
            fn mul(self, rate: PerSecond<S>) -> S {
                rate.integrated(self)
            }
        }
    };
}
precision!(f32, f32);
precision!(f64, f64);

impl<S: Accumulable<Total = S>> Accumulable for PerSecond<S> {
    type Total = Self;
    type State<A: SumAlgorithm> = S::State<A>;

    fn start<A: SumAlgorithm>() -> Self::State<A> {
        S::start::<A>()
    }

    fn accumulate<A: SumAlgorithm>(&self, state: &mut Self::State<A>) {
        self.0.accumulate::<A>(state);
    }

    fn merge<A: SumAlgorithm>(state: &mut Self::State<A>, other: Self::State<A>) {
        S::merge::<A>(state, other);
    }

    fn finish<A: SumAlgorithm>(state: Self::State<A>) -> Self {
        Self(S::finish::<A>(state))
    }
}

crate::accumulation::default_sum!([S: Accumulable<Total = S>] PerSecond<S>);
