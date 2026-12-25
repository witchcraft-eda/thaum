use super::Reading;
use crate::conversion::LinearScale;
use crate::{Coordinate, Number, RealScalar, StaticUnit, Tolerance, ToleranceValue, Unit};
use broomstick_core::{Magnitude, Scaled};
use broomstick_sum::{Accumulable, SumAlgorithm};
use core::ops::{Div, DivAssign, Mul, MulAssign};

impl<Q: Coordinate, S: StaticUnit> Reading<Q, S> {
    /// Return the absolute value of this reading in its current scale.
    pub fn abs(self) -> Self {
        Self::from_raw(Q::Scalar::from_f64(Magnitude::abs(self.raw.to_f64())))
    }

    /// Compare two readings in the same scale against `tolerance`.
    pub fn is_close(self, other: Self, tolerance: Tolerance<Q>) -> bool {
        tolerance.is_close(self, other)
    }
}

impl<Q: Coordinate, S: StaticUnit> ToleranceValue<Q> for Reading<Q, S> {
    fn tolerance_error(self, other: Self, absolute: Q, relative: Q::Scalar) -> f64 {
        let limit = self.unit().scale_from_si(absolute.into_si().to_f64());
        crate::tolerance::scaled_error(
            self.raw.to_f64(),
            other.raw.to_f64(),
            limit,
            relative.to_f64(),
        )
    }
}

macro_rules! scalar_arithmetic {
    ($p:ty) => {
        impl QuotientResult<$p> for $p {
            type Output = Number<$p>;

            fn divide(left: $p, right: $p, a: LinearScale, b: LinearScale) -> Self::Output {
                Number::divide(left, right, a, b)
            }
        }

        impl<Q: Coordinate<Scalar = $p>, S: StaticUnit> Mul<$p> for Reading<Q, S> {
            type Output = Self;

            fn mul(self, factor: $p) -> Self {
                Self::from_raw(self.raw * factor)
            }
        }

        impl<Q: Coordinate<Scalar = $p>, S: StaticUnit> Mul<Reading<Q, S>> for $p {
            type Output = Reading<Q, S>;

            fn mul(self, reading: Self::Output) -> Self::Output {
                reading * self
            }
        }

        impl<Q: Coordinate<Scalar = $p>, S: StaticUnit> Div<$p> for Reading<Q, S> {
            type Output = Self;

            fn div(self, divisor: $p) -> Self {
                Self::from_raw(self.raw / divisor)
            }
        }

        impl<Q: Coordinate<Scalar = $p>, S: StaticUnit> MulAssign<$p> for Reading<Q, S> {
            fn mul_assign(&mut self, factor: $p) {
                self.raw *= factor;
            }
        }

        impl<Q: Coordinate<Scalar = $p>, S: StaticUnit> DivAssign<$p> for Reading<Q, S> {
            fn div_assign(&mut self, divisor: $p) {
                self.raw /= divisor;
            }
        }
    };
}

scalar_arithmetic!(f32);
scalar_arithmetic!(f64);

// The existing unit operator decides whether multiplication produces another
// physical quantity or cancels both units to a dimensionless number.
#[doc(hidden)]
pub trait ProductResult<P> {
    type Output;
    fn multiply(left: P, right: P, a: LinearScale, b: LinearScale) -> Self::Output;
}

impl<Q: Coordinate, S: StaticUnit> ProductResult<Q::Scalar> for Unit<Q, S> {
    type Output = Reading<Q, S>;

    fn multiply(left: Q::Scalar, right: Q::Scalar, _: LinearScale, _: LinearScale) -> Self::Output {
        Reading::from_raw(left * right)
    }
}

impl<P: RealScalar> ProductResult<P> for Number<P> {
    type Output = Self;

    fn multiply(left: P, right: P, a: LinearScale, b: LinearScale) -> Self {
        let left_si = a.apply_wide(Scaled::new(left.to_f64()));
        let right_si = b.apply_wide(Scaled::new(right.to_f64()));
        Self::from_inner(P::from_f64(left_si.product(right_si).rounded()))
    }
}

impl<A, B, L, R, U> Mul<Reading<B, R>> for Reading<A, L>
where
    A: Coordinate,
    B: Coordinate<Scalar = A::Scalar>,
    L: StaticUnit,
    R: StaticUnit,
    Unit<A, L>: Mul<Unit<B, R>, Output = U>,
    U: ProductResult<A::Scalar>,
{
    type Output = U::Output;

    fn mul(self, rhs: Reading<B, R>) -> Self::Output {
        U::multiply(
            self.raw,
            rhs.raw,
            self.unit().conversion(),
            rhs.unit().conversion(),
        )
    }
}

// The existing unit operator decides whether division produces another
// physical quantity or cancels both units to a dimensionless number.
#[doc(hidden)]
pub trait QuotientResult<P> {
    type Output;
    fn divide(left: P, right: P, a: LinearScale, b: LinearScale) -> Self::Output;
}

impl<Q: Coordinate, S: StaticUnit> QuotientResult<Q::Scalar> for Unit<Q, S> {
    type Output = Reading<Q, S>;

    fn divide(left: Q::Scalar, right: Q::Scalar, _: LinearScale, _: LinearScale) -> Self::Output {
        Reading::from_raw(left / right)
    }
}

impl<P: RealScalar> QuotientResult<P> for Number<P> {
    type Output = Self;

    fn divide(left: P, right: P, a: LinearScale, b: LinearScale) -> Self {
        if a == b {
            return Self::from_inner(left / right);
        }

        // Do not overflow the SI operands when their quotient is representable.
        let numerator = a.apply_wide(Scaled::new(left.to_f64()));
        let denominator = b.apply_wide(Scaled::new(right.to_f64()));
        Self::from_inner(P::from_f64(numerator.ratio(denominator)))
    }
}

impl<A, B, L, R, U> Div<Reading<B, R>> for Reading<A, L>
where
    A: Coordinate,
    B: Coordinate<Scalar = A::Scalar>,
    L: StaticUnit,
    R: StaticUnit,
    Unit<A, L>: Div<Unit<B, R>, Output = U>,
    U: QuotientResult<A::Scalar>,
{
    type Output = U::Output;

    fn div(self, rhs: Reading<B, R>) -> Self::Output {
        U::divide(
            self.raw,
            rhs.raw,
            self.unit().conversion(),
            rhs.unit().conversion(),
        )
    }
}

impl<Q: Coordinate, S: StaticUnit> Accumulable for Reading<Q, S> {
    type Total = Self;
    type State<A: SumAlgorithm> = A::State<Q::Scalar>;

    fn start<A: SumAlgorithm>() -> Self::State<A> {
        A::start::<Q::Scalar>()
    }

    fn accumulate<A: SumAlgorithm>(&self, state: &mut Self::State<A>) {
        A::add::<Q::Scalar>(state, self.raw)
    }

    fn merge<A: SumAlgorithm>(state: &mut Self::State<A>, other: Self::State<A>) {
        A::merge::<Q::Scalar>(state, other);
    }

    fn finish<A: SumAlgorithm>(state: Self::State<A>) -> Self {
        Self::from_raw(A::total::<Q::Scalar>(state))
    }
}

crate::accumulation::default_sum!([Q: Coordinate, S: StaticUnit] Reading<Q, S>);
