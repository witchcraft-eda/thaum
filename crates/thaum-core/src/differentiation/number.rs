//! Bridges ordinary dimensionless results and their differentiated representation.

use super::{CheckedBranch, DifferentiationError, Dual};
use crate::Number;
use crate::family::ConstantRepresentation;

/// Construct the representation of a typed value and tangent.
#[doc(hidden)]
pub trait DualResult<D>: Sized {
    type Output;
    fn with_tangent(self, tangent: D) -> Self::Output;
}

/// Remove the outer number wrapper from a dimensionless tangent only.
#[doc(hidden)]
pub trait NumberTangent {
    type Inner;
    fn number_tangent(self) -> Self::Inner;
}

impl<R> NumberTangent for Number<R> {
    type Inner = R;
    fn number_tangent(self) -> R {
        self.into_inner()
    }
}

impl<R, D: NumberTangent> DualResult<D> for Number<R> {
    type Output = Number<Dual<R, D::Inner>>;
    fn with_tangent(self, tangent: D) -> Self::Output {
        Number::from_inner(Dual::new(self.into_inner(), tangent.number_tangent()))
    }
}

// These operations keep the full dual when a number scales a physical quantity.
macro_rules! dual_arithmetic {
    ($trait:ident, $method:ident, $op:tt) => {
        impl<F, E, V, D> core::ops::$trait<Dual<V, D>> for Number<Dual<F, E>>
        where
            Dual<F, E>: core::ops::$trait<Dual<V, D>>,
        {
            type Output = <Dual<F, E> as core::ops::$trait<Dual<V, D>>>::Output;
            fn $method(self, rhs: Dual<V, D>) -> Self::Output {
                self.into_inner() $op rhs
            }
        }

        impl<F, E, V, D> core::ops::$trait<Number<Dual<F, E>>> for Dual<V, D>
        where
            Dual<V, D>: core::ops::$trait<Dual<F, E>>,
        {
            type Output = <Dual<V, D> as core::ops::$trait<Dual<F, E>>>::Output;
            fn $method(self, rhs: Number<Dual<F, E>>) -> Self::Output {
                self $op rhs.into_inner()
            }
        }
    };
}
dual_arithmetic!(Mul, mul, *);
dual_arithmetic!(Div, div, /);

macro_rules! representation {
    ($scalar:ty) => {
        impl<D> DualResult<D> for $scalar {
            type Output = Dual<Self, D>;
            fn with_tangent(self, tangent: D) -> Self::Output {
                Dual::new(self, tangent)
            }
        }

        impl NumberTangent for $scalar {
            type Inner = Self;
            fn number_tangent(self) -> Self {
                self
            }
        }

        impl<D: crate::Coordinate<Scalar = $scalar>> ConstantRepresentation
            for Number<Dual<$scalar, D>>
        {
            fn constant_from_si(value: f64) -> Self {
                Self::from_inner(Dual::new(value as $scalar, D::from_si(0.0)))
            }
        }

        impl<D: crate::Coordinate<Scalar = $scalar>> CheckedBranch for Number<Dual<$scalar, D>> {
            fn try_abs(self) -> Result<Self, DifferentiationError> {
                self.into_inner().try_abs().map(Self::from_inner)
            }
            fn try_min(self, other: Self) -> Result<Self, DifferentiationError> {
                self.into_inner()
                    .try_min(other.into_inner())
                    .map(Self::from_inner)
            }
            fn try_max(self, other: Self) -> Result<Self, DifferentiationError> {
                self.into_inner()
                    .try_max(other.into_inner())
                    .map(Self::from_inner)
            }
            fn try_clamp(self, lower: Self, upper: Self) -> Result<Self, DifferentiationError> {
                self.into_inner()
                    .try_clamp(lower.into_inner(), upper.into_inner())
                    .map(Self::from_inner)
            }
        }
    };
}
representation!(f32);
representation!(f64);
