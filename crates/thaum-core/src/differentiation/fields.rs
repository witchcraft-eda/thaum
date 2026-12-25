//! Shared differentiation for scalar and vector fields.

use super::Dual;
use crate::{Coordinate, QuantitySpace, Vector};

/// A linear value representation that can be seeded with a typed change.
/// Implementations must preserve coordinate count and order between values and
/// perturbations. Scalars, vectors, and `quantity_space!` records implement it.
pub trait DifferentiableSpace: QuantitySpace + Copy {
    /// Seeded dual representation paired with this space.
    type Seeded: SeededSpace<Values = Self>;

    /// Attach a typed perturbation `direction` to `self`.
    fn seed(self, direction: Self) -> Self::Seeded;
}

/// Splits a seeded scalar, vector, or record into its value and typed change.
pub trait SeededSpace {
    /// Underlying primal [`DifferentiableSpace`] type.
    type Values: DifferentiableSpace<Seeded = Self>;

    /// Separate `self` into its primal value and directional tangent.
    fn split(self) -> (Self::Values, Self::Values);
}

#[doc(hidden)]
#[macro_export]
macro_rules! __differentiate_scalar {
    ($ty:ty, $seeded:ty) => {
        impl $crate::differentiation::DifferentiableSpace for $ty {
            type Seeded = $seeded;
            fn seed(self, direction: Self) -> Self::Seeded {
                $crate::differentiation::DualResult::with_tangent(self, direction)
            }
        }
    };
}

impl<V: Coordinate + DifferentiableSpace<Seeded = Self>> SeededSpace for Dual<V, V> {
    type Values = V;
    fn split(self) -> (V, V) {
        (self.value, self.tangent)
    }
}

impl<R: Copy> SeededSpace for crate::Number<Dual<R, R>>
where
    crate::Number<R>: DifferentiableSpace<Seeded = Self>,
{
    type Values = crate::Number<R>;
    fn split(self) -> (Self::Values, Self::Values) {
        let dual = self.into_inner();
        (
            crate::Number::from_inner(dual.value),
            crate::Number::from_inner(dual.tangent),
        )
    }
}

impl<V: Coordinate + DifferentiableSpace, const N: usize, F> DifferentiableSpace
    for Vector<V, N, F>
{
    type Seeded = Vector<V::Seeded, N, F>;
    fn seed(self, direction: Self) -> Self::Seeded {
        let values = self.into_array();
        let directions = direction.into_array();
        Vector::from_framed_array(core::array::from_fn(|i| values[i].seed(directions[i])))
    }
}

impl<S: SeededSpace, const N: usize, F> SeededSpace for Vector<S, N, F>
where
    S::Values: Coordinate,
{
    type Values = Vector<S::Values, N, F>;
    fn split(self) -> (Self::Values, Self::Values) {
        let parts = self.into_array().map(SeededSpace::split);
        (
            Vector::from_framed_array(parts.map(|p| p.0)),
            Vector::from_framed_array(parts.map(|p| p.1)),
        )
    }
}
