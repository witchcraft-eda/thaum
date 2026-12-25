//! Differentiation in the shared state chart. Jacobians map increments, never
//! point coordinates or quaternion components treated as additive states.
use super::{DifferentiableSpace, Dual, SeededSpace};
use crate::{StateSpace, state::Linear};

/// A [`StateSpace`] value that can be seeded with a local tangent increment.
pub trait DifferentiableState<C = Linear>: StateSpace<C> {
    /// Seeded dual representation pairing this state with a local tangent increment.
    type Seeded: SeededState<C, Values = Self>;

    /// Attach a local increment `direction` as the first-order tangent at `self`.
    fn seed_state(self, direction: Self::Increment) -> Self::Seeded;
}

/// Splits a seeded state back into its primal state and local tangent increment.
pub trait SeededState<C = Linear> {
    /// Underlying primal [`StateSpace`] type.
    type Values: StateSpace<C>;

    /// Separate `self` into its primal state and local tangent increment.
    fn split_state(self) -> (Self::Values, <Self::Values as StateSpace<C>>::Increment);
}
impl<S> DifferentiableState for S
where
    S: DifferentiableSpace + core::ops::Add<Output = S> + core::ops::Sub<Output = S>,
{
    type Seeded = S::Seeded;
    fn seed_state(self, direction: S) -> Self::Seeded {
        self.seed(direction)
    }
}
impl<S: SeededSpace> SeededState for S
where
    S::Values: core::ops::Add<Output = S::Values> + core::ops::Sub<Output = S::Values>,
{
    type Values = S::Values;
    fn split_state(self) -> (Self::Values, Self::Values) {
        self.split()
    }
}

macro_rules! temperature_state {
    ($p:ident) => {
        impl DifferentiableState for crate::$p::Temperature {
            type Seeded = Dual<crate::$p::Temperature, crate::$p::TemperatureDifference>;
            fn seed_state(self, direction: crate::$p::TemperatureDifference) -> Self::Seeded {
                Dual::new(self, direction)
            }
        }

        impl SeededState for Dual<crate::$p::Temperature, crate::$p::TemperatureDifference> {
            type Values = crate::$p::Temperature;
            fn split_state(self) -> (Self::Values, crate::$p::TemperatureDifference) {
                (self.value, self.tangent)
            }
        }
    };
}
temperature_state!(f32);
temperature_state!(f64);
