//! Quantity representations shared by family-generic models and their derivatives.
//!
//! The `autodiff` feature adds forward-mode dual numbers and seeding traits.
//! The `thaum-autodiff` crate enables this feature and provides the algorithms
//! for linearization, directional and time derivatives, and finite differences.

use crate::RealScalar;

use self::DifferentiationError as Error;

pub(crate) mod functions;
mod rate;
mod space;

pub use functions::{AbsoluteTemperature, CheckedBranch, RealFunctions, SquareRoot, Trig};
pub use rate::PerSecond;
#[doc(hidden)]
pub use rate::RateRepresentation;

#[cfg(feature = "autodiff")]
pub(crate) mod dual;
#[cfg(feature = "autodiff")]
mod dual_units;
#[cfg(feature = "autodiff")]
mod fields;
#[cfg(feature = "autodiff")]
mod number;
#[cfg(feature = "autodiff")]
mod state;

#[cfg(feature = "autodiff")]
pub use self::{
    dual::{DifferentiableValue, Dual},
    fields::{DifferentiableSpace, SeededSpace},
    state::{DifferentiableState, SeededState},
};
#[cfg(feature = "autodiff")]
#[doc(hidden)]
pub use self::{
    dual_units::UnitOperand,
    number::{DualResult, NumberTangent},
};
#[cfg(feature = "autodiff")]
pub use broomstick_differentiation::{Dual as ScalarDual, Jet};

/// Failures in checked first-order differentiation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DifferentiationError {
    /// A model input, value, or derivative was `NaN` or infinite.
    NonFinite,
    /// The primal model value changed between derivative seeds.
    InconsistentModel,
    /// Attempted to linearize an empty (zero-dimensional) input space.
    EmptySpace,
    /// A finite-difference step was non-finite or not strictly positive.
    InvalidStep,
    /// A finite-difference perturbation rounded back to the unperturbed input.
    UnresolvedStep,
    /// No derivative rule applies at this branch boundary or singular point.
    Nondifferentiable,
    /// An input lies outside the supported derivative domain.
    OutsideDomain,
}

impl core::fmt::Display for DifferentiationError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::NonFinite => "non-finite model value or derivative",
            Self::InconsistentModel => "model value changed between derivative seeds",
            Self::EmptySpace => "cannot linearize an empty input space",
            Self::InvalidStep => "finite-difference steps must be finite and positive",
            Self::UnresolvedStep => "finite-difference perturbation rounds back to its input",
            Self::Nondifferentiable => "no derivative rule at this branch boundary",
            Self::OutsideDomain => "outside the supported derivative domain",
        })
    }
}

impl core::error::Error for DifferentiationError {}

fn finite<F: RealScalar>(values: &[F]) -> Result<(), Error> {
    if values.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(Error::NonFinite)
    }
}
