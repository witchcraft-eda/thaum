//! Shared state/increment contract for integration, differentiation and uncertainty.
//! Linear values are their own increments; points and orientations are not.
use crate::{QuantitySpace, TimeDerivative};
use broomstick_core::Magnitude;
use broomstick_core::{Arithmetic, Float as RealScalar};

pub use thaum_model::state::{BodyUpdate, Linear, RotationError, StateError, WorldUpdate};

/// Local increments that took a state from the previous point to the current one.
/// Each stage uses its own starting point as the chart origin.
#[derive(Clone, Copy, Debug)]
pub enum StepPath<I> {
    /// Only the two states are known. This loses the direction of long rotations.
    Endpoints,
    /// A single-stage step represented by one local increment.
    Single(I),
    /// A two-stage step represented by two consecutive local increments.
    TwoStages {
        /// Local increment of the first stage.
        first: I,
        /// Local increment of the second stage.
        second: I,
    },
}

impl<I> StepPath<I> {
    /// Project a composite path onto one of its fields.
    pub fn map<J>(self, field: impl Fn(I) -> J) -> StepPath<J> {
        match self {
            Self::Endpoints => StepPath::Endpoints,
            Self::Single(step) => StepPath::Single(field(step)),
            Self::TwoStages { first, second } => StepPath::TwoStages {
                first: field(first),
                second: field(second),
            },
        }
    }
}

/// Local updates and differences. `difference(value, reference)` is the increment
/// at reference that reaches value, within the chart's domain. Rotations require
/// an explicit `BodyUpdate` or `WorldUpdate` convention; neither is a default.
/// Rates are obtained from `Increment: TimeDerivative`; a duration turns a rate
/// into an increment before `retract` is called.
pub trait StateSpace<C = Linear>: Copy {
    /// Local displacement. For example, an absolute temperature has a temperature difference.
    type Increment: QuantitySpace + Copy;

    /// Apply a local displacement to this state.
    ///
    /// # Errors
    ///
    /// Returns `StateError::NonFinite` if `self`, `increment`, or the result is
    /// non-finite, `StateError::OutsideDomain` if the resulting state leaves its
    /// valid physical domain, or `StateError::Rotation` if a rotational update fails.
    fn retract(self, increment: Self::Increment) -> Result<Self, StateError>;

    /// Recover the displacement from `reference` to this state.
    ///
    /// # Errors
    ///
    /// Returns `StateError::NonFinite` if either state or the resulting increment
    /// is non-finite, `StateError::OutsideDomain` if the states lie outside the
    /// chart domain, or `StateError::Rotation` if a rotational difference fails.
    fn difference(self, reference: Self) -> Result<Self::Increment, StateError>;

    /// Whether all coordinates of this state are finite.
    fn is_finite(self) -> bool;

    /// Express the previous state in the current chart for multistep methods.
    /// `path` runs forward from `self` to `current`. For states with multiple
    /// possible paths, preserve the accepted branch or return
    /// [`StateError::AmbiguousHistory`] when the path cannot be recovered.
    ///
    /// # Errors
    ///
    /// Returns [`StateError::AmbiguousHistory`] when the taken branch cannot be
    /// uniquely recovered, or any error returned by [`Self::difference`].
    fn history_difference(
        self,
        current: Self,
        _path: StepPath<Self::Increment>,
    ) -> Result<Self::Increment, StateError> {
        self.difference(current)
    }

    /// Coordinates of the reference point in the chart for one implicit step.
    /// Local charts start at zero. Additive fields can retain their absolute
    /// coordinates for accurate scaling and fused updates.
    fn chart_origin(self) -> Self::Increment {
        Self::Increment::from_coordinates(Self::Increment::splat(broomstick_core::Zero::zero()))
    }

    /// Decode a trial in the chart anchored at `self`. Override together with
    /// [`Self::chart_origin`] when using a nonzero starting coordinate.
    ///
    /// # Errors
    ///
    /// Returns `StateError` if `coordinates` cannot be decoded into a valid
    /// finite state in the chart anchored at `self` (for example
    /// `StateError::NonFinite`, `StateError::OutsideDomain`, or
    /// `StateError::Rotation`).
    fn chart_state(self, coordinates: Self::Increment) -> Result<Self, StateError> {
        self.retract(coordinates)
    }

    /// Express a physical rate at `reference.retract(at)` as the derivative
    /// of `at` in the reference chart. Return `None` to retry a shorter step
    /// when the increment leaves the chart. Additive coordinates need no change.
    fn rate_to_chart(
        _at: Self::Increment,
        rate: <Self::Increment as TimeDerivative>::Rate,
    ) -> Option<<Self::Increment as TimeDerivative>::Rate>
    where
        Self::Increment: TimeDerivative,
    {
        Some(rate)
    }

    /// Convert a dense-output derivative back to the local physical rate.
    /// This is the inverse of [`Self::rate_to_chart`] at the same increment.
    fn rate_from_chart(
        _at: Self::Increment,
        rate: <Self::Increment as TimeDerivative>::Rate,
    ) -> Option<<Self::Increment as TimeDerivative>::Rate>
    where
        Self::Increment: TimeDerivative,
    {
        Some(rate)
    }

    /// Per-coordinate reference magnitude used by adaptive ODE relative tolerances.
    #[doc(hidden)]
    fn error_reference(self, _next: Self, step_increment: Self::Increment) -> Self::Increment {
        step_increment
    }
}

/// A state with a fixed origin and globally additive increments. Implicit
/// solvers may extrapolate in these coordinates before checking a trial.
/// Orientations with local rotation charts cannot implement this contract.
pub trait AffineState: StateSpace {
    /// Displacement from the SI origin (absolute zero for temperature).
    fn displacement(self) -> Self::Increment;

    /// Reconstruct and validate a physical point from that displacement.
    ///
    /// # Errors
    ///
    /// Returns `StateError::NonFinite` if `value` contains non-finite
    /// coordinates, or `StateError::OutsideDomain` if the reconstructed point
    /// lies outside its valid physical domain.
    fn try_from_origin(value: Self::Increment) -> Result<Self, StateError>;
}

impl<S> AffineState for S
where
    S: QuantitySpace + Copy + core::ops::Add<Output = S> + core::ops::Sub<Output = S>,
{
    fn displacement(self) -> S {
        self
    }

    fn try_from_origin(value: S) -> Result<Self, StateError> {
        StateSpace::is_finite(value)
            .then_some(value)
            .ok_or(StateError::NonFinite)
    }
}

impl<S> StateSpace for S
where
    S: QuantitySpace + Copy + core::ops::Add<Output = S> + core::ops::Sub<Output = S>,
{
    type Increment = S;

    fn chart_origin(self) -> S {
        self
    }

    fn chart_state(self, coordinates: S) -> Result<Self, StateError> {
        Self::try_from_origin(coordinates)
    }

    fn retract(self, increment: S) -> Result<Self, StateError> {
        let result = self + increment;
        if StateSpace::is_finite(self)
            && StateSpace::is_finite(increment)
            && StateSpace::is_finite(result)
        {
            Ok(result)
        } else {
            Err(StateError::NonFinite)
        }
    }

    /// Recover the displacement from `reference` to this state.
    fn difference(self, reference: Self) -> Result<S, StateError> {
        let result = self - reference;
        if StateSpace::is_finite(self)
            && StateSpace::is_finite(reference)
            && StateSpace::is_finite(result)
        {
            Ok(result)
        } else {
            Err(StateError::NonFinite)
        }
    }
    fn is_finite(self) -> bool {
        self.into_coordinates()
            .as_ref()
            .iter()
            .all(|v| v.is_finite())
    }

    fn error_reference(self, next: Self, _step_increment: S) -> S {
        let a = self.into_coordinates();
        let b = next.into_coordinates();
        let mut out = S::splat(<S::Scalar as broomstick_core::Zero>::zero());
        for ((dst, &va), &vb) in out.as_mut().iter_mut().zip(a.as_ref()).zip(b.as_ref()) {
            *dst = va.abs().max(vb.abs());
        }
        S::from_coordinates(out)
    }
}

macro_rules! scalar_point {
    ($p:ident, $point:ident) => {
        impl TimeDerivative for crate::$p::$point {
            type Rate = <<Self as StateSpace>::Increment as TimeDerivative>::Rate;
            type Time = crate::$p::Time;
        }

        impl AffineState for crate::$p::$point {
            fn displacement(self) -> Self::Increment {
                use crate::{Coordinate, LocalValue};
                Self::Increment::from_si(self.nominal_si_f64() as $p)
            }

            fn try_from_origin(value: Self::Increment) -> Result<Self, StateError> {
                use crate::{Coordinate, LocalValue};
                let si = value.into_si().to_f64();
                if !si.is_finite() {
                    return Err(StateError::NonFinite);
                }
                Self::try_from_nominal_si_f64(si).ok_or(StateError::OutsideDomain)
            }
        }

        impl StateSpace for crate::$p::$point {
            type Increment = <Self as crate::LocalValue>::Difference;
            fn chart_origin(self) -> Self::Increment {
                self.displacement()
            }

            fn chart_state(self, coordinates: Self::Increment) -> Result<Self, StateError> {
                Self::try_from_origin(coordinates)
            }

            fn retract(self, increment: Self::Increment) -> Result<Self, StateError> {
                use crate::{Coordinate, LocalValue};
                let base = self.nominal_si_f64();
                let delta = increment.into_si().to_f64();
                let next = base + delta;
                if !base.is_finite() || !delta.is_finite() || !<$p>::from_f64(next).is_finite() {
                    return Err(StateError::NonFinite);
                }
                Self::try_from_nominal_si_f64(next).ok_or(StateError::OutsideDomain)
            }

            /// Recover the displacement from `reference` to this state.
            fn difference(self, reference: Self) -> Result<Self::Increment, StateError> {
                if !StateSpace::is_finite(self) || !StateSpace::is_finite(reference) {
                    return Err(StateError::NonFinite);
                }
                let delta = self.displacement() - reference.displacement();
                if delta.is_finite() {
                    Ok(delta)
                } else {
                    Err(StateError::NonFinite)
                }
            }
            fn error_reference(self, next: Self, _: Self::Increment) -> Self::Increment {
                use crate::{Coordinate, LocalValue};
                Self::Increment::from_si(
                    self.nominal_si_f64().abs().max(next.nominal_si_f64().abs()) as $p,
                )
            }

            fn is_finite(self) -> bool {
                crate::LocalValue::nominal_si_f64(self).is_finite()
            }
        }
    };
}
scalar_point!(f32, Temperature);
scalar_point!(f64, Temperature);
scalar_point!(f32, AbsolutePressure);
scalar_point!(f64, AbsolutePressure);
scalar_point!(f32, GaugePressure);
scalar_point!(f64, GaugePressure);
