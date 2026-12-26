#![cfg_attr(not(feature = "std"), no_std)]
#![deny(missing_docs)]
#![forbid(unsafe_code)]
//! Typed first- and second-order differentiation of user-written physical models.
//!
//! Use [`directional_derivative`] for a single change, [`time_derivative`] for
//! physical rates, [`linearize`] to build a reusable Jacobian, [`TypedReverseTape`]
//! and [`RevQuantity`] for reverse-mode AD of many-input scalar objectives, or
//! [`HyperDual`], [`second_derivative`], and [`hessian`] for exact second
//! derivatives and typed Hessians. Write first-order models once over
//! [`QuantityFamily`] to evaluate both ordinary values and derivatives.
//!
//! # A moving robot arm
//!
//! Recover the joint rates from the tip velocity using the local Jacobian.
//!
//! ```
//! use thaum_autodiff::{QuantityFamily, Trig, quantity_space, linearize, time_derivative};
//! use thaum::f64::*;
//!
//! quantity_space! {
//!     struct Joint => Motion { radius: Length, angle: Angle }
//! }
//! quantity_space! {
//!     struct Tip => Velocity { x: Length, y: Length }
//! }
//!
//! fn robot<Q: QuantityFamily>(s: Joint<Q>) -> Tip<Q> {
//!     let (sin, cos) = s.angle.sin_cos();
//!     Tip { x: s.radius * cos, y: s.radius * sin }
//! }
//!
//! let state: Joint = Joint { radius: 2.0 * meter, angle: 30.0 * degree };
//! let motion = Motion { radius: 0.1 * meter / second, angle: 0.2 * radian / second };
//! let local = linearize(robot, state)?;
//! let direct = time_derivative(robot, state, motion)?;
//! let mapped = local.jacobian.apply_rate(motion);
//! let recovered = local.jacobian.rate_map().solve(mapped)?;
//! let next = state + recovered * (0.1 * second);
//! assert!((direct.x - mapped.x).in_unit(meter / second).abs() < 1e-12);
//! assert!(next.radius > state.radius);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Quantities and precision
//!
//! Dimensionless results use [`thaum::Number`]. Numeric coefficients can be used
//! directly, for example `1.0 + stretch * stretch`, with the single family bound.
//! Coefficients are f64 values rounded to the model precision before arithmetic,
//! with zero tangents. Extract an ordinary primitive with `into_inner()`. For a
//! differentiated number the same method retains the complete dual.
//!
//! Linear units can be used directly in either operand order and in compound
//! expressions. A unit contributes no derivative and retains the value's family,
//! even when imported from another precision namespace. `length / meter` yields
//! a family-aware `Number`. `.in_unit(meter)` extracts an ordinary primitive.
//! Unit conversion uses the stored f64 scale and rounds to the value precision.
//! A bare `2.0 * meter` still constructs the imported namespace's ordinary kind.
//!
//! `Q::constant(parameter)` lifts a quantity, vector, or declared parameter record
//! with zero tangent. To differentiate the parameter, place it in the input.
//! Built-in aliases such as `Frequency` work alongside canonical kind names.
//! Versioned constant collections provide `for_family::<Q>()` views, rounded
//! directly from their source values into the selected representation.
//!
//! The imported field types choose a declaration's default precision. For example,
//! `use thaum::f32::*` makes its `Length` fields select `family::f32::Values`.
//! Explicit `Name<family::f64::Values>` overrides remain available. Arithmetic,
//! derivative propagation and ordinary map application use the selected precision.
//! [`LinearMap::apply_accurate`] is a separate opt-in f64 accumulation path.
//! There is no AD/diagnostic nesting or mixed-precision promotion in this API.
//!
//! # Model inputs and outputs
//!
//! Scalars, homogeneous vectors, and nested linear records can be differentiation
//! inputs and outputs. A named input usually infers the generic model's family.
//! A model taking only an associated type such as `Q::Length` may need an explicit
//! family argument. Closures accept inferred seeded scalar inputs directly.
//! Named rate declarations are optional. [`directional_derivative`] accepts an
//! input change. [`time_derivative`] accepts its time rate and returns an output
//! time rate. Missing named rates use [`PerSecond`].
//!
//! Affine temperature points can be used inside models, with difference tangents.
//! Capture an origin and use a `TemperatureDifference` state field. Matrix fields
//! and general affine state declarations remain unsupported. Framed vectors retain
//! their markers. [`linearize_state`] supports point inputs/outputs via the shared
//! [`thaum::StateSpace`] increment contract, including direct Lie-group `SO(3)` /
//! `SE(3)` seeding for `FrameRotation`, `RigidTransform3`, and `Rotation3` via
//! explicit `BodyUpdate` / `WorldUpdate` charts. Family-backed geometry preserves
//! AD through angle/translation models, and second-order AD (univariate curvature
//! and multivariate Hessians) is provided via [`HyperDual`], [`second_derivative`],
//! and [`hessian`].
//!
//! # Domain checks and model errors
//!
//! Models must be pure and independent of the derivative seed or call order.
//! AD follows the executed branch. It cannot prove smoothness. [`CheckedBranch`]
//! rejects derivatives at abs zero, min/max ties, and clamp boundaries. Ordinary
//! values at these boundaries succeed. [`SquareRoot`] accepts ordinary zero but
//! rejects its derivative. Negative inputs are outside its domain. [`RealFunctions`]
//! checks log/exp domains and finiteness. Fallible `try_*` entry points preserve
//! custom callback errors in [`LinearizationError::Model`], separately from numeric
//! failures in [`LinearizationError::Differentiation`]. Ordinary
//! arithmetic can round, overflow, or underflow. Checked entry points reject
//! nonfinite inputs, primal outputs, and derivatives, but do not estimate error.
//! Unsupported operations fail to compile. Explicitly reading [`Dual::value`]
//! detaches the derivative and is the caller's responsibility. External solvers
//! need explicit derivative rules or the [`finite_difference`] fallback.
//!
//! # Type safety
//!
//! A [`LinearMap`] preserves its input and output kinds. [`LinearMap::si_rows`]
//! gives access to the underlying scalar coefficients in canonical SI coordinates.
//!
//! Ordinary and differentiated numbers cannot mix implicitly.
//! ```compile_fail
//! use thaum::Number;
//! use thaum_autodiff::Dual;
//! let ordinary = Number::from(1.0_f64);
//! let differentiated = Number::from_inner(Dual::new(2.0_f64, 1.0_f64));
//! let _ = ordinary + differentiated;
//! ```
//!
//! Dual numbers cannot multiply an affine temperature unit.
//! ```compile_fail
//! use thaum_autodiff::Dual;
//! use thaum::f64::*;
//! let _ = Dual::new(2.0_f64, 1.0) * celsius;
//! ```
//!
//! A time rate cannot be replaced by a displacement, even if magnitudes match.
//! ```compile_fail
//! use thaum_autodiff::{quantity_space, linearize, QuantityFamily};
//! use thaum::f64::*;
//! quantity_space! { struct Position => Motion { x: Length } }
//! fn identity<Q: QuantityFamily>(s: Position<Q>) -> Position<Q> { s }
//! let state: Position = Position {x: 1.0 * meter};
//! let _ = linearize(identity, state).unwrap().jacobian.apply_rate(state);
//! ```
//!
//! Affine points are not linear state coordinates.
//! ```compile_fail
//! use thaum::{quantity_space, f64::Temperature};
//! quantity_space! { struct TemperatureState => Rate { t: Temperature } }
//! ```

extern crate alloc;
#[cfg(all(test, not(feature = "std")))]
extern crate std;

pub use thaum::differentiation::{
    AbsoluteTemperature, CheckedBranch, DifferentiableSpace, DifferentiableState,
    DifferentiableValue, DifferentiationError, Dual, Jet, PerSecond, RealFunctions, SeededSpace,
    SeededState, SquareRoot, Trig,
};
use thaum::{LinearMap, QuantitySpace, RealScalar, TimeDerivative};
pub use thaum::{QuantityFamily, family, quantity_space, state_space};

use self::DifferentiationError as Error;
use thaum::Zero;

mod dynamic;
mod finite_difference;
pub mod hyper_dual;
mod jacobian;
mod jet;
pub mod reverse;
mod state;
pub use dynamic::{
    DynamicLinearization, directional_derivative_dynamic, linearize_dynamic,
    try_directional_derivative_dynamic, try_linearize_dynamic,
};
pub use finite_difference::{
    finite_difference, finite_difference_state, forward_difference, optimal_step_central,
    optimal_step_forward, optimal_steps_central, optimal_steps_forward, try_finite_difference,
    try_finite_difference_state, try_forward_difference,
};
pub use hyper_dual::{
    DualRevVar, DualReverseTape, DynamicHessian, DynamicHessianVectorProduct, HyperDual,
    SecondDerivative, TypedHessian, TypedHessianVectorProduct, hessian, hessian_dynamic,
    hessian_forward_over_reverse, hessian_forward_over_reverse_dynamic, hvp, hvp_dynamic,
    second_derivative, try_hessian, try_hessian_dynamic, try_hessian_forward_over_reverse,
    try_hessian_forward_over_reverse_dynamic, try_hvp, try_hvp_dynamic, try_second_derivative,
};
pub use jet::{
    linearize_jet, linearize_quantities_jet, try_linearize_jet, try_linearize_quantities_jet,
};
#[cfg(feature = "alloc")]
pub use reverse::{
    DynamicGradient, ReverseWorkspace, gradient_reverse, gradient_reverse_dynamic,
    try_gradient_reverse, try_gradient_reverse_dynamic,
};
pub use reverse::{
    RevQuantity, RevSlice, RevSliceIter, RevVar, ReverseError, ReverseTape, TapeCheckpoint,
    TapeNode, TypedGradient, TypedReverseTape,
};
pub use state::{StateLinearization, linearize_state, try_linearize_state};

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
mod readme {}

/// A model value and its local physical derivative. AD evaluates once per
/// input coordinate. Finite differences report their actual callback count.
///
/// Unrelated named spaces remain distinct even when all their fields have the
/// same units.
/// ```compile_fail
/// use thaum_autodiff::{quantity_space, linearize};
/// use thaum::family::QuantityFamily;
/// use thaum::f64::*;
/// quantity_space! { struct Position => Motion { x: Length } }
/// quantity_space! { struct Other => OtherRate { x: Length } }
/// fn identity<Q: QuantityFamily>(p: Position<Q>) -> Position<Q> { p }
/// let state: Position = Position { x: 2.0 * meter };
/// let wrong: Other = Other { x: 1.0 * meter };
/// let _ = linearize(identity, state).unwrap().jacobian * wrong;
/// ```
/// Rates and changes have separate evaluation entry points.
/// ```compile_fail
/// use thaum_autodiff::directional_derivative;
/// use thaum::f64::*;
/// let _ = directional_derivative(|x| x, 2.0 * meter, 1.0 * meter / second);
/// ```
pub struct Linearization<A: QuantitySpace, B: QuantitySpace<Scalar = A::Scalar>> {
    /// Model output evaluated at the linearization point.
    pub value: B,
    /// Local linear map (Jacobian) from input changes to output changes.
    pub jacobian: LinearMap<A, B>,
    /// Number of model evaluations performed to construct this linearization.
    pub evaluations: usize,
}

impl<A: QuantitySpace, B: QuantitySpace<Scalar = A::Scalar> + core::fmt::Debug> core::fmt::Debug
    for Linearization<A, B>
where
    A::Scalar: core::fmt::Debug,
{
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Linearization")
            .field("value", &self.value)
            .field("jacobian", &self.jacobian)
            .field("evaluations", &self.evaluations)
            .finish()
    }
}

// Changes and rates use the same SI-coordinate magnitudes over one SI second.
// This bookkeeping never exposes a public cast between unrelated spaces.
fn retype<A: QuantitySpace, B: QuantitySpace<Scalar = A::Scalar>>(value: A) -> B {
    assert_eq!(
        A::DIMENSION,
        B::DIMENSION,
        "rate conversion must preserve coordinates"
    );
    let mut coordinates = B::splat(A::Scalar::zero());
    coordinates
        .as_mut()
        .copy_from_slice(value.into_coordinates().as_ref());
    B::from_coordinates(coordinates)
}

fn check<S: QuantitySpace + Copy>(value: S) -> Result<(), Error>
where
    S::Scalar: RealScalar,
{
    if value
        .into_coordinates()
        .as_ref()
        .iter()
        .all(|x| x.to_f64().is_finite())
    {
        Ok(())
    } else {
        Err(Error::NonFinite)
    }
}

/// Evaluate one typed basis direction per input coordinate. The returned value
/// comes from the first AD evaluation. There is no separate ordinary model call.
/// Models must be pure and seed-independent. Comparing the primal values across
/// seeds catches some violations, but is not a proof of purity or smoothness.
/// Storage and arithmetic use the selected precision (`f32` stays `f32`).
/// Each basis direction is one canonical SI unit, with no finite-difference step.
///
/// # Errors
///
/// Returns [`DifferentiationError::EmptySpace`] if `A` has zero dimension,
/// [`DifferentiationError::NonFinite`] if `state`, any primal output, or any
/// derivative coordinate is non-finite, or [`DifferentiationError::InconsistentModel`]
/// if primal outputs differ across basis evaluations.
pub fn linearize<A, O>(
    model: impl Fn(A::Seeded) -> O,
    state: A,
) -> Result<Linearization<A, O::Values>, Error>
where
    A: DifferentiableSpace,
    A::Scalar: RealScalar,
    O: SeededSpace,
    O::Values: DifferentiableSpace<Scalar = A::Scalar>,
{
    try_linearize(
        |seed| Ok::<_, core::convert::Infallible>(model(seed)),
        state,
    )
    .map_err(LinearizationError::into_differentiation)
}

/// Fallible version of [`linearize`], for checked elementary functions and domains.
///
/// # Errors
///
/// Returns [`LinearizationError::Model`] if `model` returns an error, or
/// [`LinearizationError::Differentiation`] if `A` is empty, any input, output,
/// or derivative is non-finite, or primal outputs disagree across seeds.
pub fn try_linearize<A, O, E>(
    model: impl Fn(A::Seeded) -> Result<O, E>,
    state: A,
) -> Result<Linearization<A, O::Values>, LinearizationError<E>>
where
    A: DifferentiableSpace,
    A::Scalar: RealScalar,
    O: SeededSpace,
    O::Values: DifferentiableSpace<Scalar = A::Scalar>,
{
    check(state)?;
    let (value, jacobian) = jacobian::assemble::<A, O::Values, _, E>(
        |direction| {
            Ok(model(state.seed(direction))
                .map_err(LinearizationError::Model)?
                .split())
        },
        check,
        |evaluated, previous| {
            Ok(previous.into_coordinates().as_ref() == evaluated.into_coordinates().as_ref())
        },
    )?;

    Ok(Linearization {
        value,
        jacobian,
        evaluations: A::DIMENSION,
    })
}

/// Differentiate along a typed input change with one model evaluation.
/// The result has the output's change kind. This does not assume a time axis.
///
/// # Errors
///
/// Returns [`DifferentiationError::NonFinite`] if `state`, `direction`, the
/// primal output, or the resulting derivative contains a non-finite coordinate.
pub fn directional_derivative<A, O>(
    model: impl FnOnce(A::Seeded) -> O,
    state: A,
    direction: A,
) -> Result<O::Values, Error>
where
    A: DifferentiableSpace,
    A::Scalar: RealScalar,
    O: SeededSpace,
    O::Values: DifferentiableSpace<Scalar = A::Scalar>,
{
    try_directional_derivative(
        |s| Ok::<_, core::convert::Infallible>(model(s)),
        state,
        direction,
    )
    .map_err(LinearizationError::into_differentiation)
}

/// Fallible directional evaluation preserving the model's own error type.
///
/// # Errors
///
/// Returns [`LinearizationError::Model`] if `model` fails, or
/// [`LinearizationError::Differentiation`] with [`DifferentiationError::NonFinite`]
/// if `state`, `direction`, the primal output, or the derivative is non-finite.
pub fn try_directional_derivative<A, O, E>(
    model: impl FnOnce(A::Seeded) -> Result<O, E>,
    state: A,
    direction: A,
) -> Result<O::Values, LinearizationError<E>>
where
    A: DifferentiableSpace,
    A::Scalar: RealScalar,
    O: SeededSpace,
    O::Values: DifferentiableSpace<Scalar = A::Scalar>,
{
    check(state)?;
    check(direction)?;
    let (value, derivative) = model(state.seed(direction))
        .map_err(LinearizationError::Model)?
        .split();
    check(value)?;
    check(derivative)?;
    Ok(derivative)
}

/// Differentiate along physical time rates with one model evaluation.
/// Conversion through one SI second is exact unit bookkeeping, not a finite
/// difference step. The result retains the registered output rate kind.
///
/// # Errors
///
/// Returns [`DifferentiationError::NonFinite`] if `state`, `rates`, the primal
/// output, or the resulting output rate contains a non-finite coordinate.
pub fn time_derivative<A, O>(
    model: impl FnOnce(A::Seeded) -> O,
    state: A,
    rates: A::Rate,
) -> Result<<O::Values as TimeDerivative>::Rate, Error>
where
    A: DifferentiableSpace + TimeDerivative,
    A::Scalar: RealScalar,
    A::Rate: QuantitySpace<Scalar = A::Scalar>,
    O: SeededSpace,
    O::Values: DifferentiableSpace<Scalar = A::Scalar> + TimeDerivative,
    <O::Values as TimeDerivative>::Rate: QuantitySpace<Scalar = A::Scalar>,
{
    try_time_derivative(
        |s| Ok::<_, core::convert::Infallible>(model(s)),
        state,
        rates,
    )
    .map_err(LinearizationError::into_differentiation)
}

/// Fallible time-rate evaluation preserving the model's own error type.
///
/// # Errors
///
/// Returns [`LinearizationError::Model`] if `model` fails, or
/// [`LinearizationError::Differentiation`] with [`DifferentiationError::NonFinite`]
/// if `state`, `rates`, the primal output, or the output rate is non-finite.
pub fn try_time_derivative<A, O, E>(
    model: impl FnOnce(A::Seeded) -> Result<O, E>,
    state: A,
    rates: A::Rate,
) -> Result<<O::Values as TimeDerivative>::Rate, LinearizationError<E>>
where
    A: DifferentiableSpace + TimeDerivative,
    A::Scalar: RealScalar,
    A::Rate: QuantitySpace<Scalar = A::Scalar>,
    O: SeededSpace,
    O::Values: DifferentiableSpace<Scalar = A::Scalar> + TimeDerivative,
    <O::Values as TimeDerivative>::Rate: QuantitySpace<Scalar = A::Scalar>,
{
    try_directional_derivative(model, state, retype(rates)).map(retype)
}

/// An error reported by the model, or by the differentiation operation itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum LinearizationError<E> {
    /// The model callback returned an error.
    #[error("model evaluation failed: {0}")]
    Model(#[source] E),
    /// Differentiation itself failed (for example, non-finite values or an empty space).
    #[error("{0}")]
    Differentiation(#[from] DifferentiationError),
}

impl LinearizationError<core::convert::Infallible> {
    fn into_differentiation(self) -> DifferentiationError {
        match self {
            Self::Differentiation(error) => error,
            Self::Model(never) => match never {},
        }
    }
}
