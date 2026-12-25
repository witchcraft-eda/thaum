//! Linearize a state-valued model in terms of its input and output increments.

use super::{DifferentiableState, DifferentiationError as Error, LinearizationError, SeededState};
use thaum::{LinearMap, QuantitySpace, RealScalar, StateSpace, state::Linear};

/// The model value and its local map from input increments to output increments.
pub struct StateLinearization<A: StateSpace<C>, B: StateSpace<D>, C = Linear, D = Linear>
where
    B::Increment: QuantitySpace<Scalar = <A::Increment as QuantitySpace>::Scalar>,
{
    /// Model output state evaluated at the linearization point.
    pub value: B,
    /// Local linear map (Jacobian) from input chart increments to output chart increments.
    pub jacobian: LinearMap<A::Increment, B::Increment>,
    /// Number of model evaluations performed to construct this linearization.
    pub evaluations: usize,
}

impl<A: StateSpace<C>, B: StateSpace<D> + core::fmt::Debug, C, D> core::fmt::Debug
    for StateLinearization<A, B, C, D>
where
    B::Increment: QuantitySpace<Scalar = <A::Increment as QuantitySpace>::Scalar>,
    <A::Increment as QuantitySpace>::Scalar: core::fmt::Debug,
{
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("StateLinearization")
            .field("value", &self.value)
            .field("jacobian", &self.jacobian)
            .field("evaluations", &self.evaluations)
            .finish()
    }
}

/// Linearize a state-valued model in explicitly selected input/output charts.
/// Linear states and points use `Linear`; orientation/pose conventions must be
/// chosen explicitly by an implementation of `DifferentiableState`.
///
/// # Errors
///
/// Returns [`crate::DifferentiationError::EmptySpace`] if `A::Increment` has zero dimension,
/// [`crate::DifferentiationError::NonFinite`] if `state`, any primal output, or any
/// tangent coordinate is non-finite, or [`crate::DifferentiationError::InconsistentModel`]
/// if primal outputs differ across basis evaluations.
pub fn linearize_state<A, O, C, D>(
    model: impl Fn(A::Seeded) -> O,
    state: A,
) -> Result<StateLinearization<A, O::Values, C, D>, Error>
where
    A: DifferentiableState<C>,
    O: SeededState<D>,
    <A::Increment as QuantitySpace>::Scalar: RealScalar,
    <O::Values as StateSpace<D>>::Increment:
        QuantitySpace<Scalar = <A::Increment as QuantitySpace>::Scalar>,
{
    try_linearize_state(|s| Ok::<_, core::convert::Infallible>(model(s)), state)
        .map_err(LinearizationError::into_differentiation)
}

/// Fallible state linearization. Models must be pure and seed-independent, as for
/// `linearize`. Checks all primal states and tangent coordinates for finiteness.
///
/// # Errors
///
/// Returns [`LinearizationError::Model`] if `model` returns an error, or
/// [`LinearizationError::Differentiation`] if `A::Increment` is empty, any state
/// or tangent is non-finite, or primal outputs disagree across seeds.
pub fn try_linearize_state<A, O, E, C, D>(
    model: impl Fn(A::Seeded) -> Result<O, E>,
    state: A,
) -> Result<StateLinearization<A, O::Values, C, D>, LinearizationError<E>>
where
    A: DifferentiableState<C>,
    O: SeededState<D>,
    <A::Increment as QuantitySpace>::Scalar: RealScalar,
    <O::Values as StateSpace<D>>::Increment:
        QuantitySpace<Scalar = <A::Increment as QuantitySpace>::Scalar>,
{
    if !state.is_finite() {
        return Err(Error::NonFinite.into());
    }
    let (value, jacobian) =
        super::jacobian::assemble::<A::Increment, <O::Values as StateSpace<D>>::Increment, _, E>(
            |direction| {
                Ok(model(state.seed_state(direction))
                    .map_err(LinearizationError::Model)?
                    .split_state())
            },
            |value| {
                if value.is_finite() {
                    Ok(())
                } else {
                    Err(Error::NonFinite)
                }
            },
            |evaluated, previous| {
                let delta = evaluated.difference(previous).map_err(|err| match err {
                    thaum::StateError::NonFinite => Error::NonFinite,
                    _ => Error::InconsistentModel,
                })?;
                Ok(delta.into_coordinates().as_ref().iter().all(|x| {
                    *x == <<A::Increment as QuantitySpace>::Scalar as thaum::Zero>::zero()
                }))
            },
        )?;

    Ok(StateLinearization {
        value,
        jacobian,
        evaluations: A::Increment::DIMENSION,
    })
}
