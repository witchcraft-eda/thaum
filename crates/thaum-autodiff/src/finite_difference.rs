//! Explicit approximate fallback for concrete, possibly opaque models.

use super::{
    DifferentiationError as Error, Linearization, LinearizationError, StateLinearization, check,
};
use alloc::vec::Vec;
use broomstick_differentiation::{secant, three_point};
use thaum::{Arithmetic, Coordinate, LinearMap, QuantitySpace, RealScalar, StateSpace, Zero};

/// Principled forward-difference step size `ε^(1/2) * max(|value|, |scale|)` in typed units.
/// Falls back to `1` canonical SI unit when both `value` and `scale` are zero.
#[must_use]
pub fn optimal_step_forward<Q: Coordinate>(value: Q, scale: Q) -> Q
where
    Q::Scalar: RealScalar,
{
    Q::from_si(broomstick_differentiation::optimal_step_forward(
        value.into_si(),
        scale.into_si(),
    ))
}

/// Principled central-difference step size `ε^(1/3) * max(|value|, |scale|)` in typed units.
/// Falls back to `1` canonical SI unit when both `value` and `scale` are zero.
#[must_use]
pub fn optimal_step_central<Q: Coordinate>(value: Q, scale: Q) -> Q
where
    Q::Scalar: RealScalar,
{
    Q::from_si(broomstick_differentiation::optimal_step_central(
        value.into_si(),
        scale.into_si(),
    ))
}

/// Per-coordinate principled forward-difference steps for a [`QuantitySpace`].
#[must_use]
pub fn optimal_steps_forward<S: QuantitySpace + Copy>(state: S, scales: S) -> S
where
    S::Scalar: RealScalar,
{
    let x = state.into_coordinates();
    let s = scales.into_coordinates();
    let mut out = S::splat(S::Scalar::zero());
    for ((dst, &xi), &si) in out.as_mut().iter_mut().zip(x.as_ref()).zip(s.as_ref()) {
        *dst = broomstick_differentiation::optimal_step_forward(xi, si);
    }
    S::from_coordinates(out)
}

/// Per-coordinate principled central-difference steps for a [`QuantitySpace`].
#[must_use]
pub fn optimal_steps_central<S: QuantitySpace + Copy>(state: S, scales: S) -> S
where
    S::Scalar: RealScalar,
{
    let x = state.into_coordinates();
    let s = scales.into_coordinates();
    let mut out = S::splat(S::Scalar::zero());
    for ((dst, &xi), &si) in out.as_mut().iter_mut().zip(x.as_ref()).zip(s.as_ref()) {
        *dst = broomstick_differentiation::optimal_step_central(xi, si);
    }
    S::from_coordinates(out)
}

macro_rules! check_scaled_derivative {
    ($scaled:expr, $zero:expr) => {{
        let scaled = $scaled;
        let derivative = scaled.rounded();
        if !derivative.is_finite() || (derivative == $zero && !scaled.is_zero()) {
            return Err(Error::NonFinite.into());
        }
        derivative
    }};
}

/// Approximate a Jacobian using central differences with a positive physical
/// step for each input coordinate. Calls the model `2 * dimension + 1` times.
///
/// Calculations use the selected scalar precision. Actual representable offsets
/// are used in a three-point formula so asymmetric rounding of `x ± h` does not
/// bias a linear model. Steps that round back to `x` are rejected. Finite checks
/// cannot detect discontinuities, cancellation, or certify a derivative's error;
/// compare several step sizes and an independent typed tolerance.
///
/// Unlike AD, this works with concrete callbacks and ordinary `QuantitySpace`
/// structs. For affine/manifold states (including `Temperature`), use
/// [`finite_difference_state`].
///
/// # Errors
///
/// Returns [`crate::DifferentiationError::EmptySpace`] if `A` has zero dimension,
/// [`crate::DifferentiationError::InvalidStep`] if any step is non-positive or non-finite,
/// [`crate::DifferentiationError::UnresolvedStep`] if `x + h == x` or `x - h == x`, or
/// [`crate::DifferentiationError::NonFinite`] if `state`, perturbed inputs, model outputs,
/// or computed derivatives are non-finite (or underflow a nonzero scaled quotient to zero).
pub fn finite_difference<A, B>(
    model: impl Fn(A) -> B,
    state: A,
    steps: A,
) -> Result<Linearization<A, B>, Error>
where
    A: QuantitySpace + Copy,
    A::Scalar: RealScalar,
    B: QuantitySpace<Scalar = A::Scalar> + Copy,
{
    try_finite_difference(
        |input| Ok::<_, core::convert::Infallible>(model(input)),
        state,
        steps,
    )
    .map_err(LinearizationError::into_differentiation)
}

/// Fallible version of [`finite_difference`]. A model error is propagated without
/// evaluating further samples.
///
/// # Errors
///
/// Returns [`LinearizationError::Model`] if `model` returns an error, or
/// [`LinearizationError::Differentiation`] on empty input space, invalid or
/// unresolved steps, or non-finite inputs, outputs, or derivatives.
pub fn try_finite_difference<A, B, E>(
    model: impl Fn(A) -> Result<B, E>,
    state: A,
    steps: A,
) -> Result<Linearization<A, B>, LinearizationError<E>>
where
    A: QuantitySpace + Copy,
    A::Scalar: RealScalar,
    B: QuantitySpace<Scalar = A::Scalar> + Copy,
{
    check(state)?;
    if A::DIMENSION == 0 {
        return Err(Error::EmptySpace.into());
    }
    let base = state.into_coordinates();
    let steps = steps.into_coordinates();
    let mut plus = base;
    let mut minus = base;

    // Validate every step before evaluating the callback.
    for ((&x, &h), (hi, lo)) in base
        .as_ref()
        .iter()
        .zip(steps.as_ref())
        .zip(plus.as_mut().iter_mut().zip(minus.as_mut()))
    {
        if !h.is_finite() || h <= A::Scalar::zero() {
            return Err(Error::InvalidStep.into());
        }
        *hi = x + h;
        *lo = x - h;
        finite(&[*hi, *lo])?;
        if *hi == x || *lo == x {
            return Err(Error::UnresolvedStep.into());
        }
    }

    let value = model(state).map_err(LinearizationError::Model)?;
    check(value)?;
    let center = value.into_coordinates();
    let mut rows = B::splat(A::splat(A::Scalar::zero()));

    for column in 0..A::DIMENSION {
        let mut high = base;
        let mut low = base;
        high.as_mut()[column] = plus.as_ref()[column];
        low.as_mut()[column] = minus.as_ref()[column];
        let forward = model(A::from_coordinates(high)).map_err(LinearizationError::Model)?;
        let backward = model(A::from_coordinates(low)).map_err(LinearizationError::Model)?;
        check(forward)?;
        check(backward)?;
        let hp = high.as_ref()[column] - base.as_ref()[column];
        let hm = base.as_ref()[column] - low.as_ref()[column];
        for (((row, &hi), &lo), &mid) in rows
            .as_mut()
            .iter_mut()
            .zip(forward.into_coordinates().as_ref())
            .zip(backward.into_coordinates().as_ref())
            .zip(center.as_ref())
        {
            let derivative = check_scaled_derivative!(
                three_point(secant(lo, mid, hm), secant(mid, hi, hp), hm, hp),
                A::Scalar::zero()
            );
            row.as_mut()[column] = derivative;
        }
    }

    Ok(Linearization {
        value,
        jacobian: LinearMap::from_si_rows(rows),
        evaluations: 2 * A::DIMENSION + 1,
    })
}

/// Approximate a Jacobian using one-sided forward differences (`x + h`),
/// calling the model `dimension + 1` times.
///
/// # Errors
///
/// Returns [`crate::DifferentiationError::EmptySpace`] if `A` has zero dimension,
/// [`crate::DifferentiationError::InvalidStep`] if any step is non-positive or non-finite,
/// [`crate::DifferentiationError::UnresolvedStep`] if `x + h == x`, or
/// [`crate::DifferentiationError::NonFinite`] if `state`, perturbed inputs, outputs,
/// or computed derivatives are non-finite (or underflow a nonzero scaled quotient to zero).
pub fn forward_difference<A, B>(
    model: impl Fn(A) -> B,
    state: A,
    steps: A,
) -> Result<Linearization<A, B>, Error>
where
    A: QuantitySpace + Copy,
    A::Scalar: RealScalar,
    B: QuantitySpace<Scalar = A::Scalar> + Copy,
{
    try_forward_difference(
        |input| Ok::<_, core::convert::Infallible>(model(input)),
        state,
        steps,
    )
    .map_err(LinearizationError::into_differentiation)
}

/// Fallible one-sided forward-difference Jacobian (`dimension + 1` evaluations).
///
/// # Errors
///
/// Returns [`LinearizationError::Model`] if `model` returns an error, or
/// [`LinearizationError::Differentiation`] on empty input space, invalid or
/// unresolved steps, or non-finite inputs, outputs, or derivatives.
pub fn try_forward_difference<A, B, E>(
    model: impl Fn(A) -> Result<B, E>,
    state: A,
    steps: A,
) -> Result<Linearization<A, B>, LinearizationError<E>>
where
    A: QuantitySpace + Copy,
    A::Scalar: RealScalar,
    B: QuantitySpace<Scalar = A::Scalar> + Copy,
{
    check(state)?;
    if A::DIMENSION == 0 {
        return Err(Error::EmptySpace.into());
    }
    let base = state.into_coordinates();
    let steps = steps.into_coordinates();
    let mut plus = base;

    for ((&x, &h), hi) in base.as_ref().iter().zip(steps.as_ref()).zip(plus.as_mut()) {
        if !h.is_finite() || h <= A::Scalar::zero() {
            return Err(Error::InvalidStep.into());
        }
        *hi = x + h;
        finite(&[*hi])?;
        if *hi == x {
            return Err(Error::UnresolvedStep.into());
        }
    }

    let value = model(state).map_err(LinearizationError::Model)?;
    check(value)?;
    let center = value.into_coordinates();
    let mut rows = B::splat(A::splat(A::Scalar::zero()));

    for column in 0..A::DIMENSION {
        let mut high = base;
        high.as_mut()[column] = plus.as_ref()[column];
        let forward = model(A::from_coordinates(high)).map_err(LinearizationError::Model)?;
        check(forward)?;
        let hp = high.as_ref()[column] - base.as_ref()[column];
        for ((row, &hi), &mid) in rows
            .as_mut()
            .iter_mut()
            .zip(forward.into_coordinates().as_ref())
            .zip(center.as_ref())
        {
            let derivative = check_scaled_derivative!(secant(mid, hi, hp), A::Scalar::zero());
            row.as_mut()[column] = derivative;
        }
    }

    Ok(Linearization {
        value,
        jacobian: LinearMap::from_si_rows(rows),
        evaluations: A::DIMENSION + 1,
    })
}

/// Approximate the local Jacobian of a [`StateSpace`] model (including affine points
/// such as `Temperature`, `state_space!` records, and manifold poses) using central
/// differences in the input and output charts. Calls the model `2 * dimension + 1` times.
///
/// # Errors
///
/// Returns [`crate::DifferentiationError::EmptySpace`] if `A::Increment` has zero dimension,
/// [`crate::DifferentiationError::InvalidStep`] if a step is non-positive, non-finite, or
/// fails chart retraction, [`crate::DifferentiationError::UnresolvedStep`] if the realized
/// chart offset is non-positive, or [`crate::DifferentiationError::NonFinite`] if any state,
/// chart difference, or computed derivative is non-finite.
pub fn finite_difference_state<A, B, C, D>(
    model: impl Fn(A) -> B,
    state: A,
    steps: A::Increment,
) -> Result<StateLinearization<A, B, C, D>, Error>
where
    A: StateSpace<C>,
    B: StateSpace<D>,
    <A::Increment as QuantitySpace>::Scalar: RealScalar,
    B::Increment: QuantitySpace<Scalar = <A::Increment as QuantitySpace>::Scalar>,
{
    try_finite_difference_state(
        |input| Ok::<_, core::convert::Infallible>(model(input)),
        state,
        steps,
    )
    .map_err(LinearizationError::into_differentiation)
}

/// Fallible version of [`finite_difference_state`].
///
/// # Errors
///
/// Returns [`LinearizationError::Model`] if `model` returns an error, or
/// [`LinearizationError::Differentiation`] on empty input space, invalid or
/// unresolved chart steps, or non-finite states, differences, or derivatives.
pub fn try_finite_difference_state<A, B, E, C, D>(
    model: impl Fn(A) -> Result<B, E>,
    state: A,
    steps: A::Increment,
) -> Result<StateLinearization<A, B, C, D>, LinearizationError<E>>
where
    A: StateSpace<C>,
    B: StateSpace<D>,
    <A::Increment as QuantitySpace>::Scalar: RealScalar,
    B::Increment: QuantitySpace<Scalar = <A::Increment as QuantitySpace>::Scalar>,
{
    type S<A, C> = <<A as StateSpace<C>>::Increment as QuantitySpace>::Scalar;

    if !state.is_finite() {
        return Err(Error::NonFinite.into());
    }
    let dim = A::Increment::DIMENSION;
    if dim == 0 {
        return Err(Error::EmptySpace.into());
    }
    let step_coords = steps.into_coordinates();
    for &h in step_coords.as_ref() {
        if !h.is_finite() || h <= S::<A, C>::zero() {
            return Err(Error::InvalidStep.into());
        }
    }

    // Pre-validate every retracted sample before invoking the model callback.
    let mut perturbed = Vec::with_capacity(dim);
    for col in 0..dim {
        let h = step_coords.as_ref()[col];
        let mut inc_pos = A::Increment::splat(S::<A, C>::zero());
        let mut inc_neg = A::Increment::splat(S::<A, C>::zero());
        inc_pos.as_mut()[col] = h;
        inc_neg.as_mut()[col] = -h;
        let plus = state
            .retract(A::Increment::from_coordinates(inc_pos))
            .map_err(|err| match err {
                thaum::StateError::NonFinite => Error::NonFinite,
                _ => Error::InvalidStep,
            })?;
        let minus = state
            .retract(A::Increment::from_coordinates(inc_neg))
            .map_err(|err| match err {
                thaum::StateError::NonFinite => Error::NonFinite,
                _ => Error::InvalidStep,
            })?;
        if !plus.is_finite() || !minus.is_finite() {
            return Err(Error::NonFinite.into());
        }
        let hp_vec = plus.difference(state).map_err(|_| Error::NonFinite)?;
        let hm_vec = state.difference(minus).map_err(|_| Error::NonFinite)?;
        let hp = hp_vec.into_coordinates().as_ref()[col];
        let hm = hm_vec.into_coordinates().as_ref()[col];
        if !hp.is_finite() || !hm.is_finite() {
            return Err(Error::NonFinite.into());
        }
        if hp <= S::<A, C>::zero() || hm <= S::<A, C>::zero() {
            return Err(Error::UnresolvedStep.into());
        }
        perturbed.push((plus, minus, hp, hm));
    }

    let value = model(state).map_err(LinearizationError::Model)?;
    if !value.is_finite() {
        return Err(Error::NonFinite.into());
    }
    let mut rows = B::Increment::splat(A::Increment::splat(S::<A, C>::zero()));

    for (column, (plus, minus, hp, hm)) in perturbed.into_iter().enumerate() {
        let forward = model(plus).map_err(LinearizationError::Model)?;
        let backward = model(minus).map_err(LinearizationError::Model)?;
        if !forward.is_finite() || !backward.is_finite() {
            return Err(Error::NonFinite.into());
        }
        let df_plus = forward
            .difference(value)
            .map_err(|_| Error::NonFinite)?
            .into_coordinates();
        let df_minus = value
            .difference(backward)
            .map_err(|_| Error::NonFinite)?
            .into_coordinates();
        let zero = S::<A, C>::zero();
        for ((row, &dp), &dm) in rows
            .as_mut()
            .iter_mut()
            .zip(df_plus.as_ref())
            .zip(df_minus.as_ref())
        {
            let derivative = check_scaled_derivative!(
                three_point(secant(zero, dm, hm), secant(zero, dp, hp), hm, hp),
                zero
            );
            row.as_mut()[column] = derivative;
        }
    }

    Ok(StateLinearization {
        value,
        jacobian: LinearMap::from_si_rows(rows),
        evaluations: 2 * dim + 1,
    })
}

fn finite<F: RealScalar>(values: &[F]) -> Result<(), Error> {
    if values.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(Error::NonFinite)
    }
}
