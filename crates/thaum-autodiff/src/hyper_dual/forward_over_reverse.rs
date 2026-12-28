use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use broomstick_differentiation::Dual as ScalarDual;
use thaum::{Arithmetic, Coordinate, One, QuantitySpace, RealScalar, Zero};

use super::hessian::{DynamicHessian, TypedHessian};
use super::{DualRevVar, DualReverseTape};
use crate::{DifferentiationError as Error, LinearizationError};

/// Primal value, canonical-SI gradient, and Hessian-vector product `H(state) · v`
/// computed in a single Forward-over-Reverse pass over a typed [`QuantitySpace`].
#[must_use]
pub struct TypedHessianVectorProduct<S: QuantitySpace, Y: Coordinate<Scalar = S::Scalar>> {
    /// Model output `f(state)` evaluated at the expansion point.
    pub value: Y,
    /// Gradient vector `∇f(state)` in canonical SI coordinates.
    pub gradient_si: S::Array<S::Scalar>,
    /// Hessian-vector product `H(state) · direction` in canonical SI coordinates.
    pub product_si: S::Array<S::Scalar>,
}

impl<S: QuantitySpace, Y: Coordinate<Scalar = S::Scalar>> Clone
    for TypedHessianVectorProduct<S, Y>
{
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<S: QuantitySpace, Y: Coordinate<Scalar = S::Scalar>> Copy for TypedHessianVectorProduct<S, Y> {}

impl<S: QuantitySpace, Y: Coordinate<Scalar = S::Scalar> + PartialEq> PartialEq
    for TypedHessianVectorProduct<S, Y>
{
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value
            && self.gradient_si.as_ref() == other.gradient_si.as_ref()
            && self.product_si.as_ref() == other.product_si.as_ref()
    }
}

impl<S: QuantitySpace, Y: Coordinate<Scalar = S::Scalar> + fmt::Debug> fmt::Debug
    for TypedHessianVectorProduct<S, Y>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TypedHessianVectorProduct")
            .field("value", &self.value)
            .field("gradient_si", &self.gradient_si.as_ref())
            .field("product_si", &self.product_si.as_ref())
            .finish()
    }
}

impl<S: QuantitySpace, Y: Coordinate<Scalar = S::Scalar>> TypedHessianVectorProduct<S, Y> {
    /// First-order directional derivative `∇f(state) · dx`, typed as `Y`.
    #[must_use]
    pub fn directional_derivative(&self, dx: S) -> Y {
        let dx_coords = dx.into_coordinates();
        let mut sum = S::Scalar::zero();

        for (&g, &d) in self.gradient_si.as_ref().iter().zip(dx_coords.as_ref()) {
            sum += g * d;
        }

        Y::from_si(sum)
    }

    /// Second-order curvature `uᵀ (H(state) · direction)`, typed as `Y`.
    #[must_use]
    pub fn curvature(&self, u: S) -> Y {
        let u_coords = u.into_coordinates();
        let mut sum = S::Scalar::zero();

        for (&p, &ui) in self.product_si.as_ref().iter().zip(u_coords.as_ref()) {
            sum += p * ui;
        }

        Y::from_si(sum)
    }
}

/// Primal value, gradient vector, and Hessian-vector product `H(x) · v` for a
/// runtime-sized scalar model over `&[F]`.
#[derive(Clone, Debug, PartialEq)]
#[must_use]
pub struct DynamicHessianVectorProduct<F> {
    /// Model output `f(state)` evaluated at the expansion point.
    pub value: F,
    /// Gradient vector `∇f(state)` of length `dim`.
    pub gradient: Vec<F>,
    /// Hessian-vector product `H(state) · direction` of length `dim`.
    pub product: Vec<F>,
}

impl<F: RealScalar> DynamicHessianVectorProduct<F> {
    /// Input space dimension.
    #[inline]
    #[must_use]
    pub fn dim(&self) -> usize {
        self.product.len()
    }
}

/// Compute the value, gradient, and exact symmetric Hessian of a scalar physical model
/// over a [`QuantitySpace`] `S` in `S::DIMENSION` Forward-over-Reverse passes (compared
/// to `N * (N + 1) / 2` for pure forward [`HyperDual`](super::HyperDual)).
///
/// # Errors
///
/// Returns [`Error::EmptySpace`] if `S::DIMENSION == 0`, [`Error::NonFinite`] if
/// any input coordinate, primal output, gradient entry, or Hessian entry is non-finite,
/// or [`Error::InconsistentModel`] if the primal output differs across passes.
pub fn hessian_forward_over_reverse<S, Y>(
    model: impl for<'t> Fn(
        &'t DualReverseTape<S::Scalar>,
        S::Array<DualRevVar<'t, S::Scalar>>,
    ) -> DualRevVar<'t, S::Scalar>,
    state: S,
) -> Result<TypedHessian<S, Y>, Error>
where
    S: QuantitySpace,
    Y: Coordinate<Scalar = S::Scalar>,
{
    try_hessian_forward_over_reverse(
        |tape, x| Ok::<_, core::convert::Infallible>(model(tape, x)),
        state,
    )
    .map_err(LinearizationError::into_differentiation)
}

/// Fallible version of [`hessian_forward_over_reverse`], preserving the model's error type.
///
/// # Errors
///
/// Returns [`LinearizationError::Model`] if `model` returns an error, or
/// [`LinearizationError::Differentiation`] if `S::DIMENSION == 0`, any input,
/// output, gradient, or Hessian entry is non-finite, or primal outputs disagree
/// across passes.
pub fn try_hessian_forward_over_reverse<S, Y, E>(
    model: impl for<'t> Fn(
        &'t DualReverseTape<S::Scalar>,
        S::Array<DualRevVar<'t, S::Scalar>>,
    ) -> Result<DualRevVar<'t, S::Scalar>, E>,
    state: S,
) -> Result<TypedHessian<S, Y>, LinearizationError<E>>
where
    S: QuantitySpace,
    Y: Coordinate<Scalar = S::Scalar>,
{
    let dim = S::DIMENSION;

    if dim == 0 {
        return Err(Error::EmptySpace.into());
    }

    let coords = state.into_coordinates();

    if !coords.as_ref().iter().all(|x| x.is_finite()) {
        return Err(Error::NonFinite.into());
    }

    let tape = DualReverseTape::<S::Scalar>::with_capacity(dim.saturating_mul(8));
    let mut adjoints: Vec<ScalarDual<S::Scalar>> = Vec::with_capacity(dim.saturating_mul(8));
    let mut primal: Option<S::Scalar> = None;
    let mut gradient_si = S::splat(S::Scalar::zero());
    let mut hessian_si = S::splat(S::splat(S::Scalar::zero()));

    for col in 0..dim {
        tape.reset();

        let first_tan = if col == 0 {
            S::Scalar::one()
        } else {
            S::Scalar::zero()
        };
        let first = tape.var(coords.as_ref()[0], first_tan);
        let mut vars = S::splat(first);

        for (i, (slot, &coord)) in vars
            .as_mut()
            .iter_mut()
            .zip(coords.as_ref())
            .enumerate()
            .skip(1)
        {
            let tan = if i == col {
                S::Scalar::one()
            } else {
                S::Scalar::zero()
            };
            *slot = tape.var(coord, tan);
        }

        let output = model(&tape, vars).map_err(LinearizationError::Model)?;

        if !output.is_finite() {
            return Err(Error::NonFinite.into());
        }

        if let Some(prev) = primal {
            if output.value() != prev {
                return Err(Error::InconsistentModel.into());
            }
        } else {
            primal = Some(output.value());
        }

        let needed = tape.len();

        if needed < dim {
            return Err(Error::NonFinite.into());
        }

        if adjoints.len() < needed {
            adjoints.resize(needed, ScalarDual::ZERO);
        }

        tape.backward_into(output, &mut adjoints)
            .map_err(|_| Error::NonFinite)?;

        for (row, &adj) in adjoints[..dim].iter().enumerate() {
            if !adj.value.is_finite() || !adj.tangent.is_finite() {
                return Err(Error::NonFinite.into());
            }

            if col == 0 {
                gradient_si.as_mut()[row] = adj.value;
            }

            hessian_si.as_mut()[row].as_mut()[col] = adj.tangent;
        }
    }

    let half = S::Scalar::from_f64(0.5);

    for i in 0..dim {
        for j in (i + 1)..dim {
            let sym =
                half * (hessian_si.as_ref()[i].as_ref()[j] + hessian_si.as_ref()[j].as_ref()[i]);
            hessian_si.as_mut()[i].as_mut()[j] = sym;
            hessian_si.as_mut()[j].as_mut()[i] = sym;
        }
    }

    Ok(TypedHessian {
        value: Y::from_si(primal.ok_or(Error::EmptySpace)?),
        gradient_si,
        hessian_si,
        evaluations: dim,
    })
}

#[inline(never)]
fn run_for_pass_stack<const CAP: usize, F: RealScalar, E>(
    tape: &DualReverseTape<F>,
    adjoints: &mut Vec<ScalarDual<F>>,
    state: &[F],
    col: usize,
    model: &impl for<'t> Fn(&[DualRevVar<'t, F>]) -> Result<DualRevVar<'t, F>, E>,
) -> Result<F, LinearizationError<E>> {
    tape.reset();

    let dummy = tape.constant(F::zero());
    tape.reset();

    let mut vars = [dummy; CAP];
    let active = &mut vars[..state.len()];

    for (i, (slot, &x)) in active.iter_mut().zip(state).enumerate() {
        let tan = if i == col { F::one() } else { F::zero() };
        *slot = tape.var(x, tan);
    }

    let output = model(active).map_err(LinearizationError::Model)?;

    if !output.is_finite() {
        return Err(Error::NonFinite.into());
    }

    let needed = tape.len();

    if needed < state.len() {
        return Err(Error::NonFinite.into());
    }

    if adjoints.len() < needed {
        adjoints.resize(needed, ScalarDual::ZERO);
    }

    tape.backward_into(output, adjoints)
        .map_err(|_| Error::NonFinite)?;

    Ok(output.value())
}

fn run_for_pass_vec<F: RealScalar, E>(
    tape: &DualReverseTape<F>,
    adjoints: &mut Vec<ScalarDual<F>>,
    state: &[F],
    col: usize,
    model: &impl for<'t> Fn(&[DualRevVar<'t, F>]) -> Result<DualRevVar<'t, F>, E>,
) -> Result<F, LinearizationError<E>> {
    tape.reset();

    let mut vars = Vec::with_capacity(state.len());

    for (i, &x) in state.iter().enumerate() {
        let tan = if i == col { F::one() } else { F::zero() };
        vars.push(tape.var(x, tan));
    }

    let output = model(&vars).map_err(LinearizationError::Model)?;

    if !output.is_finite() {
        return Err(Error::NonFinite.into());
    }

    let needed = tape.len();

    if needed < state.len() {
        return Err(Error::NonFinite.into());
    }

    if adjoints.len() < needed {
        adjoints.resize(needed, ScalarDual::ZERO);
    }

    tape.backward_into(output, adjoints)
        .map_err(|_| Error::NonFinite)?;

    Ok(output.value())
}

/// Compute the value, gradient, and exact symmetric Hessian of a runtime-sized
/// scalar model `f(&[DualRevVar<F>]) -> DualRevVar<F>` in `state.len()`
/// Forward-over-Reverse passes (instead of `n * (n + 1) / 2`).
///
/// # Errors
///
/// Returns [`Error::EmptySpace`] if `state` is empty, [`Error::NonFinite`] if
/// any input, primal output, gradient entry, or Hessian entry is non-finite, or
/// [`Error::InconsistentModel`] if the primal value changes across passes.
pub fn hessian_forward_over_reverse_dynamic<F: RealScalar>(
    model: impl for<'t> Fn(&[DualRevVar<'t, F>]) -> DualRevVar<'t, F>,
    state: &[F],
) -> Result<DynamicHessian<F>, Error> {
    try_hessian_forward_over_reverse_dynamic(
        |x| Ok::<_, core::convert::Infallible>(model(x)),
        state,
    )
    .map_err(LinearizationError::into_differentiation)
}

/// Fallible runtime-sized Forward-over-Reverse `O(N)` Hessian computation over `&[F]`.
///
/// # Errors
///
/// Returns [`LinearizationError::Model`] if `model` returns an error, or
/// [`LinearizationError::Differentiation`] if `state` is empty, any input,
/// primal output, gradient entry, or Hessian entry is non-finite, or primal
/// outputs disagree across passes.
pub fn try_hessian_forward_over_reverse_dynamic<F: RealScalar, E>(
    model: impl for<'t> Fn(&[DualRevVar<'t, F>]) -> Result<DualRevVar<'t, F>, E>,
    state: &[F],
) -> Result<DynamicHessian<F>, LinearizationError<E>> {
    let dim = state.len();

    if dim == 0 {
        return Err(Error::EmptySpace.into());
    }

    if !state.iter().all(|x| x.is_finite()) {
        return Err(Error::NonFinite.into());
    }

    let tape = DualReverseTape::<F>::with_capacity(dim.saturating_mul(8));
    let mut adjoints: Vec<ScalarDual<F>> = Vec::with_capacity(dim.saturating_mul(8));
    let mut gradient = vec![F::zero(); dim];
    let mut hessian = vec![F::zero(); dim * dim];
    let mut primal: Option<F> = None;

    for col in 0..dim {
        let out_val = if dim <= 32 {
            run_for_pass_stack::<32, F, E>(&tape, &mut adjoints, state, col, &model)?
        } else if dim <= 128 {
            run_for_pass_stack::<128, F, E>(&tape, &mut adjoints, state, col, &model)?
        } else if dim <= 512 {
            run_for_pass_stack::<512, F, E>(&tape, &mut adjoints, state, col, &model)?
        } else {
            run_for_pass_vec(&tape, &mut adjoints, state, col, &model)?
        };

        if let Some(prev) = primal {
            if out_val != prev {
                return Err(Error::InconsistentModel.into());
            }
        } else {
            primal = Some(out_val);
        }

        for (row, &adj) in adjoints[..dim].iter().enumerate() {
            if !adj.value.is_finite() || !adj.tangent.is_finite() {
                return Err(Error::NonFinite.into());
            }

            if col == 0 {
                gradient[row] = adj.value;
            }

            hessian[row * dim + col] = adj.tangent;
        }
    }

    let half = F::from_f64(0.5);

    for i in 0..dim {
        for j in (i + 1)..dim {
            let sym = half * (hessian[i * dim + j] + hessian[j * dim + i]);
            hessian[i * dim + j] = sym;
            hessian[j * dim + i] = sym;
        }
    }

    Ok(DynamicHessian {
        value: primal.ok_or(Error::EmptySpace)?,
        gradient,
        hessian,
        evaluations: dim,
        dim,
    })
}

/// Compute the primal value, gradient, and exact Hessian-vector product `H(state) · direction`
/// over a typed [`QuantitySpace`] `S` in a single Forward-over-Reverse pass.
///
/// # Errors
///
/// Returns [`Error::EmptySpace`] if `S::DIMENSION == 0`, or [`Error::NonFinite`] if
/// any input coordinate, direction coordinate, primal output, gradient entry, or
/// Hessian-vector product entry is non-finite.
pub fn hvp<S, Y>(
    model: impl for<'t> FnOnce(
        &'t DualReverseTape<S::Scalar>,
        S::Array<DualRevVar<'t, S::Scalar>>,
    ) -> DualRevVar<'t, S::Scalar>,
    state: S,
    direction: S,
) -> Result<TypedHessianVectorProduct<S, Y>, Error>
where
    S: QuantitySpace,
    Y: Coordinate<Scalar = S::Scalar>,
{
    try_hvp(
        |tape, x| Ok::<_, core::convert::Infallible>(model(tape, x)),
        state,
        direction,
    )
    .map_err(LinearizationError::into_differentiation)
}

/// Fallible single-pass typed Hessian-vector product `H(state) · direction`.
///
/// # Errors
///
/// Returns [`LinearizationError::Model`] if `model` returns an error, or
/// [`LinearizationError::Differentiation`] if `S::DIMENSION == 0` or any input,
/// direction, primal output, gradient entry, or HVP entry is non-finite.
pub fn try_hvp<S, Y, E>(
    model: impl for<'t> FnOnce(
        &'t DualReverseTape<S::Scalar>,
        S::Array<DualRevVar<'t, S::Scalar>>,
    ) -> Result<DualRevVar<'t, S::Scalar>, E>,
    state: S,
    direction: S,
) -> Result<TypedHessianVectorProduct<S, Y>, LinearizationError<E>>
where
    S: QuantitySpace,
    Y: Coordinate<Scalar = S::Scalar>,
{
    let dim = S::DIMENSION;

    if dim == 0 {
        return Err(Error::EmptySpace.into());
    }

    let coords = state.into_coordinates();
    let dir_coords = direction.into_coordinates();

    if !coords.as_ref().iter().all(|x| x.is_finite())
        || !dir_coords.as_ref().iter().all(|d| d.is_finite())
    {
        return Err(Error::NonFinite.into());
    }

    let tape = DualReverseTape::<S::Scalar>::with_capacity(dim.saturating_mul(8));
    let first = tape.var(coords.as_ref()[0], dir_coords.as_ref()[0]);
    let mut vars = S::splat(first);

    for (slot, (&coord, &dir)) in vars
        .as_mut()
        .iter_mut()
        .zip(coords.as_ref().iter().zip(dir_coords.as_ref()))
        .skip(1)
    {
        *slot = tape.var(coord, dir);
    }

    let output = model(&tape, vars).map_err(LinearizationError::Model)?;

    if !output.is_finite() {
        return Err(Error::NonFinite.into());
    }

    let needed = tape.len();

    if needed < dim {
        return Err(Error::NonFinite.into());
    }

    let mut adjoints = vec![ScalarDual::ZERO; needed];

    tape.backward_into(output, &mut adjoints)
        .map_err(|_| Error::NonFinite)?;

    let mut gradient_si = S::splat(S::Scalar::zero());
    let mut product_si = S::splat(S::Scalar::zero());

    for (i, &adj) in adjoints[..dim].iter().enumerate() {
        if !adj.value.is_finite() || !adj.tangent.is_finite() {
            return Err(Error::NonFinite.into());
        }

        gradient_si.as_mut()[i] = adj.value;
        product_si.as_mut()[i] = adj.tangent;
    }

    Ok(TypedHessianVectorProduct {
        value: Y::from_si(output.value()),
        gradient_si,
        product_si,
    })
}

/// Compute the primal value, gradient, and exact Hessian-vector product `H(state) · direction`
/// for a runtime-sized scalar model in a single Forward-over-Reverse pass.
///
/// # Errors
///
/// Returns [`Error::InvalidStep`] if `state.len() != direction.len()`,
/// [`Error::EmptySpace`] if `state` is empty, or [`Error::NonFinite`] if any
/// input, direction, primal output, gradient entry, or HVP entry is non-finite.
pub fn hvp_dynamic<F: RealScalar>(
    model: impl for<'t> FnOnce(&[DualRevVar<'t, F>]) -> DualRevVar<'t, F>,
    state: &[F],
    direction: &[F],
) -> Result<DynamicHessianVectorProduct<F>, Error> {
    try_hvp_dynamic(
        |x| Ok::<_, core::convert::Infallible>(model(x)),
        state,
        direction,
    )
    .map_err(LinearizationError::into_differentiation)
}

/// Fallible single-pass runtime-sized Hessian-vector product `H(state) · direction`.
///
/// # Errors
///
/// Returns [`LinearizationError::Model`] if `model` returns an error, or
/// [`LinearizationError::Differentiation`] if `state.len() != direction.len()`,
/// `state` is empty, or any input, direction, primal output, gradient entry, or
/// HVP entry is non-finite.
pub fn try_hvp_dynamic<F: RealScalar, E>(
    model: impl for<'t> FnOnce(&[DualRevVar<'t, F>]) -> Result<DualRevVar<'t, F>, E>,
    state: &[F],
    direction: &[F],
) -> Result<DynamicHessianVectorProduct<F>, LinearizationError<E>> {
    if state.len() != direction.len() {
        return Err(Error::InvalidStep.into());
    }

    let dim = state.len();

    if dim == 0 {
        return Err(Error::EmptySpace.into());
    }

    if !state.iter().all(|x| x.is_finite()) || !direction.iter().all(|d| d.is_finite()) {
        return Err(Error::NonFinite.into());
    }

    let tape = DualReverseTape::<F>::with_capacity(dim.saturating_mul(8));
    let mut vars = Vec::with_capacity(dim);

    for (&x, &v) in state.iter().zip(direction) {
        vars.push(tape.var(x, v));
    }

    let output = model(&vars).map_err(LinearizationError::Model)?;

    if !output.is_finite() {
        return Err(Error::NonFinite.into());
    }

    let needed = tape.len();

    if needed < dim {
        return Err(Error::NonFinite.into());
    }

    let mut adjoints = vec![ScalarDual::ZERO; needed];

    tape.backward_into(output, &mut adjoints)
        .map_err(|_| Error::NonFinite)?;

    let mut gradient = Vec::with_capacity(dim);
    let mut product = Vec::with_capacity(dim);

    for &adj in &adjoints[..dim] {
        if !adj.value.is_finite() || !adj.tangent.is_finite() {
            return Err(Error::NonFinite.into());
        }

        gradient.push(adj.value);
        product.push(adj.tangent);
    }

    Ok(DynamicHessianVectorProduct {
        value: output.value(),
        gradient,
        product,
    })
}
