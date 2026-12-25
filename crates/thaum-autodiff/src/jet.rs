//! Single-pass vector-mode forward differentiation backed by [`broomstick_differentiation::Jet`].

use super::{DifferentiationError as Error, Linearization, LinearizationError, check};
use broomstick_differentiation::Jet;
use thaum::{
    Arithmetic, Coordinate, LinearKind, LinearMap, Quantity, QuantitySpace, RealScalar, Vector,
    Zero,
};

/// Linearization of a mapping between homogeneous typed quantity vectors.
pub type QuantityLinearization<KA, KB, F, const N: usize, const M: usize> =
    Linearization<Vector<Quantity<KA, F>, N>, Vector<Quantity<KB, F>, M>>;

/// Compute the full Jacobian of a vector of homogeneous typed quantities in a **single**
/// model evaluation using [`Jet<F, N>`] vector-mode forward AD.
///
/// # Errors
///
/// Returns [`crate::DifferentiationError::EmptySpace`] if `N == 0`, or
/// [`crate::DifferentiationError::NonFinite`] if any input, primal output, or
/// partial derivative is non-finite.
pub fn linearize_quantities_jet<KA, KB, F, const N: usize, const M: usize>(
    model: impl FnOnce([Quantity<KA, Jet<F, N>>; N]) -> [Quantity<KB, Jet<F, N>>; M],
    state: [Quantity<KA, F>; N],
) -> Result<QuantityLinearization<KA, KB, F, N, M>, Error>
where
    KA: LinearKind,
    KB: LinearKind,
    F: RealScalar,
{
    try_linearize_quantities_jet(|x| Ok::<_, core::convert::Infallible>(model(x)), state)
        .map_err(LinearizationError::into_differentiation)
}

/// Fallible single-pass vector-mode forward AD for homogeneous typed quantity arrays.
///
/// # Errors
///
/// Returns [`LinearizationError::Model`] if `model` returns an error, or
/// [`LinearizationError::Differentiation`] if `N == 0` or any input, primal
/// output, or partial derivative is non-finite.
pub fn try_linearize_quantities_jet<KA, KB, F, E, const N: usize, const M: usize>(
    model: impl FnOnce([Quantity<KA, Jet<F, N>>; N]) -> Result<[Quantity<KB, Jet<F, N>>; M], E>,
    state: [Quantity<KA, F>; N],
) -> Result<QuantityLinearization<KA, KB, F, N, M>, LinearizationError<E>>
where
    KA: LinearKind,
    KB: LinearKind,
    F: RealScalar,
{
    if N == 0 {
        return Err(Error::EmptySpace.into());
    }
    let state_vec = Vector::from_array(state);
    check(state_vec)?;

    let seeded: [Quantity<KA, Jet<F, N>>; N] =
        core::array::from_fn(|i| Quantity::variable_jet(state[i], i));
    let output = model(seeded).map_err(LinearizationError::Model)?;

    let mut values = [Quantity::<KB, F>::zero(); M];
    let mut rows = [[F::zero(); N]; M];
    for i in 0..M {
        let jet = output[i].into_jet();
        if !jet.value.is_finite() || !jet.partials.iter().all(|g| g.is_finite()) {
            return Err(Error::NonFinite.into());
        }
        values[i] = Quantity::<KB, F>::from_si(jet.value);
        rows[i] = jet.partials;
    }

    Ok(Linearization {
        value: Vector::from_array(values),
        jacobian: LinearMap::from_si_rows(rows),
        evaluations: 1,
    })
}

/// Compute the full Jacobian of any [`QuantitySpace`] mapping in a **single** model
/// evaluation using [`Jet<A::Scalar, N>`], where `N == A::DIMENSION`.
///
/// # Errors
///
/// Returns [`crate::DifferentiationError::EmptySpace`] if `A::DIMENSION == 0` or `N == 0`,
/// or [`crate::DifferentiationError::NonFinite`] if any input, primal output, or
/// partial derivative is non-finite.
pub fn linearize_jet<A, B, const N: usize>(
    model: impl FnOnce([Jet<A::Scalar, N>; N]) -> B::Array<Jet<A::Scalar, N>>,
    state: A,
) -> Result<Linearization<A, B>, Error>
where
    A: QuantitySpace + Copy,
    A::Scalar: RealScalar,
    B: QuantitySpace<Scalar = A::Scalar> + Copy,
{
    try_linearize_jet(|x| Ok::<_, core::convert::Infallible>(model(x)), state)
        .map_err(LinearizationError::into_differentiation)
}

/// Fallible single-pass vector-mode forward AD for arbitrary [`QuantitySpace`] pairs.
///
/// # Errors
///
/// Returns [`LinearizationError::Model`] if `model` returns an error, or
/// [`LinearizationError::Differentiation`] if `A::DIMENSION == 0` or `N == 0`,
/// or if any input, primal output, or partial derivative is non-finite.
pub fn try_linearize_jet<A, B, E, const N: usize>(
    model: impl FnOnce([Jet<A::Scalar, N>; N]) -> Result<B::Array<Jet<A::Scalar, N>>, E>,
    state: A,
) -> Result<Linearization<A, B>, LinearizationError<E>>
where
    A: QuantitySpace + Copy,
    A::Scalar: RealScalar,
    B: QuantitySpace<Scalar = A::Scalar> + Copy,
{
    if A::DIMENSION == 0 || N == 0 {
        return Err(Error::EmptySpace.into());
    }
    assert_eq!(A::DIMENSION, N, "Jet lane count N must equal A::DIMENSION");
    check(state)?;

    let coords = state.into_coordinates();
    let seeded: [Jet<A::Scalar, N>; N] =
        core::array::from_fn(|i| Jet::variable(coords.as_ref()[i], i));
    let output = model(seeded).map_err(LinearizationError::Model)?;

    let mut primal = B::splat(A::Scalar::zero());
    let mut rows = B::splat(A::splat(A::Scalar::zero()));
    for ((dst_val, dst_row), jet) in primal
        .as_mut()
        .iter_mut()
        .zip(rows.as_mut().iter_mut())
        .zip(output.as_ref())
    {
        if !jet.value.is_finite() || !jet.partials.iter().all(|g| g.is_finite()) {
            return Err(Error::NonFinite.into());
        }
        *dst_val = jet.value;
        dst_row.as_mut().copy_from_slice(&jet.partials);
    }

    Ok(Linearization {
        value: B::from_coordinates(primal),
        jacobian: LinearMap::from_si_rows(rows),
        evaluations: 1,
    })
}
