//! Runtime-sized forward-mode automatic differentiation for typed quantity slices.

use super::{
    DifferentiableSpace, DifferentiationError as Error, LinearizationError, SeededSpace, check,
};
use alloc::vec::Vec;
use thaum::{Coordinate, One, QuantitySpace, RealScalar, Zero};

/// Primal output vector and row-major canonical-SI Jacobian for a runtime-sized typed model.
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicLinearization<Q: Coordinate, R: Coordinate<Scalar = Q::Scalar>> {
    /// Model output vector evaluated at the linearization point.
    pub value: Vec<R>,
    /// Row-major `nrows × ncols` Jacobian in canonical SI units (`nrows = value.len()`, `ncols = state.len()`).
    pub jacobian_si: Vec<Q::Scalar>,
    /// Number of model evaluations performed to build this linearization.
    pub evaluations: usize,
    ncols: usize,
}

impl<Q: Coordinate, R: Coordinate<Scalar = Q::Scalar>> DynamicLinearization<Q, R>
where
    Q::Scalar: RealScalar,
{
    /// Number of output elements (Jacobian rows).
    #[inline]
    pub fn nrows(&self) -> usize {
        self.value.len()
    }

    /// Number of input elements (Jacobian columns).
    #[inline]
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Borrow row `i` of the canonical-SI Jacobian (`length == ncols`).
    #[inline]
    pub fn row_si(&self, row: usize) -> &[Q::Scalar] {
        let start = row * self.ncols;
        &self.jacobian_si[start..start + self.ncols]
    }

    /// Canonical-SI entry `(row, col)`.
    #[inline]
    pub fn entry_si(&self, row: usize, col: usize) -> Q::Scalar {
        self.jacobian_si[row * self.ncols + col]
    }

    /// Apply the Jacobian to an input displacement slice, returning the typed output displacement.
    ///
    /// # Errors
    ///
    /// Returns [`crate::DifferentiationError::InvalidStep`] if `direction.len() != self.ncols()`.
    pub fn apply(&self, direction: &[Q]) -> Result<Vec<R>, Error> {
        if direction.len() != self.ncols {
            return Err(Error::InvalidStep);
        }
        let mut out = Vec::with_capacity(self.nrows());
        for row in 0..self.nrows() {
            let mut sum = Q::Scalar::zero();
            let row_slice = self.row_si(row);
            for (&coeff, &dx) in row_slice.iter().zip(direction) {
                sum += coeff * dx.into_si();
            }
            out.push(R::from_si(sum));
        }
        Ok(out)
    }
}

/// Differentiate a runtime-sized typed model `f(&[Q::Seeded]) -> Vec<O>` by seeding
/// one canonical SI basis direction per input element.
///
/// # Errors
///
/// Returns [`crate::DifferentiationError::EmptySpace`] if `state` is empty,
/// [`crate::DifferentiationError::NonFinite`] if any input, primal output, or
/// derivative is non-finite, or [`crate::DifferentiationError::InconsistentModel`]
/// if the model returns differing primal lengths or values across basis passes.
pub fn linearize_dynamic<Q, O>(
    model: impl Fn(&[Q::Seeded]) -> Vec<O>,
    state: &[Q],
) -> Result<DynamicLinearization<Q, O::Values>, Error>
where
    Q: DifferentiableSpace + Coordinate<Scalar = <Q as QuantitySpace>::Scalar>,
    <Q as Coordinate>::Scalar: RealScalar,
    O: SeededSpace,
    O::Values: DifferentiableSpace<Scalar = <Q as Coordinate>::Scalar>
        + Coordinate<Scalar = <Q as Coordinate>::Scalar>,
{
    try_linearize_dynamic(
        |seeded| Ok::<_, core::convert::Infallible>(model(seeded)),
        state,
    )
    .map_err(LinearizationError::into_differentiation)
}

/// Fallible runtime-sized forward-mode linearization.
///
/// # Errors
///
/// Returns [`LinearizationError::Model`] if `model` returns an error, or
/// [`LinearizationError::Differentiation`] if `state` is empty, any input,
/// primal output, or derivative is non-finite, or primal outputs disagree across passes.
pub fn try_linearize_dynamic<Q, O, E>(
    model: impl Fn(&[Q::Seeded]) -> Result<Vec<O>, E>,
    state: &[Q],
) -> Result<DynamicLinearization<Q, O::Values>, LinearizationError<E>>
where
    Q: DifferentiableSpace + Coordinate<Scalar = <Q as QuantitySpace>::Scalar>,
    <Q as Coordinate>::Scalar: RealScalar,
    O: SeededSpace,
    O::Values: DifferentiableSpace<Scalar = <Q as Coordinate>::Scalar>
        + Coordinate<Scalar = <Q as Coordinate>::Scalar>,
{
    type S<Q> = <Q as Coordinate>::Scalar;

    let ncols = state.len();
    if ncols == 0 {
        return Err(Error::EmptySpace.into());
    }
    for &x in state {
        check(x)?;
    }

    let zero_q = Q::from_si(S::<Q>::zero());
    let unit_q = Q::from_si(S::<Q>::one());
    let mut seeded: Vec<Q::Seeded> = state.iter().map(|&x| x.seed(zero_q)).collect();

    let mut primal: Vec<O::Values> = Vec::new();
    let mut jacobian_si: Vec<S<Q>> = Vec::new();
    let mut col_derivs: Vec<S<Q>> = Vec::new();

    for col in 0..ncols {
        seeded[col] = state[col].seed(unit_q);
        let raw_out = model(&seeded).map_err(LinearizationError::Model)?;
        seeded[col] = state[col].seed(zero_q);

        let nrows = raw_out.len();
        col_derivs.clear();

        if col == 0 {
            primal.reserve_exact(nrows);
            col_derivs.reserve_exact(nrows);
            jacobian_si.resize(nrows * ncols, S::<Q>::zero());

            for item in raw_out {
                let (v, d) = item.split();
                check(v)?;
                check(d)?;
                primal.push(v);
                col_derivs.push(d.into_si());
            }
        } else {
            let mut consistent = primal.len() == nrows;

            for (row, item) in raw_out.into_iter().enumerate() {
                let (v, d) = item.split();
                check(v)?;
                check(d)?;

                if consistent && primal[row].into_si() != v.into_si() {
                    consistent = false;
                }

                col_derivs.push(d.into_si());
            }

            if !consistent {
                return Err(Error::InconsistentModel.into());
            }
        }

        for (row, &deriv) in col_derivs.iter().enumerate() {
            jacobian_si[row * ncols + col] = deriv;
        }
    }

    Ok(DynamicLinearization {
        value: primal,
        jacobian_si,
        evaluations: ncols,
        ncols,
    })
}

/// Single-pass directional derivative of a runtime-sized typed slice model.
///
/// # Errors
///
/// Returns [`crate::DifferentiationError::InvalidStep`] if `state.len() != direction.len()`,
/// [`crate::DifferentiationError::EmptySpace`] if `state` is empty, or
/// [`crate::DifferentiationError::NonFinite`] if any input, direction, primal
/// output, or derivative is non-finite.
pub fn directional_derivative_dynamic<Q, O>(
    model: impl FnOnce(&[Q::Seeded]) -> Vec<O>,
    state: &[Q],
    direction: &[Q],
) -> Result<Vec<O::Values>, Error>
where
    Q: DifferentiableSpace + Coordinate<Scalar = <Q as QuantitySpace>::Scalar>,
    <Q as Coordinate>::Scalar: RealScalar,
    O: SeededSpace,
    O::Values: DifferentiableSpace<Scalar = <Q as Coordinate>::Scalar>
        + Coordinate<Scalar = <Q as Coordinate>::Scalar>,
{
    try_directional_derivative_dynamic(
        |seeded| Ok::<_, core::convert::Infallible>(model(seeded)),
        state,
        direction,
    )
    .map_err(LinearizationError::into_differentiation)
}

/// Fallible single-pass directional derivative of a runtime-sized typed slice model.
///
/// # Errors
///
/// Returns [`LinearizationError::Model`] if `model` fails, or
/// [`LinearizationError::Differentiation`] if `state` and `direction` differ in
/// length, `state` is empty, or any input, direction, primal output, or derivative is non-finite.
pub fn try_directional_derivative_dynamic<Q, O, E>(
    model: impl FnOnce(&[Q::Seeded]) -> Result<Vec<O>, E>,
    state: &[Q],
    direction: &[Q],
) -> Result<Vec<O::Values>, LinearizationError<E>>
where
    Q: DifferentiableSpace + Coordinate<Scalar = <Q as QuantitySpace>::Scalar>,
    <Q as Coordinate>::Scalar: RealScalar,
    O: SeededSpace,
    O::Values: DifferentiableSpace<Scalar = <Q as Coordinate>::Scalar>
        + Coordinate<Scalar = <Q as Coordinate>::Scalar>,
{
    if state.len() != direction.len() {
        return Err(Error::InvalidStep.into());
    }
    if state.is_empty() {
        return Err(Error::EmptySpace.into());
    }
    let mut seeded = Vec::with_capacity(state.len());
    for (&x, &dx) in state.iter().zip(direction) {
        check(x)?;
        check(dx)?;
        seeded.push(x.seed(dx));
    }
    let raw_out = model(&seeded).map_err(LinearizationError::Model)?;
    let mut derivs = Vec::with_capacity(raw_out.len());
    for item in raw_out {
        let (v, d) = item.split();
        check(v)?;
        check(d)?;
        derivs.push(d);
    }
    Ok(derivs)
}
