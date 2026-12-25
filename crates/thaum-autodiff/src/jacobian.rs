//! Shared basis evaluation and column assembly for linear and nonlinear states.
//! Callers retain their value checks and equality/chart policy; this layer only
//! handles the common linear increment coordinates.
use super::{DifferentiationError as Error, LinearizationError};
use thaum::{LinearMap, QuantitySpace, RealScalar};
use thaum::{One, Zero};

pub(super) fn assemble<A, B, V, E>(
    mut evaluate: impl FnMut(A) -> Result<(V, B), LinearizationError<E>>,
    check_value: impl Fn(V) -> Result<(), Error>,
    same_value: impl Fn(V, V) -> Result<bool, Error>,
) -> Result<(V, LinearMap<A, B>), LinearizationError<E>>
where
    A: QuantitySpace,
    B: QuantitySpace<Scalar = A::Scalar> + Copy,
    V: Copy,
    A::Scalar: RealScalar,
{
    let mut value = None;
    let mut rows = B::splat(A::splat(A::Scalar::zero()));
    for column in 0..A::DIMENSION {
        let mut basis = A::splat(A::Scalar::zero());
        basis.as_mut()[column] = A::Scalar::one();
        let (evaluated, derivative) = evaluate(A::from_coordinates(basis))?;
        check_value(evaluated)?;
        super::check(derivative)?;
        if let Some(previous) = value {
            if !same_value(evaluated, previous)? {
                return Err(Error::InconsistentModel.into());
            }
        } else {
            value = Some(evaluated);
        }
        for (row, entry) in rows
            .as_mut()
            .iter_mut()
            .zip(derivative.into_coordinates().as_ref())
        {
            row.as_mut()[column] = *entry;
        }
    }
    Ok((
        value.ok_or(Error::EmptySpace)?,
        LinearMap::from_si_rows(rows),
    ))
}
