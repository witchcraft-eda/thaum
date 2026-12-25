//! Typed banded and tridiagonal direct LU solver over homogeneous physical quantities.
use crate::SolveError;
use gemmstone::sparse::{BandLu, BandLuWorkspace};
use std::marker::PhantomData;
use std::ops::{Div, Mul};
use thaum::{PhysicalQuantity, ScalarStorage};
use thaum_arrays::DynamicVector;

/// Reusable compact band LU workspace with partial pivoting for homogeneous `f64` physical
/// quantities (e.g., 1D thermal/RC chains, spline/tridiagonal solves).
#[derive(Default)]
pub struct TypedBandLuWorkspace<Q: PhysicalQuantity<f64>> {
    inner: BandLuWorkspace,
    marker: PhantomData<fn() -> Q>,
}

impl<Q: PhysicalQuantity<f64>> std::fmt::Debug for TypedBandLuWorkspace<Q> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TypedBandLuWorkspace")
            .field("kind", &Q::KIND_NAME)
            .finish_non_exhaustive()
    }
}

/// Completed banded LU factorization borrowing its [`TypedBandLuWorkspace`].
pub struct TypedBandLu<'a, Q: PhysicalQuantity<f64>> {
    factor: BandLu<'a>,
    marker: PhantomData<fn() -> Q>,
}

impl<Q: PhysicalQuantity<f64>> TypedBandLuWorkspace<Q> {
    /// Create empty band storage with zero heap allocations.
    pub const fn new() -> Self {
        Self {
            inner: BandLuWorkspace::new(),
            marker: PhantomData,
        }
    }

    /// Factor an `n × n` banded matrix with `lower` subdiagonals and `upper` superdiagonals.
    /// `entry(row, col)` is called once per in-band entry.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Backend`] if the band dimensions are invalid, workspace allocation
    /// fails, or the matrix is singular.
    pub fn factor(
        &mut self,
        n: usize,
        lower: usize,
        upper: usize,
        mut entry: impl FnMut(usize, usize) -> Q,
    ) -> Result<TypedBandLu<'_, Q>, SolveError> {
        let factor = self
            .inner
            .factor(n, lower, upper, |i, j| entry(i, j).into_field())?;
        Ok(TypedBandLu {
            factor,
            marker: PhantomData,
        })
    }

    /// Factor a tridiagonal system from `lower` (`len = n - 1`), `diagonal` (`len = n`),
    /// and `upper` (`len = n - 1`) slices of typed quantities.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Backend`] if the slice lengths are inconsistent, workspace allocation
    /// fails, or the matrix is singular.
    pub fn tridiagonal(
        &mut self,
        lower: &[Q],
        diagonal: &[Q],
        upper: &[Q],
    ) -> Result<TypedBandLu<'_, Q>, SolveError> {
        let factor = self.inner.tridiagonal(
            <Q as ScalarStorage<f64>>::scalars(lower),
            <Q as ScalarStorage<f64>>::scalars(diagonal),
            <Q as ScalarStorage<f64>>::scalars(upper),
        )?;
        Ok(TypedBandLu {
            factor,
            marker: PhantomData,
        })
    }
}

impl<Q: PhysicalQuantity<f64>> TypedBandLu<'_, Q> {
    /// Allocate and solve `A x = rhs`, inferring `X` from `B / Q`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Backend`] if output allocation fails or `rhs` length does not match
    /// the factored dimension.
    pub fn solve<B, X>(&self, rhs: &[B]) -> Result<DynamicVector<X>, SolveError>
    where
        B: PhysicalQuantity<f64> + Div<Q, Output = X>,
        X: PhysicalQuantity<f64>,
        Q: Mul<X, Output = B>,
    {
        let mut out = DynamicVector::try_from_fn(rhs.len(), |_| X::from_field(0.0))
            .map_err(gemmstone_core::SolveError::from)?;
        self.solve_into(rhs, out.as_mut_slice())?;
        Ok(out)
    }

    /// Solve `A x = rhs` into `out` with **zero heap allocations**.
    /// Errors leave `out` untouched if lengths mismatch.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs` and `out` have different lengths, or
    /// [`SolveError::Backend`] if their length does not match the factored dimension.
    pub fn solve_into<B, X>(&self, rhs: &[B], out: &mut [X]) -> Result<(), SolveError>
    where
        B: PhysicalQuantity<f64> + Div<Q, Output = X>,
        X: PhysicalQuantity<f64>,
        Q: Mul<X, Output = B>,
    {
        if rhs.len() != out.len() {
            return Err(SolveError::DimensionMismatch {
                operand: "band RHS and solution",
                expected: (rhs.len(), 1),
                actual: (out.len(), 1),
            });
        }
        let dst = <X as ScalarStorage<f64>>::scalars_mut(out);
        dst.copy_from_slice(<B as ScalarStorage<f64>>::scalars(rhs));
        self.factor.solve_in_place(dst).map_err(SolveError::from)
    }
}
