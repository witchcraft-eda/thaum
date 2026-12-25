use std::marker::PhantomData;
use std::ops::{Deref, Div, Mul};

use gemmstone::Lu;
use gemmstone_core::{
    ConjTrans, Executor, KernelScalar, LANE_ALIGN, MatrixView, MatrixViewMut, MemBuffer, MemStack,
    Scratch, StackReq, VectorViewMut,
};
use thaum::{PhysicalQuantity, ScalarStorage};
use thaum_arrays::{DynamicMatrix, DynamicVector};

use crate::SolveError;

/// Solve homogeneous systems using the physical relationship `coefficient × unknown = rhs`.
///
/// ```
/// use thaum_linalg::{f64::*, prelude::*};
///
/// let k = DynamicMatrix::from_rows(vec![vec![2.0 * newton_per_meter]])?;
/// let forces = DynamicVector::from_vec(vec![6.0 * newton]);
/// let displacement = k.solve(&forces)?;
/// assert_eq!(displacement[0], 3.0 * meter);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// ```compile_fail
/// use thaum_linalg::{f64::*, prelude::*};
/// let k = DynamicMatrix::from_rows(vec![vec![2.0 * newton_per_meter]]).unwrap();
/// let forces = DynamicVector::from_vec(vec![6.0 * newton]);
/// let _: DynamicVector<Time> = k.solve(&forces).unwrap();
/// ```
pub trait DynamicSolve<Q: PhysicalQuantity<T>, T: KernelScalar> {
    /// Borrow the typed coefficients, preserving strides.
    fn coefficients(&self) -> MatrixView<'_, Q>;

    /// Factor once for repeated loads. The factor owns its coefficients.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if the matrix is not square, or [`SolveError::Backend`]
    /// if dense LU factorization fails.
    fn factor(&self) -> Result<DynamicLu<Q, T>, SolveError> {
        self.factor_with(crate::DenseLuOptions::default())
    }

    /// Set scaling and pivot tolerance for repeated solves.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if the matrix is not square, or [`SolveError::Backend`]
    /// if options are invalid or dense LU factorization fails.
    fn factor_with(
        &self,
        options: crate::DenseLuOptions<T::Real>,
    ) -> Result<DynamicLu<Q, T>, SolveError> {
        let a = self.coefficients();
        let (rows, cols) = (a.nrows(), a.ncols());

        if rows != cols {
            return Err(SolveError::NonSquare { rows, cols });
        }

        Ok(DynamicLu {
            lu: Lu::factor_with(Q::scalar_view(a), options)?,
            coefficient: PhantomData,
        })
    }

    /// Solve a square system without modifying the inputs.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if the matrix is not square, [`SolveError::DimensionMismatch`]
    /// if `rhs` length does not match the matrix dimension, or [`SolveError::Backend`] if
    /// factorization or solving fails.
    fn solve<B, X, S>(&self, rhs: &DynamicVector<B, S>) -> Result<DynamicVector<X>, SolveError>
    where
        B: PhysicalQuantity<T> + Div<Q, Output = X>,
        X: PhysicalQuantity<T>,
        Q: Mul<X, Output = B>,
        S: Deref,
        S::Target: AsRef<[B]>,
    {
        self.factor()?.solve(rhs)
    }
}

impl<Q: PhysicalQuantity<T>, T: KernelScalar, S: Deref> DynamicSolve<Q, T> for DynamicMatrix<Q, S>
where
    S::Target: AsRef<[Q]>,
{
    fn coefficients(&self) -> MatrixView<'_, Q> {
        self.view()
    }
}

impl<Q: PhysicalQuantity<T>, T: KernelScalar> DynamicSolve<Q, T> for MatrixView<'_, Q> {
    fn coefficients(&self) -> MatrixView<'_, Q> {
        *self
    }
}

/// A reusable dense LU factorization with coefficients of physical type `Q`.
pub struct DynamicLu<Q, T: KernelScalar> {
    lu: Lu<T>,
    coefficient: PhantomData<fn() -> Q>,
}

impl<Q: PhysicalQuantity<T>, T: KernelScalar> DynamicLu<Q, T> {
    /// Solve for a new vector whose units follow from `rhs / coefficient`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs` length does not match the factored
    /// dimension, or [`SolveError::Backend`] if allocation or solving fails.
    pub fn solve<B, X, S>(&self, rhs: &DynamicVector<B, S>) -> Result<DynamicVector<X>, SolveError>
    where
        B: PhysicalQuantity<T> + Div<Q, Output = X>,
        X: PhysicalQuantity<T>,
        Q: Mul<X, Output = B>,
        S: Deref,
        S::Target: AsRef<[B]>,
    {
        let mut out = DynamicVector::try_from_fn(self.lu.nrows(), |_| X::from_field(T::ZERO))
            .map_err(gemmstone_core::SolveError::from)?;
        self.solve_into(rhs, &mut out)?;
        Ok(out)
    }

    /// Write a solution, leaving `out` untouched on failure.
    /// Uses a stack scratch fast path for small and medium systems to avoid heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs` or `out` length does not match the
    /// factored dimension, or [`SolveError::Backend`] if solving fails.
    pub fn solve_into<B, X, S>(
        &self,
        rhs: &DynamicVector<B, S>,
        out: &mut DynamicVector<X>,
    ) -> Result<(), SolveError>
    where
        B: PhysicalQuantity<T> + Div<Q, Output = X>,
        X: PhysicalQuantity<T>,
        Q: Mul<X, Output = B>,
        S: Deref,
        S::Target: AsRef<[B]>,
    {
        const STACK_BYTES: usize = 16 * 1024;
        let exec = Executor::Seq;
        let req = self.solve_scratch_req(exec);
        if req.size_bytes() <= STACK_BYTES && req.align_bytes() <= LANE_ALIGN {
            #[repr(C, align(128))]
            struct Local([std::mem::MaybeUninit<u8>; STACK_BYTES]);
            let mut buf = Local([std::mem::MaybeUninit::uninit(); STACK_BYTES]);
            self.solve_into_with_scratch(rhs, out, exec, MemStack::new(&mut buf.0))
        } else {
            self.solve_into_with_scratch(rhs, out, exec, &mut MemBuffer::new(req))
        }
    }

    /// Solve a block of right-hand sides `A X = B`, inferring column units from `B / Q`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs` row count does not match the factored
    /// dimension, or [`SolveError::Backend`] if allocation or solving fails.
    pub fn solve_multi<B, X, S>(
        &self,
        rhs: &DynamicMatrix<B, S>,
    ) -> Result<DynamicMatrix<X>, SolveError>
    where
        B: PhysicalQuantity<T> + Div<Q, Output = X>,
        X: PhysicalQuantity<T>,
        Q: Mul<X, Output = B>,
        S: Deref,
        S::Target: AsRef<[B]>,
    {
        let mut out =
            DynamicMatrix::try_from_fn(self.lu.nrows(), rhs.ncols(), |_, _| X::from_field(T::ZERO))
                .map_err(gemmstone_core::SolveError::from)?;
        self.solve_multi_into(rhs, &mut out)?;
        Ok(out)
    }

    /// Write solutions for multiple right-hand sides, leaving `out` untouched on failure.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs` or `out` shapes do not match the
    /// factored dimension, or [`SolveError::Backend`] if solving fails.
    pub fn solve_multi_into<B, X, S>(
        &self,
        rhs: &DynamicMatrix<B, S>,
        out: &mut DynamicMatrix<X>,
    ) -> Result<(), SolveError>
    where
        B: PhysicalQuantity<T> + Div<Q, Output = X>,
        X: PhysicalQuantity<T>,
        Q: Mul<X, Output = B>,
        S: Deref,
        S::Target: AsRef<[B]>,
    {
        let exec = Executor::Seq;
        let req = self.solve_multi_scratch_req(rhs.ncols(), exec);
        self.solve_multi_into_with_scratch(rhs, out, exec, &mut MemBuffer::new(req))
    }

    /// Scratch for a multi-RHS solve with `nrhs` columns.
    pub fn solve_multi_scratch_req(&self, nrhs: usize, exec: Executor<'_>) -> StackReq {
        let n = self.lu.nrows();
        StackReq::new_aligned::<T>(n.saturating_mul(nrhs), LANE_ALIGN)
            .and(self.lu.solve_scratch_req(nrhs, exec))
    }

    /// Solve multiple right-hand sides with caller-provided execution and scratch.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs` or `out` shapes do not match, or
    /// [`SolveError::Backend`] if `scratch` is insufficient, execution is cancelled, or solving fails.
    pub fn solve_multi_into_with_scratch<'s, B, X, S>(
        &self,
        rhs: &DynamicMatrix<B, S>,
        out: &mut DynamicMatrix<X>,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError>
    where
        B: PhysicalQuantity<T> + Div<Q, Output = X>,
        X: PhysicalQuantity<T>,
        Q: Mul<X, Output = B>,
        S: Deref,
        S::Target: AsRef<[B]>,
    {
        let n = self.lu.nrows();
        let nrhs = rhs.ncols();
        if rhs.nrows() != n {
            return Err(SolveError::DimensionMismatch {
                operand: "rhs",
                expected: (n, nrhs),
                actual: rhs.shape(),
            });
        }
        if out.shape() != (n, nrhs) {
            return Err(SolveError::DimensionMismatch {
                operand: "solution",
                expected: (n, nrhs),
                actual: out.shape(),
            });
        }
        if nrhs == 0 || n == 0 {
            return Ok(());
        }

        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(self.solve_multi_scratch_req(nrhs, exec))?;
        let (mut work, stack) = stack.make_aligned_with::<T>(n * nrhs, LANE_ALIGN, |idx| {
            let col = idx / n;
            let row = idx % n;
            rhs[(row, col)].into_field()
        });
        let view = MatrixViewMut::from_col_major(&mut work, n, nrhs)
            .map_err(gemmstone_core::SolveError::from)?;
        self.lu
            .solve_in_place(view, ConjTrans::NoTrans, exec, stack)?;
        for col in 0..nrhs {
            for row in 0..n {
                out[(row, col)] = X::from_field(work[col * n + row]);
            }
        }
        Ok(())
    }

    /// Scratch for a solve with a separate destination.
    pub fn solve_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        let n = self.lu.nrows();
        StackReq::new_aligned::<T>(n, LANE_ALIGN).and(self.lu.solve_scratch_req(1, exec))
    }

    /// Solve with caller-provided execution and fixed or growable scratch.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs` or `out` length does not match, or
    /// [`SolveError::Backend`] if `scratch` is insufficient, execution is cancelled, or solving fails.
    pub fn solve_into_with_scratch<'s, B, X, S>(
        &self,
        rhs: &DynamicVector<B, S>,
        out: &mut DynamicVector<X>,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError>
    where
        B: PhysicalQuantity<T> + Div<Q, Output = X>,
        X: PhysicalQuantity<T>,
        Q: Mul<X, Output = B>,
        S: Deref,
        S::Target: AsRef<[B]>,
    {
        let n = self.lu.nrows();
        for (operand, len) in [("rhs", rhs.len()), ("solution", out.len())] {
            if len != n {
                return Err(SolveError::DimensionMismatch {
                    operand,
                    expected: (n, 1),
                    actual: (len, 1),
                });
            }
        }

        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(self.solve_scratch_req(exec))?;
        let (mut work, stack) =
            stack.make_aligned_with::<T>(n, LANE_ALIGN, |i| rhs[i].into_field());
        self.lu.solve_vec_in_place(
            VectorViewMut::from_slice(&mut work),
            ConjTrans::NoTrans,
            exec,
            stack,
        )?;
        out.as_mut_slice().copy_from_slice(X::from_scalars(&work));
        Ok(())
    }
}
