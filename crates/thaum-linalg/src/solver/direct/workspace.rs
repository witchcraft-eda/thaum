use super::*;
use crate::PartitionedVector;
use gemmstone::sparse::SparseLuWorkspace;
use gemmstone_core::{MemBuffer, Scratch};

/// Reusable sparse analysis and storage for a sequence of matrices on the same spaces.
/// A failed factorization releases the borrow, so the caller can correct the values and retry.
pub struct TypedSparseLuWorkspace<T: KernelScalar, I: SparseIndex = usize> {
    spaces: (u64, u64),
    scales: ScaleDescriptor<T::Real>,
    numeric: SparseLuWorkspace<T, I>,
    values: Vec<T>,
    scratch: MemBuffer,
}

/// A factor borrowing the workspace and the precise matrix used for diagnostics.
pub struct TypedSparseLuRef<'a, T: KernelScalar, I: SparseIndex = usize> {
    direct: Direct<'a, T, I>,
    original: &'a TypedCompressedMat<T, I>,
    scaled_values: &'a [T],
    scratch: &'a mut MemBuffer,
}

impl<T: KernelScalar, I: SparseIndex> TypedSparseLuWorkspace<T, I> {
    /// Analyze the pattern once. Coefficients may be stamped after analysis.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `mat` is not square, [`SolveError::SpaceMismatch`] or
    /// [`SolveError::DimensionMismatch`] if `scales` do not match, or [`SolveError::Backend`] if
    /// symbolic analysis or workspace allocation fails.
    pub fn analyze(
        mat: &TypedCompressedMat<T, I>,
        scales: ScaleDescriptor<T::Real>,
    ) -> Result<Self, SolveError> {
        Self::analyze_with(mat, scales, LuOptions::default())
    }

    /// Choose ordering and pivot policy for every numeric update.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `mat` is not square, [`SolveError::SpaceMismatch`] or
    /// [`SolveError::DimensionMismatch`] if `scales` do not match, or [`SolveError::Backend`] if
    /// options are invalid, symbolic analysis fails, or workspace allocation fails.
    pub fn analyze_with(
        mat: &TypedCompressedMat<T, I>,
        scales: ScaleDescriptor<T::Real>,
        options: LuOptions,
    ) -> Result<Self, SolveError> {
        let (rows, cols) = (mat.codomain().dim(), mat.domain().dim());
        if rows != cols {
            return Err(SolveError::NonSquare { rows, cols });
        }

        scales.check_spaces(mat.domain(), mat.codomain())?;
        let numeric = SparseLuWorkspace::analyze_with_options(mat.pattern(), options)?;
        let mut values = Vec::new();
        values.try_reserve_exact(mat.nnz()).map_err(|_| {
            gemmstone_core::SolveError::from(thaum::ShapeError::AllocationFailed {
                elements: mat.nnz(),
            })
        })?;
        values.resize(mat.nnz(), T::ZERO);

        Ok(Self {
            spaces: (mat.domain().id(), mat.codomain().id()),
            scales,
            numeric,
            values,
            scratch: MemBuffer::new(StackReq::EMPTY),
        })
    }

    /// Inspect the current physical reference scales.
    #[inline]
    pub fn scales(&self) -> &ScaleDescriptor<T::Real> {
        &self.scales
    }

    /// Update physical reference scales without re-running symbolic analysis.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::SpaceMismatch`] or [`SolveError::DimensionMismatch`] if the spaces
    /// or `scales` do not match this workspace.
    pub fn set_scales(
        &mut self,
        domain: &PartitionedSpace<T>,
        codomain: &PartitionedSpace<T>,
        scales: ScaleDescriptor<T::Real>,
    ) -> Result<(), SolveError> {
        if self.spaces != (domain.id(), codomain.id()) {
            return Err(SolveError::SpaceMismatch);
        }
        scales.check_spaces(domain, codomain)?;
        self.scales = scales;
        Ok(())
    }

    /// Factor the current values, reusing pivots and buffers when possible.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::SpaceMismatch`] if `mat` belongs to different spaces, or
    /// [`SolveError`] if normalization, pattern matching, or numeric factorization fails.
    pub fn factor<'a>(
        &'a mut self,
        mat: &'a TypedCompressedMat<T, I>,
    ) -> Result<TypedSparseLuRef<'a, T, I>, SolveError> {
        self.update(mat, Executor::Seq, None)
    }

    /// Workspace for either a first factorization or a numeric update.
    pub fn factor_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        self.numeric.factor_scratch_req(exec)
    }

    /// Use a supplied executor and checked scratch for the numeric update.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::SpaceMismatch`] if `mat` belongs to different spaces, or
    /// [`SolveError`] if execution is cancelled, `scratch` is insufficient, normalization fails,
    /// or numeric factorization fails.
    pub fn factor_with_scratch<'a, 's>(
        &'a mut self,
        mat: &'a TypedCompressedMat<T, I>,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<TypedSparseLuRef<'a, T, I>, SolveError> {
        self.update(mat, exec, Some(scratch.into()))
    }

    fn update<'a>(
        &'a mut self,
        mat: &'a TypedCompressedMat<T, I>,
        exec: Executor<'_>,
        scratch: Option<Scratch<'_>>,
    ) -> Result<TypedSparseLuRef<'a, T, I>, SolveError> {
        exec.check_cancelled()?;
        if self.spaces != (mat.domain().id(), mat.codomain().id()) {
            return Err(SolveError::SpaceMismatch);
        }

        self.scales
            .normalize_compressed(mat.raw(), &mut self.values)?;
        let view = CompressedView::from_parts(mat.pattern(), &self.values)?;
        let numeric = match scratch {
            Some(scratch) => self.numeric.factor(view, (exec, scratch))?,
            None => self.numeric.factor(view, (exec, &mut self.scratch))?,
        };
        Ok(TypedSparseLuRef {
            direct: Direct {
                domain: mat.domain(),
                codomain: mat.codomain(),
                scales: &self.scales,
                numeric,
            },
            original: mat,
            scaled_values: &self.values,
            scratch: &mut self.scratch,
        })
    }
}

impl<T: KernelScalar, I: SparseIndex> TypedSparseLuRef<'_, T, I> {
    /// Pivot reuse status, or `None` on the first factorization.
    pub fn status(&self) -> Option<RefactorStatus> {
        self.direct.numeric.status()
    }

    /// Borrow this factored normalized sparse LU as a [`gemmstone_core::Inverse`] preconditioner.
    #[inline]
    pub fn as_preconditioner(&self) -> gemmstone_core::Inverse<'_, SparseLu<T, I>> {
        gemmstone_core::Factorization::as_preconditioner(self.direct.numeric)
    }

    /// Allocate the solution in the matrix's domain.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::SpaceMismatch`] if `rhs` belongs to the wrong space,
    /// [`SolveError::Operator`] if output allocation fails, or [`SolveError`] if scaling, solving,
    /// or unscaling fails.
    pub fn solve(
        &mut self,
        rhs: &PartitionedVector<T>,
    ) -> Result<PartitionedVector<T>, SolveError> {
        let mut sol = self.direct.domain.try_zeros()?;
        self.solve_into(rhs, &mut sol)?;
        Ok(sol)
    }

    /// Reuse the workspace's solve buffer. Errors leave the destination unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::SpaceMismatch`] if `rhs` or `sol` belongs to the wrong space, or
    /// [`SolveError`] if scratch preparation, scaling, solving, or unscaling fails.
    pub fn solve_into(
        &mut self,
        rhs: &PartitionedVector<T>,
        sol: &mut PartitionedVector<T>,
    ) -> Result<(), SolveError> {
        let exec = Executor::Seq;
        let mut scratch = Scratch::Growable(self.scratch);
        let stack = scratch.try_as_stack(self.direct.solve_scratch_req(exec))?;
        self.direct
            .solve_into(rhs.view(), sol.view_mut(), exec, stack)
    }

    /// Storage for an explicit solve.
    pub fn solve_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        self.direct.solve_scratch_req(exec)
    }

    /// Solve with caller-provided execution and fixed or growable scratch.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::SpaceMismatch`] if `rhs` or `sol` belongs to the wrong space, or
    /// [`SolveError`] if `scratch` is insufficient, execution is cancelled, or scaling, solving,
    /// or unscaling fails.
    pub fn solve_into_with_scratch<'s>(
        &self,
        rhs: &PartitionedVector<T>,
        sol: &mut PartitionedVector<T>,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(self.solve_scratch_req(exec))?;
        self.direct
            .solve_into(rhs.view(), sol.view_mut(), exec, stack)
    }

    /// Solve and measure residuals against the exact coefficients that were factored.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::SpaceMismatch`] if `rhs` belongs to the wrong space,
    /// [`SolveError::Operator`] if output allocation fails, or [`SolveError`] if solving or
    /// residual reporting fails.
    pub fn solve_with_report(
        &mut self,
        rhs: &PartitionedVector<T>,
    ) -> Result<(PartitionedVector<T>, SolveReport<T::Real>), SolveError> {
        let mut sol = self.direct.domain.try_zeros()?;
        let exec = Executor::Seq;
        let mut scratch = Scratch::Growable(self.scratch);
        let stack = scratch.try_as_stack(self.direct.solve_into_with_report_scratch_req(exec))?;
        let report = self.direct.solve_into_with_report(
            self.original,
            rhs.view(),
            sol.view_mut(),
            exec,
            stack,
        )?;
        Ok((sol, report))
    }

    /// Solve `Aᴴ y = c` for objective sensitivities using the workspace's solve buffer.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::SpaceMismatch`] if `rhs` or `sol` belongs to the wrong space, or
    /// [`SolveError`] if scaling, solving, or unscaling fails.
    pub fn solve_adjoint_into<O: PhysicalQuantity<T>>(
        &mut self,
        rhs: &DualVector<T, O>,
        sol: &mut DualVector<T, O>,
    ) -> Result<(), SolveError> {
        let exec = Executor::Seq;
        let mut scratch = Scratch::Growable(self.scratch);
        let stack = scratch.try_as_stack(self.direct.solve_scratch_req(exec))?;
        self.direct.solve_adjoint_into(rhs, sol, exec, stack)
    }

    /// Solve `Aᵀ y = c` without conjugating complex coefficients.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::SpaceMismatch`] if `rhs` or `sol` belongs to the wrong space, or
    /// [`SolveError`] if scaling, solving, or unscaling fails.
    pub fn solve_transpose_into<O: PhysicalQuantity<T>>(
        &mut self,
        rhs: &DualVector<T, O>,
        sol: &mut DualVector<T, O>,
    ) -> Result<(), SolveError> {
        let exec = Executor::Seq;
        let mut scratch = Scratch::Growable(self.scratch);
        let stack = scratch.try_as_stack(self.direct.solve_scratch_req(exec))?;
        self.direct.solve_transpose_into(rhs, sol, exec, stack)
    }

    /// Solve in canonical SI coordinates with explicit transpose/adjoint mode.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs` or `sol` length does not match the
    /// system dimension, or [`SolveError`] if scaling, solving, or unscaling fails.
    pub fn solve_si_into(
        &mut self,
        trans: ConjTrans,
        rhs: &[T],
        sol: &mut [T],
    ) -> Result<(), SolveError> {
        let exec = Executor::Seq;
        let mut scratch = Scratch::Growable(self.scratch);
        let stack = scratch.try_as_stack(self.direct.solve_scratch_req(exec))?;
        self.direct.solve_si_into(trans, rhs, sol, exec, stack)
    }

    /// Solve multiple right-hand sides `A X = B` stored column-by-column in canonical SI units.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs` or `sol` shapes do not match, or
    /// [`SolveError`] if scaling, solving, or unscaling fails.
    pub fn solve_multi_into(
        &mut self,
        rhs: gemmstone_core::MatrixView<'_, T>,
        sol: gemmstone_core::MatrixViewMut<'_, T>,
    ) -> Result<(), SolveError> {
        let exec = Executor::Seq;
        let req = self.direct.solve_multi_scratch_req(rhs.ncols(), exec);
        let mut scratch = Scratch::Growable(self.scratch);
        let stack = scratch.try_as_stack(req)?;
        self.direct.solve_multi_into(rhs, sol, exec, stack)
    }

    /// Perform iterative refinement on `sol` in place against the factored matrix.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::SpaceMismatch`] if `rhs` or `sol` belongs to the wrong space, or
    /// [`SolveError`] if scaling, iterative refinement, or unscaling fails.
    pub fn refine_in_place(
        &mut self,
        rhs: &PartitionedVector<T>,
        sol: &mut PartitionedVector<T>,
        max_steps: usize,
    ) -> Result<RefinementReport<T::Real>, SolveError> {
        self.direct
            .check_system(self.original, rhs.view(), sol.view())?;
        let exec = Executor::Seq;
        let n = self.direct.domain.dim();
        let vec_req = StackReq::new_aligned::<T>(n, LANE_ALIGN);
        let req = vec_req
            .and(vec_req)
            .and(self.direct.numeric.refine_scratch_req(exec));
        let mut scratch = Scratch::Growable(self.scratch);
        let stack = scratch.try_as_stack(req)?;
        let scaled_view = CompressedView::from_parts(self.original.pattern(), self.scaled_values)
            .map_err(SolveError::from)?;
        let (mut b_hat, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut x_hat, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        self.direct.scales.scale_rhs(rhs.as_raw(), &mut b_hat)?;
        self.direct
            .scales
            .scale_solution(sol.as_raw(), &mut x_hat)?;
        let report = self
            .direct
            .numeric
            .refine_in_place(
                scaled_view,
                VectorView::from_slice(&b_hat),
                VectorViewMut::from_slice(&mut x_hat),
                max_steps,
                exec,
                stack,
            )
            .map_err(SolveError::from)?;
        self.direct.scales.unscale_solution_in_place(&mut x_hat)?;
        sol.as_raw_mut().copy_from_slice(&x_hat);
        Ok(report)
    }

    /// Estimate the reciprocal 1-norm condition number `rcond_1(A_hat)` of the normalized system.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Backend`] if scratch allocation, norm computation, or condition
    /// estimation fails.
    pub fn estimate_rcond_1(&mut self) -> Result<T::Real, SolveError> {
        let exec = Executor::Seq;
        let req = self.direct.rcond_scratch_req(exec);
        let mut scratch = Scratch::Growable(self.scratch);
        let stack = scratch.try_as_stack(req)?;
        self.direct
            .estimate_rcond_1(self.original.pattern(), self.scaled_values, exec, stack)
    }

    /// Solve and build a full [`SolveReport`] including [`SolveReport::condition_estimate`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::SpaceMismatch`] if `rhs` belongs to the wrong space,
    /// [`SolveError::Operator`] if output allocation fails, or [`SolveError`] if solving,
    /// residual reporting, or condition estimation fails.
    pub fn solve_with_full_report(
        &mut self,
        rhs: &PartitionedVector<T>,
    ) -> Result<(PartitionedVector<T>, SolveReport<T::Real>), SolveError> {
        let (sol, mut report) = self.solve_with_report(rhs)?;
        report.condition_estimate = Some(self.estimate_rcond_1()?);
        Ok((sol, report))
    }
}
