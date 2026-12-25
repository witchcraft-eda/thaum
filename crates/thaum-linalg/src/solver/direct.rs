use super::*;
use crate::DualVector;

mod workspace;
pub use workspace::{TypedSparseLuRef, TypedSparseLuWorkspace};

/// Symbolic analysis tied to its source matrix. Size the numeric workspace
/// after block decomposition to avoid reserving for a single dense block.
pub struct TypedSymbolicLu<'a, T: KernelScalar, I: SparseIndex = usize> {
    mat: &'a TypedCompressedMat<T, I>,
    symbolic: SymbolicLu<I>,
}

impl<T: KernelScalar, I: SparseIndex> std::fmt::Debug for TypedSymbolicLu<'_, T, I> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TypedSymbolicLu")
            .field("nnz", &self.mat.nnz())
            .finish_non_exhaustive()
    }
}

impl<T: KernelScalar, I: SparseIndex> TypedSymbolicLu<'_, T, I> {
    /// Exact transient workspace for [`Self::factor`].
    pub fn factor_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        self.symbolic.factor_scratch_req::<T>(exec)
    }

    /// Normalize and factor the analyzed matrix. The resulting solver owns its factors.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InsufficientScratch`] if `stack` is too small,
    /// [`SolveError::SpaceMismatch`] or [`SolveError::DimensionMismatch`] if `scales` do not match
    /// the matrix spaces, or [`SolveError`] if execution is cancelled, options are invalid,
    /// normalization fails, or numeric factorization fails.
    pub fn factor(
        self,
        scales: ScaleDescriptor<T::Real>,
        options: NumericLuOptions,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<TypedSparseLu<T, I>, SolveError> {
        exec.check_cancelled().map_err(SolveError::from)?;
        options.validate().map_err(SolveError::from)?;
        check_scratch(stack, self.factor_scratch_req(exec))?;
        let Self { mat, symbolic } = self;
        scales.check_spaces(mat.domain(), mat.codomain())?;
        let mut scaled_values = vec![T::ZERO; mat.nnz()];
        scales.normalize_compressed(mat.raw(), &mut scaled_values)?;
        let scaled_view =
            CompressedView::from_parts(mat.pattern(), &scaled_values).map_err(SolveError::from)?;
        let numeric = SparseLu::factor(scaled_view, &symbolic, options, exec, stack)
            .map_err(SolveError::from)?;
        Ok(TypedSparseLu {
            domain: mat.domain().clone(),
            codomain: mat.codomain().clone(),
            scales,
            numeric,
            scaled_values,
        })
    }
}

/// Normalized, pattern-locked typed sparse direct solver (`TypedCompressedMat` + `D_x`/`D_b`
/// + KLU-style `SymbolicLu` / `SparseLu`).
///
/// Reuses its normalized values buffer across `refactor` calls for **zero heap allocations**
/// inside Newton-Raphson / transient simulation loops.
pub struct TypedSparseLu<T: KernelScalar, I: SparseIndex = usize> {
    domain: PartitionedSpace<T>,
    codomain: PartitionedSpace<T>,
    scales: ScaleDescriptor<T::Real>,
    numeric: SparseLu<T, I>,
    /// Reusable buffer storing `A_hat = D_b⁻¹ A D_x` values without allocating in `refactor`.
    scaled_values: Vec<T>,
}

impl<T: KernelScalar, I: SparseIndex> std::fmt::Debug for TypedSparseLu<T, I> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TypedSparseLu")
            .field("dimension", &self.domain.dim())
            .field("nnz", &self.scaled_values.len())
            .field("last_refactor_status", &self.numeric.status())
            .finish_non_exhaustive()
    }
}

impl<T: KernelScalar, I: SparseIndex> TypedSparseLu<T, I> {
    /// Workspace for [`Self::analyze`].
    pub fn analyze_scratch_req(n: usize, exec: Executor<'_>) -> StackReq {
        SymbolicLu::<I>::analyze_scratch_req(n, exec)
    }

    /// Analyze the pattern before sizing the numeric workspace.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `mat` is not square, or [`SolveError::Backend`] if
    /// symbolic analysis fails.
    pub fn analyze<'a>(
        mat: &'a TypedCompressedMat<T, I>,
        options: SymbolicLuOptions,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<TypedSymbolicLu<'a, T, I>, SolveError> {
        if mat.domain().dim() != mat.codomain().dim() {
            return Err(SolveError::NonSquare {
                rows: mat.codomain().dim(),
                cols: mat.domain().dim(),
            });
        }
        let symbolic =
            SymbolicLu::analyze(mat.pattern(), options, exec, stack).map_err(SolveError::from)?;
        Ok(TypedSymbolicLu { mat, symbolic })
    }

    /// Worst-case bound for [`Self::analyze_and_factor`] before analysis.
    /// Use [`Self::analyze`] and [`TypedSymbolicLu::factor_scratch_req`] for block-aware sizing.
    pub fn factor_scratch_req(n: usize, exec: Executor<'_>) -> StackReq {
        SymbolicLu::<I>::analyze_scratch_req(n, exec)
            .or(SymbolicLu::<I>::factor_scratch_req_for_dim::<T>(n, exec))
    }

    /// Analyze, normalize (`D_b⁻¹ A D_x`), and factorize a CSC or CSR matrix from
    /// [`crate::TypedCoo::compile_csc`] or [`crate::TypedCoo::compile_csr`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `mat` is not square,
    /// [`SolveError::InsufficientScratch`] if `stack` is too small,
    /// [`SolveError::SpaceMismatch`] or [`SolveError::DimensionMismatch`] if `scales` do not match,
    /// or [`SolveError`] if analysis, normalization, or factorization fails.
    pub fn analyze_and_factor(
        mat: &TypedCompressedMat<T, I>,
        scales: ScaleDescriptor<T::Real>,
        options: LuOptions,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<Self, SolveError> {
        Self::analyze(mat, options.symbolic, exec, stack)?.factor(
            scales,
            options.numeric,
            exec,
            stack,
        )
    }

    /// Borrow the current physical reference scales.
    #[inline]
    pub fn scales(&self) -> &ScaleDescriptor<T::Real> {
        &self.scales
    }

    /// Update physical reference scales before the next [`Self::refactor`] call without
    /// re-running symbolic analysis.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::SpaceMismatch`] or [`SolveError::DimensionMismatch`] if `scales`
    /// do not match this solver's spaces.
    pub fn set_scales(&mut self, scales: ScaleDescriptor<T::Real>) -> Result<(), SolveError> {
        scales.check_spaces(&self.domain, &self.codomain)?;
        self.scales = scales;
        Ok(())
    }

    /// Borrow this factored normalized sparse LU as a [`gemmstone_core::Inverse`] suitable for
    /// [`solve_partitioned_iterative`] (e.g., lagged-Jacobian Newton-Krylov preconditioning).
    #[inline]
    pub fn as_preconditioner(&self) -> gemmstone_core::Inverse<'_, SparseLu<T, I>> {
        gemmstone_core::Factorization::as_preconditioner(&self.numeric)
    }

    /// Pivot reuse status of the last refactorization, or `None` after initial factorization.
    #[inline]
    pub fn status(&self) -> Option<RefactorStatus> {
        self.numeric.status()
    }

    /// Transient workspace required by [`Self::refactor`].
    pub fn refactor_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        self.numeric.symbolic().refactor_scratch_req::<T>(exec)
    }

    fn direct(&self) -> Direct<'_, T, I> {
        Direct {
            domain: &self.domain,
            codomain: &self.codomain,
            scales: &self.scales,
            numeric: &self.numeric,
        }
    }

    /// Transient workspace required by [`Self::solve_into`], [`Self::solve_adjoint_into`],
    /// [`Self::solve_transpose_into`], and [`Self::solve_si_into`].
    #[inline]
    pub fn solve_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        self.direct().solve_scratch_req(exec)
    }

    /// Workspace for [`Self::solve_multi_into`] with `nrhs` right-hand side columns.
    #[inline]
    pub fn solve_multi_scratch_req(&self, nrhs: usize, exec: Executor<'_>) -> StackReq {
        self.direct().solve_multi_scratch_req(nrhs, exec)
    }

    /// Workspace for [`Self::estimate_rcond_1`].
    #[inline]
    pub fn rcond_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        self.direct().rcond_scratch_req(exec)
    }

    /// Workspace for [`Self::solve_into_with_full_report`] (includes reciprocal condition estimate).
    #[inline]
    pub fn solve_into_with_full_report_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        self.direct()
            .solve_into_with_report_scratch_req(exec)
            .or(self.direct().rcond_scratch_req(exec))
    }

    /// Transient workspace required by [`Self::refine_in_place`].
    #[inline]
    pub fn refine_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        let n = self.domain.dim();
        let nnz = self.numeric.symbolic().nnz();
        let scaled_req = StackReq::new_aligned::<T>(nnz, LANE_ALIGN);
        let vec_req = StackReq::new_aligned::<T>(n, LANE_ALIGN);
        scaled_req
            .and(vec_req)
            .and(vec_req)
            .and(self.numeric.refine_scratch_req(exec))
    }

    /// The candidate solution stays in scratch until the report succeeds.
    #[inline]
    pub fn solve_into_with_report_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        self.direct().solve_into_with_report_scratch_req(exec)
    }

    /// Workspace for checking an existing solution with [`Self::report`].
    pub fn report_scratch_req(&self) -> StackReq {
        self.direct().report_scratch_req()
    }

    /// Re-normalize `mat` (`D_b⁻¹ A D_x`) into internal storage and run fast pattern-reusing
    /// sparse LU refactorization with **zero heap allocations** on `RefactorStatus::Reused`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::SpaceMismatch`] if `mat` belongs to different spaces,
    /// [`SolveError::InsufficientScratch`] if `stack` is too small, or [`SolveError`] if
    /// normalization, pattern validation, or numeric refactorization fails.
    pub fn refactor(
        mut self,
        mat: &TypedCompressedMat<T, I>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<Self, SolveError> {
        if mat.domain().id() != self.domain.id() || mat.codomain().id() != self.codomain.id() {
            return Err(SolveError::SpaceMismatch);
        }
        check_scratch(stack, self.refactor_scratch_req(exec))?;
        self.scales
            .normalize_compressed(mat.raw(), &mut self.scaled_values)?;
        let scaled_view = CompressedView::from_parts(mat.pattern(), &self.scaled_values)
            .map_err(SolveError::from)?;
        self.numeric = self
            .numeric
            .refactor(scaled_view, exec, stack)
            .map_err(SolveError::from)?;
        Ok(self)
    }

    /// Solve `A x = b` in physical units (`b_hat = D_b⁻¹ b`, solve `A_hat x_hat = b_hat`,
    /// `x = D_x x_hat`) with **zero heap allocations**. Errors leave `sol` unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::SpaceMismatch`] if `rhs` or `sol` belongs to the wrong space,
    /// [`SolveError::InsufficientScratch`] if `stack` is too small, or [`SolveError`] if scaling,
    /// solving, or unscaling fails.
    pub fn solve_into(
        &self,
        rhs: PartitionedVectorView<'_, T>,
        sol: PartitionedVectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.direct().solve_into(rhs, sol, exec, stack)
    }

    /// Solve multiple right-hand sides `A X = B` stored column-by-column in canonical SI units
    /// with **zero heap allocations**. Errors leave `sol` unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs` or `sol` shapes do not match,
    /// [`SolveError::InsufficientScratch`] if `stack` is too small, or [`SolveError`] if scaling,
    /// solving, or unscaling fails.
    pub fn solve_multi_into(
        &self,
        rhs: gemmstone_core::MatrixView<'_, T>,
        sol: gemmstone_core::MatrixViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.direct().solve_multi_into(rhs, sol, exec, stack)
    }

    /// Estimate the reciprocal 1-norm condition number `rcond_1(A_hat)` of the normalized
    /// system `A_hat = D_b⁻¹ A D_x` against the factored matrix pattern.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::SpaceMismatch`] if `original` belongs to different spaces,
    /// [`SolveError::InsufficientScratch`] if `stack` is too small, or [`SolveError::Backend`]
    /// if norm or condition estimation fails.
    pub fn estimate_rcond_1(
        &self,
        original: &TypedCompressedMat<T, I>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<T::Real, SolveError> {
        if original.domain().id() != self.domain.id()
            || original.codomain().id() != self.codomain.id()
        {
            return Err(SolveError::SpaceMismatch);
        }
        self.direct()
            .estimate_rcond_1(original.pattern(), &self.scaled_values, exec, stack)
    }

    /// Solve `Aᴴ y = c` for the sensitivities of the same objective on both spaces.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::SpaceMismatch`] if `rhs` or `sol` belongs to the wrong space,
    /// [`SolveError::InsufficientScratch`] if `stack` is too small, or [`SolveError`] if scaling,
    /// solving, or unscaling fails.
    pub fn solve_adjoint_into<O: PhysicalQuantity<T>>(
        &self,
        rhs: &DualVector<T, O>,
        sol: &mut DualVector<T, O>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.direct().solve_adjoint_into(rhs, sol, exec, stack)
    }

    /// Solve `Aᵀ y = c` without conjugating complex coefficients.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::SpaceMismatch`] if `rhs` or `sol` belongs to the wrong space,
    /// [`SolveError::InsufficientScratch`] if `stack` is too small, or [`SolveError`] if scaling,
    /// solving, or unscaling fails.
    pub fn solve_transpose_into<O: PhysicalQuantity<T>>(
        &self,
        rhs: &DualVector<T, O>,
        sol: &mut DualVector<T, O>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.direct().solve_transpose_into(rhs, sol, exec, stack)
    }

    /// Solve using canonical SI coordinates without assigning primal units to adjoints.
    /// For `A: V -> A`, a transpose solve takes objective/volt and returns objective/ampere.
    /// Both transpose modes solve `op(A_hat) (D_b y) = D_x c` in normalized coordinates.
    /// Uses the same workspace as [`Self::solve_into`]. Errors leave `sol` unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs` or `sol` length does not match the
    /// system dimension, [`SolveError::InsufficientScratch`] if `stack` is too small, or
    /// [`SolveError`] if scaling, solving, or unscaling fails.
    pub fn solve_si_into(
        &self,
        trans: ConjTrans,
        rhs: &[T],
        sol: &mut [T],
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.direct().solve_si_into(trans, rhs, sol, exec, stack)
    }

    /// Perform iterative refinement on `sol` in place for `A x = b` in normalized coordinates
    /// with **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::SpaceMismatch`] if spaces do not match, [`SolveError::InvalidPattern`]
    /// if `original` has a different nonzero count, [`SolveError::InsufficientScratch`] if `stack`
    /// is too small, or [`SolveError`] if normalization, scaling, refinement, or unscaling fails.
    pub fn refine_in_place(
        &self,
        original: &TypedCompressedMat<T, I>,
        rhs: PartitionedVectorView<'_, T>,
        mut sol: PartitionedVectorViewMut<'_, T>,
        max_steps: usize,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<RefinementReport<T::Real>, SolveError> {
        self.direct().check_system(original, rhs, sol.as_view())?;
        if original.nnz() != self.numeric.symbolic().nnz() {
            return Err(SolveError::InvalidPattern);
        }
        check_scratch(stack, self.refine_scratch_req(exec))?;
        let n = self.domain.dim();
        let (mut scaled_orig, stack) =
            stack.make_aligned_with::<T>(original.nnz(), LANE_ALIGN, |_| T::ZERO);
        self.scales
            .normalize_compressed(original.raw(), &mut scaled_orig)?;
        let scaled_view = CompressedView::from_parts(original.pattern(), &scaled_orig)
            .map_err(SolveError::from)?;
        let (mut b_hat, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut x_hat, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        self.scales.scale_rhs(rhs.as_raw(), &mut b_hat)?;
        self.scales.scale_solution(sol.as_raw(), &mut x_hat)?;
        let report = self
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
        self.scales.unscale_solution_in_place(&mut x_hat)?;
        sol.as_raw_mut().copy_from_slice(&x_hat);
        Ok(report)
    }

    /// Solve and report against `original`. Componentwise backward error and
    /// block residuals traverse the matrix and can cost more than a solve.
    /// For intermediate iterates use [`Self::solve_into`] and call
    /// [`Self::report`] when diagnostics are needed. Errors leave `sol` unchanged,
    /// including when diagnostics fail after a successful solve.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::SpaceMismatch`] if spaces do not match,
    /// [`SolveError::InsufficientScratch`] if `stack` is too small, or [`SolveError`] if solving
    /// or residual reporting fails.
    pub fn solve_into_with_report(
        &self,
        original: &TypedCompressedMat<T, I>,
        rhs: PartitionedVectorView<'_, T>,
        sol: PartitionedVectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<SolveReport<T::Real>, SolveError> {
        self.direct()
            .solve_into_with_report(original, rhs, sol, exec, stack)
    }

    /// Like [`Self::solve_into_with_report`], additionally populating
    /// [`SolveReport::condition_estimate`] with `rcond_1(A_hat)`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::SpaceMismatch`] if spaces do not match,
    /// [`SolveError::InsufficientScratch`] if `stack` is too small, or [`SolveError`] if solving,
    /// residual reporting, or condition estimation fails.
    pub fn solve_into_with_full_report(
        &self,
        original: &TypedCompressedMat<T, I>,
        rhs: PartitionedVectorView<'_, T>,
        sol: PartitionedVectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<SolveReport<T::Real>, SolveError> {
        let mut report = self
            .direct()
            .solve_into_with_report(original, rhs, sol, exec, stack)?;
        let rcond =
            self.direct()
                .estimate_rcond_1(original.pattern(), &self.scaled_values, exec, stack)?;
        report.condition_estimate = Some(rcond);
        Ok(report)
    }

    /// Check an existing solution against the supplied physical matrix without solving again.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::SpaceMismatch`] if spaces do not match,
    /// [`SolveError::InsufficientScratch`] if `stack` is too small, or [`SolveError::Backend`]
    /// if backward-error evaluation fails.
    pub fn report(
        &self,
        original: &TypedCompressedMat<T, I>,
        rhs: PartitionedVectorView<'_, T>,
        sol: PartitionedVectorView<'_, T>,
        stack: &mut MemStack,
    ) -> Result<SolveReport<T::Real>, SolveError> {
        self.direct().report(original, rhs, sol, stack)
    }
}

/// The owned and workspace APIs share all scaling, validation and reporting paths.
struct Direct<'a, T: KernelScalar, I: SparseIndex> {
    domain: &'a PartitionedSpace<T>,
    codomain: &'a PartitionedSpace<T>,
    scales: &'a ScaleDescriptor<T::Real>,
    numeric: &'a SparseLu<T, I>,
}

impl<T: KernelScalar, I: SparseIndex> Direct<'_, T, I> {
    #[inline]
    fn solve_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        let n = self.domain.dim();
        let vec_req = StackReq::new_aligned::<T>(n, LANE_ALIGN);
        vec_req.and(self.numeric.symbolic().solve_scratch_req::<T>(1, exec))
    }

    #[inline]
    fn solve_multi_scratch_req(&self, nrhs: usize, exec: Executor<'_>) -> StackReq {
        let n = self.domain.dim();
        StackReq::new_aligned::<T>(n.saturating_mul(nrhs), LANE_ALIGN)
            .and(self.numeric.symbolic().solve_scratch_req::<T>(nrhs, exec))
    }

    #[inline]
    fn rcond_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        let n = self.domain.dim();
        let major = self.numeric.symbolic().pattern().major();
        gemmstone::sparse::compressed_norm_1_scratch_req::<T>(major, n)
            .or(self.numeric.rcond_scratch_req(exec))
    }

    fn estimate_rcond_1(
        &self,
        pattern: &gemmstone::sparse::CompressedPattern<I>,
        scaled_values: &[T],
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<T::Real, SolveError> {
        check_scratch(stack, self.rcond_scratch_req(exec))?;
        let view = CompressedView::from_parts(pattern, scaled_values).map_err(SolveError::from)?;
        let a_norm_1 = gemmstone::sparse::compressed_norm_1_with_scratch(view, &mut *stack)
            .map_err(SolveError::from)?;
        self.numeric
            .estimate_rcond_1(a_norm_1, exec, stack)
            .map_err(SolveError::from)
    }

    fn solve_multi_into(
        &self,
        rhs: gemmstone_core::MatrixView<'_, T>,
        mut sol: gemmstone_core::MatrixViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let n = self.domain.dim();
        let nrhs = rhs.ncols();
        if rhs.nrows() != n {
            return Err(SolveError::DimensionMismatch {
                operand: "multi-RHS matrix",
                expected: (n, nrhs),
                actual: rhs.shape(),
            });
        }
        if sol.shape() != (n, nrhs) {
            return Err(SolveError::DimensionMismatch {
                operand: "multi-RHS solution",
                expected: (n, nrhs),
                actual: sol.shape(),
            });
        }
        if n == 0 || nrhs == 0 {
            return Ok(());
        }
        check_scratch(stack, self.solve_multi_scratch_req(nrhs, exec))?;
        let (mut work, stack) = stack.make_aligned_with::<T>(n * nrhs, LANE_ALIGN, |_| T::ZERO);
        for col in 0..nrhs {
            for row in 0..n {
                work[col * n + row] = checked_div_scale(rhs[(row, col)], self.scales.d_b()[row])?;
            }
        }
        let view = gemmstone_core::MatrixViewMut::from_col_major(&mut work, n, nrhs)
            .map_err(gemmstone_core::SolveError::from)?;
        self.numeric
            .solve_in_place(view, ConjTrans::NoTrans, exec, stack)
            .map_err(SolveError::from)?;
        for col in 0..nrhs {
            for row in 0..n {
                work[col * n + row] =
                    checked_mul_scale(work[col * n + row], self.scales.d_x()[row])?;
            }
        }
        for col in 0..nrhs {
            for row in 0..n {
                sol[(row, col)] = work[col * n + row];
            }
        }
        Ok(())
    }

    #[inline]
    fn solve_into_with_report_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        StackReq::new_aligned::<T>(self.domain.dim(), LANE_ALIGN).and(
            self.numeric
                .symbolic()
                .solve_scratch_req::<T>(1, exec)
                .or(self.report_scratch_req()),
        )
    }

    fn report_scratch_req(&self) -> StackReq {
        sparse_componentwise_backward_error_scratch_req::<T>(self.domain.dim())
    }

    fn solve_into(
        &self,
        rhs: PartitionedVectorView<'_, T>,
        sol: PartitionedVectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let mut sol = sol;
        if rhs.space().id() != self.codomain.id() || sol.space().id() != self.domain.id() {
            return Err(SolveError::SpaceMismatch);
        }
        self.solve_si_into(
            ConjTrans::NoTrans,
            rhs.as_raw(),
            sol.as_raw_mut(),
            exec,
            stack,
        )
    }

    fn solve_adjoint_into<O: PhysicalQuantity<T>>(
        &self,
        rhs: &DualVector<T, O>,
        sol: &mut DualVector<T, O>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.solve_dual(ConjTrans::ConjTrans, rhs, sol, exec, stack)
    }

    fn solve_transpose_into<O: PhysicalQuantity<T>>(
        &self,
        rhs: &DualVector<T, O>,
        sol: &mut DualVector<T, O>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.solve_dual(ConjTrans::Trans, rhs, sol, exec, stack)
    }

    fn solve_dual<O: PhysicalQuantity<T>>(
        &self,
        trans: ConjTrans,
        rhs: &DualVector<T, O>,
        sol: &mut DualVector<T, O>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        if rhs.space().id() != self.domain.id() || sol.space().id() != self.codomain.id() {
            return Err(SolveError::SpaceMismatch);
        }
        self.solve_si_into(trans, rhs.as_si(), sol.as_si_mut(), exec, stack)
    }

    fn solve_si_into(
        &self,
        trans: ConjTrans,
        rhs: &[T],
        sol: &mut [T],
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let n = self.domain.dim();
        if rhs.len() != n || sol.len() != n {
            return Err(SolveError::DimensionMismatch {
                operand: "RHS and solution lengths",
                expected: (n, n),
                actual: (rhs.len(), sol.len()),
            });
        }
        check_scratch(stack, self.solve_scratch_req(exec))?;
        let (mut work, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        self.solve_into_work(trans, rhs, &mut work, exec, stack)?;
        sol.copy_from_slice(&work);
        Ok(())
    }

    fn solve_into_work(
        &self,
        trans: ConjTrans,
        rhs: &[T],
        work: &mut [T],
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        if trans == ConjTrans::NoTrans {
            self.scales.scale_rhs(rhs, work)?;
        } else {
            for ((&c, &dx), dst) in rhs.iter().zip(self.scales.d_x()).zip(work.iter_mut()) {
                *dst = checked_mul_scale(c, dx)?;
            }
        }
        self.numeric
            .solve_vec_in_place(VectorViewMut::from_slice(work), trans, exec, stack)
            .map_err(SolveError::from)?;
        if trans == ConjTrans::NoTrans {
            self.scales.unscale_solution_in_place(work)?;
        } else {
            for (y, &db) in work.iter_mut().zip(self.scales.d_b()) {
                *y = checked_div_scale(*y, db)?;
            }
        }
        Ok(())
    }

    fn check_system(
        &self,
        original: &TypedCompressedMat<T, I>,
        rhs: PartitionedVectorView<'_, T>,
        sol: PartitionedVectorView<'_, T>,
    ) -> Result<(), SolveError> {
        if original.domain().id() != self.domain.id()
            || original.codomain().id() != self.codomain.id()
            || rhs.space().id() != self.codomain.id()
            || sol.space().id() != self.domain.id()
        {
            return Err(SolveError::SpaceMismatch);
        }
        Ok(())
    }

    fn solve_into_with_report(
        &self,
        original: &TypedCompressedMat<T, I>,
        rhs: PartitionedVectorView<'_, T>,
        mut sol: PartitionedVectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<SolveReport<T::Real>, SolveError> {
        self.check_system(original, rhs, sol.as_view())?;
        check_scratch(stack, self.solve_into_with_report_scratch_req(exec))?;
        let (mut work, stack) =
            stack.make_aligned_with::<T>(self.domain.dim(), LANE_ALIGN, |_| T::ZERO);
        self.solve_into_work(ConjTrans::NoTrans, rhs.as_raw(), &mut work, exec, stack)?;
        let report = self.build_report(original, rhs.as_raw(), &work, stack)?;
        sol.as_raw_mut().copy_from_slice(&work);
        Ok(report)
    }

    fn report(
        &self,
        original: &TypedCompressedMat<T, I>,
        rhs: PartitionedVectorView<'_, T>,
        sol: PartitionedVectorView<'_, T>,
        stack: &mut MemStack,
    ) -> Result<SolveReport<T::Real>, SolveError> {
        self.check_system(original, rhs, sol)?;
        check_scratch(stack, self.report_scratch_req())?;
        self.build_report(original, rhs.as_raw(), sol.as_raw(), stack)
    }

    fn build_report(
        &self,
        original: &TypedCompressedMat<T, I>,
        rhs: &[T],
        sol: &[T],
        stack: &mut MemStack,
    ) -> Result<SolveReport<T::Real>, SolveError> {
        let mut residuals = ResidualSummary::new(original.codomain().blocks(), self.scales.d_b());
        let backward_error = sparse_backward_error_with_residuals(
            original.raw(),
            ConjTrans::NoTrans,
            VectorView::from_slice(rhs),
            VectorView::from_slice(sol),
            stack,
            |i, r| residuals.add(i, r),
        )
        .map_err(SolveError::from)?;
        let normalized_residual =
            normalized_residual(residuals.scaled_norm, scaled_norm(rhs, self.scales.d_b()));

        Ok(SolveReport {
            physical_residuals: residuals.physical,
            normalized_residual: Some(normalized_residual),
            error: ErrorMeasure::ComponentwiseBackward(backward_error),
            condition_estimate: None,
            refactor_status: self.numeric.status(),
            iterations: None,
            termination_reason: None,
        })
    }
}
