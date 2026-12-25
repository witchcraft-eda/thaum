//! Normalized incomplete-LU preconditioners (`ILU(0)`, `ILUT(p, tau)`) and mixed-precision
//! SPD preconditioned conjugate gradients (`AMG` / `IC(0)` / `Jacobi`) for typed sparse systems.
use super::*;
use crate::PartitionedVector;
use gemmstone::sparse::{
    Ilu0Preconditioner, Ilu0Workspace, IlutOptions, IlutPreconditioner, IlutWorkspace, MixedPcg,
    MixedPcgPreconditioner, PreparedMixedPcg,
};
use gemmstone_core::MemBuffer;

/// Pattern-locked normalized `ILU(0)` workspace operating in `D_b⁻¹ A D_x` coordinates.
///
/// Warm updates perform zero heap allocations and return `&Ilu0Preconditioner<T, I>`
/// ready to pass directly into [`IterativeSolvePlan::new`].
pub struct TypedIlu0Workspace<T: KernelScalar, I: SparseIndex = usize> {
    spaces: (u64, u64),
    scales: ScaleDescriptor<T::Real>,
    inner: Ilu0Workspace<T, I>,
    scaled_values: Vec<T>,
    scratch: MemBuffer,
}

impl<T: KernelScalar, I: SparseIndex> std::fmt::Debug for TypedIlu0Workspace<T, I> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TypedIlu0Workspace")
            .field("dimension", &self.scales.d_x().len())
            .field("nnz", &self.scaled_values.len())
            .finish_non_exhaustive()
    }
}

impl<T: KernelScalar, I: SparseIndex> TypedIlu0Workspace<T, I> {
    /// Build a pattern-locked `ILU(0)` workspace from `mat` and `scales`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `mat` is not square, [`SolveError::SpaceMismatch`] or
    /// [`SolveError::DimensionMismatch`] if `scales` do not match, or [`SolveError`] if
    /// normalization or `ILU(0)` factorization fails.
    pub fn analyze(
        mat: &TypedCompressedMat<T, I>,
        scales: ScaleDescriptor<T::Real>,
    ) -> Result<Self, SolveError> {
        Self::analyze_with_diag_shift(mat, scales, T::Real::ZERO)
    }

    /// Build a pattern-locked `ILU(0)` workspace with an optional non-negative diagonal shift
    /// stabilizing zero-diagonal saddle-point or MNA branch rows.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `mat` is not square, [`SolveError::SpaceMismatch`] or
    /// [`SolveError::DimensionMismatch`] if `scales` do not match, or [`SolveError`] if
    /// normalization, shift validation, or `ILU(0)` factorization fails.
    pub fn analyze_with_diag_shift(
        mat: &TypedCompressedMat<T, I>,
        scales: ScaleDescriptor<T::Real>,
        diag_shift: T::Real,
    ) -> Result<Self, SolveError> {
        let (rows, cols) = (mat.codomain().dim(), mat.domain().dim());
        if rows != cols {
            return Err(SolveError::NonSquare { rows, cols });
        }
        scales.check_spaces(mat.domain(), mat.codomain())?;
        let mut scaled_values = vec![T::ZERO; mat.nnz()];
        scales.normalize_compressed(mat.raw(), &mut scaled_values)?;
        let view = CompressedView::from_parts(mat.pattern(), &scaled_values)?;
        let pre = Ilu0Preconditioner::factor_with_diag_shift(view, diag_shift)?;
        let scratch = MemBuffer::new(Ilu0Preconditioner::<T, I>::refactor_scratch_req(rows));
        Ok(Self {
            spaces: (mat.domain().id(), mat.codomain().id()),
            scales,
            inner: pre.into_workspace(),
            scaled_values,
            scratch,
        })
    }

    /// Borrow the current physical reference scales.
    #[inline]
    pub fn scales(&self) -> &ScaleDescriptor<T::Real> {
        &self.scales
    }

    /// Update physical scales without rebuilding the `ILU(0)` pattern.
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

    /// Re-normalize `mat` and recompute `ILU(0)` factors with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::SpaceMismatch`] if `mat` belongs to different spaces, or
    /// [`SolveError`] if normalization, pattern matching, or `ILU(0)` factorization fails.
    pub fn factor(
        &mut self,
        mat: &TypedCompressedMat<T, I>,
    ) -> Result<&Ilu0Preconditioner<T, I>, SolveError> {
        if self.spaces != (mat.domain().id(), mat.codomain().id()) {
            return Err(SolveError::SpaceMismatch);
        }
        self.scales
            .normalize_compressed(mat.raw(), &mut self.scaled_values)?;
        let view = CompressedView::from_parts(mat.pattern(), &self.scaled_values)?;
        self.inner
            .factor(view, &mut self.scratch)
            .map_err(SolveError::from)
    }
}

/// Reusable normalized Saad dual-threshold `ILUT(p, tau)` workspace operating in
/// `D_b⁻¹ A D_x` coordinates.
pub struct TypedIlutWorkspace<T: KernelScalar, I: SparseIndex = usize> {
    spaces: (u64, u64),
    scales: ScaleDescriptor<T::Real>,
    inner: IlutWorkspace<T, I>,
    scaled_values: Vec<T>,
    scratch: MemBuffer,
}

impl<T: KernelScalar, I: SparseIndex> std::fmt::Debug for TypedIlutWorkspace<T, I> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TypedIlutWorkspace")
            .field("dimension", &self.scales.d_x().len())
            .finish_non_exhaustive()
    }
}

impl<T: KernelScalar, I: SparseIndex> TypedIlutWorkspace<T, I> {
    /// Construct a normalized `ILUT` workspace bound to `(domain, codomain)` and `scales`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `domain` and `codomain` dimensions differ, or
    /// [`SolveError::SpaceMismatch`] or [`SolveError::DimensionMismatch`] if `scales` do not match.
    pub fn new(
        domain: &PartitionedSpace<T>,
        codomain: &PartitionedSpace<T>,
        scales: ScaleDescriptor<T::Real>,
    ) -> Result<Self, SolveError> {
        if domain.dim() != codomain.dim() {
            return Err(SolveError::NonSquare {
                rows: codomain.dim(),
                cols: domain.dim(),
            });
        }
        scales.check_spaces(domain, codomain)?;
        Ok(Self {
            spaces: (domain.id(), codomain.id()),
            scales,
            inner: IlutWorkspace::new(),
            scaled_values: Vec::new(),
            scratch: MemBuffer::new(IlutPreconditioner::<T, I>::factor_scratch_req(domain.dim())),
        })
    }

    /// Borrow the current physical reference scales.
    #[inline]
    pub fn scales(&self) -> &ScaleDescriptor<T::Real> {
        &self.scales
    }

    /// Update physical scales while keeping allocated `L`/`U` buffer capacity.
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

    /// Re-normalize `mat` and compute `ILUT(p, tau)` factors, returning a preconditioner
    /// ready for [`IterativeSolvePlan::new`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::SpaceMismatch`] if `mat` belongs to different spaces, or
    /// [`SolveError`] if normalization, option validation, or `ILUT` factorization fails.
    pub fn factor(
        &mut self,
        mat: &TypedCompressedMat<T, I>,
        options: IlutOptions,
    ) -> Result<&IlutPreconditioner<T, I>, SolveError> {
        if self.spaces != (mat.domain().id(), mat.codomain().id()) {
            return Err(SolveError::SpaceMismatch);
        }
        self.scaled_values.resize(mat.nnz(), T::ZERO);
        self.scales
            .normalize_compressed(mat.raw(), &mut self.scaled_values)?;
        let view = CompressedView::from_parts(mat.pattern(), &self.scaled_values)?;
        self.inner
            .factor(view, options, &mut self.scratch)
            .map_err(SolveError::from)
    }

    /// Release excess capacity retained in the internal `ILUT` factor buffers.
    pub fn shrink_to_fit(&mut self) {
        self.inner.shrink_to_fit();
    }
}

/// Workspace for mixed-precision (`FP64` outer PCG + `FP32` `AMG` / `IC(0)` / `Jacobi`)
/// solves on symmetric positive-definite typed sparse systems.
pub struct TypedMixedPcgWorkspace<I: SparseIndex = usize> {
    spaces: (u64, u64),
    scales: ScaleDescriptor<f64>,
    scaled_values: Vec<f64>,
    work_b: Vec<f64>,
    work_x: Vec<f64>,
    diag_scratch: MemBuffer,
    _index: PhantomData<I>,
}

impl<I: SparseIndex> std::fmt::Debug for TypedMixedPcgWorkspace<I> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TypedMixedPcgWorkspace")
            .field("dimension", &self.scales.d_x().len())
            .finish_non_exhaustive()
    }
}

/// Prepared mixed-precision PCG solver retaining the `FP32` AMG/IC(0) hierarchy across
/// multiple right-hand sides for the same SPD matrix.
pub struct PreparedTypedMixedPcg<'a, I: SparseIndex = usize> {
    original: &'a TypedCompressedMat<f64, I>,
    scales: &'a ScaleDescriptor<f64>,
    prepared: PreparedMixedPcg<'a, I>,
    work_b: &'a mut [f64],
    work_x: &'a mut [f64],
    diag_scratch: &'a mut MemBuffer,
}

impl<I: SparseIndex> TypedMixedPcgWorkspace<I> {
    /// Construct a mixed-precision PCG workspace validated for congruence scaling.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `domain` and `codomain` dimensions differ,
    /// [`SolveError::SpaceMismatch`] or [`SolveError::DimensionMismatch`] if `scales` do not match,
    /// or [`SolveError::InvalidScale`] if `scales` violate the congruence condition.
    pub fn new(
        domain: &PartitionedSpace<f64>,
        codomain: &PartitionedSpace<f64>,
        scales: ScaleDescriptor<f64>,
    ) -> Result<Self, SolveError> {
        let n = domain.dim();
        if n != codomain.dim() {
            return Err(SolveError::NonSquare {
                rows: codomain.dim(),
                cols: n,
            });
        }
        scales.check_spaces(domain, codomain)?;
        scales.check_congruence()?;
        Ok(Self {
            spaces: (domain.id(), codomain.id()),
            scales,
            scaled_values: Vec::new(),
            work_b: vec![0.0; n],
            work_x: vec![0.0; n],
            diag_scratch: MemBuffer::new(sparse_componentwise_backward_error_scratch_req::<f64>(n)),
            _index: PhantomData,
        })
    }

    /// Normalize `mat` under congruence scaling and prepare an `FP32` `AMG`, `IC(0)`, or
    /// `Jacobi` preconditioner for one or more right-hand sides.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::SpaceMismatch`] if `mat` belongs to different spaces, or
    /// [`SolveError`] if normalization or preconditioner setup fails.
    pub fn prepare<'a>(
        &'a mut self,
        mat: &'a TypedCompressedMat<f64, I>,
        kind: MixedPcgPreconditioner,
    ) -> Result<PreparedTypedMixedPcg<'a, I>, SolveError> {
        if self.spaces != (mat.domain().id(), mat.codomain().id()) {
            return Err(SolveError::SpaceMismatch);
        }
        self.scaled_values.resize(mat.nnz(), 0.0);
        self.scales
            .normalize_compressed(mat.raw(), &mut self.scaled_values)?;
        let view = CompressedView::from_parts(mat.pattern(), &self.scaled_values)?;
        let prepared = MixedPcg::prepare(view, kind)?;
        Ok(PreparedTypedMixedPcg {
            original: mat,
            scales: &self.scales,
            prepared,
            work_b: &mut self.work_b,
            work_x: &mut self.work_x,
            diag_scratch: &mut self.diag_scratch,
        })
    }
}

impl<I: SparseIndex> PreparedTypedMixedPcg<'_, I> {
    /// Solve `A x = b` from the initial guess in `sol` using mixed-precision PCG, returning
    /// a physical [`SolveReport`] on convergence.
    ///
    /// # Errors
    ///
    /// Returns [`IterativeSolveError::Operator`] if `rhs` or `sol` spaces do not match,
    /// [`IterativeSolveError::NotConverged`] if PCG stops before reaching tolerance, or
    /// [`IterativeSolveError::Solve`] if scaling, execution, backward-error evaluation, or the
    /// physical residual check fails.
    pub fn solve_into(
        &mut self,
        rhs: PartitionedVectorView<'_, f64>,
        mut sol: PartitionedVectorViewMut<'_, f64>,
        options: IterativeOptions<f64>,
        exec: Executor<'_>,
    ) -> Result<SolveReport<f64>, IterativeSolveError<f64>> {
        if rhs.space().id() != self.original.codomain().id() {
            return Err(OperatorError::SpaceMismatch {
                expected_space: self.original.codomain().id(),
                actual_space: rhs.space().id(),
            }
            .into());
        }
        if sol.space().id() != self.original.domain().id() {
            return Err(OperatorError::SpaceMismatch {
                expected_space: self.original.domain().id(),
                actual_space: sol.space().id(),
            }
            .into());
        }
        self.scales.scale_rhs(rhs.as_raw(), self.work_b)?;
        self.scales.scale_solution(sol.as_raw(), self.work_x)?;

        let outcome = self
            .prepared
            .solve_with_executor(
                VectorView::from_slice(self.work_b),
                VectorViewMut::from_slice(self.work_x),
                options,
                exec,
            )
            .map_err(SolveError::from)?;

        let diagnostics = (|| -> Result<_, IterativeSolveError<f64>> {
            self.scales.unscale_solution_in_place(self.work_x)?;
            if !outcome.is_converged() {
                sol.as_raw_mut().copy_from_slice(self.work_x);
            }
            let stack = MemStack::new(self.diag_scratch);
            let mut residuals =
                ResidualSummary::new(self.original.codomain().blocks(), self.scales.d_b());
            let backward_error = sparse_backward_error_with_residuals(
                self.original.raw(),
                ConjTrans::NoTrans,
                VectorView::from_slice(rhs.as_raw()),
                VectorView::from_slice(self.work_x),
                stack,
                |i, r| residuals.add(i, r),
            )
            .map_err(SolveError::from)?;
            let norm_r = residuals.scaled_norm;
            let norm_b = scaled_norm(rhs.as_raw(), self.scales.d_b());
            let slack = Scaled::new(1.0 + 64.0 * f64::EPSILON);
            if outcome.is_converged()
                && norm_r.abs_greater_than(Scaled::new(options.atol).product(slack))
                && norm_r.abs_greater_than(norm_b.product(Scaled::new(options.rtol)).product(slack))
            {
                return Err(SolveError::Inaccurate.into());
            }
            if outcome.is_converged() {
                sol.as_raw_mut().copy_from_slice(self.work_x);
            }
            Ok(SolveReport {
                physical_residuals: residuals.physical,
                normalized_residual: Some(normalized_residual(norm_r, norm_b)),
                error: ErrorMeasure::ComponentwiseBackward(backward_error),
                condition_estimate: None,
                refactor_status: None,
                iterations: Some(outcome.iterations()),
                termination_reason: None,
            })
        })();

        match outcome {
            IterativeOutcome::Converged { .. } => diagnostics,
            IterativeOutcome::NotConverged {
                reason,
                iterations,
                last_residual,
            } => {
                let mut report = diagnostics.unwrap_or_else(|_| SolveReport {
                    physical_residuals: Vec::new(),
                    normalized_residual: None,
                    error: ErrorMeasure::Unavailable,
                    condition_estimate: None,
                    refactor_status: None,
                    iterations: Some(iterations),
                    termination_reason: None,
                });
                report.termination_reason = Some(reason);
                Err(IterativeSolveError::NotConverged {
                    reason,
                    last_residual,
                    report,
                })
            }
        }
    }

    /// Convenience allocating solve starting from zero initial guess.
    ///
    /// # Errors
    ///
    /// Returns [`IterativeSolveError::Operator`] if `rhs` belongs to the wrong space or output
    /// allocation fails, [`IterativeSolveError::NotConverged`] if PCG does not converge, or
    /// [`IterativeSolveError::Solve`] if scaling, execution, or residual checks fail.
    pub fn solve(
        &mut self,
        rhs: &PartitionedVector<f64>,
        options: IterativeOptions<f64>,
    ) -> Result<(PartitionedVector<f64>, SolveReport<f64>), IterativeSolveError<f64>> {
        let mut sol = self.original.domain().try_zeros()?;
        let report = self.solve_into(rhs.view(), sol.view_mut(), options, Executor::Seq)?;
        Ok((sol, report))
    }
}
