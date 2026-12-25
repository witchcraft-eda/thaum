//! Typed symmetric/Hermitian sparse direct solvers (`Cholesky` and `LDLT`) with
//! congruence physical scaling (`D_b⁻¹ A D_x` preserving symmetry/Hermiticity).
use super::*;
use crate::PartitionedVector;
use gemmstone::sparse::{
    CholeskyOptions, SparseCholesky, SparseCholeskyWorkspace, SparseLdlt, SparseLdltWorkspace,
    compressed_hermitian_norm_1_scratch_req, compressed_hermitian_norm_1_with_scratch,
};
use gemmstone_core::{MatrixView, MatrixViewMut, MemBuffer, Scratch};

macro_rules! typed_symmetric_solver {
    (
        $workspace:ident,
        $borrowed:ident,
        $raw_ws:ident,
        $raw_factor:ident,
        $doc:literal
    ) => {
        #[doc = $doc]
        pub struct $workspace<T: KernelScalar, I: SparseIndex = usize> {
            spaces: (u64, u64),
            scales: ScaleDescriptor<T::Real>,
            numeric: $raw_ws<T, I>,
            values: Vec<T>,
            scratch: MemBuffer,
        }

        /// Borrowed completed symmetric/Hermitian factorization tied to its source matrix.
        pub struct $borrowed<'a, T: KernelScalar, I: SparseIndex = usize> {
            domain: &'a PartitionedSpace<T>,
            codomain: &'a PartitionedSpace<T>,
            scales: &'a ScaleDescriptor<T::Real>,
            factor: &'a $raw_factor<T, I>,
            scaled_values: &'a [T],
            original: &'a TypedCompressedMat<T, I>,
            scratch: &'a mut MemBuffer,
        }

        impl<T: KernelScalar, I: SparseIndex> std::fmt::Debug for $workspace<T, I> {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.debug_struct(stringify!($workspace))
                    .field("dimension", &self.scales.d_x().len())
                    .field("nnz", &self.values.len())
                    .finish_non_exhaustive()
            }
        }

        impl<T: KernelScalar, I: SparseIndex> $workspace<T, I> {
            /// Analyze a symmetric/Hermitian sparse pattern with default [`CholeskyOptions`].
            ///
            /// `scales` must satisfy the congruence condition (`d_x[i] * d_b[i]` constant)
            /// so `A_hat = D_b⁻¹ A D_x` remains symmetric/Hermitian.
            ///
            /// # Errors
            ///
            /// Returns [`SolveError::NonSquare`] if `mat` is not square,
            /// [`SolveError::SpaceMismatch`] or [`SolveError::DimensionMismatch`] if `scales` do
            /// not match, [`SolveError::InvalidScale`] if `scales` violate congruence, or
            /// [`SolveError::Backend`] if symbolic analysis or buffer allocation fails.
            pub fn analyze(
                mat: &TypedCompressedMat<T, I>,
                scales: ScaleDescriptor<T::Real>,
            ) -> Result<Self, SolveError> {
                Self::analyze_with(mat, scales, CholeskyOptions::default())
            }

            /// Analyze a symmetric/Hermitian pattern with explicit [`CholeskyOptions`].
            ///
            /// # Errors
            ///
            /// Returns [`SolveError::NonSquare`] if `mat` is not square,
            /// [`SolveError::SpaceMismatch`] or [`SolveError::DimensionMismatch`] if `scales` do
            /// not match, [`SolveError::InvalidScale`] if `scales` violate congruence, or
            /// [`SolveError::Backend`] if options are invalid, symbolic analysis fails, or buffer
            /// allocation fails.
            pub fn analyze_with(
                mat: &TypedCompressedMat<T, I>,
                scales: ScaleDescriptor<T::Real>,
                options: CholeskyOptions,
            ) -> Result<Self, SolveError> {
                let (rows, cols) = (mat.codomain().dim(), mat.domain().dim());
                if rows != cols {
                    return Err(SolveError::NonSquare { rows, cols });
                }
                scales.check_spaces(mat.domain(), mat.codomain())?;
                scales.check_congruence()?;
                let numeric = $raw_ws::analyze_with_options(mat.pattern(), options)?;
                Self::finish_init(mat, scales, numeric)
            }

            /// Analyze a matrix inspecting numerical values (e.g., deferring structurally
            /// or numerically zero diagonal rows in quasi-definite saddle-point systems).
            ///
            /// # Errors
            ///
            /// Returns [`SolveError::NonSquare`] if `mat` is not square,
            /// [`SolveError::SpaceMismatch`] or [`SolveError::DimensionMismatch`] if `scales` do
            /// not match, [`SolveError::InvalidScale`] if `scales` violate congruence, or
            /// [`SolveError`] if normalization, numeric analysis, or buffer allocation fails.
            pub fn analyze_matrix(
                mat: &TypedCompressedMat<T, I>,
                scales: ScaleDescriptor<T::Real>,
                options: CholeskyOptions,
            ) -> Result<Self, SolveError> {
                let (rows, cols) = (mat.codomain().dim(), mat.domain().dim());
                if rows != cols {
                    return Err(SolveError::NonSquare { rows, cols });
                }
                scales.check_spaces(mat.domain(), mat.codomain())?;
                scales.check_congruence()?;
                let mut scaled = vec![T::ZERO; mat.nnz()];
                scales.normalize_compressed(mat.raw(), &mut scaled)?;
                let view = CompressedView::from_parts(mat.pattern(), &scaled)?;
                let numeric = $raw_ws::analyze_matrix(view, options)?;
                Self::finish_init(mat, scales, numeric)
            }

            fn finish_init(
                mat: &TypedCompressedMat<T, I>,
                scales: ScaleDescriptor<T::Real>,
                numeric: $raw_ws<T, I>,
            ) -> Result<Self, SolveError> {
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

            /// Borrow the current physical congruence scales.
            #[inline]
            pub fn scales(&self) -> &ScaleDescriptor<T::Real> {
                &self.scales
            }

            /// Update physical congruence scales without re-running symbolic analysis.
            ///
            /// # Errors
            ///
            /// Returns [`SolveError::SpaceMismatch`] or [`SolveError::DimensionMismatch`] if the
            /// spaces or `scales` do not match this workspace, or [`SolveError::InvalidScale`] if
            /// `scales` violate congruence.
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
                scales.check_congruence()?;
                self.scales = scales;
                Ok(())
            }

            /// Transient workspace required for numeric factorization or refactorization.
            pub fn factor_scratch_req(&self, exec: Executor<'_>) -> StackReq {
                self.numeric.factor_scratch_req(exec)
            }

            /// Normalize and factor/refactor `mat`, reusing internal storage.
            ///
            /// # Errors
            ///
            /// Returns [`SolveError::SpaceMismatch`] if `mat` belongs to different spaces, or
            /// [`SolveError`] if normalization, pattern matching, or numeric factorization fails.
            pub fn factor<'a>(
                &'a mut self,
                mat: &'a TypedCompressedMat<T, I>,
            ) -> Result<$borrowed<'a, T, I>, SolveError> {
                self.factor_with_executor(mat, Executor::Seq)
            }

            /// Normalize and factor/refactor `mat` with the requested executor.
            ///
            /// # Errors
            ///
            /// Returns [`SolveError::SpaceMismatch`] if `mat` belongs to different spaces, or
            /// [`SolveError`] if execution is cancelled, normalization fails, or numeric
            /// factorization fails.
            pub fn factor_with_executor<'a>(
                &'a mut self,
                mat: &'a TypedCompressedMat<T, I>,
                exec: Executor<'_>,
            ) -> Result<$borrowed<'a, T, I>, SolveError> {
                exec.check_cancelled()?;
                if self.spaces != (mat.domain().id(), mat.codomain().id()) {
                    return Err(SolveError::SpaceMismatch);
                }
                self.scales
                    .normalize_compressed(mat.raw(), &mut self.values)?;
                let view = CompressedView::from_parts(mat.pattern(), &self.values)?;
                let factor = self.numeric.factor(view, (exec, &mut self.scratch))?;
                Ok($borrowed {
                    domain: mat.domain(),
                    codomain: mat.codomain(),
                    scales: &self.scales,
                    factor,
                    scaled_values: &self.values,
                    original: mat,
                    scratch: &mut self.scratch,
                })
            }
        }

        impl<T: KernelScalar, I: SparseIndex> $borrowed<'_, T, I> {
            /// Borrow the normalized factor as a [`gemmstone_core::Inverse`] preconditioner.
            #[inline]
            pub fn as_preconditioner(&self) -> gemmstone_core::Inverse<'_, $raw_factor<T, I>> {
                gemmstone_core::Factorization::as_preconditioner(self.factor)
            }

            /// Transient workspace required for a single right-hand side solve.
            pub fn solve_scratch_req(&self, exec: Executor<'_>) -> StackReq {
                let n = self.domain.dim();
                StackReq::new_aligned::<T>(n, LANE_ALIGN)
                    .and(self.factor.symbolic().solve_scratch_req::<T>(1, exec))
            }

            /// Allocate and solve `A x = b` in physical units.
            ///
            /// # Errors
            ///
            /// Returns [`SolveError::SpaceMismatch`] if `rhs` belongs to the wrong space,
            /// [`SolveError::Operator`] if output allocation fails, or [`SolveError`] if scaling,
            /// solving, or unscaling fails.
            pub fn solve(
                &mut self,
                rhs: &PartitionedVector<T>,
            ) -> Result<PartitionedVector<T>, SolveError> {
                let mut sol = self.domain.try_zeros()?;
                self.solve_into(rhs, &mut sol)?;
                Ok(sol)
            }

            /// Solve `A x = b` into `sol`, reusing internal scratch. Errors leave `sol` unchanged.
            ///
            /// # Errors
            ///
            /// Returns [`SolveError::SpaceMismatch`] if `rhs` or `sol` belongs to the wrong space,
            /// or [`SolveError`] if scratch allocation, scaling, solving, or unscaling fails.
            pub fn solve_into(
                &mut self,
                rhs: &PartitionedVector<T>,
                sol: &mut PartitionedVector<T>,
            ) -> Result<(), SolveError> {
                if rhs.space().id() != self.codomain.id() || sol.space().id() != self.domain.id() {
                    return Err(SolveError::SpaceMismatch);
                }
                let exec = Executor::Seq;
                let n = self.domain.dim();
                let req = self.solve_scratch_req(exec);
                let mut scratch = Scratch::Growable(self.scratch);
                let stack = scratch.try_as_stack(req)?;
                let (mut work, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
                self.scales.scale_rhs(rhs.as_raw(), &mut work)?;
                self.factor.solve_vec_in_place(
                    VectorViewMut::from_slice(&mut work),
                    exec,
                    stack,
                )?;
                self.scales.unscale_solution_in_place(&mut work)?;
                sol.as_raw_mut().copy_from_slice(&work);
                Ok(())
            }

            /// Solve multiple right-hand sides `A X = B` stored column-by-column in canonical SI.
            ///
            /// # Errors
            ///
            /// Returns [`SolveError::DimensionMismatch`] if `rhs` or `sol` shapes do not match,
            /// or [`SolveError`] if scratch allocation, scaling, solving, or unscaling fails.
            pub fn solve_multi_into(
                &mut self,
                rhs: MatrixView<'_, T>,
                mut sol: MatrixViewMut<'_, T>,
            ) -> Result<(), SolveError> {
                let n = self.domain.dim();
                let nrhs = rhs.ncols();
                if rhs.nrows() != n {
                    return Err(SolveError::DimensionMismatch {
                        operand: "rhs",
                        expected: (n, nrhs),
                        actual: rhs.shape(),
                    });
                }
                if sol.shape() != (n, nrhs) {
                    return Err(SolveError::DimensionMismatch {
                        operand: "solution",
                        expected: (n, nrhs),
                        actual: sol.shape(),
                    });
                }
                if n == 0 || nrhs == 0 {
                    return Ok(());
                }
                let exec = Executor::Seq;
                let req = StackReq::new_aligned::<T>(n * nrhs, LANE_ALIGN)
                    .and(self.factor.symbolic().solve_scratch_req::<T>(nrhs, exec));
                let mut scratch = Scratch::Growable(self.scratch);
                let stack = scratch.try_as_stack(req)?;
                let (mut work, stack) =
                    stack.make_aligned_with::<T>(n * nrhs, LANE_ALIGN, |_| T::ZERO);
                for col in 0..nrhs {
                    for row in 0..n {
                        work[col * n + row] =
                            checked_div_scale(rhs[(row, col)], self.scales.d_b()[row])?;
                    }
                }
                let view = MatrixViewMut::from_col_major(&mut work, n, nrhs)
                    .map_err(gemmstone_core::SolveError::from)?;
                self.factor.solve_in_place(view, exec, stack)?;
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

            /// Estimate the reciprocal 1-norm condition number of the normalized system `A_hat`.
            ///
            /// # Errors
            ///
            /// Returns [`SolveError::Backend`] if scratch allocation, Hermitian 1-norm computation,
            /// or condition estimation fails.
            pub fn estimate_rcond_1(&mut self) -> Result<T::Real, SolveError> {
                let exec = Executor::Seq;
                let n = self.domain.dim();
                let norm_req = compressed_hermitian_norm_1_scratch_req::<T>(n);
                let rcond_req = self.factor.symbolic().rcond_scratch_req::<T>(exec);
                let mut scratch = Scratch::Growable(self.scratch);
                let stack = scratch.try_as_stack(norm_req.or(rcond_req))?;
                let view = CompressedView::from_parts(self.original.pattern(), self.scaled_values)?;
                let a_norm_1 = compressed_hermitian_norm_1_with_scratch(view, &mut *stack)?;
                self.factor
                    .estimate_rcond_1(a_norm_1, exec, stack)
                    .map_err(SolveError::from)
            }

            /// Solve and build a physical residual & backward-error [`SolveReport`].
            ///
            /// # Errors
            ///
            /// Returns [`SolveError::SpaceMismatch`] if `rhs` belongs to the wrong space,
            /// [`SolveError::Operator`] if output allocation fails, or [`SolveError`] if solving
            /// or backward-error reporting fails.
            pub fn solve_with_report(
                &mut self,
                rhs: &PartitionedVector<T>,
            ) -> Result<(PartitionedVector<T>, SolveReport<T::Real>), SolveError> {
                let sol = self.solve(rhs)?;
                let req = sparse_componentwise_backward_error_scratch_req::<T>(self.domain.dim());
                let mut scratch = Scratch::Growable(self.scratch);
                let stack = scratch.try_as_stack(req)?;
                let mut residuals =
                    ResidualSummary::new(self.original.codomain().blocks(), self.scales.d_b());
                let backward_error = sparse_backward_error_with_residuals(
                    self.original.raw(),
                    ConjTrans::NoTrans,
                    VectorView::from_slice(rhs.as_raw()),
                    VectorView::from_slice(sol.as_raw()),
                    stack,
                    |i, r| residuals.add(i, r),
                )
                .map_err(SolveError::from)?;
                let norm_res = normalized_residual(
                    residuals.scaled_norm,
                    scaled_norm(rhs.as_raw(), self.scales.d_b()),
                );
                Ok((
                    sol,
                    SolveReport {
                        physical_residuals: residuals.physical,
                        normalized_residual: Some(norm_res),
                        error: ErrorMeasure::ComponentwiseBackward(backward_error),
                        condition_estimate: None,
                        refactor_status: None,
                        iterations: None,
                        termination_reason: None,
                    },
                ))
            }
        }
    };
}

typed_symmetric_solver!(
    TypedSparseCholeskyWorkspace,
    TypedSparseCholeskyRef,
    SparseCholeskyWorkspace,
    SparseCholesky,
    "Reusable typed sparse Cholesky (`P A_hat Pᵀ = L Lᴴ`) solver for symmetric/Hermitian positive-definite physical systems."
);

typed_symmetric_solver!(
    TypedSparseLdltWorkspace,
    TypedSparseLdltRef,
    SparseLdltWorkspace,
    SparseLdlt,
    "Reusable typed sparse `LDLᴴ` solver for symmetric/Hermitian quasi-definite and saddle-point physical systems."
);

impl<T: KernelScalar, I: SparseIndex> TypedSparseLdltRef<'_, T, I> {
    /// Counts of `(positive, negative, zero)` pivots of the normalized `D` factor.
    #[inline]
    pub fn inertia(&self) -> (usize, usize, usize) {
        self.factor.inertia()
    }

    /// Whether every pivot of `D` is strictly positive.
    #[inline]
    pub fn is_positive_definite(&self) -> bool {
        self.factor.is_positive_definite()
    }
}
