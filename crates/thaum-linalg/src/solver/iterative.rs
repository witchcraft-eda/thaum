use super::*;

pub use gemmstone::iterative::KrylovMethod;

/// Configuration shared by workspace sizing and execution. Construct with
/// [`Self::new`], optionally call `Self::prepare_sparse` for repeated products,
/// then use [`Self::scratch_req`] and [`Self::solve_into`].
pub struct IterativeSolvePlan<'a, T: KernelScalar, Op, P, A = NormalizedPartitionedLinOp<'a, T, Op>>
{
    op: &'a Op,
    domain: &'a PartitionedSpace<T>,
    codomain: &'a PartitionedSpace<T>,
    scales: &'a ScaleDescriptor<T::Real>,
    precond: &'a P,
    method: KrylovMethod,
    options: IterativeOptions<T::Real>,
    exec: Executor<'a>,
    normalized: A,
}

impl<T: KernelScalar, Op, P, A> std::fmt::Debug for IterativeSolvePlan<'_, T, Op, P, A> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IterativeSolvePlan")
            .field("dimension", &self.domain.dim())
            .field("method", &self.method)
            .finish_non_exhaustive()
    }
}

impl<'a, T: KernelScalar, Op: Operator<Partitioned<T>, Partitioned<T>>, P: Preconditioner<T>>
    IterativeSolvePlan<'a, T, Op, P>
{
    /// Validate dimensions, spaces, and Krylov options to build a reusable partitioned solve plan.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `domain` and `codomain` dimensions differ,
    /// [`SolveError::SpaceMismatch`] or [`SolveError::DimensionMismatch`] if `scales` do not match,
    /// or [`SolveError::Backend`] if the Krylov options or preconditioner dimensions are invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        op: &'a Op,
        domain: &'a PartitionedSpace<T>,
        codomain: &'a PartitionedSpace<T>,
        scales: &'a ScaleDescriptor<T::Real>,
        precond: &'a P,
        method: KrylovMethod,
        options: IterativeOptions<T::Real>,
        exec: Executor<'a>,
    ) -> Result<Self, SolveError> {
        if domain.dim() != codomain.dim() {
            return Err(SolveError::NonSquare {
                rows: codomain.dim(),
                cols: domain.dim(),
            });
        }
        let normalized = NormalizedPartitionedLinOp::new(op, domain, codomain, scales)?;
        method
            .prepare(&normalized, precond, options)
            .map_err(SolveError::from)?;
        Ok(Self {
            op,
            domain,
            codomain,
            scales,
            precond,
            method,
            options,
            exec,
            normalized,
        })
    }
}

/// A solve plan with precomputed normalized CSC or CSR coefficients.
#[cfg(feature = "sparse")]
pub type PreparedSparseSolvePlan<'a, T, I, P> =
    IterativeSolvePlan<'a, T, TypedCompressedMat<T, I>, P, CompressedView<'a, T, I>>;

#[cfg(feature = "sparse")]
impl<'a, T: KernelScalar, I: SparseIndex, P: Preconditioner<T>>
    IterativeSolvePlan<'a, T, TypedCompressedMat<T, I>, P>
{
    /// Normalize once into exactly `op.nnz()` entries. The plan borrows the
    /// matrix and scales through the last product, preventing stale coefficients.
    /// Drop it before restamping and reuse the storage to prepare the next plan.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::SpaceMismatch`] if `op` spaces do not match this plan,
    /// [`SolveError::DimensionMismatch`] if `values.len()` does not equal `op.nnz()`, or
    /// [`SolveError`] if normalization or view construction fails.
    pub fn prepare_sparse(
        self,
        values: &'a mut [T],
    ) -> Result<PreparedSparseSolvePlan<'a, T, I, P>, SolveError> {
        let Self {
            op,
            domain,
            codomain,
            scales,
            precond,
            method,
            options,
            exec,
            ..
        } = self;
        if op.domain().id() != domain.id() || op.codomain().id() != codomain.id() {
            return Err(SolveError::SpaceMismatch);
        }
        scales.normalize_compressed(op.raw(), values)?;
        let normalized =
            CompressedView::from_parts(op.pattern(), values).map_err(SolveError::from)?;
        Ok(IterativeSolvePlan {
            op,
            domain,
            codomain,
            scales,
            precond,
            method,
            options,
            exec,
            normalized,
        })
    }
}

impl<
    T: KernelScalar,
    Op: Operator<Partitioned<T>, Partitioned<T>>,
    P: Preconditioner<T>,
    A: LinOp<T>,
> IterativeSolvePlan<'_, T, Op, P, A>
{
    /// Access the same normalized operator used for each Krylov product.
    pub fn normalized_operator(&self) -> &A {
        &self.normalized
    }

    /// Aligned scratch memory required by [`Self::solve_into`].
    pub fn scratch_req(&self) -> StackReq {
        let exec = self.exec;
        let v = StackReq::new_aligned::<T>(self.domain.dim(), LANE_ALIGN);
        let solver = self
            .method
            .scratch_req(&self.normalized, self.precond, self.options, exec);
        v.and(v).and(
            solver
                .or(self.op.apply_scratch_req(exec))
                .or(self.op.backward_error_scratch_req()),
        )
    }

    /// Solve from the initial guess in `sol`, checking scratch capacity before writing.
    /// The final check uses the original coefficients for typed sparse matrices.
    /// For matrix-free operators it is limited by the accuracy of `apply_into`.
    ///
    /// # Errors
    ///
    /// Returns [`IterativeSolveError::Operator`] if `rhs` or `sol` spaces do not match,
    /// [`IterativeSolveError::InsufficientScratch`] if `stack` is too small,
    /// [`IterativeSolveError::NotConverged`] if the Krylov method stops before converging, or
    /// [`IterativeSolveError::Solve`] if execution is cancelled, scaling or operator evaluation
    /// fails, or the physical residual check fails.
    pub fn solve_into(
        &self,
        rhs: PartitionedVectorView<'_, T>,
        mut sol: PartitionedVectorViewMut<'_, T>,
        stack: &mut MemStack,
    ) -> Result<SolveReport<T::Real>, IterativeSolveError<T::Real>> {
        let (op, domain, codomain, scales) = (self.op, self.domain, self.codomain, self.scales);
        let (precond, method, options, exec) = (self.precond, self.method, self.options, self.exec);
        let norm_op = &self.normalized;
        if rhs.space().id() != codomain.id() {
            return Err(OperatorError::SpaceMismatch {
                expected_space: codomain.id(),
                actual_space: rhs.space().id(),
            }
            .into());
        }
        if sol.space().id() != domain.id() {
            return Err(OperatorError::SpaceMismatch {
                expected_space: domain.id(),
                actual_space: sol.space().id(),
            }
            .into());
        }
        exec.check_cancelled().map_err(SolveError::from)?;
        let plan = method
            .prepare(norm_op, precond, options)
            .map_err(SolveError::from)?;
        let required = self.scratch_req();
        if !stack.can_hold(required) {
            return Err(IterativeSolveError::InsufficientScratch {
                required_bytes: required.size_bytes(),
                available_bytes: stack.len_bytes(),
            });
        }
        let n = domain.dim();
        let (mut b_hat, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut x_hat, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        scales.scale_rhs(rhs.as_raw(), &mut b_hat)?;
        scales.scale_solution(sol.as_raw(), &mut x_hat)?;

        let outcome = plan
            .solve_in_place(
                VectorView::from_slice(&b_hat),
                VectorViewMut::from_slice(&mut x_hat),
                exec,
                &mut *stack,
            )
            .map_err(SolveError::from)?;

        let diagnostics = (|| -> Result<_, IterativeSolveError<T::Real>> {
            scales.unscale_solution_in_place(&mut x_hat)?;
            // Return the last representable iterate on nonconvergence. A claimed
            // success stays in scratch until the physical check passes.
            if !outcome.is_converged() {
                sol.as_raw_mut().copy_from_slice(&x_hat);
            }
            let candidate = domain.borrow(&x_hat)?;
            let mut residuals = ResidualSummary::new(codomain.blocks(), scales.d_b());
            let operator_error = |error: Op::Error| {
                SolveError::from(gemmstone_core::SolveError::Operator(
                    error.to_string().into_boxed_str(),
                ))
            };
            let mut componentwise = op
                .backward_error_with_residuals(rhs, candidate, stack, |i, r| residuals.add(i, r))
                .map_err(operator_error)?;
            let mut norm_ax = Scaled::new(T::Real::ZERO);
            if componentwise.is_none() {
                componentwise = op
                    .componentwise_backward_error(rhs, candidate, stack)
                    .map_err(operator_error)?
                    .map(T::Real::from_f64);
                op.apply_into(candidate, codomain.borrow_mut(&mut b_hat)?, exec, stack)
                    .map_err(operator_error)?;
                norm_ax = scaled_norm(b_hat.iter(), scales.d_b());
                for (i, (&ax, &b)) in b_hat.iter().zip(rhs.as_raw()).enumerate() {
                    if !ax.is_finite() {
                        return Err(SolveError::NonFinite.into());
                    }
                    let mut r = ProductAccumulator::new();
                    r.add_term(ax);
                    r.sub_term(b);
                    residuals.add(i, r.abs_total());
                }
            }
            let norm_r = residuals.scaled_norm;
            let norm_b = scaled_norm(rhs.as_raw(), scales.d_b());
            // Check the physical iterate against the solver's actual tolerance with modest
            // rounding slack for D_x / D_b unscaling so converged solves at the exact boundary
            // are not falsely rejected.
            let slack = Scaled::new(T::Real::ONE + T::Real::from_f64(64.0) * T::Real::EPSILON);
            if outcome.is_converged()
                && norm_r.abs_greater_than(Scaled::new(options.atol).product(slack))
                && norm_r.abs_greater_than(norm_b.product(Scaled::new(options.rtol)).product(slack))
            {
                return Err(SolveError::Inaccurate.into());
            }
            if outcome.is_converged() {
                sol.as_raw_mut().copy_from_slice(&x_hat);
            }
            let normalized_residual = normalized_residual(norm_r, norm_b);
            let error = match componentwise {
                Some(error) => ErrorMeasure::ComponentwiseBackward(error),
                None => {
                    let ratio = if norm_r.is_zero() {
                        T::Real::ZERO
                    } else {
                        norm_r.ratio(norm_ax.plus(norm_b))
                    };
                    ErrorMeasure::RelativeResidual {
                        norm: ResidualNorm::L2,
                        value: ratio,
                    }
                }
            };
            Ok(SolveReport {
                physical_residuals: residuals.physical,
                normalized_residual: Some(normalized_residual),
                error,
                condition_estimate: None,
                #[cfg(feature = "sparse")]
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
                // Preserve the actual solver outcome even if its iterate cannot be represented.
                let mut report = diagnostics.unwrap_or_else(|_| SolveReport {
                    physical_residuals: Vec::new(),
                    normalized_residual: None,
                    error: ErrorMeasure::Unavailable,
                    condition_estimate: None,
                    #[cfg(feature = "sparse")]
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
}

/// Scratch memory required for [`solve_partitioned_iterative`]. Pass `options.restart`
/// or use [`IterativeSolvePlan`] to keep configuration and sizing together.
#[allow(clippy::too_many_arguments)]
pub fn iterative_solve_scratch_req<
    T: KernelScalar,
    Op: Operator<Partitioned<T>, Partitioned<T>>,
    P: Preconditioner<T>,
>(
    op: &Op,
    domain: &PartitionedSpace<T>,
    codomain: &PartitionedSpace<T>,
    scales: &ScaleDescriptor<T::Real>,
    precond: &P,
    method: KrylovMethod,
    restart: usize,
    exec: Executor<'_>,
) -> StackReq {
    // This helper has no iteration budget, so size for a full restart.
    let options = IterativeOptions {
        restart,
        max_iterations: usize::MAX,
        ..Default::default()
    };
    IterativeSolvePlan::new(op, domain, codomain, scales, precond, method, options, exec)
        .map_or(StackReq::EMPTY, |plan| plan.scratch_req())
}

/// Solve a typed [`Partitioned`] operator using `Cg`, `Gmres`, or `BiCgStab` in normalized
/// `D_x` / `D_b` coordinates, returning `Ok(SolveReport)` ONLY on convergence and
/// `Err(IterativeSolveError::NotConverged { reason, last_residual, report })` otherwise.
///
/// # Errors
///
/// Returns [`IterativeSolveError::Operator`] if spaces do not match,
/// [`IterativeSolveError::InsufficientScratch`] if `stack` is too small,
/// [`IterativeSolveError::NotConverged`] if the Krylov solver does not converge, or
/// [`IterativeSolveError::Solve`] if plan setup, scaling, execution, or accuracy checks fail.
#[allow(clippy::too_many_arguments)]
pub fn solve_partitioned_iterative<
    T: KernelScalar,
    Op: Operator<Partitioned<T>, Partitioned<T>>,
    P: Preconditioner<T>,
>(
    op: &Op,
    domain: &PartitionedSpace<T>,
    codomain: &PartitionedSpace<T>,
    scales: &ScaleDescriptor<T::Real>,
    precond: &P,
    rhs: PartitionedVectorView<'_, T>,
    sol: PartitionedVectorViewMut<'_, T>,
    method: KrylovMethod,
    options: IterativeOptions<T::Real>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<SolveReport<T::Real>, IterativeSolveError<T::Real>> {
    IterativeSolvePlan::new(op, domain, codomain, scales, precond, method, options, exec)?
        .solve_into(rhs, sol, stack)
}

/// Reusable iterative solve plan for homogeneous [`DynamicSpace`] operators (such as
/// [`crate::MatrixFreeOperator`] stencils and `DynamicMatrix`), normalizing inputs/outputs
/// with `D_x`/`D_b` scales.
pub struct DynamicIterativeSolvePlan<'a, T, X, Y, Op, P>
where
    T: KernelScalar,
{
    op: &'a Op,
    dim: usize,
    scales: &'a ScaleDescriptor<T::Real>,
    precond: &'a P,
    method: KrylovMethod,
    options: IterativeOptions<T::Real>,
    exec: Executor<'a>,
    normalized: NormalizedDynamicLinOp<'a, T, X, Y, Op>,
}

impl<T: KernelScalar, X, Y, Op, P> std::fmt::Debug
    for DynamicIterativeSolvePlan<'_, T, X, Y, Op, P>
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DynamicIterativeSolvePlan")
            .field("dimension", &self.dim)
            .field("method", &self.method)
            .finish_non_exhaustive()
    }
}

impl<'a, T, X, Y, Op, P> DynamicIterativeSolvePlan<'a, T, X, Y, Op, P>
where
    T: KernelScalar,
    X: PhysicalQuantity<T>,
    Y: PhysicalQuantity<T>,
    Op: Operator<DynamicSpace<X>, DynamicSpace<Y>>,
    P: Preconditioner<T>,
{
    /// Validate scales and Krylov options to build a reusable dynamic iterative solve plan.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::SpaceMismatch`] if `scales` are bound to a partitioned space,
    /// [`SolveError::DimensionMismatch`] if `scales` dimensions do not match `dim`, or
    /// [`SolveError::Backend`] if the Krylov options or preconditioner dimensions are invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        op: &'a Op,
        dim: usize,
        scales: &'a ScaleDescriptor<T::Real>,
        precond: &'a P,
        method: KrylovMethod,
        options: IterativeOptions<T::Real>,
        exec: Executor<'a>,
    ) -> Result<Self, SolveError> {
        let normalized = NormalizedDynamicLinOp::new(op, scales, dim, dim)?;
        method
            .prepare(&normalized, precond, options)
            .map_err(SolveError::from)?;
        Ok(Self {
            op,
            dim,
            scales,
            precond,
            method,
            options,
            exec,
            normalized,
        })
    }

    /// Borrow the normalized linear operator used for each Krylov product.
    pub fn normalized_operator(&self) -> &NormalizedDynamicLinOp<'a, T, X, Y, Op> {
        &self.normalized
    }

    /// Aligned scratch memory required by [`Self::solve_into`].
    pub fn scratch_req(&self) -> StackReq {
        let v = StackReq::new_aligned::<T>(self.dim, LANE_ALIGN);
        let y_phys = StackReq::new_aligned::<Y>(self.dim, LANE_ALIGN);
        let solver =
            self.method
                .scratch_req(&self.normalized, self.precond, self.options, self.exec);
        v.and(v)
            .and(solver.or(y_phys.and(self.op.apply_scratch_req(self.exec))))
    }

    /// Solve a homogeneous dynamic system from the initial guess in `sol`.
    ///
    /// # Errors
    ///
    /// Returns [`IterativeSolveError::InsufficientScratch`] if `stack` is too small,
    /// [`IterativeSolveError::NotConverged`] if the Krylov solver does not converge, or
    /// [`IterativeSolveError::Solve`] if vector lengths do not match, execution is cancelled,
    /// scaling or operator evaluation fails, or the physical residual check fails.
    pub fn solve_into(
        &self,
        rhs: VectorView<'_, Y>,
        mut sol: VectorViewMut<'_, X>,
        stack: &mut MemStack,
    ) -> Result<SolveReport<T::Real>, IterativeSolveError<T::Real>> {
        let n = self.dim;
        if rhs.len() != n {
            return Err(SolveError::DimensionMismatch {
                operand: "rhs",
                expected: (n, 1),
                actual: (rhs.len(), 1),
            }
            .into());
        }
        if sol.len() != n {
            return Err(SolveError::DimensionMismatch {
                operand: "solution",
                expected: (n, 1),
                actual: (sol.len(), 1),
            }
            .into());
        }
        self.exec.check_cancelled().map_err(SolveError::from)?;
        let plan = self
            .method
            .prepare(&self.normalized, self.precond, self.options)
            .map_err(SolveError::from)?;
        let required = self.scratch_req();
        if !stack.can_hold(required) {
            return Err(IterativeSolveError::InsufficientScratch {
                required_bytes: required.size_bytes(),
                available_bytes: stack.len_bytes(),
            });
        }
        let (mut b_hat, stack) =
            stack.make_aligned_with::<T>(n, LANE_ALIGN, |i| rhs[i].into_field());
        let (mut x_hat, stack) =
            stack.make_aligned_with::<T>(n, LANE_ALIGN, |i| sol[i].into_field());
        for (dst, &db) in b_hat.iter_mut().zip(self.scales.d_b()) {
            *dst = checked_div_scale(*dst, db)?;
        }
        for (dst, &dx) in x_hat.iter_mut().zip(self.scales.d_x()) {
            *dst = checked_div_scale(*dst, dx)?;
        }

        let outcome = plan
            .solve_in_place(
                VectorView::from_slice(&b_hat),
                VectorViewMut::from_slice(&mut x_hat),
                self.exec,
                &mut *stack,
            )
            .map_err(SolveError::from)?;

        let diagnostics = (|| -> Result<_, IterativeSolveError<T::Real>> {
            self.scales.unscale_solution_in_place(&mut x_hat)?;
            if !outcome.is_converged() {
                for (i, &v) in x_hat.iter().enumerate() {
                    sol[i] = X::from_field(v);
                }
            }
            let x_phys = <X as thaum::ScalarStorage<T>>::from_scalars(&x_hat);
            let (mut y_phys, stack) =
                stack.make_aligned_with::<Y>(n, LANE_ALIGN, |_| Y::from_field(T::ZERO));
            self.op
                .apply_into(
                    VectorView::from_slice(x_phys),
                    VectorViewMut::from_slice(&mut y_phys),
                    self.exec,
                    stack,
                )
                .map_err(|error| {
                    SolveError::from(gemmstone_core::SolveError::Operator(
                        error.to_string().into_boxed_str(),
                    ))
                })?;

            let mut max_abs = T::Real::ZERO;
            let mut l2_phys = Scaled::new(T::Real::ZERO);
            let mut norm_r = Scaled::new(T::Real::ZERO);
            let mut norm_ax = Scaled::new(T::Real::ZERO);
            let mut norm_b = Scaled::new(T::Real::ZERO);
            for i in 0..n {
                let ax = y_phys[i].into_field();
                let b = rhs[i].into_field();
                if !ax.is_finite() {
                    return Err(SolveError::NonFinite.into());
                }
                let db = Scaled::new(self.scales.d_b()[i]);
                norm_ax = norm_ax.hypot(Scaled::new(ax.abs()).quotient(db));
                norm_b = norm_b.hypot(Scaled::new(b.abs()).quotient(db));
                let mut r = ProductAccumulator::new();
                r.add_term(ax);
                r.sub_term(b);
                let r_abs = r.abs_total();
                let mag = r_abs.rounded();
                if mag.is_nan() || max_abs.is_nan() {
                    max_abs = T::Real::NAN;
                } else if mag > max_abs {
                    max_abs = mag;
                }
                l2_phys = l2_phys.hypot(r_abs);
                norm_r = norm_r.hypot(r_abs.quotient(db));
            }
            let slack = Scaled::new(T::Real::ONE + T::Real::from_f64(64.0) * T::Real::EPSILON);
            if outcome.is_converged()
                && norm_r.abs_greater_than(Scaled::new(self.options.atol).product(slack))
                && norm_r.abs_greater_than(
                    norm_b
                        .product(Scaled::new(self.options.rtol))
                        .product(slack),
                )
            {
                return Err(SolveError::Inaccurate.into());
            }
            if outcome.is_converged() {
                for (i, &v) in x_hat.iter().enumerate() {
                    sol[i] = X::from_field(v);
                }
            }
            let normalized_res = normalized_residual(norm_r, norm_b);
            let ratio = if norm_r.is_zero() {
                T::Real::ZERO
            } else {
                norm_r.ratio(norm_ax.plus(norm_b))
            };
            Ok(SolveReport {
                physical_residuals: vec![BlockResidual {
                    name: "dynamic",
                    kind_name: Y::KIND_NAME,
                    max_abs_si: max_abs,
                    l2_si: l2_phys.rounded(),
                }],
                normalized_residual: Some(normalized_res),
                error: ErrorMeasure::RelativeResidual {
                    norm: ResidualNorm::L2,
                    value: ratio,
                },
                condition_estimate: None,
                #[cfg(feature = "sparse")]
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
                    #[cfg(feature = "sparse")]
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
}

/// One-shot convenience wrapper around [`DynamicIterativeSolvePlan`].
///
/// # Errors
///
/// Returns [`IterativeSolveError::InsufficientScratch`] if `stack` is too small,
/// [`IterativeSolveError::NotConverged`] if the Krylov solver does not converge, or
/// [`IterativeSolveError::Solve`] if plan setup, dimensions, scaling, execution, or accuracy
/// checks fail.
#[allow(clippy::too_many_arguments)]
pub fn solve_dynamic_iterative<T, X, Y, Op, P>(
    op: &Op,
    scales: &ScaleDescriptor<T::Real>,
    precond: &P,
    rhs: VectorView<'_, Y>,
    sol: VectorViewMut<'_, X>,
    method: KrylovMethod,
    options: IterativeOptions<T::Real>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<SolveReport<T::Real>, IterativeSolveError<T::Real>>
where
    T: KernelScalar,
    X: PhysicalQuantity<T>,
    Y: PhysicalQuantity<T>,
    Op: Operator<DynamicSpace<X>, DynamicSpace<Y>>,
    P: Preconditioner<T>,
{
    DynamicIterativeSolvePlan::new(op, rhs.len(), scales, precond, method, options, exec)?
        .solve_into(rhs, sol, stack)
}
