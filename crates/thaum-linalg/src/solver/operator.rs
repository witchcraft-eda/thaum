use super::*;

/// Build a zero-diagonal-safe [`JacobiPreconditioner`] in normalized `D_b⁻¹ A D_x`
/// coordinates for a square [`TypedCompressedMat`] (substituting `fallback_diag` wherever
/// a diagonal entry is absent or zero, such as MNA voltage-source/inductor rows).
///
/// # Errors
///
/// Returns [`SolveError::NonSquare`] if `mat` is not square, [`SolveError::SpaceMismatch`] or
/// [`SolveError::DimensionMismatch`] if `scales` do not match, [`SolveError::OutOfRange`] or
/// [`SolveError::NonFinite`] if diagonal rescaling fails, or [`SolveError::Backend`] if
/// constructing the Jacobi preconditioner fails.
#[cfg(feature = "sparse")]
pub fn normalized_jacobi_preconditioner<T: KernelScalar, I: SparseIndex>(
    mat: &TypedCompressedMat<T, I>,
    scales: &ScaleDescriptor<T::Real>,
    fallback_diag: T,
) -> Result<JacobiPreconditioner<T>, SolveError> {
    let n = mat.domain().dim();
    if n != mat.codomain().dim() {
        return Err(SolveError::NonSquare {
            rows: mat.codomain().dim(),
            cols: mat.domain().dim(),
        });
    }
    scales.check_spaces(mat.domain(), mat.codomain())?;
    let raw = mat.raw();
    let d_x = scales.d_x();
    let d_b = scales.d_b();
    let mut diag = vec![T::ZERO; n];
    for (lane, slot) in diag.iter_mut().enumerate().take(n) {
        let (idx, vals) = raw.lane(lane);
        let key = I::try_from_usize(lane).ok_or(SolveError::OutOfRange)?;
        if let Ok(pos) = idx.binary_search(&key) {
            *slot = rescale_checked(vals[pos], d_x[lane], d_b[lane])?;
        }
    }
    JacobiPreconditioner::from_diagonal_with_fallback(&diag, fallback_diag)
        .map_err(SolveError::from)
}

/// Bridge adapting any dynamic homogeneous `thaum::Operator<DynamicSpace<X>, DynamicSpace<Y>>`
/// (e.g., matrix-free PDE stencils) plus `D_x` / `D_b` scales into `gemmstone::sparse::LinOp<T>`.
#[derive(Debug)]
pub struct NormalizedDynamicLinOp<'a, T, X, Y, Op>
where
    T: KernelScalar,
{
    op: &'a Op,
    common: T::Real,
    scales: &'a ScaleDescriptor<T::Real>,
    nrows: usize,
    ncols: usize,
    marker: PhantomData<fn(X) -> Y>,
}

impl<'a, T, X, Y, Op> NormalizedDynamicLinOp<'a, T, X, Y, Op>
where
    T: KernelScalar,
    X: PhysicalQuantity<T>,
    Y: PhysicalQuantity<T>,
    Op: Operator<DynamicSpace<X>, DynamicSpace<Y>>,
{
    /// Wrap a dynamic homogeneous operator with unbound `D_x` and `D_b` scales.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::SpaceMismatch`] if `scales` are bound to a partitioned space, or
    /// [`SolveError::DimensionMismatch`] if `scales` dimensions do not match `(nrows, ncols)`.
    pub fn new(
        op: &'a Op,
        scales: &'a ScaleDescriptor<T::Real>,
        nrows: usize,
        ncols: usize,
    ) -> Result<Self, SolveError> {
        scales.check_unbound()?;
        if scales.d_x().len() != ncols || scales.d_b().len() != nrows {
            return Err(SolveError::DimensionMismatch {
                operand: "scales",
                expected: (nrows, ncols),
                actual: (scales.d_b().len(), scales.d_x().len()),
            });
        }
        Ok(Self {
            op,
            common: scales.common_scale(),
            scales,
            nrows,
            ncols,
            marker: PhantomData,
        })
    }
}

impl<T, X, Y, Op> LinOp<T> for NormalizedDynamicLinOp<'_, T, X, Y, Op>
where
    T: KernelScalar,
    X: PhysicalQuantity<T>,
    Y: PhysicalQuantity<T>,
    Op: Operator<DynamicSpace<X>, DynamicSpace<Y>>,
{
    #[inline]
    fn nrows(&self) -> usize {
        self.nrows
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.ncols
    }

    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        let x_req = StackReq::new_aligned::<X>(self.ncols, LANE_ALIGN);
        let y_req = StackReq::new_aligned::<Y>(self.nrows, LANE_ALIGN);
        x_req.and(y_req).and(self.op.apply_scratch_req(exec))
    }

    fn apply(
        &self,
        x_hat: VectorView<'_, T>,
        mut y_hat: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), gemmstone_core::SolveError> {
        exec.check_cancelled()?;
        if x_hat.len() != self.ncols {
            return Err(gemmstone_core::SolveError::DimensionMismatch {
                expected: (self.ncols, 1),
                actual: (x_hat.len(), 1),
            });
        }
        if y_hat.len() != self.nrows {
            return Err(gemmstone_core::SolveError::DimensionMismatch {
                expected: (self.nrows, 1),
                actual: (y_hat.len(), 1),
            });
        }
        let d_x = self.scales.d_x();
        let d_b = self.scales.d_b();
        let (mut x_phys, stack) =
            stack.make_aligned_with::<X>(self.ncols, LANE_ALIGN, |_| X::from_field(T::ZERO));
        for j in 0..self.ncols {
            x_phys[j] = X::from_field(rescale_checked(x_hat[j], d_x[j], self.common).map_err(
                |error| gemmstone_core::SolveError::Operator(error.to_string().into_boxed_str()),
            )?);
        }
        let (mut y_phys, stack) =
            stack.make_aligned_with::<Y>(self.nrows, LANE_ALIGN, |_| Y::from_field(T::ZERO));

        self.op
            .apply_into(
                VectorView::from_slice(&x_phys),
                VectorViewMut::from_slice(&mut y_phys),
                exec,
                stack,
            )
            .map_err(|error| {
                gemmstone_core::SolveError::Operator(error.to_string().into_boxed_str())
            })?;

        for i in 0..self.nrows {
            let scaled =
                rescale_checked(y_phys[i].into_field(), self.common, d_b[i]).map_err(|error| {
                    gemmstone_core::SolveError::Operator(error.to_string().into_boxed_str())
                })?;
            let term = KernelScalar::mul_fast(alpha, scaled);
            if accum == Accum::Add {
                y_hat[i] += term;
            } else {
                y_hat[i] = term;
            }
        }
        Ok(())
    }
}

/// Bridge adapting a [`Partitioned`] operator (`TypedCompressedMat` or custom partitioned operator)
/// plus `D_x` / `D_b` scales into `gemmstone::sparse::LinOp<T>`.
#[derive(Debug)]
pub struct NormalizedPartitionedLinOp<'a, T: KernelScalar, Op> {
    op: &'a Op,
    domain: &'a PartitionedSpace<T>,
    codomain: &'a PartitionedSpace<T>,
    common: T::Real,
    scales: &'a ScaleDescriptor<T::Real>,
}

impl<'a, T: KernelScalar, Op: Operator<Partitioned<T>, Partitioned<T>>>
    NormalizedPartitionedLinOp<'a, T, Op>
{
    /// Wrap a partitioned operator with `D_x` and `D_b` scales validated against `domain` and `codomain`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::SpaceMismatch`] or [`SolveError::DimensionMismatch`] if `scales` do
    /// not match `domain` and `codomain`.
    pub fn new(
        op: &'a Op,
        domain: &'a PartitionedSpace<T>,
        codomain: &'a PartitionedSpace<T>,
        scales: &'a ScaleDescriptor<T::Real>,
    ) -> Result<Self, SolveError> {
        scales.check_spaces(domain, codomain)?;
        Ok(Self {
            op,
            domain,
            codomain,
            common: scales.common_scale(),
            scales,
        })
    }
}

impl<T: KernelScalar, Op: Operator<Partitioned<T>, Partitioned<T>>> LinOp<T>
    for NormalizedPartitionedLinOp<'_, T, Op>
{
    #[inline]
    fn nrows(&self) -> usize {
        self.codomain.dim()
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.domain.dim()
    }

    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        let x_req = StackReq::new_aligned::<T>(self.domain.dim(), LANE_ALIGN);
        let y_req = StackReq::new_aligned::<T>(self.codomain.dim(), LANE_ALIGN);
        x_req.and(y_req).and(self.op.apply_scratch_req(exec))
    }

    fn apply(
        &self,
        x_hat: VectorView<'_, T>,
        mut y_hat: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), gemmstone_core::SolveError> {
        exec.check_cancelled()?;
        let ncols = self.domain.dim();
        let nrows = self.codomain.dim();
        if x_hat.len() != ncols {
            return Err(gemmstone_core::SolveError::DimensionMismatch {
                expected: (ncols, 1),
                actual: (x_hat.len(), 1),
            });
        }
        if y_hat.len() != nrows {
            return Err(gemmstone_core::SolveError::DimensionMismatch {
                expected: (nrows, 1),
                actual: (y_hat.len(), 1),
            });
        }
        let d_x = self.scales.d_x();
        let d_b = self.scales.d_b();
        let (mut x, stack) = stack.make_aligned_with::<T>(ncols, LANE_ALIGN, |j| x_hat[j]);
        let (mut y, stack) = stack.make_aligned_with::<T>(nrows, LANE_ALIGN, |_| T::ZERO);
        let x_view = self.domain.borrow(&x).map_err(|error| {
            gemmstone_core::SolveError::Operator(error.to_string().into_boxed_str())
        })?;
        let y_view = self.codomain.borrow_mut(&mut y).map_err(|error| {
            gemmstone_core::SolveError::Operator(error.to_string().into_boxed_str())
        })?;
        let normalized = self
            .op
            .apply_normalized_into(x_view, y_view, self.scales)
            .map_err(|error| {
                gemmstone_core::SolveError::Operator(error.to_string().into_boxed_str())
            })?;
        if !normalized {
            for j in 0..ncols {
                x[j] = rescale_checked(x[j], d_x[j], self.common).map_err(|error| {
                    gemmstone_core::SolveError::Operator(error.to_string().into_boxed_str())
                })?;
            }
            let x_view = self.domain.borrow(&x).map_err(|error| {
                gemmstone_core::SolveError::Operator(error.to_string().into_boxed_str())
            })?;
            let y_view = self.codomain.borrow_mut(&mut y).map_err(|error| {
                gemmstone_core::SolveError::Operator(error.to_string().into_boxed_str())
            })?;
            self.op
                .apply_into(x_view, y_view, exec, stack)
                .map_err(|error| {
                    gemmstone_core::SolveError::Operator(error.to_string().into_boxed_str())
                })?;
            for i in 0..nrows {
                y[i] = rescale_checked(y[i], self.common, d_b[i]).map_err(|error| {
                    gemmstone_core::SolveError::Operator(error.to_string().into_boxed_str())
                })?;
            }
        }

        for i in 0..nrows {
            let scaled = y[i];
            let term = KernelScalar::mul_fast(alpha, scaled);
            if accum == Accum::Add {
                y_hat[i] += term;
            } else {
                y_hat[i] = term;
            }
        }
        Ok(())
    }
}
