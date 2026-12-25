use super::*;

/// Positive scales for the unknowns and right-hand side of a mixed-unit system.
///
/// The diagonal matrices `D_x` and `D_b` transform `A x = b` into the normalized
/// system `A_hat x_hat = b_hat`.
///
/// - Matrix `A_hat = D_b⁻¹ A D_x`
/// - Unknowns `x_hat = D_x⁻¹ x`
/// - Right-hand side `b_hat = D_b⁻¹ b`
///
/// Storing canonical SI magnitudes guarantees that changing display units (e.g., `mV` vs `V`,
/// `uA` vs `A`) produces identical normalized systems and reports.
#[derive(Clone, Debug, PartialEq)]
pub struct ScaleDescriptor<R: KernelReal> {
    spaces: Option<(u64, u64)>,
    d_x: Vec<R>,
    d_b: Vec<R>,
}

#[inline]
pub(crate) fn checked_div_scale<T: KernelScalar>(
    value: T,
    divisor: T::Real,
) -> Result<T, SolveError> {
    gemmstone_core::checked_div_scale(value, divisor).map_err(SolveError::from)
}

#[inline]
pub(crate) fn checked_mul_scale<T: KernelScalar>(
    value: T,
    factor: T::Real,
) -> Result<T, SolveError> {
    gemmstone_core::checked_mul_scale(value, factor).map_err(SolveError::from)
}

#[inline]
pub(crate) fn rescale_checked<T: KernelScalar>(
    value: T,
    factor: T::Real,
    divisor: T::Real,
) -> Result<T, SolveError> {
    gemmstone_core::rescale_field(value, factor, divisor).map_err(SolveError::from)
}

impl<R: KernelReal> ScaleDescriptor<R> {
    /// Unit scaling (`D_x = I`, `D_b = I`).
    pub fn uniform(dim_x: usize, dim_b: usize) -> Self {
        Self {
            spaces: None,
            d_x: vec![R::ONE; dim_x],
            d_b: vec![R::ONE; dim_b],
        }
    }

    /// Construct scales directly from validated positive canonical-SI slices.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidScale`] if any entry in `d_x` or `d_b` is non-finite or
    /// non-positive.
    pub fn from_raw(d_x: Vec<R>, d_b: Vec<R>) -> Result<Self, SolveError> {
        for (axis, values) in [("domain", &d_x), ("codomain", &d_b)] {
            if let Some(index) = values.iter().position(|&s| !s.is_finite() || s <= R::ZERO) {
                return Err(SolveError::InvalidScale { axis, index });
            }
        }
        Ok(Self {
            spaces: None,
            d_x,
            d_b,
        })
    }

    /// Construct congruence scales (`d_b[i] = reference_product / d_x[i]`) that preserve
    /// symmetry/Hermiticity of `A_hat = D_b⁻¹ A D_x = (1 / reference_product) D_x A D_x`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidScale`] if `reference_product`, any `d_x` entry, or any
    /// derived `d_b` entry is non-finite or non-positive.
    pub fn congruence_from_domain(d_x: Vec<R>, reference_product: R) -> Result<Self, SolveError> {
        if !reference_product.is_finite() || reference_product <= R::ZERO {
            return Err(SolveError::InvalidScale {
                axis: "congruence",
                index: 0,
            });
        }
        let mut d_b = Vec::with_capacity(d_x.len());
        for (index, &dx) in d_x.iter().enumerate() {
            if !dx.is_finite() || dx <= R::ZERO {
                return Err(SolveError::InvalidScale {
                    axis: "domain",
                    index,
                });
            }
            let db = reference_product / dx;
            if !db.is_finite() || db <= R::ZERO {
                return Err(SolveError::InvalidScale {
                    axis: "codomain",
                    index,
                });
            }
            d_b.push(db);
        }
        Ok(Self {
            spaces: None,
            d_x,
            d_b,
        })
    }

    /// Verify that `d_x[i] * d_b[i]` is constant across all coordinates so diagonal scaling
    /// `D_b⁻¹ A D_x` acts as a symmetric congruence transform `c⁻¹ D_x A D_x`.
    #[cfg(feature = "sparse")]
    pub(crate) fn check_congruence(&self) -> Result<(), SolveError> {
        if self.d_x.len() != self.d_b.len() {
            return Err(SolveError::NonSquare {
                rows: self.d_b.len(),
                cols: self.d_x.len(),
            });
        }
        if self.d_x.is_empty() {
            return Ok(());
        }
        let p0 = Scaled::new(self.d_x[0]).product(Scaled::new(self.d_b[0]));
        let tol = R::from_f64(64.0) * R::EPSILON;
        for (index, (&dx, &db)) in self.d_x.iter().zip(&self.d_b).enumerate().skip(1) {
            let pi = Scaled::new(dx).product(Scaled::new(db));
            let rel = pi.quotient(p0).rounded() - R::ONE;
            if !rel.is_finite() || rel.abs() > tol {
                return Err(SolveError::InvalidScale {
                    axis: "congruence",
                    index,
                });
            }
        }
        Ok(())
    }

    pub(super) fn check_spaces<T: KernelScalar<Real = R>>(
        &self,
        domain: &PartitionedSpace<T>,
        codomain: &PartitionedSpace<T>,
    ) -> Result<(), SolveError> {
        if self
            .spaces
            .is_some_and(|ids| ids != (domain.id(), codomain.id()))
        {
            return Err(SolveError::SpaceMismatch);
        }
        if self.d_x.len() != domain.dim() || self.d_b.len() != codomain.dim() {
            return Err(SolveError::DimensionMismatch {
                operand: "scales",
                expected: (codomain.dim(), domain.dim()),
                actual: (self.d_b.len(), self.d_x.len()),
            });
        }
        Ok(())
    }

    pub(super) fn check_unbound(&self) -> Result<(), SolveError> {
        if self.spaces.is_some() {
            return Err(SolveError::SpaceMismatch);
        }
        Ok(())
    }

    /// Start building per-block physical scales for a heterogeneous `PartitionedSpace` pair.
    pub fn builder<'a, T: KernelScalar<Real = R>>(
        domain: &'a PartitionedSpace<T>,
        codomain: &'a PartitionedSpace<T>,
    ) -> ScaleDescriptorBuilder<'a, T> {
        ScaleDescriptorBuilder {
            domain,
            codomain,
            d_x: vec![R::ONE; domain.dim()],
            d_b: vec![R::ONE; codomain.dim()],
        }
    }

    /// Canonical-SI domain reference scales `D_x`.
    #[inline]
    pub fn d_x(&self) -> &[R] {
        &self.d_x
    }

    /// Canonical-SI codomain reference scales `D_b`.
    #[inline]
    pub fn d_b(&self) -> &[R] {
        &self.d_b
    }

    // A linear operator is unchanged by dividing both diagonal scales by
    // the same constant. Remove a common magnitude before applying it so a
    // tiny (or huge) physical intermediate does not erase the result.
    pub(super) fn common_scale(&self) -> R {
        let mut min = R::MAX;
        let mut max = R::ZERO;
        for &s in self.d_x.iter().chain(&self.d_b) {
            min = min.min(s);
            max = max.max(s);
        }
        if max == R::ZERO {
            R::ONE
        } else {
            R::ONE.max(min).min(max)
        }
    }

    /// Normalize RHS: `b_hat[i] = b[i] / d_b[i]`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs` or `out` length does not match `d_b`,
    /// or [`SolveError::NonFinite`] or [`SolveError::OutOfRange`] if scaling fails.
    pub fn scale_rhs<T: KernelScalar<Real = R>>(
        &self,
        rhs: &[T],
        out: &mut [T],
    ) -> Result<(), SolveError> {
        if rhs.len() != self.d_b.len() || out.len() != self.d_b.len() {
            return Err(SolveError::DimensionMismatch {
                operand: "RHS and output lengths",
                expected: (self.d_b.len(), self.d_b.len()),
                actual: (rhs.len(), out.len()),
            });
        }
        for ((&b, &db), dst) in rhs.iter().zip(&self.d_b).zip(out.iter_mut()) {
            *dst = checked_div_scale(b, db)?;
        }
        Ok(())
    }

    /// Scale initial guess into normalized coordinates: `x_hat[j] = x[j] / d_x[j]`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `x` or `out` length does not match `d_x`,
    /// or [`SolveError::NonFinite`] or [`SolveError::OutOfRange`] if scaling fails.
    pub fn scale_solution<T: KernelScalar<Real = R>>(
        &self,
        x: &[T],
        out: &mut [T],
    ) -> Result<(), SolveError> {
        if x.len() != self.d_x.len() || out.len() != self.d_x.len() {
            return Err(SolveError::DimensionMismatch {
                operand: "input and output lengths",
                expected: (self.d_x.len(), self.d_x.len()),
                actual: (x.len(), out.len()),
            });
        }
        for ((&val, &dx), dst) in x.iter().zip(&self.d_x).zip(out.iter_mut()) {
            *dst = checked_div_scale(val, dx)?;
        }
        Ok(())
    }

    /// Rescale normalized solution back into canonical SI physical coordinates: `x[j] = d_x[j] * x_hat[j]`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `x_hat` or `out` length does not match `d_x`,
    /// or [`SolveError::NonFinite`] or [`SolveError::OutOfRange`] if rescaling fails.
    pub fn unscale_solution<T: KernelScalar<Real = R>>(
        &self,
        x_hat: &[T],
        out: &mut [T],
    ) -> Result<(), SolveError> {
        if x_hat.len() != self.d_x.len() || out.len() != self.d_x.len() {
            return Err(SolveError::DimensionMismatch {
                operand: "input and output lengths",
                expected: (self.d_x.len(), self.d_x.len()),
                actual: (x_hat.len(), out.len()),
            });
        }
        for ((&xh, &dx), dst) in x_hat.iter().zip(&self.d_x).zip(out.iter_mut()) {
            *dst = checked_mul_scale(xh, dx)?;
        }
        Ok(())
    }

    // Convert a private work buffer before publishing the solution to the caller.
    pub(crate) fn unscale_solution_in_place<T: KernelScalar<Real = R>>(
        &self,
        work: &mut [T],
    ) -> Result<(), SolveError> {
        debug_assert_eq!(work.len(), self.d_x.len());
        for (x, &dx) in work.iter_mut().zip(&self.d_x) {
            *x = checked_mul_scale(*x, dx)?;
        }
        Ok(())
    }

    /// Normalize a compressed sparse matrix into caller-provided `dst_values`
    /// (`A_hat[i, j] = A[i, j] * d_x[j] / d_b[i]`) with **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `dst_values.len()` does not equal `src.nnz()`
    /// or matrix dimensions do not match the scales, or [`SolveError::NonFinite`] or
    /// [`SolveError::OutOfRange`] if rescaling any entry fails.
    #[cfg(feature = "sparse")]
    pub fn normalize_compressed<T: KernelScalar<Real = R>, I: SparseIndex>(
        &self,
        src: CompressedView<'_, T, I>,
        dst_values: &mut [T],
    ) -> Result<(), SolveError> {
        if dst_values.len() != src.nnz() {
            return Err(SolveError::DimensionMismatch {
                operand: "nonzero entries",
                expected: (src.nnz(), 1),
                actual: (dst_values.len(), 1),
            });
        }
        if src.nrows() != self.d_b.len() || src.ncols() != self.d_x.len() {
            return Err(SolveError::DimensionMismatch {
                operand: "scales",
                expected: (src.nrows(), src.ncols()),
                actual: (self.d_b.len(), self.d_x.len()),
            });
        }
        match src.major() {
            gemmstone::sparse::Major::Col => {
                let ptrs = src.ptrs();
                let indices = src.indices();
                let vals = src.values();
                for col in 0..src.ncols() {
                    let dx = self.d_x[col];
                    let start = ptrs[col].to_usize();
                    let end = ptrs[col + 1].to_usize();
                    for pos in start..end {
                        let row = indices[pos].to_usize();
                        dst_values[pos] = rescale_checked(vals[pos], dx, self.d_b[row])?;
                    }
                }
            }
            gemmstone::sparse::Major::Row => {
                let ptrs = src.ptrs();
                let indices = src.indices();
                let vals = src.values();
                for row in 0..src.nrows() {
                    let db = self.d_b[row];
                    let start = ptrs[row].to_usize();
                    let end = ptrs[row + 1].to_usize();
                    for pos in start..end {
                        let col = indices[pos].to_usize();
                        dst_values[pos] = rescale_checked(vals[pos], self.d_x[col], db)?;
                    }
                }
            }
        }
        Ok(())
    }
}

// A real scale is a positive reference. Complex references carry a phase,
// which drops out of diagonal scaling.
fn reference_scale<T: KernelScalar>(value: T) -> Result<T::Real, OperatorError> {
    let magnitude = if std::any::TypeId::of::<T>() == std::any::TypeId::of::<T::Real>() {
        value.real()
    } else {
        value.abs()
    };
    if !value.is_finite() || !magnitude.is_finite() || magnitude <= T::Real::ZERO {
        return Err(OperatorError::InvalidScale);
    }
    Ok(magnitude)
}

/// Typed per-block builder for [`ScaleDescriptor`].
/// Real references must be positive. Complex references use their nonzero magnitude.
#[derive(Debug)]
pub struct ScaleDescriptorBuilder<'a, T: KernelScalar> {
    domain: &'a PartitionedSpace<T>,
    codomain: &'a PartitionedSpace<T>,
    d_x: Vec<T::Real>,
    d_b: Vec<T::Real>,
}

impl<'a, T: KernelScalar> ScaleDescriptorBuilder<'a, T> {
    /// Set the positive physical scale `D_x` for every entry in domain block `block`.
    ///
    /// # Errors
    ///
    /// Returns [`OperatorError::SpaceMismatch`] or [`OperatorError::IndexOutOfBounds`] if `block`
    /// is not valid for the domain space, or [`OperatorError::InvalidScale`] if `reference` is
    /// non-finite or non-positive.
    pub fn domain_scale<Q: PhysicalQuantity<T>>(
        mut self,
        block: &BlockId<Q>,
        reference: Q,
    ) -> Result<Self, OperatorError> {
        self.domain.validate_block(block)?;
        let mag = reference_scale(reference.into_field())?;
        for s in &mut self.d_x[block.range()] {
            *s = mag;
        }
        Ok(self)
    }

    /// Set the positive physical scale `D_b` for every entry in codomain block `block`.
    ///
    /// # Errors
    ///
    /// Returns [`OperatorError::SpaceMismatch`] or [`OperatorError::IndexOutOfBounds`] if `block`
    /// is not valid for the codomain space, or [`OperatorError::InvalidScale`] if `reference` is
    /// non-finite or non-positive.
    pub fn codomain_scale<Q: PhysicalQuantity<T>>(
        mut self,
        block: &BlockId<Q>,
        reference: Q,
    ) -> Result<Self, OperatorError> {
        self.codomain.validate_block(block)?;
        let mag = reference_scale(reference.into_field())?;
        for s in &mut self.d_b[block.range()] {
            *s = mag;
        }
        Ok(self)
    }

    /// Validate all scales and build a [`ScaleDescriptor`] bound to the domain and codomain spaces.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidScale`] if any scale entry is non-finite or non-positive.
    pub fn build(self) -> Result<ScaleDescriptor<T::Real>, SolveError> {
        let mut scales = ScaleDescriptor::from_raw(self.d_x, self.d_b)?;
        scales.spaces = Some((self.domain.id(), self.codomain.id()));
        Ok(scales)
    }
}
