//! Typed Schur (Kron) condensation eliminating interior DOFs onto an ordered port set.
use super::*;
use gemmstone::sparse::{KronRef, KronWorkspace};
use gemmstone_core::MatrixView;
use thaum_arrays::DynamicMatrix;

/// Reusable Kron / Schur-complement condensation workspace for a CSC [`TypedCompressedMat`].
pub struct TypedKronWorkspace<T: KernelScalar, I: SparseIndex = usize> {
    domain: PartitionedSpace<T>,
    codomain: PartitionedSpace<T>,
    ports: Vec<usize>,
    inner: KronWorkspace<T, I>,
}

/// Borrowed completed Schur complement `S = A_pp - A_pi A_ii⁻¹ A_ip` and interior factors.
pub struct TypedKronRef<'a, T: KernelScalar, I: SparseIndex = usize> {
    domain: &'a PartitionedSpace<T>,
    codomain: &'a PartitionedSpace<T>,
    ports: &'a [usize],
    inner: KronRef<'a, T, I>,
}

impl<T: KernelScalar, I: SparseIndex> std::fmt::Debug for TypedKronWorkspace<T, I> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TypedKronWorkspace")
            .field("dimension", &self.domain.dim())
            .field("ports", &self.ports.len())
            .finish_non_exhaustive()
    }
}

impl<T: KernelScalar, I: SparseIndex> TypedKronWorkspace<T, I> {
    /// Analyze a square CSC matrix pattern and partition it into `ports` and interior nodes.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `mat` is not square, or [`SolveError::Backend`] if
    /// `ports` are invalid or symbolic analysis fails.
    pub fn analyze(mat: &TypedCompressedMat<T, I>, ports: &[usize]) -> Result<Self, SolveError> {
        let (rows, cols) = (mat.codomain().dim(), mat.domain().dim());
        if rows != cols {
            return Err(SolveError::NonSquare { rows, cols });
        }
        let inner = KronWorkspace::analyze(mat.pattern(), ports)?;
        Ok(Self {
            domain: mat.domain().clone(),
            codomain: mat.codomain().clone(),
            ports: ports.to_vec(),
            inner,
        })
    }

    /// Analyze using every coordinate of a single typed port [`BlockId`] as the retained ports.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Operator`] if `port_block` does not belong to `mat`'s domain,
    /// [`SolveError::NonSquare`] if `mat` is not square, or [`SolveError::Backend`] if symbolic
    /// analysis fails.
    pub fn analyze_block<Q: PhysicalQuantity<T>>(
        mat: &TypedCompressedMat<T, I>,
        port_block: &BlockId<Q>,
    ) -> Result<Self, SolveError> {
        mat.domain().validate_block(port_block)?;
        let ports: Vec<usize> = port_block.range().collect();
        Self::analyze(mat, &ports)
    }

    /// Global indices of the retained port coordinates in condensation order.
    #[inline]
    pub fn ports(&self) -> &[usize] {
        &self.ports
    }

    /// Factor the interior block and form the dense Schur complement `A_pp - A_pi A_ii⁻¹ A_ip`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::SpaceMismatch`] if `mat` belongs to different spaces, or
    /// [`SolveError::Backend`] if the sparsity pattern does not match or interior factorization fails.
    pub fn condense<'a>(
        &'a mut self,
        mat: &'a TypedCompressedMat<T, I>,
    ) -> Result<TypedKronRef<'a, T, I>, SolveError> {
        if mat.domain().id() != self.domain.id() || mat.codomain().id() != self.codomain.id() {
            return Err(SolveError::SpaceMismatch);
        }
        let inner = self.inner.condense(mat.raw())?;
        Ok(TypedKronRef {
            domain: &self.domain,
            codomain: &self.codomain,
            ports: &self.ports,
            inner,
        })
    }
}

impl<T: KernelScalar, I: SparseIndex> TypedKronRef<'_, T, I> {
    /// Raw canonical-SI dense Schur complement matrix (`p × p`, port order).
    #[inline]
    pub fn schur_si(&self) -> MatrixView<'_, T> {
        self.inner.schur()
    }

    /// Materialize the reduced `p × p` port matrix as a typed [`DynamicMatrix<Q>`], verifying
    /// that `Q * domain[port_col] == codomain[port_row]` for every port pair.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Operator`] if any port index is out of bounds or `Q` is dimensionally
    /// incompatible with a port pair, or [`SolveError::Backend`] if matrix allocation fails.
    pub fn schur_typed<Q: PhysicalQuantity<T>>(&self) -> Result<DynamicMatrix<Q>, SolveError> {
        for &row in self.ports {
            let row_block =
                self.codomain
                    .block_of_index(row)
                    .ok_or(OperatorError::IndexOutOfBounds {
                        index: row,
                        len: self.codomain.dim(),
                    })?;
            for &col in self.ports {
                let col_block =
                    self.domain
                        .block_of_index(col)
                        .ok_or(OperatorError::IndexOutOfBounds {
                            index: col,
                            len: self.domain.dim(),
                        })?;
                if Q::KIND.product(col_block.kind) != Some(row_block.kind) {
                    return Err(OperatorError::DimensionMismatch {
                        row_kind: row_block.kind_name,
                        col_kind: col_block.kind_name,
                        stamp_kind: Q::KIND_NAME,
                    }
                    .into());
                }
            }
        }
        let s = self.inner.schur();
        DynamicMatrix::try_from_fn(s.nrows(), s.ncols(), |r, c| Q::from_field(s[(r, c)]))
            .map_err(|e| SolveError::Backend(e.into()))
    }

    /// Reduce a full partitioned load vector to `b_p - A_pi A_ii⁻¹ b_i` in canonical SI port order.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::SpaceMismatch`] if `rhs` belongs to another codomain space, or
    /// [`SolveError::Backend`] if `out` length does not match the port count or reduction fails.
    pub fn reduce_rhs(
        &mut self,
        rhs: PartitionedVectorView<'_, T>,
        out: &mut [T],
    ) -> Result<(), SolveError> {
        if rhs.space().id() != self.codomain.id() {
            return Err(SolveError::SpaceMismatch);
        }
        self.inner
            .reduce_rhs(rhs.as_raw(), out)
            .map_err(SolveError::from)
    }

    /// Recover the complete physical solution from the full load `rhs` and solved port vector `ports`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::SpaceMismatch`] if `rhs` or `out` belongs to the wrong space, or
    /// [`SolveError::Backend`] if `ports` length does not match or interior recovery fails.
    pub fn recover(
        &mut self,
        rhs: PartitionedVectorView<'_, T>,
        ports: &[T],
        mut out: PartitionedVectorViewMut<'_, T>,
    ) -> Result<(), SolveError> {
        if rhs.space().id() != self.codomain.id() || out.space().id() != self.domain.id() {
            return Err(SolveError::SpaceMismatch);
        }
        self.inner
            .recover(rhs.as_raw(), ports, out.as_raw_mut())
            .map_err(SolveError::from)
    }
}
