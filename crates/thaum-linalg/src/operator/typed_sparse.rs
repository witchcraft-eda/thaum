//! Pattern-locked typed sparse assembly (`TypedCoo`, `TypedStampMap`, `TypedStampSlot<Q>`)
//! and `TypedCompressedMat<T, I>` bridging EDA MNA stamping to `gemmstone::sparse`.
//!
//! All physical kind checks occur once during topology setup (`TypedCoo::push` / `push_block`).
//! Hot-loop stamping checks the compiled layout ID before updating the scalar, with
//! no kind lookups or allocations.
//!
//! Wrong-unit stamping is rejected at compile time:
//! ```compile_fail
//! use thaum::f64::*;
//! use thaum_linalg::{PartitionedSpace, TypedCoo};
//! let mut dom_b = PartitionedSpace::<f64>::builder();
//! let v = dom_b.push_block::<Voltage>("v", 1);
//! let dom = dom_b.build();
//! let mut cod_b = PartitionedSpace::<f64>::builder();
//! let i = cod_b.push_block::<Current>("i", 1);
//! let cod = cod_b.build();
//! let mut coo = TypedCoo::<f64, u32>::new(dom, cod);
//! let tri = coo.push_block(&i, 0, &v, 0, 1.0 * siemens).unwrap();
//! let (mut mat, map) = coo.compile_csc().unwrap();
//! let slot = map.slot(tri);
//! // Cannot stamp a Resistance into a TypedStampSlot<ElectricalConductance>!
//! mat.stamp(slot, 10.0 * ohm);
//! ```
//!
//! No misleading typed transpose is exposed on a mixed-unit sparse operator:
//! ```compile_fail
//! use thaum::f64::*;
//! use thaum_linalg::{PartitionedSpace, TypedCoo};
//! let mut dom_b = PartitionedSpace::<f64>::builder();
//! let v = dom_b.push_block::<Voltage>("v", 1);
//! let dom = dom_b.build();
//! let mut cod_b = PartitionedSpace::<f64>::builder();
//! let i = cod_b.push_block::<Current>("i", 1);
//! let cod = cod_b.build();
//! let mut coo = TypedCoo::<f64, u32>::new(dom, cod);
//! coo.push_block(&i, 0, &v, 0, 1.0 * siemens).unwrap();
//! let (mat, _) = coo.compile_csc().unwrap();
//! let _invalid = mat.transpose();
//! ```
#![forbid(unsafe_code)]

use crate::operator::partitioned::{
    BlockId, OperatorError, PartitionedSpace, PartitionedVectorView, PartitionedVectorViewMut,
    PhysicalQuantity,
};
use crate::operator::{Operator, Partitioned};
use gemmstone::sparse::{
    Accum, CompressedMat, CompressedPattern, CompressedView, ConjTrans, Coo, SparseIndex, StampMap,
    StampSlot, spmv,
};
use gemmstone_core::Float;
use gemmstone_core::{Executor, KernelReal, KernelScalar, MemStack};
use std::marker::PhantomData;
use std::ops::Mul;
use std::sync::atomic::{AtomicU64, Ordering};

// Assign identities at insertion, so clones share the handles for their common
// prefix but cannot resolve a later insertion from a different branch.
fn next_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.try_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_add(1))
        .expect("sparse assembly ID space exhausted")
}

/// Typed handle returned by [`TypedCoo::push`] / [`TypedCoo::push_block`] before compilation.
#[derive(Debug)]
pub struct TypedTriplet<Q> {
    index: usize,
    id: u64,
    marker: PhantomData<fn(Q)>,
}

impl<Q> Copy for TypedTriplet<Q> {}

impl<Q> Clone for TypedTriplet<Q> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<Q> PartialEq for TypedTriplet<Q> {
    fn eq(&self, other: &Self) -> bool {
        self.index == other.index && self.id == other.id
    }
}

impl<Q> Eq for TypedTriplet<Q> {}

/// Typed direct offset into a compiled [`TypedCompressedMat`]'s raw value array.
///
/// The quantity kind is checked statically. The layout ID distinguishes even
/// CSR and CSC compilations of the same builder.
#[derive(Debug)]
pub struct TypedStampSlot<Q> {
    slot: StampSlot,
    layout: u64,
    marker: PhantomData<fn(Q)>,
}

impl<Q> Copy for TypedStampSlot<Q> {}

impl<Q> Clone for TypedStampSlot<Q> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<Q> PartialEq for TypedStampSlot<Q> {
    fn eq(&self, other: &Self) -> bool {
        self.slot == other.slot && self.layout == other.layout
    }
}

impl<Q> Eq for TypedStampSlot<Q> {}

impl<Q> TypedStampSlot<Q> {
    /// Zero-based index into the compiled matrix's raw value array.
    #[inline]
    pub const fn offset(self) -> usize {
        self.slot.offset()
    }

    /// Underlying untyped [`StampSlot`].
    #[inline]
    pub const fn raw_slot(self) -> StampSlot {
        self.slot
    }

    /// Accumulate into the originating matrix or a clone. Panics on a foreign layout.
    #[inline]
    pub fn stamp<T: KernelScalar, I: SparseIndex>(
        self,
        mat: &mut TypedCompressedMat<T, I>,
        value: Q,
    ) where
        Q: PhysicalQuantity<T>,
    {
        mat.stamp(self, value);
    }

    /// Overwrite a coefficient in the originating matrix or a clone. Panics on a foreign layout.
    #[inline]
    pub fn set<T: KernelScalar, I: SparseIndex>(self, mat: &mut TypedCompressedMat<T, I>, value: Q)
    where
        Q: PhysicalQuantity<T>,
    {
        mat.set(self, value);
    }
}

/// Compiled mapping resolving [`TypedTriplet<Q>`] handles into [`TypedStampSlot<Q>`] slots.
#[derive(Clone, Debug)]
pub struct TypedStampMap {
    inner: StampMap,
    triplets: Vec<u64>,
    layout: u64,
}

impl TypedStampMap {
    /// Resolve a typed triplet handle into a [`TypedStampSlot<Q>`].
    /// Panics if the triplet does not belong to this assembly.
    #[inline]
    pub fn slot<Q>(&self, triplet: TypedTriplet<Q>) -> TypedStampSlot<Q> {
        self.try_slot(triplet)
            .expect("triplet belongs to another assembly")
    }

    /// Resolve a handle, rejecting stale or foreign triplets.
    ///
    /// # Errors
    ///
    /// Returns [`OperatorError::ForeignTriplet`] if `triplet` did not originate from this assembly.
    pub fn try_slot<Q>(
        &self,
        triplet: TypedTriplet<Q>,
    ) -> Result<TypedStampSlot<Q>, OperatorError> {
        if self.triplets.get(triplet.index) != Some(&triplet.id) {
            return Err(OperatorError::ForeignTriplet);
        }
        Ok(TypedStampSlot {
            layout: self.layout,
            slot: self.inner.slot(triplet.index),
            marker: PhantomData,
        })
    }

    /// Number of recorded triplet handles mapped by this table.
    #[inline]
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Returns `true` if no triplets were compiled into this map.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Number of unique structural nonzeros in the compiled matrix.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.inner.nnz()
    }
}

/// Kind-checked sparse triplet builder mapping `domain` -> `codomain`.
#[derive(Clone, Debug)]
pub struct TypedCoo<T: KernelScalar, I: SparseIndex = usize> {
    domain: PartitionedSpace<T>,
    codomain: PartitionedSpace<T>,
    inner: Coo<T, I>,
    triplets: Vec<u64>,
}

impl<T: KernelScalar, I: SparseIndex> TypedCoo<T, I> {
    /// Create an empty typed triplet builder mapping `domain` to `codomain`.
    pub fn new(domain: PartitionedSpace<T>, codomain: PartitionedSpace<T>) -> Self {
        let nrows = codomain.dim();
        let ncols = domain.dim();
        Self {
            domain,
            codomain,
            inner: Coo::new(nrows, ncols),
            triplets: Vec::new(),
        }
    }

    /// Create an empty typed triplet builder with preallocated triplet capacity.
    pub fn with_capacity(
        domain: PartitionedSpace<T>,
        codomain: PartitionedSpace<T>,
        capacity: usize,
    ) -> Self {
        let nrows = codomain.dim();
        let ncols = domain.dim();
        Self {
            domain,
            codomain,
            inner: Coo::with_capacity(nrows, ncols, capacity),
            triplets: Vec::with_capacity(capacity),
        }
    }

    /// Domain [`PartitionedSpace`] of the matrix under construction.
    #[inline]
    pub fn domain(&self) -> &PartitionedSpace<T> {
        &self.domain
    }

    /// Codomain [`PartitionedSpace`] of the matrix under construction.
    #[inline]
    pub fn codomain(&self) -> &PartitionedSpace<T> {
        &self.codomain
    }

    /// Push a stamp at global `(row, col)`, checking the registered product
    /// `Q * domain[col] == codomain[row]`, including kinds that share dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`OperatorError::IndexOutOfBounds`] if `row` or `col` is out of range,
    /// [`OperatorError::DimensionMismatch`] if `Q` is incompatible with the block kinds,
    /// or [`OperatorError::Sparse`] if inserting the triplet fails.
    pub fn push<Q: PhysicalQuantity<T>>(
        &mut self,
        row: usize,
        col: usize,
        value: Q,
    ) -> Result<TypedTriplet<Q>, OperatorError> {
        let row_block =
            self.codomain
                .block_of_index(row)
                .ok_or(OperatorError::IndexOutOfBounds {
                    index: row,
                    len: self.codomain.dim(),
                })?;
        let col_block = self
            .domain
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
            });
        }

        self.insert(row, col, value)
    }

    /// Push a stamp using typed block handles, statically enforcing `Q * Dom == Cod`
    /// at compile time and checking block membership + local bounds at setup time.
    ///
    /// # Errors
    ///
    /// Returns [`OperatorError::SpaceMismatch`] if either block handle belongs to another space,
    /// [`OperatorError::IndexOutOfBounds`] if a local index is out of range, or
    /// [`OperatorError::Sparse`] if inserting the triplet fails.
    pub fn push_block<Cod, Dom, Q>(
        &mut self,
        row_block: &BlockId<Cod>,
        local_row: usize,
        col_block: &BlockId<Dom>,
        local_col: usize,
        value: Q,
    ) -> Result<TypedTriplet<Q>, OperatorError>
    where
        Cod: PhysicalQuantity<T>,
        Dom: PhysicalQuantity<T>,
        Q: PhysicalQuantity<T> + Mul<Dom, Output = Cod>,
    {
        self.codomain.validate_block(row_block)?;
        self.domain.validate_block(col_block)?;
        let row = row_block
            .global_index(local_row)
            .ok_or(OperatorError::IndexOutOfBounds {
                index: local_row,
                len: row_block.len(),
            })?;
        let col = col_block
            .global_index(local_col)
            .ok_or(OperatorError::IndexOutOfBounds {
                index: local_col,
                len: col_block.len(),
            })?;
        self.insert(row, col, value)
    }

    fn insert<Q: PhysicalQuantity<T>>(
        &mut self,
        row: usize,
        col: usize,
        value: Q,
    ) -> Result<TypedTriplet<Q>, OperatorError> {
        let index = self.inner.try_push(row, col, value.into_field())?;
        let id = next_id();
        self.triplets.push(id);
        Ok(TypedTriplet {
            index,
            id,
            marker: PhantomData,
        })
    }

    /// Compile into a CSC [`TypedCompressedMat`] and its [`TypedStampMap`].
    ///
    /// # Errors
    ///
    /// Returns [`OperatorError::Sparse`] if CSC compilation or index conversion fails.
    pub fn compile_csc(self) -> Result<(TypedCompressedMat<T, I>, TypedStampMap), OperatorError> {
        let (mat, map) = self.inner.compile_csc()?;
        let layout = next_id();
        Ok((
            TypedCompressedMat {
                layout,
                domain: self.domain,
                codomain: self.codomain,
                inner: mat,
            },
            TypedStampMap {
                inner: map,
                triplets: self.triplets,
                layout,
            },
        ))
    }

    /// Compile into a CSR [`TypedCompressedMat`] and its [`TypedStampMap`].
    ///
    /// # Errors
    ///
    /// Returns [`OperatorError::Sparse`] if CSR compilation or index conversion fails.
    pub fn compile_csr(self) -> Result<(TypedCompressedMat<T, I>, TypedStampMap), OperatorError> {
        let (mat, map) = self.inner.compile_csr()?;
        let layout = next_id();
        Ok((
            TypedCompressedMat {
                layout,
                domain: self.domain,
                codomain: self.codomain,
                inner: mat,
            },
            TypedStampMap {
                inner: map,
                triplets: self.triplets,
                layout,
            },
        ))
    }
}

/// Pattern-locked typed compressed sparse operator mapping `domain` -> `codomain`.
///
/// Deliberately does **not** expose a typed `.transpose()`, since transposing a mixed-unit
/// matrix (e.g. MNA `Voltage/Current -> Current/Voltage`) does not map `codomain` back to `domain`.
#[derive(Clone, Debug)]
pub struct TypedCompressedMat<T: KernelScalar, I: SparseIndex = usize> {
    domain: PartitionedSpace<T>,
    codomain: PartitionedSpace<T>,
    inner: CompressedMat<T, I>,
    layout: u64,
}

impl<T: KernelScalar, I: SparseIndex> TypedCompressedMat<T, I> {
    /// Domain [`PartitionedSpace`] of this operator.
    #[inline]
    pub fn domain(&self) -> &PartitionedSpace<T> {
        &self.domain
    }

    /// Codomain [`PartitionedSpace`] of this operator.
    #[inline]
    pub fn codomain(&self) -> &PartitionedSpace<T> {
        &self.codomain
    }

    /// Immutable compressed sparsity pattern.
    #[inline]
    pub fn pattern(&self) -> &CompressedPattern<I> {
        self.inner.pattern()
    }

    fn check_spaces(
        &self,
        input: &PartitionedSpace<T>,
        output: &PartitionedSpace<T>,
    ) -> Result<(), OperatorError> {
        if input.id() != self.domain.id() {
            return Err(OperatorError::SpaceMismatch {
                expected_space: self.domain.id(),
                actual_space: input.id(),
            });
        }
        if output.id() != self.codomain.id() {
            return Err(OperatorError::SpaceMismatch {
                expected_space: self.codomain.id(),
                actual_space: output.id(),
            });
        }
        Ok(())
    }

    /// Borrow the underlying untyped [`CompressedView`] in canonical SI units.
    #[inline]
    pub fn raw(&self) -> CompressedView<'_, T, I> {
        self.inner.as_view()
    }

    /// Borrow the canonical-SI nonzero value array.
    #[inline]
    pub fn values(&self) -> &[T] {
        self.inner.values()
    }

    /// Mutably borrow the canonical-SI nonzero value array.
    #[inline]
    pub fn values_mut(&mut self) -> &mut [T] {
        self.inner.values_mut()
    }

    /// Number of stored structural nonzeros.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.inner.nnz()
    }

    /// Set every stored nonzero entry to zero while preserving the pattern.
    #[inline]
    pub fn fill_zero(&mut self) {
        self.inner.fill_zero();
    }

    /// O(1) zero-allocation hot-loop stamp into a compile-time type-checked [`TypedStampSlot<Q>`].
    /// Panics if the slot belongs to another compiled layout.
    #[inline(always)]
    pub fn stamp<Q: PhysicalQuantity<T>>(&mut self, slot: TypedStampSlot<Q>, value: Q) {
        self.try_stamp(slot, value)
            .expect("slot belongs to another layout");
    }

    /// Reject a foreign slot before touching any coefficient.
    ///
    /// # Errors
    ///
    /// Returns [`OperatorError::ForeignStampSlot`] if `slot` belongs to another compiled layout.
    #[inline]
    pub fn try_stamp<Q: PhysicalQuantity<T>>(
        &mut self,
        slot: TypedStampSlot<Q>,
        value: Q,
    ) -> Result<(), OperatorError> {
        if slot.layout != self.layout {
            return Err(OperatorError::ForeignStampSlot);
        }
        self.inner.values_mut()[slot.offset()] += value.into_field();
        Ok(())
    }

    /// O(1) overwrite of a compile-time type-checked [`TypedStampSlot<Q>`].
    /// Panics if the slot belongs to another compiled layout.
    #[inline(always)]
    pub fn set<Q: PhysicalQuantity<T>>(&mut self, slot: TypedStampSlot<Q>, value: Q) {
        self.try_set(slot, value)
            .expect("slot belongs to another layout");
    }

    /// Reject a foreign slot before touching any coefficient.
    ///
    /// # Errors
    ///
    /// Returns [`OperatorError::ForeignStampSlot`] if `slot` belongs to another compiled layout.
    #[inline]
    pub fn try_set<Q: PhysicalQuantity<T>>(
        &mut self,
        slot: TypedStampSlot<Q>,
        value: Q,
    ) -> Result<(), OperatorError> {
        if slot.layout != self.layout {
            return Err(OperatorError::ForeignStampSlot);
        }
        self.inner.values_mut()[slot.offset()] = value.into_field();
        Ok(())
    }
}

fn check_real_complex_space_compat<R: KernelReal>(
    real_space: &PartitionedSpace<R>,
    complex_space: &PartitionedSpace<gemmstone_core::Complex<R>>,
) -> Result<(), OperatorError> {
    if real_space.dim() != complex_space.dim() {
        return Err(OperatorError::LengthMismatch {
            expected: real_space.dim(),
            actual: complex_space.dim(),
        });
    }
    if real_space.blocks().len() != complex_space.blocks().len() {
        return Err(OperatorError::SpaceMismatch {
            expected_space: real_space.id(),
            actual_space: complex_space.id(),
        });
    }
    for (rb, cb) in real_space.blocks().iter().zip(complex_space.blocks()) {
        if rb.range != cb.range || rb.kind != cb.kind {
            return Err(OperatorError::DimensionMismatch {
                row_kind: cb.kind_name,
                col_kind: rb.kind_name,
                stamp_kind: "complex_ac",
            });
        }
    }
    Ok(())
}

impl<R: KernelReal, I: SparseIndex> TypedCompressedMat<gemmstone_core::Complex<R>, I>
where
    gemmstone_core::Complex<R>: KernelScalar<Real = R>,
{
    /// Assemble a complex AC sparse matrix `Y(jω) = G + j ω C` from real conductance/stiffness
    /// matrix `g` and real capacitance/damping matrix `c` sharing the same `(domain, codomain)`
    /// spaces (their sparsity patterns need not match; the union pattern is compiled).
    ///
    /// `complex_domain` and `complex_codomain` must have matching block ranges and physical
    /// kinds to `g`'s domain and codomain.
    ///
    /// # Errors
    ///
    /// Returns [`OperatorError::SpaceMismatch`], [`OperatorError::LengthMismatch`], or
    /// [`OperatorError::DimensionMismatch`] if the real and complex spaces are incompatible,
    /// or [`OperatorError::Sparse`] if `omega_rad_s` or any product is non-finite or compilation fails.
    pub fn combine_ac_complex(
        g: &TypedCompressedMat<R, I>,
        c: &TypedCompressedMat<R, I>,
        omega_rad_s: R,
        complex_domain: PartitionedSpace<gemmstone_core::Complex<R>>,
        complex_codomain: PartitionedSpace<gemmstone_core::Complex<R>>,
    ) -> Result<Self, OperatorError> {
        if g.domain().id() != c.domain().id() {
            return Err(OperatorError::SpaceMismatch {
                expected_space: g.domain().id(),
                actual_space: c.domain().id(),
            });
        }
        if g.codomain().id() != c.codomain().id() {
            return Err(OperatorError::SpaceMismatch {
                expected_space: g.codomain().id(),
                actual_space: c.codomain().id(),
            });
        }
        check_real_complex_space_compat(g.domain(), &complex_domain)?;
        check_real_complex_space_compat(g.codomain(), &complex_codomain)?;
        if !omega_rad_s.is_finite() {
            return Err(OperatorError::Sparse(gemmstone_core::SolveError::NonFinite));
        }

        let major = g.raw().major();
        let nrows = complex_codomain.dim();
        let ncols = complex_domain.dim();
        let mut coo = Coo::<gemmstone_core::Complex<R>, I>::with_capacity(
            nrows,
            ncols,
            g.nnz().saturating_add(c.nnz()),
        );
        for lane in 0..g.raw().major_dim() {
            let (idx, vals) = g.raw().lane(lane);
            for (&minor, &val) in idx.iter().zip(vals) {
                let (r, col) = match major {
                    gemmstone::sparse::Major::Col => (minor.to_usize(), lane),
                    gemmstone::sparse::Major::Row => (lane, minor.to_usize()),
                };
                coo.try_push(r, col, gemmstone_core::Complex::new(val, R::ZERO))?;
            }
        }
        let c_major = c.raw().major();
        for lane in 0..c.raw().major_dim() {
            let (idx, vals) = c.raw().lane(lane);
            for (&minor, &val) in idx.iter().zip(vals) {
                let (r, col) = match c_major {
                    gemmstone::sparse::Major::Col => (minor.to_usize(), lane),
                    gemmstone::sparse::Major::Row => (lane, minor.to_usize()),
                };
                let imag = omega_rad_s * val;
                if !imag.is_finite() {
                    return Err(OperatorError::Sparse(gemmstone_core::SolveError::NonFinite));
                }
                coo.try_push(r, col, gemmstone_core::Complex::new(R::ZERO, imag))?;
            }
        }
        let (mat, _) = match major {
            gemmstone::sparse::Major::Col => coo.compile_csc()?,
            gemmstone::sparse::Major::Row => coo.compile_csr()?,
        };
        Ok(Self {
            domain: complex_domain,
            codomain: complex_codomain,
            inner: mat,
            layout: next_id(),
        })
    }

    /// Zero-allocation frequency-sweep update `self = G + j ω C` when `self`, `g`, and `c`
    /// share the exact same sparsity pattern and major orientation.
    ///
    /// # Errors
    ///
    /// Returns [`OperatorError::SpaceMismatch`], [`OperatorError::LengthMismatch`], or
    /// [`OperatorError::DimensionMismatch`] if the spaces are incompatible, or
    /// [`OperatorError::Sparse`] if `omega_rad_s` or any coefficient is non-finite or if shapes,
    /// major orientations, or sparsity patterns do not match.
    pub fn stamp_ac_complex_into(
        &mut self,
        g: &TypedCompressedMat<R, I>,
        c: &TypedCompressedMat<R, I>,
        omega_rad_s: R,
    ) -> Result<(), OperatorError> {
        if g.domain().id() != c.domain().id() {
            return Err(OperatorError::SpaceMismatch {
                expected_space: g.domain().id(),
                actual_space: c.domain().id(),
            });
        }
        if g.codomain().id() != c.codomain().id() {
            return Err(OperatorError::SpaceMismatch {
                expected_space: g.codomain().id(),
                actual_space: c.codomain().id(),
            });
        }
        check_real_complex_space_compat(g.domain(), &self.domain)?;
        check_real_complex_space_compat(g.codomain(), &self.codomain)?;
        if !omega_rad_s.is_finite() {
            return Err(OperatorError::Sparse(gemmstone_core::SolveError::NonFinite));
        }
        for raw in [g.raw(), c.raw()] {
            if raw.shape() != self.pattern().shape() {
                return Err(OperatorError::Sparse(
                    gemmstone_core::SolveError::DimensionMismatch {
                        expected: self.pattern().shape(),
                        actual: raw.shape(),
                    },
                ));
            }
            if raw.major() != self.pattern().major() {
                return Err(OperatorError::Sparse(
                    gemmstone_core::StructureError::WrongMajor {
                        expected: self.pattern().major(),
                        actual: raw.major(),
                    }
                    .into(),
                ));
            }
            if !raw.matches_pattern(self.pattern()) {
                return Err(OperatorError::Sparse(
                    gemmstone_core::StructureError::PatternMismatch.into(),
                ));
            }
        }
        for ((dst, &gv), &cv) in self
            .inner
            .values_mut()
            .iter_mut()
            .zip(g.values())
            .zip(c.values())
        {
            let imag = omega_rad_s * cv;
            if !gv.is_finite() || !imag.is_finite() {
                return Err(OperatorError::Sparse(gemmstone_core::SolveError::NonFinite));
            }
            *dst = gemmstone_core::Complex::new(gv, imag);
        }
        Ok(())
    }
}

type ResidualReal<T> = <Partitioned<T> as super::ResidualSpace>::Real;

impl<T: KernelScalar, I: SparseIndex> Operator<Partitioned<T>, Partitioned<T>>
    for TypedCompressedMat<T, I>
{
    type Error = OperatorError;

    fn backward_error_scratch_req(&self) -> gemmstone_core::StackReq {
        gemmstone::sparse::sparse_componentwise_backward_error_scratch_req::<T>(self.codomain.dim())
    }

    fn componentwise_backward_error(
        &self,
        rhs: PartitionedVectorView<'_, T>,
        sol: PartitionedVectorView<'_, T>,
        stack: &mut MemStack,
    ) -> Result<Option<f64>, OperatorError> {
        self.backward_error_with_residuals(rhs, sol, stack, |_, _| {})
            .map(|error| error.map(gemmstone_core::Float::to_f64))
    }

    fn backward_error_with_residuals(
        &self,
        rhs: PartitionedVectorView<'_, T>,
        sol: PartitionedVectorView<'_, T>,
        stack: &mut MemStack,
        visit: impl FnMut(usize, gemmstone_core::Scaled<ResidualReal<T>>),
    ) -> Result<Option<ResidualReal<T>>, OperatorError> {
        self.check_spaces(sol.space(), rhs.space())?;
        let error = gemmstone::sparse::lu::sparse_backward_error_with_residuals(
            self.raw(),
            ConjTrans::NoTrans,
            rhs.as_vector_view(),
            sol.as_vector_view(),
            stack,
            visit,
        )?;
        Ok(Some(error))
    }

    fn apply_normalized_into<R: KernelReal>(
        &self,
        input: PartitionedVectorView<'_, T>,
        mut output: PartitionedVectorViewMut<'_, T>,
        scales: &crate::ScaleDescriptor<R>,
    ) -> Result<bool, OperatorError> {
        self.check_spaces(input.space(), output.space())?;
        if std::any::TypeId::of::<R>() != std::any::TypeId::of::<T::Real>()
            || scales.d_x().len() != self.domain.dim()
            || scales.d_b().len() != self.codomain.dim()
        {
            return Err(OperatorError::InvalidScale);
        }
        let a = self.raw();
        let x = input.as_raw();
        let y = output.as_raw_mut();
        y.fill(T::ZERO);
        for lane in 0..a.major_dim() {
            let (indices, values) = a.lane(lane);
            for (&index, &value) in indices.iter().zip(values) {
                let (i, j) = match a.major() {
                    gemmstone::sparse::Major::Row => (lane, index.to_usize()),
                    gemmstone::sparse::Major::Col => (index.to_usize(), lane),
                };
                let coefficient = crate::solver::rescale_checked(
                    value,
                    T::Real::from_f64(scales.d_x()[j].to_f64()),
                    T::Real::from_f64(scales.d_b()[i].to_f64()),
                )
                .map_err(|err| match err {
                    crate::SolveError::NonFinite => {
                        OperatorError::Sparse(gemmstone_core::SolveError::NonFinite)
                    }
                    crate::SolveError::OutOfRange => {
                        OperatorError::Sparse(gemmstone_core::SolveError::OutOfRange)
                    }
                    crate::SolveError::Backend(e) => OperatorError::Sparse(e),
                    _ => OperatorError::InvalidScale,
                })?;
                y[i] = gemmstone_core::Arithmetic::mul_add(coefficient, x[j], y[i]);
            }
        }
        Ok(true)
    }

    fn apply_into(
        &self,
        input: PartitionedVectorView<'_, T>,
        mut output: PartitionedVectorViewMut<'_, T>,
        _exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), Self::Error> {
        self.check_spaces(input.space(), output.space())?;
        spmv(
            self.inner.as_view(),
            ConjTrans::NoTrans,
            input.as_vector_view(),
            output.as_vector_view_mut(),
            Accum::Replace,
            T::ONE,
        )?;
        Ok(())
    }

    fn apply_add_into(
        &self,
        input: PartitionedVectorView<'_, T>,
        mut output: PartitionedVectorViewMut<'_, T>,
        _exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), Self::Error> {
        self.check_spaces(input.space(), output.space())?;
        spmv(
            self.inner.as_view(),
            ConjTrans::NoTrans,
            input.as_vector_view(),
            output.as_vector_view_mut(),
            Accum::Add,
            T::ONE,
        )?;
        Ok(())
    }
}
