//! Heterogeneous partitioned vector spaces (`PartitionedSpace`, `SpaceBlock`, `BlockId`)
//! over flat `Vec<f32>` / `Vec<f64>` / `Vec<Complex<f32>>` / `Vec<Complex<f64>>` buffers.
//!
//! Designed for EDA Modified Nodal Analysis (MNA) and multi-physics systems where a single
//! flat solver vector holds contiguous typed blocks (e.g., node `Voltage`s followed by
//! branch `Current`s) with zero-copy typed slice access and zero runtime checks in hot loops.
#![deny(unsafe_op_in_unsafe_fn)]

use gemmstone_core::{KernelScalar, VectorView, VectorViewMut};
use std::any::TypeId;
use std::marker::PhantomData;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use thaum::PhysicalKind;

pub use thaum::PhysicalQuantity;

static NEXT_SPACE_ID: AtomicU64 = AtomicU64::new(1);

/// Errors arising from partitioned space / typed operator mismatches.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum OperatorError {
    /// A vector, block handle, or matrix belonged to a different [`PartitionedSpace`].
    #[error("expected partitioned space {expected_space}, got {actual_space}")]
    SpaceMismatch {
        /// Identifier of the expected partitioned space.
        expected_space: u64,
        /// Identifier of the supplied partitioned space.
        actual_space: u64,
    },
    /// A flat slice or vector length did not match the expected dimension.
    #[error("expected vector length {expected}, got {actual}")]
    LengthMismatch {
        /// Expected number of elements.
        expected: usize,
        /// Actual number of elements supplied.
        actual: usize,
    },
    /// A block or coordinate index was out of range.
    #[error("index {index} out of bounds for length {len}")]
    IndexOutOfBounds {
        /// Out-of-bounds index.
        index: usize,
        /// Exclusive upper bound.
        len: usize,
    },
    /// A stamped quantity kind was incompatible with the row and column block kinds.
    #[error("incompatible stamp kind `{stamp_kind}` for row `{row_kind}` and column `{col_kind}`")]
    DimensionMismatch {
        /// Physical kind name of the target row block.
        row_kind: &'static str,
        /// Physical kind name of the source column block.
        col_kind: &'static str,
        /// Physical kind name of the stamped coefficient.
        stamp_kind: &'static str,
    },
    /// A reference scale was non-finite, non-positive, or incompatible with the operator.
    #[error("scale magnitude must be finite and strictly positive")]
    InvalidScale,
    /// A triplet handle did not belong to the compiled stamp map.
    #[error("triplet belongs to another assembly")]
    ForeignTriplet,
    /// A stamp slot did not belong to the target compiled matrix layout.
    #[error("slot belongs to another layout")]
    ForeignStampSlot,
    /// Adding a block would overflow the index space or allocation layout.
    #[error("block {name} with {len} entries exceeds the capacity of this space")]
    BlockOverflow {
        /// Name of the block that overflowed.
        name: &'static str,
        /// Requested number of entries in the block.
        len: usize,
    },
    /// Error propagated from the underlying sparse matrix backend.
    #[cfg(feature = "sparse")]
    #[error(transparent)]
    Sparse(#[from] gemmstone_core::SolveError),
    /// Error propagated from matrix or vector shape and allocation validation.
    #[error(transparent)]
    Shape(#[from] thaum::ShapeError),
}

#[cfg(feature = "sparse")]
impl From<gemmstone_core::StructureError> for OperatorError {
    fn from(error: gemmstone_core::StructureError) -> Self {
        Self::Sparse(error.into())
    }
}

/// Metadata describing one homogeneous typed contiguous block inside a [`PartitionedSpace`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpaceBlock {
    /// Human-readable name identifying this block.
    pub name: &'static str,
    /// Global index range of this block within the flat vector.
    pub range: Range<usize>,
    /// Static physical kind name for elements in this block.
    pub kind_name: &'static str,
    /// Runtime physical kind metadata for elements in this block.
    pub kind: PhysicalKind,
    pub(crate) type_id: TypeId,
}

impl SpaceBlock {
    /// Number of scalar coordinates in this block.
    #[inline]
    pub fn len(&self) -> usize {
        self.range.len()
    }

    /// Returns `true` if this block has zero coordinates.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.range.is_empty()
    }
}

/// Strongly typed handle to a homogeneous block of quantity `Q` inside a [`PartitionedSpace`].
#[derive(Debug)]
pub struct BlockId<Q> {
    block_index: usize,
    start: usize,
    len: usize,
    space_id: u64,
    marker: PhantomData<fn() -> Q>,
}

impl<Q> Copy for BlockId<Q> {}

impl<Q> Clone for BlockId<Q> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<Q> PartialEq for BlockId<Q> {
    fn eq(&self, other: &Self) -> bool {
        self.space_id == other.space_id
            && self.block_index == other.block_index
            && self.start == other.start
            && self.len == other.len
    }
}

impl<Q> Eq for BlockId<Q> {}

impl<Q> BlockId<Q> {
    /// Zero-based position of this block in its [`PartitionedSpace`].
    #[inline]
    pub fn block_index(&self) -> usize {
        self.block_index
    }

    /// Global index range covered by this block.
    #[inline]
    pub fn range(&self) -> Range<usize> {
        self.start..self.start + self.len
    }

    /// Number of coordinates in this block.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if this block has zero coordinates.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Unique identifier of the owning [`PartitionedSpace`].
    #[inline]
    pub fn space_id(&self) -> u64 {
        self.space_id
    }

    /// Translate a block-local index `0..self.len()` into its global index in the flat vector.
    #[inline]
    pub fn global_index(&self, local: usize) -> Option<usize> {
        (local < self.len).then(|| self.start + local)
    }
}

/// Builder for a heterogeneous [`PartitionedSpace<T>`].
#[derive(Debug)]
pub struct PartitionedSpaceBuilder<T: KernelScalar> {
    space_id: u64,
    blocks: Vec<SpaceBlock>,
    dim: usize,
    marker: PhantomData<T>,
}

impl<T: KernelScalar> PartitionedSpaceBuilder<T> {
    /// Append a contiguous block of `len` elements of physical quantity `Q`.
    pub fn push_block<Q: PhysicalQuantity<T>>(
        &mut self,
        name: &'static str,
        len: usize,
    ) -> BlockId<Q> {
        self.try_push_block(name, len)
            .expect("invalid partitioned space")
    }

    /// Check the entire backing layout before adding a runtime-sized block.
    ///
    /// # Errors
    ///
    /// Returns [`OperatorError::BlockOverflow`] if the total dimension exceeds `usize` or
    /// array layout limits, or [`OperatorError::Shape`] if reserving block metadata fails.
    pub fn try_push_block<Q: PhysicalQuantity<T>>(
        &mut self,
        name: &'static str,
        len: usize,
    ) -> Result<BlockId<Q>, OperatorError> {
        let start = self.dim;
        let end = start
            .checked_add(len)
            .filter(|&n| std::alloc::Layout::array::<T>(n).is_ok())
            .ok_or(OperatorError::BlockOverflow { name, len })?;
        self.blocks
            .try_reserve(1)
            .map_err(|_| thaum::ShapeError::AllocationFailed {
                elements: self.blocks.len() + 1,
            })?;

        let block_index = self.blocks.len();
        self.blocks.push(SpaceBlock {
            name,
            range: start..end,
            kind_name: Q::KIND_NAME,
            kind: Q::KIND,
            type_id: TypeId::of::<Q>(),
        });
        self.dim = end;
        Ok(BlockId {
            block_index,
            start,
            len,
            space_id: self.space_id,
            marker: PhantomData,
        })
    }

    /// Finalize the builder into an immutable [`PartitionedSpace`].
    pub fn build(self) -> PartitionedSpace<T> {
        PartitionedSpace {
            space_id: self.space_id,
            blocks: self.blocks,
            dim: self.dim,
            marker: PhantomData,
        }
    }
}

/// Runtime descriptor of contiguous typed quantity blocks sharing a flat `Vec<T>` storage layout.
#[derive(Clone, Debug)]
pub struct PartitionedSpace<T: KernelScalar> {
    space_id: u64,
    blocks: Vec<SpaceBlock>,
    dim: usize,
    marker: PhantomData<T>,
}

impl<T: KernelScalar> PartitionedSpace<T> {
    /// Create a new [`PartitionedSpaceBuilder`] with a fresh space identifier.
    pub fn builder() -> PartitionedSpaceBuilder<T> {
        PartitionedSpaceBuilder {
            space_id: NEXT_SPACE_ID.fetch_add(1, Ordering::Relaxed),
            blocks: Vec::new(),
            dim: 0,
            marker: PhantomData,
        }
    }

    /// Unique runtime identifier of this partitioned space.
    #[inline]
    pub fn id(&self) -> u64 {
        self.space_id
    }

    /// Total number of scalar coordinates across all blocks.
    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Slice of metadata describing all blocks in layout order.
    #[inline]
    pub fn blocks(&self) -> &[SpaceBlock] {
        &self.blocks
    }

    /// Find the block containing global coordinate `index`.
    pub fn block_of_index(&self, index: usize) -> Option<&SpaceBlock> {
        if index >= self.dim {
            return None;
        }
        let pos = self.blocks.partition_point(|b| b.range.end <= index);
        self.blocks.get(pos).filter(|b| b.range.contains(&index))
    }

    /// Verify that `block` belongs to this space and matches its recorded type.
    ///
    /// # Errors
    ///
    /// Returns [`OperatorError::SpaceMismatch`] if `block` belongs to another space, or
    /// [`OperatorError::IndexOutOfBounds`] if its block index is out of range.
    #[inline]
    pub fn validate_block<Q: PhysicalQuantity<T>>(
        &self,
        block: &BlockId<Q>,
    ) -> Result<(), OperatorError> {
        if block.space_id != self.space_id {
            return Err(OperatorError::SpaceMismatch {
                expected_space: self.space_id,
                actual_space: block.space_id,
            });
        }
        let meta = self
            .blocks
            .get(block.block_index)
            .ok_or(OperatorError::IndexOutOfBounds {
                index: block.block_index,
                len: self.blocks.len(),
            })?;
        debug_assert_eq!(meta.type_id, TypeId::of::<Q>());
        debug_assert_eq!(meta.range, block.range());
        Ok(())
    }

    /// Allocate a zero-initialized [`PartitionedVector<T>`] conforming to this space.
    pub fn zeros(&self) -> PartitionedVector<T> {
        self.try_zeros()
            .expect("partitioned vector allocation failed")
    }

    /// Allocate a zero vector with a checked capacity.
    ///
    /// # Errors
    ///
    /// Returns [`OperatorError::Shape`] if allocating the backing buffer fails.
    pub fn try_zeros(&self) -> Result<PartitionedVector<T>, OperatorError> {
        let mut data = Vec::new();
        data.try_reserve_exact(self.dim)
            .map_err(|_| thaum::ShapeError::AllocationFailed { elements: self.dim })?;
        data.resize(self.dim, T::ZERO);
        Ok(PartitionedVector {
            space: self.clone(),
            data,
        })
    }

    /// Allocate sensitivities of objective `O` with respect to the blocks of this space.
    ///
    /// # Errors
    ///
    /// Returns [`OperatorError::Shape`] if allocating the backing buffer fails.
    pub fn dual_zeros<O: PhysicalQuantity<T>>(&self) -> Result<DualVector<T, O>, OperatorError> {
        Ok(DualVector {
            coordinates: self.try_zeros()?,
            objective: PhantomData,
        })
    }

    /// Borrow a flat slice as a read-only [`PartitionedVectorView`].
    ///
    /// # Errors
    ///
    /// Returns [`OperatorError::LengthMismatch`] if `data.len()` does not equal [`Self::dim`].
    pub fn borrow<'a>(
        &'a self,
        data: &'a [T],
    ) -> Result<PartitionedVectorView<'a, T>, OperatorError> {
        if data.len() != self.dim {
            return Err(OperatorError::LengthMismatch {
                expected: self.dim,
                actual: data.len(),
            });
        }
        Ok(PartitionedVectorView { space: self, data })
    }

    /// Borrow a flat mutable slice as a [`PartitionedVectorViewMut`].
    ///
    /// # Errors
    ///
    /// Returns [`OperatorError::LengthMismatch`] if `data.len()` does not equal [`Self::dim`].
    pub fn borrow_mut<'a>(
        &'a self,
        data: &'a mut [T],
    ) -> Result<PartitionedVectorViewMut<'a, T>, OperatorError> {
        if data.len() != self.dim {
            return Err(OperatorError::LengthMismatch {
                expected: self.dim,
                actual: data.len(),
            });
        }
        Ok(PartitionedVectorViewMut { space: self, data })
    }
}

/// Owned flat numerical vector paired with its heterogeneous [`PartitionedSpace`].
#[derive(Clone, Debug)]
pub struct PartitionedVector<T: KernelScalar> {
    space: PartitionedSpace<T>,
    data: Vec<T>,
}

impl<T: KernelScalar> PartitionedVector<T> {
    /// Partitioned space describing this vector's layout.
    #[inline]
    pub fn space(&self) -> &PartitionedSpace<T> {
        &self.space
    }

    /// Total number of scalar coordinates.
    #[inline]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns `true` if this vector has zero coordinates.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Reset every coordinate to zero.
    #[inline]
    pub fn fill_zero(&mut self) {
        self.data.fill(T::ZERO);
    }

    /// Borrow the underlying flat canonical-SI scalar buffer.
    #[inline]
    pub fn as_raw(&self) -> &[T] {
        &self.data
    }

    /// Mutably borrow the underlying flat canonical-SI scalar buffer.
    #[inline]
    pub fn as_raw_mut(&mut self) -> &mut [T] {
        &mut self.data
    }

    /// Borrow an immutable [`PartitionedVectorView`] of this vector.
    #[inline]
    pub fn view(&self) -> PartitionedVectorView<'_, T> {
        PartitionedVectorView {
            space: &self.space,
            data: &self.data,
        }
    }

    /// Borrow a mutable [`PartitionedVectorViewMut`] of this vector.
    #[inline]
    pub fn view_mut(&mut self) -> PartitionedVectorViewMut<'_, T> {
        PartitionedVectorViewMut {
            space: &self.space,
            data: &mut self.data,
        }
    }

    /// Zero-copy read access to a typed physical block (`&[Q]`).
    #[inline]
    pub fn block<Q: PhysicalQuantity<T>>(&self, id: &BlockId<Q>) -> &[Q] {
        self.try_block(id)
            .expect("BlockId must belong to this PartitionedSpace")
    }

    /// Zero-copy mutable access to a typed physical block (`&mut [Q]`).
    #[inline]
    pub fn block_mut<Q: PhysicalQuantity<T>>(&mut self, id: &BlockId<Q>) -> &mut [Q] {
        self.try_block_mut(id)
            .expect("BlockId must belong to this PartitionedSpace")
    }

    /// Fallible zero-copy read access to a typed physical block.
    ///
    /// # Errors
    ///
    /// Returns [`OperatorError::SpaceMismatch`] or [`OperatorError::IndexOutOfBounds`] if `id`
    /// is not valid for this vector's space.
    #[inline]
    pub fn try_block<Q: PhysicalQuantity<T>>(
        &self,
        id: &BlockId<Q>,
    ) -> Result<&[Q], OperatorError> {
        self.space.validate_block(id)?;
        Ok(reinterpret_slice::<T, Q>(&self.data[id.range()]))
    }

    /// Fallible zero-copy mutable access to a typed physical block.
    ///
    /// # Errors
    ///
    /// Returns [`OperatorError::SpaceMismatch`] or [`OperatorError::IndexOutOfBounds`] if `id`
    /// is not valid for this vector's space.
    #[inline]
    pub fn try_block_mut<Q: PhysicalQuantity<T>>(
        &mut self,
        id: &BlockId<Q>,
    ) -> Result<&mut [Q], OperatorError> {
        self.space.validate_block(id)?;
        Ok(reinterpret_slice_mut::<T, Q>(&mut self.data[id.range()]))
    }

    fn check_same_space(&self, other: &Self) -> Result<(), OperatorError> {
        if self.space.id() != other.space.id() {
            return Err(OperatorError::SpaceMismatch {
                expected_space: self.space.id(),
                actual_space: other.space.id(),
            });
        }
        Ok(())
    }

    /// Elementwise sum `self + rhs`, verifying both vectors belong to the same space.
    ///
    /// # Errors
    ///
    /// Returns [`OperatorError::SpaceMismatch`] if `rhs` belongs to another space, or
    /// [`OperatorError::Shape`] if allocating the output fails.
    pub fn try_add(&self, rhs: &Self) -> Result<Self, OperatorError> {
        self.check_same_space(rhs)?;
        let mut out = self.space.try_zeros()?;
        for ((dst, &a), &b) in out.data.iter_mut().zip(&self.data).zip(&rhs.data) {
            *dst = a + b;
        }
        Ok(out)
    }

    /// Elementwise difference `self - rhs`, verifying both vectors belong to the same space.
    ///
    /// # Errors
    ///
    /// Returns [`OperatorError::SpaceMismatch`] if `rhs` belongs to another space, or
    /// [`OperatorError::Shape`] if allocating the output fails.
    pub fn try_sub(&self, rhs: &Self) -> Result<Self, OperatorError> {
        self.check_same_space(rhs)?;
        let mut out = self.space.try_zeros()?;
        for ((dst, &a), &b) in out.data.iter_mut().zip(&self.data).zip(&rhs.data) {
            *dst = a - b;
        }
        Ok(out)
    }

    /// In-place addition `self += rhs`, verifying space compatibility before mutating.
    ///
    /// # Errors
    ///
    /// Returns [`OperatorError::SpaceMismatch`] if `rhs` belongs to another space.
    pub fn add_assign_checked(&mut self, rhs: &Self) -> Result<(), OperatorError> {
        self.check_same_space(rhs)?;
        for (dst, &src) in self.data.iter_mut().zip(&rhs.data) {
            *dst += src;
        }
        Ok(())
    }

    /// In-place subtraction `self -= rhs`, verifying space compatibility before mutating.
    ///
    /// # Errors
    ///
    /// Returns [`OperatorError::SpaceMismatch`] if `rhs` belongs to another space.
    pub fn sub_assign_checked(&mut self, rhs: &Self) -> Result<(), OperatorError> {
        self.check_same_space(rhs)?;
        for (dst, &src) in self.data.iter_mut().zip(&rhs.data) {
            *dst -= src;
        }
        Ok(())
    }

    /// In-place AXPY `self += alpha * rhs`, verifying space compatibility before mutating.
    ///
    /// # Errors
    ///
    /// Returns [`OperatorError::SpaceMismatch`] if `rhs` belongs to another space.
    pub fn axpy(&mut self, alpha: T, rhs: &Self) -> Result<(), OperatorError> {
        self.check_same_space(rhs)?;
        for (dst, &src) in self.data.iter_mut().zip(&rhs.data) {
            *dst = gemmstone_core::Arithmetic::mul_add(alpha, src, *dst);
        }
        Ok(())
    }

    /// In-place scalar scaling `self *= factor`.
    pub fn scale(&mut self, factor: T) {
        for dst in &mut self.data {
            *dst = KernelScalar::mul_fast(factor, *dst);
        }
    }

    /// Copy raw entries from `src`, verifying space compatibility before mutating.
    ///
    /// # Errors
    ///
    /// Returns [`OperatorError::SpaceMismatch`] if `src` belongs to another space.
    pub fn copy_from_checked(&mut self, src: &Self) -> Result<(), OperatorError> {
        self.check_same_space(src)?;
        self.data.copy_from_slice(&src.data);
        Ok(())
    }
}

/// Borrowed read-only heterogeneous vector view.
#[derive(Debug)]
pub struct PartitionedVectorView<'a, T: KernelScalar> {
    space: &'a PartitionedSpace<T>,
    data: &'a [T],
}

impl<T: KernelScalar> Copy for PartitionedVectorView<'_, T> {}

impl<T: KernelScalar> Clone for PartitionedVectorView<'_, T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, T: KernelScalar> PartitionedVectorView<'a, T> {
    /// Partitioned space describing this view's layout.
    #[inline]
    pub fn space(self) -> &'a PartitionedSpace<T> {
        self.space
    }

    /// Underlying flat canonical-SI scalar slice.
    #[inline]
    pub fn as_raw(self) -> &'a [T] {
        self.data
    }

    /// View the raw canonical-SI slice as a [`VectorView`].
    #[inline]
    pub fn as_vector_view(self) -> VectorView<'a, T> {
        VectorView::from_slice(self.data)
    }

    /// Zero-copy read access to a typed physical block (`&[Q]`).
    #[inline]
    pub fn block<Q: PhysicalQuantity<T>>(self, id: &BlockId<Q>) -> &'a [Q] {
        self.try_block(id)
            .expect("BlockId must belong to this PartitionedSpace")
    }

    /// Fallible zero-copy read access to a typed physical block.
    ///
    /// # Errors
    ///
    /// Returns [`OperatorError::SpaceMismatch`] or [`OperatorError::IndexOutOfBounds`] if `id`
    /// is not valid for this view's space.
    #[inline]
    pub fn try_block<Q: PhysicalQuantity<T>>(
        self,
        id: &BlockId<Q>,
    ) -> Result<&'a [Q], OperatorError> {
        self.space.validate_block(id)?;
        Ok(reinterpret_slice::<T, Q>(&self.data[id.range()]))
    }
}

/// Borrowed mutable heterogeneous vector view.
#[derive(Debug)]
pub struct PartitionedVectorViewMut<'a, T: KernelScalar> {
    space: &'a PartitionedSpace<T>,
    data: &'a mut [T],
}

impl<'a, T: KernelScalar> PartitionedVectorViewMut<'a, T> {
    /// Partitioned space describing this view's layout.
    #[inline]
    pub fn space(&self) -> &'a PartitionedSpace<T> {
        self.space
    }

    /// Downgrade to a read-only [`PartitionedVectorView`].
    #[inline]
    pub fn as_view(&self) -> PartitionedVectorView<'_, T> {
        PartitionedVectorView {
            space: self.space,
            data: self.data,
        }
    }

    /// Reborrow this mutable view with a shorter lifetime.
    #[inline]
    pub fn reborrow(&mut self) -> PartitionedVectorViewMut<'_, T> {
        PartitionedVectorViewMut {
            space: self.space,
            data: self.data,
        }
    }

    /// Borrow the underlying flat canonical-SI scalar slice.
    #[inline]
    pub fn as_raw(&self) -> &[T] {
        self.data
    }

    /// Mutably borrow the underlying flat canonical-SI scalar slice.
    #[inline]
    pub fn as_raw_mut(&mut self) -> &mut [T] {
        self.data
    }

    /// View the raw canonical-SI slice as a mutable [`VectorViewMut`].
    #[inline]
    pub fn as_vector_view_mut(&mut self) -> VectorViewMut<'_, T> {
        VectorViewMut::from_slice(self.data)
    }

    /// Fallible zero-copy read access to a typed physical block.
    ///
    /// # Errors
    ///
    /// Returns [`OperatorError::SpaceMismatch`] or [`OperatorError::IndexOutOfBounds`] if `id`
    /// is not valid for this view's space.
    #[inline]
    pub fn try_block<Q: PhysicalQuantity<T>>(
        &self,
        id: &BlockId<Q>,
    ) -> Result<&[Q], OperatorError> {
        self.as_view().try_block(id)
    }

    /// Zero-copy read access to a typed physical block (`&[Q]`).
    #[inline]
    pub fn block<Q: PhysicalQuantity<T>>(&self, id: &BlockId<Q>) -> &[Q] {
        self.as_view().block(id)
    }

    /// Zero-copy mutable access to a typed physical block (`&mut [Q]`).
    #[inline]
    pub fn block_mut<Q: PhysicalQuantity<T>>(&mut self, id: &BlockId<Q>) -> &mut [Q] {
        self.try_block_mut(id)
            .expect("BlockId must belong to this PartitionedSpace")
    }

    /// Fallible zero-copy mutable access to a typed physical block.
    ///
    /// # Errors
    ///
    /// Returns [`OperatorError::SpaceMismatch`] or [`OperatorError::IndexOutOfBounds`] if `id`
    /// is not valid for this view's space.
    #[inline]
    pub fn try_block_mut<Q: PhysicalQuantity<T>>(
        &mut self,
        id: &BlockId<Q>,
    ) -> Result<&mut [Q], OperatorError> {
        self.space.validate_block(id)?;
        Ok(reinterpret_slice_mut::<T, Q>(&mut self.data[id.range()]))
    }
}

#[inline]
fn reinterpret_slice<T: KernelScalar, Q: PhysicalQuantity<T>>(slice: &[T]) -> &[Q] {
    <Q as thaum::ScalarStorage<T>>::from_scalars(slice)
}

#[inline]
fn reinterpret_slice_mut<T: KernelScalar, Q: PhysicalQuantity<T>>(slice: &mut [T]) -> &mut [Q] {
    <Q as thaum::ScalarStorage<T>>::from_scalars_mut(slice)
}

/// Sensitivities of a scalar objective `O`. A block with primal quantity `Q`
/// stores derivatives in units of `O / Q`. Only raw SI access bypasses that rule.
///
/// ```compile_fail
/// use thaum::f64::*;
/// use thaum_linalg::PartitionedSpace;
/// let mut space = PartitionedSpace::<f64>::builder();
/// let v = space.try_push_block::<Voltage>("node", 1).unwrap();
/// let mut gradient = space.build().dual_zeros::<Power>().unwrap();
/// gradient.try_block_mut(&v).unwrap()[0] = 4.0 * volt; // Requires current.
/// ```
#[derive(Debug, Clone)]
pub struct DualVector<T: KernelScalar, O: PhysicalQuantity<T>> {
    coordinates: PartitionedVector<T>,
    objective: PhantomData<fn() -> O>,
}

impl<T: KernelScalar, O: PhysicalQuantity<T>> DualVector<T, O> {
    /// Primal [`PartitionedSpace`] over which sensitivities are stored.
    pub fn space(&self) -> &PartitionedSpace<T> {
        self.coordinates.space()
    }

    /// Borrow the raw canonical-SI sensitivity coordinates.
    pub fn as_si(&self) -> &[T] {
        self.coordinates.as_raw()
    }

    /// Mutably borrow the raw canonical-SI sensitivity coordinates.
    pub fn as_si_mut(&mut self) -> &mut [T] {
        self.coordinates.as_raw_mut()
    }

    /// Fallible zero-copy read access to the sensitivity block in units of `O / Q`.
    ///
    /// # Errors
    ///
    /// Returns [`OperatorError::SpaceMismatch`] or [`OperatorError::IndexOutOfBounds`] if `id`
    /// is not valid for this vector's space.
    pub fn try_block<Q: PhysicalQuantity<T>>(
        &self,
        id: &BlockId<Q>,
    ) -> Result<&[O::Output], OperatorError>
    where
        O: std::ops::Div<Q>,
        O::Output: PhysicalQuantity<T>,
    {
        self.space().validate_block(id)?;
        Ok(reinterpret_slice(&self.as_si()[id.range()]))
    }

    /// Fallible zero-copy mutable access to the sensitivity block in units of `O / Q`.
    ///
    /// # Errors
    ///
    /// Returns [`OperatorError::SpaceMismatch`] or [`OperatorError::IndexOutOfBounds`] if `id`
    /// is not valid for this vector's space.
    pub fn try_block_mut<Q: PhysicalQuantity<T>>(
        &mut self,
        id: &BlockId<Q>,
    ) -> Result<&mut [O::Output], OperatorError>
    where
        O: std::ops::Div<Q>,
        O::Output: PhysicalQuantity<T>,
    {
        self.space().validate_block(id)?;
        Ok(reinterpret_slice_mut(&mut self.as_si_mut()[id.range()]))
    }
}
