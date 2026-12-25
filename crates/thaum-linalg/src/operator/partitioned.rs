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
    #[error("expected partitioned space {expected_space}, got {actual_space}")]
    SpaceMismatch {
        expected_space: u64,
        actual_space: u64,
    },
    #[error("expected vector length {expected}, got {actual}")]
    LengthMismatch { expected: usize, actual: usize },
    #[error("index {index} out of bounds for length {len}")]
    IndexOutOfBounds { index: usize, len: usize },
    #[error("incompatible stamp kind `{stamp_kind}` for row `{row_kind}` and column `{col_kind}`")]
    DimensionMismatch {
        row_kind: &'static str,
        col_kind: &'static str,
        stamp_kind: &'static str,
    },
    #[error("scale magnitude must be finite and strictly positive")]
    InvalidScale,
    #[error("triplet belongs to another assembly")]
    ForeignTriplet,
    #[error("slot belongs to another layout")]
    ForeignStampSlot,
    #[error("block {name} with {len} entries exceeds the capacity of this space")]
    BlockOverflow { name: &'static str, len: usize },
    #[cfg(feature = "sparse")]
    #[error(transparent)]
    Sparse(#[from] gemmstone_core::SolveError),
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
    pub name: &'static str,
    pub range: Range<usize>,
    pub kind_name: &'static str,
    pub kind: PhysicalKind,
    pub(crate) type_id: TypeId,
}

impl SpaceBlock {
    #[inline]
    pub fn len(&self) -> usize {
        self.range.len()
    }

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
    #[inline]
    pub fn block_index(&self) -> usize {
        self.block_index
    }

    #[inline]
    pub fn range(&self) -> Range<usize> {
        self.start..self.start + self.len
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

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
    pub fn builder() -> PartitionedSpaceBuilder<T> {
        PartitionedSpaceBuilder {
            space_id: NEXT_SPACE_ID.fetch_add(1, Ordering::Relaxed),
            blocks: Vec::new(),
            dim: 0,
            marker: PhantomData,
        }
    }

    #[inline]
    pub fn id(&self) -> u64 {
        self.space_id
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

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
    pub fn dual_zeros<O: PhysicalQuantity<T>>(&self) -> Result<DualVector<T, O>, OperatorError> {
        Ok(DualVector {
            coordinates: self.try_zeros()?,
            objective: PhantomData,
        })
    }

    /// Borrow a flat slice as a read-only [`PartitionedVectorView`].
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
    #[inline]
    pub fn space(&self) -> &PartitionedSpace<T> {
        &self.space
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    #[inline]
    pub fn fill_zero(&mut self) {
        self.data.fill(T::ZERO);
    }

    #[inline]
    pub fn as_raw(&self) -> &[T] {
        &self.data
    }

    #[inline]
    pub fn as_raw_mut(&mut self) -> &mut [T] {
        &mut self.data
    }

    #[inline]
    pub fn view(&self) -> PartitionedVectorView<'_, T> {
        PartitionedVectorView {
            space: &self.space,
            data: &self.data,
        }
    }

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
    #[inline]
    pub fn try_block<Q: PhysicalQuantity<T>>(
        &self,
        id: &BlockId<Q>,
    ) -> Result<&[Q], OperatorError> {
        self.space.validate_block(id)?;
        Ok(reinterpret_slice::<T, Q>(&self.data[id.range()]))
    }

    /// Fallible zero-copy mutable access to a typed physical block.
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
    pub fn try_add(&self, rhs: &Self) -> Result<Self, OperatorError> {
        self.check_same_space(rhs)?;
        let mut out = self.space.try_zeros()?;
        for ((dst, &a), &b) in out.data.iter_mut().zip(&self.data).zip(&rhs.data) {
            *dst = a + b;
        }
        Ok(out)
    }

    /// Elementwise difference `self - rhs`, verifying both vectors belong to the same space.
    pub fn try_sub(&self, rhs: &Self) -> Result<Self, OperatorError> {
        self.check_same_space(rhs)?;
        let mut out = self.space.try_zeros()?;
        for ((dst, &a), &b) in out.data.iter_mut().zip(&self.data).zip(&rhs.data) {
            *dst = a - b;
        }
        Ok(out)
    }

    /// In-place addition `self += rhs`, verifying space compatibility before mutating.
    pub fn add_assign_checked(&mut self, rhs: &Self) -> Result<(), OperatorError> {
        self.check_same_space(rhs)?;
        for (dst, &src) in self.data.iter_mut().zip(&rhs.data) {
            *dst += src;
        }
        Ok(())
    }

    /// In-place subtraction `self -= rhs`, verifying space compatibility before mutating.
    pub fn sub_assign_checked(&mut self, rhs: &Self) -> Result<(), OperatorError> {
        self.check_same_space(rhs)?;
        for (dst, &src) in self.data.iter_mut().zip(&rhs.data) {
            *dst -= src;
        }
        Ok(())
    }

    /// In-place AXPY `self += alpha * rhs`, verifying space compatibility before mutating.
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
    #[inline]
    pub fn space(self) -> &'a PartitionedSpace<T> {
        self.space
    }

    #[inline]
    pub fn as_raw(self) -> &'a [T] {
        self.data
    }

    #[inline]
    pub fn as_vector_view(self) -> VectorView<'a, T> {
        VectorView::from_slice(self.data)
    }

    #[inline]
    pub fn block<Q: PhysicalQuantity<T>>(self, id: &BlockId<Q>) -> &'a [Q] {
        self.try_block(id)
            .expect("BlockId must belong to this PartitionedSpace")
    }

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
    #[inline]
    pub fn space(&self) -> &'a PartitionedSpace<T> {
        self.space
    }

    #[inline]
    pub fn as_view(&self) -> PartitionedVectorView<'_, T> {
        PartitionedVectorView {
            space: self.space,
            data: self.data,
        }
    }

    #[inline]
    pub fn reborrow(&mut self) -> PartitionedVectorViewMut<'_, T> {
        PartitionedVectorViewMut {
            space: self.space,
            data: self.data,
        }
    }

    #[inline]
    pub fn as_raw(&self) -> &[T] {
        self.data
    }

    #[inline]
    pub fn as_raw_mut(&mut self) -> &mut [T] {
        self.data
    }

    #[inline]
    pub fn as_vector_view_mut(&mut self) -> VectorViewMut<'_, T> {
        VectorViewMut::from_slice(self.data)
    }

    #[inline]
    pub fn try_block<Q: PhysicalQuantity<T>>(
        &self,
        id: &BlockId<Q>,
    ) -> Result<&[Q], OperatorError> {
        self.as_view().try_block(id)
    }

    #[inline]
    pub fn block<Q: PhysicalQuantity<T>>(&self, id: &BlockId<Q>) -> &[Q] {
        self.as_view().block(id)
    }

    #[inline]
    pub fn block_mut<Q: PhysicalQuantity<T>>(&mut self, id: &BlockId<Q>) -> &mut [Q] {
        self.try_block_mut(id)
            .expect("BlockId must belong to this PartitionedSpace")
    }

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
    pub fn space(&self) -> &PartitionedSpace<T> {
        self.coordinates.space()
    }

    pub fn as_si(&self) -> &[T] {
        self.coordinates.as_raw()
    }

    pub fn as_si_mut(&mut self) -> &mut [T] {
        self.coordinates.as_raw_mut()
    }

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
