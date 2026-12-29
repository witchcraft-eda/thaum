//! Cache-line and SIMD-aligned contiguous buffers for typed physical quantities
//! in pure `#![forbid(unsafe_code)]` Rust.

use alloc::vec::Vec;
use core::fmt;
use core::ops::{Deref, DerefMut, Index, IndexMut};

use thaum::{Coordinate, DotProduct, ShapeError, Zero};
use thaum_simd::SimdElement;

use crate::{VectorView, VectorViewMut};

/// Contiguous heap buffer of typed physical quantities whose starting address is
/// guaranteed aligned to `ALIGN` bytes (default `64 B` cache line; also supports
/// `128 B` Apple Silicon / dual-cache-line alignment) without any `unsafe` code.
///
/// Implements `Deref<Target = [Q]>`, `AsRef<[Q]>`, and `AsMut<[Q]>` so it
/// interoperates directly with `thaum-simd`, [`VectorView`], [`VectorViewMut`],
/// and [`DynamicVector<Q, AlignedQuantityBuffer<Q, ALIGN>>`](crate::DynamicVector).
///
/// ```
/// use thaum_arrays::f64::*;
/// use thaum_arrays::AlignedQuantityBuffer;
///
/// let mut buf: AlignedQuantityBuffer<Voltage, 64> =
///     AlignedQuantityBuffer::try_from_slice(&[1.0 * volt, 2.0 * volt, 3.0 * volt])?;
/// assert_eq!(buf.as_ptr() as usize % 64, 0);
///
/// buf.scale(2.0);
/// assert_eq!(buf.as_slice(), &[2.0 * volt, 4.0 * volt, 6.0 * volt]);
/// # Ok::<(), thaum_arrays::ShapeError>(())
/// ```
pub struct AlignedQuantityBuffer<Q, const ALIGN: usize = 64> {
    storage: Vec<Q>,
    offset: usize,
    len: usize,
}

impl<Q, const ALIGN: usize> AlignedQuantityBuffer<Q, ALIGN> {
    const CHECK_ALIGN: () = {
        assert!(
            ALIGN.is_power_of_two() && ALIGN >= 1,
            "AlignedQuantityBuffer ALIGN must be a non-zero power of two"
        );
    };

    /// Return the configured byte alignment (`ALIGN`).
    #[must_use]
    #[inline]
    pub const fn alignment() -> usize {
        let () = Self::CHECK_ALIGN;
        ALIGN
    }

    /// Create an empty aligned buffer with zero heap allocation.
    #[must_use]
    #[inline]
    pub const fn new() -> Self {
        let () = Self::CHECK_ALIGN;

        Self {
            storage: Vec::new(),
            offset: 0,
            len: 0,
        }
    }

    /// Allocate a buffer of `len` elements filled with `fill`, aligned to `ALIGN` bytes.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::AllocationFailed`] if reserving the aligned backing
    /// storage fails or `Q`'s layout cannot satisfy `ALIGN` byte alignment.
    pub fn try_filled(len: usize, fill: Q) -> Result<Self, ShapeError>
    where
        Q: Clone,
    {
        let () = Self::CHECK_ALIGN;

        if len == 0 {
            return Ok(Self::new());
        }

        let elem_size = core::mem::size_of::<Q>();
        let pad = if elem_size == 0 {
            0
        } else {
            (ALIGN / core::mem::align_of::<Q>()).max(1)
        };

        let total = len
            .checked_add(pad)
            .ok_or(ShapeError::AllocationFailed { elements: len })?;
        let mut storage = crate::reserved::<Q>(total)?;
        let offset = if elem_size == 0 {
            0
        } else {
            storage.as_ptr().align_offset(ALIGN)
        };

        if offset == usize::MAX || offset > pad {
            return Err(ShapeError::AllocationFailed { elements: len });
        }

        storage.resize(offset + len, fill);
        debug_assert_eq!(storage[offset..].as_ptr() as usize % ALIGN, 0);

        Ok(Self {
            storage,
            offset,
            len,
        })
    }

    /// Allocate an `ALIGN`-byte-aligned buffer of `len` zero quantities.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::AllocationFailed`] if allocation or alignment fails.
    pub fn try_zeros(len: usize) -> Result<Self, ShapeError>
    where
        Q: Zero + Clone,
    {
        Self::try_filled(len, Q::zero())
    }

    /// Allocate an `ALIGN`-byte-aligned buffer of `len` zero quantities.
    ///
    /// # Panics
    ///
    /// Panics if backing storage allocation or alignment fails.
    #[must_use]
    pub fn zeros(len: usize) -> Self
    where
        Q: Zero + Clone,
    {
        Self::try_zeros(len).expect("aligned quantity buffer allocation failed")
    }

    /// Construct an `ALIGN`-byte-aligned buffer by cloning elements from `values`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::AllocationFailed`] if allocation or alignment fails.
    pub fn try_from_slice(values: &[Q]) -> Result<Self, ShapeError>
    where
        Q: Clone,
    {
        let () = Self::CHECK_ALIGN;

        let Some(first) = values.first() else {
            return Ok(Self::new());
        };

        let len = values.len();
        let elem_size = core::mem::size_of::<Q>();
        let pad = if elem_size == 0 {
            0
        } else {
            (ALIGN / core::mem::align_of::<Q>()).max(1)
        };

        let total = len
            .checked_add(pad)
            .ok_or(ShapeError::AllocationFailed { elements: len })?;
        let mut storage = crate::reserved::<Q>(total)?;
        let offset = if elem_size == 0 {
            0
        } else {
            storage.as_ptr().align_offset(ALIGN)
        };

        if offset == usize::MAX || offset > pad {
            return Err(ShapeError::AllocationFailed { elements: len });
        }

        storage.resize(offset, first.clone());
        storage.extend_from_slice(values);
        debug_assert_eq!(storage[offset..].as_ptr() as usize % ALIGN, 0);

        Ok(Self {
            storage,
            offset,
            len,
        })
    }

    /// Construct an `ALIGN`-byte-aligned buffer by evaluating `f(i)` for `i in 0..len`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::AllocationFailed`] if allocation or alignment fails.
    pub fn try_from_fn(len: usize, mut f: impl FnMut(usize) -> Q) -> Result<Self, ShapeError>
    where
        Q: Zero + Clone,
    {
        let () = Self::CHECK_ALIGN;

        if len == 0 {
            return Ok(Self::new());
        }

        let elem_size = core::mem::size_of::<Q>();
        let pad = if elem_size == 0 {
            0
        } else {
            (ALIGN / core::mem::align_of::<Q>()).max(1)
        };

        let total = len
            .checked_add(pad)
            .ok_or(ShapeError::AllocationFailed { elements: len })?;
        let mut storage = crate::reserved::<Q>(total)?;
        let offset = if elem_size == 0 {
            0
        } else {
            storage.as_ptr().align_offset(ALIGN)
        };

        if offset == usize::MAX || offset > pad {
            return Err(ShapeError::AllocationFailed { elements: len });
        }

        storage.resize(offset, Q::zero());

        for i in 0..len {
            storage.push(f(i));
        }

        debug_assert_eq!(storage[offset..].as_ptr() as usize % ALIGN, 0);

        Ok(Self {
            storage,
            offset,
            len,
        })
    }

    /// Number of logical elements stored in the buffer.
    #[must_use]
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Return `true` if the buffer contains no elements.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Return `true` if the buffer is empty or its data pointer is aligned to `ALIGN` bytes.
    #[must_use]
    #[inline]
    pub fn is_aligned(&self) -> bool {
        self.len == 0 || (self.as_slice().as_ptr() as usize).is_multiple_of(ALIGN)
    }

    /// Borrow the aligned elements as a contiguous slice.
    #[must_use]
    #[inline]
    pub fn as_slice(&self) -> &[Q] {
        &self.storage[self.offset..self.offset + self.len]
    }

    /// Borrow the aligned elements as a mutable contiguous slice.
    #[must_use]
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [Q] {
        &mut self.storage[self.offset..self.offset + self.len]
    }

    /// Borrow an immutable [`VectorView`] of the aligned buffer.
    #[inline]
    pub fn view(&self) -> VectorView<'_, Q> {
        VectorView::from_slice(self.as_slice())
    }

    /// Borrow a mutable [`VectorViewMut`] of the aligned buffer.
    #[inline]
    pub fn view_mut(&mut self) -> VectorViewMut<'_, Q> {
        VectorViewMut::from_slice(self.as_mut_slice())
    }

    /// Convert into a tightly packed `Vec<Q>` by copying or shifting out the alignment prefix.
    #[must_use]
    pub fn into_vec(mut self) -> Vec<Q> {
        if self.offset == 0 {
            self.storage.truncate(self.len);
            return self.storage;
        }

        self.storage.drain(0..self.offset);
        self.storage.truncate(self.len);
        self.storage
    }
}

impl<Q, const ALIGN: usize> AlignedQuantityBuffer<Q, ALIGN>
where
    Q: SimdElement + Coordinate<Scalar = <Q as SimdElement>::Scalar>,
{
    /// SIMD elementwise in-place addition `self[i] += rhs[i]`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::LengthMismatch`] if `self.len() != rhs.len()`.
    pub fn try_add_assign(&mut self, rhs: &[Q]) -> Result<(), ShapeError> {
        thaum_simd::add_assign_slice(self.as_mut_slice(), rhs)
    }

    /// SIMD elementwise in-place subtraction `self[i] -= rhs[i]`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::LengthMismatch`] if `self.len() != rhs.len()`.
    pub fn try_sub_assign(&mut self, rhs: &[Q]) -> Result<(), ShapeError> {
        thaum_simd::sub_assign_slice(self.as_mut_slice(), rhs)
    }

    /// SIMD in-place scaling `self[i] *= factor`.
    pub fn scale(&mut self, factor: f64) {
        thaum_simd::scale_in_place(self.as_mut_slice(), factor);
    }

    /// SIMD in-place AXPY `self[i] += alpha * rhs[i]`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::LengthMismatch`] if `self.len() != rhs.len()`.
    pub fn axpy(&mut self, alpha: <Q as Coordinate>::Scalar, rhs: &[Q]) -> Result<(), ShapeError> {
        thaum_simd::axpy_slice(alpha, rhs, self.as_mut_slice())
    }

    /// SIMD compensated Euclidean `L2` norm preserving physical unit `Q`.
    #[must_use]
    pub fn norm_l2(&self) -> Q {
        thaum_simd::norm_l2(self.as_slice())
    }

    /// SIMD finiteness check across all elements.
    #[must_use]
    pub fn is_finite(&self) -> bool {
        thaum_simd::all_finite(self.as_slice())
    }

    /// SIMD compensated dot product preserving registered physical output unit.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::LengthMismatch`] if `self.len() != rhs.len()`.
    pub fn dot<R>(&self, rhs: &[R]) -> Result<<Q as DotProduct<R>>::Output, ShapeError>
    where
        Q: DotProduct<R>,
        R: Coordinate<Scalar = <Q as Coordinate>::Scalar>
            + SimdElement<Scalar = <Q as Coordinate>::Scalar>,
        <Q as DotProduct<R>>::Output: Coordinate<Scalar = <Q as Coordinate>::Scalar>,
    {
        thaum_simd::dot_blocked_neumaier(self.as_slice(), rhs)
    }
}

impl<Q, const ALIGN: usize> Default for AlignedQuantityBuffer<Q, ALIGN> {
    fn default() -> Self {
        Self::new()
    }
}

impl<Q: Clone, const ALIGN: usize> Clone for AlignedQuantityBuffer<Q, ALIGN> {
    fn clone(&self) -> Self {
        Self::try_from_slice(self.as_slice()).expect("aligned quantity buffer clone failed")
    }
}

impl<Q: PartialEq, const ALIGN: usize> PartialEq for AlignedQuantityBuffer<Q, ALIGN> {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<Q: Eq, const ALIGN: usize> Eq for AlignedQuantityBuffer<Q, ALIGN> {}

impl<Q: fmt::Debug, const ALIGN: usize> fmt::Debug for AlignedQuantityBuffer<Q, ALIGN> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AlignedQuantityBuffer")
            .field("align", &ALIGN)
            .field("data", &self.as_slice())
            .finish()
    }
}

impl<Q, const ALIGN: usize> Deref for AlignedQuantityBuffer<Q, ALIGN> {
    type Target = [Q];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl<Q, const ALIGN: usize> DerefMut for AlignedQuantityBuffer<Q, ALIGN> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_slice()
    }
}

impl<Q, const ALIGN: usize> AsRef<[Q]> for AlignedQuantityBuffer<Q, ALIGN> {
    #[inline]
    fn as_ref(&self) -> &[Q] {
        self.as_slice()
    }
}

impl<Q, const ALIGN: usize> AsMut<[Q]> for AlignedQuantityBuffer<Q, ALIGN> {
    #[inline]
    fn as_mut(&mut self) -> &mut [Q] {
        self.as_mut_slice()
    }
}

impl<Q, const ALIGN: usize> Index<usize> for AlignedQuantityBuffer<Q, ALIGN> {
    type Output = Q;

    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        &self.as_slice()[index]
    }
}

impl<Q, const ALIGN: usize> IndexMut<usize> for AlignedQuantityBuffer<Q, ALIGN> {
    #[inline]
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.as_mut_slice()[index]
    }
}
