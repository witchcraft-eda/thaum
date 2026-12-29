//! SIMD-aligned multi-component typed 3D vector field containers in Struct-of-Arrays
//! ([`Field3SoA`]) and Array-of-Structures-of-Arrays ([`Field3AoSoA`]) layouts.
//!
//! All storage and kernels remain strictly `#![forbid(unsafe_code)]` and `#![no_std]` + `alloc`
//! compatible while dispatching contiguous lane arithmetic onto `thaum-simd`.

use alloc::vec::Vec;

use thaum::{Coordinate, CrossProduct, DotProduct, Elementary, Float, ShapeError, Vector, Zero};
use thaum_simd::SimdElement;

use crate::AlignedQuantityBuffer;

/// Multi-component typed 3D vector field stored as three separate SIMD-aligned
/// contiguous component buffers (`x`, `y`, `z`) in Struct-of-Arrays (`SoA`) layout.
///
/// ```
/// use thaum_arrays::f64::*;
/// use thaum_arrays::Field3SoA;
///
/// let mut field: Field3SoA<Velocity> = Field3SoA::from_aos(&[
///     [3.0 * meter_per_second, 4.0 * meter_per_second, 0.0 * meter_per_second],
///     [0.0 * meter_per_second, 5.0 * meter_per_second, 12.0 * meter_per_second],
/// ])?;
///
/// let mut mags = [Velocity::ZERO; 2];
/// field.magnitudes_into(&mut mags)?;
/// assert_eq!(mags, [5.0 * meter_per_second, 13.0 * meter_per_second]);
/// # Ok::<(), thaum_arrays::ShapeError>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Field3SoA<Q, const ALIGN: usize = 64> {
    x: AlignedQuantityBuffer<Q, ALIGN>,
    y: AlignedQuantityBuffer<Q, ALIGN>,
    z: AlignedQuantityBuffer<Q, ALIGN>,
}

impl<Q, const ALIGN: usize> Field3SoA<Q, ALIGN> {
    /// Create an empty 3D SoA field with zero heap allocation.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            x: AlignedQuantityBuffer::new(),
            y: AlignedQuantityBuffer::new(),
            z: AlignedQuantityBuffer::new(),
        }
    }

    /// Allocate a zero-initialized 3D SoA field of `len` vectors.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::AllocationFailed`] if aligned allocation fails.
    pub fn try_zeros(len: usize) -> Result<Self, ShapeError>
    where
        Q: Zero + Clone,
    {
        Ok(Self {
            x: AlignedQuantityBuffer::try_zeros(len)?,
            y: AlignedQuantityBuffer::try_zeros(len)?,
            z: AlignedQuantityBuffer::try_zeros(len)?,
        })
    }

    /// Allocate a zero-initialized 3D SoA field of `len` vectors.
    ///
    /// # Panics
    ///
    /// Panics if allocation fails.
    #[must_use]
    pub fn zeros(len: usize) -> Self
    where
        Q: Zero + Clone,
    {
        Self::try_zeros(len).expect("Field3SoA allocation failed")
    }

    /// Construct a 3D SoA field from separate `x`, `y`, and `z` component slices.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::LengthMismatch`] if the three slices differ in length,
    /// or [`ShapeError::AllocationFailed`] if allocation fails.
    pub fn from_components(x: &[Q], y: &[Q], z: &[Q]) -> Result<Self, ShapeError>
    where
        Q: Clone,
    {
        if x.len() != y.len() {
            return Err(ShapeError::LengthMismatch {
                expected: x.len(),
                actual: y.len(),
            });
        }

        if x.len() != z.len() {
            return Err(ShapeError::LengthMismatch {
                expected: x.len(),
                actual: z.len(),
            });
        }

        Ok(Self {
            x: AlignedQuantityBuffer::try_from_slice(x)?,
            y: AlignedQuantityBuffer::try_from_slice(y)?,
            z: AlignedQuantityBuffer::try_from_slice(z)?,
        })
    }

    /// Construct a 3D SoA field by transposing an Array-of-Structures slice `&[[Q; 3]]`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::AllocationFailed`] if allocation fails.
    pub fn from_aos(vectors: &[[Q; 3]]) -> Result<Self, ShapeError>
    where
        Q: Zero + Copy,
    {
        let n = vectors.len();
        let mut out = Self::try_zeros(n)?;
        let (xs, ys, zs) = out.components_mut();

        for (i, &[vx, vy, vz]) in vectors.iter().enumerate() {
            xs[i] = vx;
            ys[i] = vy;
            zs[i] = vz;
        }

        Ok(out)
    }

    /// Construct a 3D SoA field from fixed-size `thaum::Vector<Q, 3>` samples.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::AllocationFailed`] if allocation fails.
    pub fn from_vectors(vectors: &[Vector<Q, 3>]) -> Result<Self, ShapeError>
    where
        Q: Zero + Copy,
    {
        let n = vectors.len();
        let mut out = Self::try_zeros(n)?;
        let (xs, ys, zs) = out.components_mut();

        for (i, v) in vectors.iter().enumerate() {
            let arr = v.into_array();
            xs[i] = arr[0];
            ys[i] = arr[1];
            zs[i] = arr[2];
        }

        Ok(out)
    }

    /// Construct a 3D SoA field by evaluating `f(i) -> [x, y, z]` for `i in 0..len`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::AllocationFailed`] if allocation fails.
    pub fn try_from_fn(len: usize, mut f: impl FnMut(usize) -> [Q; 3]) -> Result<Self, ShapeError>
    where
        Q: Zero + Copy,
    {
        let mut out = Self::try_zeros(len)?;
        let (xs, ys, zs) = out.components_mut();

        for i in 0..len {
            let [vx, vy, vz] = f(i);
            xs[i] = vx;
            ys[i] = vy;
            zs[i] = vz;
        }

        Ok(out)
    }

    /// Number of 3D vector entries stored in this field.
    #[must_use]
    #[inline]
    pub const fn len(&self) -> usize {
        self.x.len()
    }

    /// Return `true` if the field contains no vectors.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.x.is_empty()
    }

    /// Borrow the contiguous aligned `x`-component slice.
    #[must_use]
    #[inline]
    pub fn x(&self) -> &[Q] {
        self.x.as_slice()
    }

    /// Borrow the contiguous aligned `y`-component slice.
    #[must_use]
    #[inline]
    pub fn y(&self) -> &[Q] {
        self.y.as_slice()
    }

    /// Borrow the contiguous aligned `z`-component slice.
    #[must_use]
    #[inline]
    pub fn z(&self) -> &[Q] {
        self.z.as_slice()
    }

    /// Borrow the mutable contiguous aligned `x`-component slice.
    #[must_use]
    #[inline]
    pub fn x_mut(&mut self) -> &mut [Q] {
        self.x.as_mut_slice()
    }

    /// Borrow the mutable contiguous aligned `y`-component slice.
    #[must_use]
    #[inline]
    pub fn y_mut(&mut self) -> &mut [Q] {
        self.y.as_mut_slice()
    }

    /// Borrow the mutable contiguous aligned `z`-component slice.
    #[must_use]
    #[inline]
    pub fn z_mut(&mut self) -> &mut [Q] {
        self.z.as_mut_slice()
    }

    /// Simultaneously borrow all three aligned component slices mutably.
    #[must_use]
    #[inline]
    pub fn components_mut(&mut self) -> (&mut [Q], &mut [Q], &mut [Q]) {
        (
            self.x.as_mut_slice(),
            self.y.as_mut_slice(),
            self.z.as_mut_slice(),
        )
    }

    /// Return `true` if all three component buffers satisfy `ALIGN`-byte alignment.
    #[must_use]
    #[inline]
    pub fn is_aligned(&self) -> bool {
        self.x.is_aligned() && self.y.is_aligned() && self.z.is_aligned()
    }

    /// Read the 3D vector at `index`, or `None` if out of bounds.
    #[must_use]
    #[inline]
    pub fn get(&self, index: usize) -> Option<[Q; 3]>
    where
        Q: Copy,
    {
        if index < self.len() {
            Some([self.x[index], self.y[index], self.z[index]])
        } else {
            None
        }
    }

    /// Overwrite the 3D vector at `index`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::LengthMismatch`] if `index >= self.len()`.
    pub fn set(&mut self, index: usize, value: [Q; 3]) -> Result<(), ShapeError> {
        if index >= self.len() {
            return Err(ShapeError::LengthMismatch {
                expected: self.len(),
                actual: index + 1,
            });
        }

        let [vx, vy, vz] = value;
        self.x[index] = vx;
        self.y[index] = vy;
        self.z[index] = vz;

        Ok(())
    }

    /// Transpose into an Array-of-Structures `Vec<[Q; 3]>`.
    #[must_use]
    pub fn to_aos(&self) -> Vec<[Q; 3]>
    where
        Q: Copy,
    {
        let mut out = Vec::with_capacity(self.len());

        for i in 0..self.len() {
            out.push([self.x[i], self.y[i], self.z[i]]);
        }

        out
    }

    /// Repack into a SIMD-tiled [`Field3AoSoA<Q, W>`] container.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::AllocationFailed`] if allocation fails.
    pub fn to_aosoa<const W: usize>(&self) -> Result<Field3AoSoA<Q, W>, ShapeError>
    where
        Q: Zero + Copy,
    {
        Field3AoSoA::from_soa(self)
    }
}

impl<Q, const ALIGN: usize> Default for Field3SoA<Q, ALIGN> {
    fn default() -> Self {
        Self::new()
    }
}

impl<Q, const ALIGN: usize> Field3SoA<Q, ALIGN>
where
    Q: SimdElement + Coordinate<Scalar = <Q as SimdElement>::Scalar>,
{
    /// SIMD elementwise in-place field addition `self += rhs`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::LengthMismatch`] if `self.len() != rhs.len()`.
    pub fn try_add_assign(&mut self, rhs: &Self) -> Result<(), ShapeError> {
        if self.len() != rhs.len() {
            return Err(ShapeError::LengthMismatch {
                expected: self.len(),
                actual: rhs.len(),
            });
        }

        self.x.try_add_assign(rhs.x())?;
        self.y.try_add_assign(rhs.y())?;
        self.z.try_add_assign(rhs.z())?;

        Ok(())
    }

    /// SIMD elementwise in-place field subtraction `self -= rhs`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::LengthMismatch`] if `self.len() != rhs.len()`.
    pub fn try_sub_assign(&mut self, rhs: &Self) -> Result<(), ShapeError> {
        if self.len() != rhs.len() {
            return Err(ShapeError::LengthMismatch {
                expected: self.len(),
                actual: rhs.len(),
            });
        }

        self.x.try_sub_assign(rhs.x())?;
        self.y.try_sub_assign(rhs.y())?;
        self.z.try_sub_assign(rhs.z())?;

        Ok(())
    }

    /// SIMD in-place field scaling `self *= factor`.
    pub fn scale(&mut self, factor: f64) {
        self.x.scale(factor);
        self.y.scale(factor);
        self.z.scale(factor);
    }

    /// SIMD in-place field AXPY `self += alpha * rhs`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::LengthMismatch`] if `self.len() != rhs.len()`.
    pub fn axpy(&mut self, alpha: <Q as Coordinate>::Scalar, rhs: &Self) -> Result<(), ShapeError> {
        if self.len() != rhs.len() {
            return Err(ShapeError::LengthMismatch {
                expected: self.len(),
                actual: rhs.len(),
            });
        }

        self.x.axpy(alpha, rhs.x())?;
        self.y.axpy(alpha, rhs.y())?;
        self.z.axpy(alpha, rhs.z())?;

        Ok(())
    }

    /// Return `true` iff every `x`, `y`, and `z` component is finite.
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }

    /// Overall Euclidean Frobenius norm across all `3 * len` field components via `thaum-simd`.
    #[must_use]
    pub fn frobenius_norm(&self) -> Q {
        let nx = self.x.norm_l2().into_si();
        let ny = self.y.norm_l2().into_si();
        let nz = self.z.norm_l2().into_si();
        let combined = thaum_simd::norm_l2(&[nx.to_f64(), ny.to_f64(), nz.to_f64()]);

        Q::from_si(<Q as Coordinate>::Scalar::from_f64(combined))
    }

    /// Compute per-point Euclidean vector magnitudes `out[i] = sqrt(x[i]^2 + y[i]^2 + z[i]^2)`
    /// into caller storage with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::LengthMismatch`] if `out.len() != self.len()`.
    pub fn magnitudes_into(&self, out: &mut [Q]) -> Result<(), ShapeError> {
        if out.len() != self.len() {
            return Err(ShapeError::LengthMismatch {
                expected: self.len(),
                actual: out.len(),
            });
        }

        for i in 0..self.len() {
            let vx = self.x[i].into_si().to_f64();
            let vy = self.y[i].into_si().to_f64();
            let vz = self.z[i].into_si().to_f64();
            let mag = Elementary::sqrt(vx * vx + vy * vy + vz * vz);
            out[i] = Q::from_si(<Q as Coordinate>::Scalar::from_f64(mag));
        }

        Ok(())
    }

    /// Compute per-point 3D dot products `out[i] = self_x[i]*rhs_x[i] + self_y[i]*rhs_y[i] + self_z[i]*rhs_z[i]`
    /// preserving registered [`DotProduct`] output units (for example `Length · Force -> Energy`)
    /// with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::LengthMismatch`] if `self`, `rhs`, and `out` differ in length.
    pub fn dot_field_into<R>(
        &self,
        rhs: &Field3SoA<R, ALIGN>,
        out: &mut [<Q as DotProduct<R>>::Output],
    ) -> Result<(), ShapeError>
    where
        Q: DotProduct<R>,
        R: SimdElement<Scalar = <Q as Coordinate>::Scalar>
            + Coordinate<Scalar = <Q as Coordinate>::Scalar>,
        <Q as DotProduct<R>>::Output: Coordinate<Scalar = <Q as Coordinate>::Scalar>,
    {
        if self.len() != rhs.len() {
            return Err(ShapeError::LengthMismatch {
                expected: self.len(),
                actual: rhs.len(),
            });
        }

        if self.len() != out.len() {
            return Err(ShapeError::LengthMismatch {
                expected: self.len(),
                actual: out.len(),
            });
        }

        for i in 0..self.len() {
            let px = self.x[i].into_si() * rhs.x()[i].into_si();
            let py = self.y[i].into_si() * rhs.y()[i].into_si();
            let pz = self.z[i].into_si() * rhs.z()[i].into_si();
            out[i] = <Q as DotProduct<R>>::Output::from_si(px + py + pz);
        }

        Ok(())
    }

    /// Compute per-point right-handed 3D cross products `out[i] = self[i] × rhs[i]`
    /// preserving registered [`CrossProduct`] units with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::LengthMismatch`] if `self`, `rhs`, and `out` differ in length.
    pub fn cross_into<R>(
        &self,
        rhs: &Field3SoA<R, ALIGN>,
        out: &mut Field3SoA<<Q as CrossProduct<R>>::Output, ALIGN>,
    ) -> Result<(), ShapeError>
    where
        Q: CrossProduct<R>,
        R: SimdElement<Scalar = <Q as Coordinate>::Scalar>
            + Coordinate<Scalar = <Q as Coordinate>::Scalar>,
        <Q as CrossProduct<R>>::Output: Coordinate<Scalar = <Q as Coordinate>::Scalar>,
    {
        if self.len() != rhs.len() {
            return Err(ShapeError::LengthMismatch {
                expected: self.len(),
                actual: rhs.len(),
            });
        }

        if self.len() != out.len() {
            return Err(ShapeError::LengthMismatch {
                expected: self.len(),
                actual: out.len(),
            });
        }

        let (ax, ay, az) = (self.x(), self.y(), self.z());
        let (bx, by, bz) = (rhs.x(), rhs.y(), rhs.z());
        let (ox, oy, oz) = out.components_mut();

        for i in 0..self.len() {
            let (ax_s, ay_s, az_s) = (ax[i].into_si(), ay[i].into_si(), az[i].into_si());
            let (bx_s, by_s, bz_s) = (bx[i].into_si(), by[i].into_si(), bz[i].into_si());

            ox[i] = <Q as CrossProduct<R>>::Output::from_si(ay_s * bz_s - az_s * by_s);
            oy[i] = <Q as CrossProduct<R>>::Output::from_si(az_s * bx_s - ax_s * bz_s);
            oz[i] = <Q as CrossProduct<R>>::Output::from_si(ax_s * by_s - ay_s * bx_s);
        }

        Ok(())
    }
}

/// Single SIMD-tiled `W`-wide block of `(x, y, z)` lanes inside [`Field3AoSoA`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Field3Block<Q, const W: usize> {
    /// Contiguous SIMD lane of `W` `x`-components.
    pub x: [Q; W],
    /// Contiguous SIMD lane of `W` `y`-components.
    pub y: [Q; W],
    /// Contiguous SIMD lane of `W` `z`-components.
    pub z: [Q; W],
}

impl<Q: Zero + Copy, const W: usize> Field3Block<Q, W> {
    /// Construct a zero-initialized SIMD block.
    #[must_use]
    pub fn zeros() -> Self {
        Self {
            x: [Q::zero(); W],
            y: [Q::zero(); W],
            z: [Q::zero(); W],
        }
    }
}

/// Multi-component typed 3D vector field in Array-of-Structures-of-Arrays (`AoSoA`)
/// layout packing `W` contiguous SIMD lanes per block (`[x; W], [y; W], [z; W]`).
///
/// Combines spatial cache locality of `(x, y, z)` within each block with full
/// horizontal SIMD vectorization across `W` lanes (for example `W = 4` or `W = 8`).
/// Tail padding lanes in the final partial block are always zero-initialized.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Field3AoSoA<Q, const W: usize = 8> {
    blocks: Vec<Field3Block<Q, W>>,
    len: usize,
}

impl<Q, const W: usize> Field3AoSoA<Q, W> {
    const CHECK_WIDTH: () = {
        assert!(W > 0, "Field3AoSoA lane width W must be non-zero");
    };

    /// Return the compile-time SIMD lane width `W`.
    #[must_use]
    #[inline]
    pub const fn lane_width() -> usize {
        let () = Self::CHECK_WIDTH;
        W
    }

    /// Create an empty AoSoA field with zero heap allocation.
    #[must_use]
    #[inline]
    pub const fn new() -> Self {
        let () = Self::CHECK_WIDTH;

        Self {
            blocks: Vec::new(),
            len: 0,
        }
    }

    /// Allocate a zero-initialized AoSoA field of `len` vectors.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::AllocationFailed`] if reserving the block vector fails.
    pub fn try_zeros(len: usize) -> Result<Self, ShapeError>
    where
        Q: Zero + Copy,
    {
        let () = Self::CHECK_WIDTH;
        let num_blocks = len.div_ceil(W);
        let mut blocks = crate::reserved::<Field3Block<Q, W>>(num_blocks)?;
        blocks.resize(num_blocks, Field3Block::zeros());

        Ok(Self { blocks, len })
    }

    /// Allocate a zero-initialized AoSoA field of `len` vectors.
    ///
    /// # Panics
    ///
    /// Panics if allocation fails.
    #[must_use]
    pub fn zeros(len: usize) -> Self
    where
        Q: Zero + Copy,
    {
        Self::try_zeros(len).expect("Field3AoSoA allocation failed")
    }

    /// Pack separate `x`, `y`, and `z` component slices into `W`-wide AoSoA blocks.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::LengthMismatch`] if the slices differ in length,
    /// or [`ShapeError::AllocationFailed`] if allocation fails.
    pub fn from_components(x: &[Q], y: &[Q], z: &[Q]) -> Result<Self, ShapeError>
    where
        Q: Zero + Copy,
    {
        if x.len() != y.len() {
            return Err(ShapeError::LengthMismatch {
                expected: x.len(),
                actual: y.len(),
            });
        }

        if x.len() != z.len() {
            return Err(ShapeError::LengthMismatch {
                expected: x.len(),
                actual: z.len(),
            });
        }

        let n = x.len();
        let mut out = Self::try_zeros(n)?;

        for (b_idx, block) in out.blocks.iter_mut().enumerate() {
            let base = b_idx * W;
            let count = (n - base).min(W);
            block.x[..count].copy_from_slice(&x[base..base + count]);
            block.y[..count].copy_from_slice(&y[base..base + count]);
            block.z[..count].copy_from_slice(&z[base..base + count]);
        }

        Ok(out)
    }

    /// Pack an Array-of-Structures slice `&[[Q; 3]]` into `W`-wide AoSoA blocks.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::AllocationFailed`] if allocation fails.
    pub fn from_aos(vectors: &[[Q; 3]]) -> Result<Self, ShapeError>
    where
        Q: Zero + Copy,
    {
        let n = vectors.len();
        let mut out = Self::try_zeros(n)?;

        for (i, &[vx, vy, vz]) in vectors.iter().enumerate() {
            let b = i / W;
            let lane = i % W;
            out.blocks[b].x[lane] = vx;
            out.blocks[b].y[lane] = vy;
            out.blocks[b].z[lane] = vz;
        }

        Ok(out)
    }

    /// Pack a [`Field3SoA`] container into `W`-wide AoSoA blocks.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::AllocationFailed`] if allocation fails.
    pub fn from_soa<const ALIGN: usize>(soa: &Field3SoA<Q, ALIGN>) -> Result<Self, ShapeError>
    where
        Q: Zero + Copy,
    {
        Self::from_components(soa.x(), soa.y(), soa.z())
    }

    /// Number of logical 3D vectors stored in this field.
    #[must_use]
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Return `true` if the field contains no vectors.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Number of `W`-wide SIMD blocks backing this field (`ceil(len / W)`).
    #[must_use]
    #[inline]
    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    /// Borrow the packed AoSoA SIMD blocks.
    #[must_use]
    #[inline]
    pub fn blocks(&self) -> &[Field3Block<Q, W>] {
        &self.blocks
    }

    /// Borrow the packed AoSoA SIMD blocks mutably.
    #[must_use]
    #[inline]
    pub fn blocks_mut(&mut self) -> &mut [Field3Block<Q, W>] {
        &mut self.blocks
    }

    /// Read the 3D vector at `index`, or `None` if out of bounds.
    #[must_use]
    #[inline]
    pub fn get(&self, index: usize) -> Option<[Q; 3]>
    where
        Q: Copy,
    {
        if index < self.len {
            let block = &self.blocks[index / W];
            let lane = index % W;

            Some([block.x[lane], block.y[lane], block.z[lane]])
        } else {
            None
        }
    }

    /// Overwrite the 3D vector at `index`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::LengthMismatch`] if `index >= self.len()`.
    pub fn set(&mut self, index: usize, value: [Q; 3]) -> Result<(), ShapeError> {
        if index >= self.len {
            return Err(ShapeError::LengthMismatch {
                expected: self.len,
                actual: index + 1,
            });
        }

        let block = &mut self.blocks[index / W];
        let lane = index % W;
        let [vx, vy, vz] = value;
        block.x[lane] = vx;
        block.y[lane] = vy;
        block.z[lane] = vz;

        Ok(())
    }

    /// Unpack into an aligned [`Field3SoA`] container.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::AllocationFailed`] if aligned allocation fails.
    pub fn to_soa<const ALIGN: usize>(&self) -> Result<Field3SoA<Q, ALIGN>, ShapeError>
    where
        Q: Zero + Copy,
    {
        let mut out = Field3SoA::try_zeros(self.len)?;
        let (xs, ys, zs) = out.components_mut();

        for (b_idx, block) in self.blocks.iter().enumerate() {
            let base = b_idx * W;
            let count = (self.len - base).min(W);
            xs[base..base + count].copy_from_slice(&block.x[..count]);
            ys[base..base + count].copy_from_slice(&block.y[..count]);
            zs[base..base + count].copy_from_slice(&block.z[..count]);
        }

        Ok(out)
    }

    /// Unpack into an Array-of-Structures `Vec<[Q; 3]>`.
    #[must_use]
    pub fn to_aos(&self) -> Vec<[Q; 3]>
    where
        Q: Copy,
    {
        let mut out = Vec::with_capacity(self.len);

        for (b_idx, block) in self.blocks.iter().enumerate() {
            let base = b_idx * W;
            let count = (self.len - base).min(W);

            for lane in 0..count {
                out.push([block.x[lane], block.y[lane], block.z[lane]]);
            }
        }

        out
    }

    #[inline]
    fn clear_tail_padding(&mut self)
    where
        Q: Zero + Copy,
    {
        let rem = self.len % W;

        if rem != 0
            && let Some(last) = self.blocks.last_mut()
        {
            for lane in rem..W {
                last.x[lane] = Q::zero();
                last.y[lane] = Q::zero();
                last.z[lane] = Q::zero();
            }
        }
    }
}

impl<Q, const W: usize> Default for Field3AoSoA<Q, W> {
    fn default() -> Self {
        Self::new()
    }
}

impl<Q, const W: usize> Field3AoSoA<Q, W>
where
    Q: SimdElement + Coordinate<Scalar = <Q as SimdElement>::Scalar> + Zero,
{
    /// SIMD block-wise in-place field addition `self += rhs`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::LengthMismatch`] if `self.len() != rhs.len()`.
    pub fn try_add_assign(&mut self, rhs: &Self) -> Result<(), ShapeError> {
        if self.len != rhs.len {
            return Err(ShapeError::LengthMismatch {
                expected: self.len,
                actual: rhs.len,
            });
        }

        for (dst, src) in self.blocks.iter_mut().zip(&rhs.blocks) {
            thaum_simd::add_assign_slice(&mut dst.x, &src.x)?;
            thaum_simd::add_assign_slice(&mut dst.y, &src.y)?;
            thaum_simd::add_assign_slice(&mut dst.z, &src.z)?;
        }

        self.clear_tail_padding();
        Ok(())
    }

    /// SIMD block-wise in-place field subtraction `self -= rhs`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::LengthMismatch`] if `self.len() != rhs.len()`.
    pub fn try_sub_assign(&mut self, rhs: &Self) -> Result<(), ShapeError> {
        if self.len != rhs.len {
            return Err(ShapeError::LengthMismatch {
                expected: self.len,
                actual: rhs.len,
            });
        }

        for (dst, src) in self.blocks.iter_mut().zip(&rhs.blocks) {
            thaum_simd::sub_assign_slice(&mut dst.x, &src.x)?;
            thaum_simd::sub_assign_slice(&mut dst.y, &src.y)?;
            thaum_simd::sub_assign_slice(&mut dst.z, &src.z)?;
        }

        self.clear_tail_padding();
        Ok(())
    }

    /// SIMD block-wise in-place scaling `self *= factor`.
    pub fn scale(&mut self, factor: f64) {
        for block in &mut self.blocks {
            thaum_simd::scale_in_place(&mut block.x, factor);
            thaum_simd::scale_in_place(&mut block.y, factor);
            thaum_simd::scale_in_place(&mut block.z, factor);
        }

        self.clear_tail_padding();
    }

    /// SIMD block-wise in-place AXPY `self += alpha * rhs`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::LengthMismatch`] if `self.len() != rhs.len()`.
    pub fn axpy(&mut self, alpha: <Q as Coordinate>::Scalar, rhs: &Self) -> Result<(), ShapeError> {
        if self.len != rhs.len {
            return Err(ShapeError::LengthMismatch {
                expected: self.len,
                actual: rhs.len,
            });
        }

        for (dst, src) in self.blocks.iter_mut().zip(&rhs.blocks) {
            thaum_simd::axpy_slice(alpha, &src.x, &mut dst.x)?;
            thaum_simd::axpy_slice(alpha, &src.y, &mut dst.y)?;
            thaum_simd::axpy_slice(alpha, &src.z, &mut dst.z)?;
        }

        self.clear_tail_padding();
        Ok(())
    }

    /// Return `true` iff every active `(x, y, z)` component is finite.
    #[must_use]
    pub fn is_finite(&self) -> bool {
        for (b_idx, block) in self.blocks.iter().enumerate() {
            let base = b_idx * W;
            let count = (self.len - base).min(W);

            if !thaum_simd::all_finite(&block.x[..count])
                || !thaum_simd::all_finite(&block.y[..count])
                || !thaum_simd::all_finite(&block.z[..count])
            {
                return false;
            }
        }

        true
    }

    /// Overall Euclidean Frobenius norm across all `3 * len` active components via `thaum-simd`.
    #[must_use]
    pub fn frobenius_norm(&self) -> Q {
        let mut norm_acc = 0.0_f64;

        for (b_idx, block) in self.blocks.iter().enumerate() {
            let base = b_idx * W;
            let count = (self.len - base).min(W);
            let nx = thaum_simd::norm_l2(&block.x[..count]).into_si().to_f64();
            let ny = thaum_simd::norm_l2(&block.y[..count]).into_si().to_f64();
            let nz = thaum_simd::norm_l2(&block.z[..count]).into_si().to_f64();
            norm_acc = thaum_simd::norm_l2(&[norm_acc, nx, ny, nz]);
        }

        Q::from_si(<Q as Coordinate>::Scalar::from_f64(norm_acc))
    }

    /// Compute per-point Euclidean vector magnitudes `out[i] = sqrt(x[i]^2 + y[i]^2 + z[i]^2)`
    /// into caller storage with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::LengthMismatch`] if `out.len() != self.len()`.
    pub fn magnitudes_into(&self, out: &mut [Q]) -> Result<(), ShapeError> {
        if out.len() != self.len {
            return Err(ShapeError::LengthMismatch {
                expected: self.len,
                actual: out.len(),
            });
        }

        for (b_idx, block) in self.blocks.iter().enumerate() {
            let base = b_idx * W;
            let count = (self.len - base).min(W);

            for lane in 0..count {
                let vx = block.x[lane].into_si().to_f64();
                let vy = block.y[lane].into_si().to_f64();
                let vz = block.z[lane].into_si().to_f64();
                let mag = Elementary::sqrt(vx * vx + vy * vy + vz * vz);
                out[base + lane] = Q::from_si(<Q as Coordinate>::Scalar::from_f64(mag));
            }
        }

        Ok(())
    }

    /// Compute per-point 3D dot products preserving registered [`DotProduct`] output units.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::LengthMismatch`] if `self`, `rhs`, and `out` differ in length.
    pub fn dot_field_into<R>(
        &self,
        rhs: &Field3AoSoA<R, W>,
        out: &mut [<Q as DotProduct<R>>::Output],
    ) -> Result<(), ShapeError>
    where
        Q: DotProduct<R>,
        R: SimdElement<Scalar = <Q as Coordinate>::Scalar>
            + Coordinate<Scalar = <Q as Coordinate>::Scalar>
            + Zero,
        <Q as DotProduct<R>>::Output: Coordinate<Scalar = <Q as Coordinate>::Scalar>,
    {
        if self.len != rhs.len {
            return Err(ShapeError::LengthMismatch {
                expected: self.len,
                actual: rhs.len,
            });
        }

        if self.len != out.len() {
            return Err(ShapeError::LengthMismatch {
                expected: self.len,
                actual: out.len(),
            });
        }

        for (b_idx, (a, b)) in self.blocks.iter().zip(&rhs.blocks).enumerate() {
            let base = b_idx * W;
            let count = (self.len - base).min(W);

            for lane in 0..count {
                let px = a.x[lane].into_si() * b.x[lane].into_si();
                let py = a.y[lane].into_si() * b.y[lane].into_si();
                let pz = a.z[lane].into_si() * b.z[lane].into_si();
                out[base + lane] = <Q as DotProduct<R>>::Output::from_si(px + py + pz);
            }
        }

        Ok(())
    }

    /// Compute per-point right-handed 3D cross products `out[i] = self[i] × rhs[i]`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::LengthMismatch`] if `self`, `rhs`, and `out` differ in length.
    pub fn cross_into<R>(
        &self,
        rhs: &Field3AoSoA<R, W>,
        out: &mut Field3AoSoA<<Q as CrossProduct<R>>::Output, W>,
    ) -> Result<(), ShapeError>
    where
        Q: CrossProduct<R>,
        R: SimdElement<Scalar = <Q as Coordinate>::Scalar>
            + Coordinate<Scalar = <Q as Coordinate>::Scalar>
            + Zero,
        <Q as CrossProduct<R>>::Output: Coordinate<Scalar = <Q as Coordinate>::Scalar> + Zero,
    {
        if self.len != rhs.len {
            return Err(ShapeError::LengthMismatch {
                expected: self.len,
                actual: rhs.len,
            });
        }

        if self.len != out.len {
            return Err(ShapeError::LengthMismatch {
                expected: self.len,
                actual: out.len,
            });
        }

        for (b_idx, ((a, b), dst)) in self
            .blocks
            .iter()
            .zip(&rhs.blocks)
            .zip(&mut out.blocks)
            .enumerate()
        {
            let base = b_idx * W;
            let count = (self.len - base).min(W);

            for lane in 0..count {
                let (ax, ay, az) = (
                    a.x[lane].into_si(),
                    a.y[lane].into_si(),
                    a.z[lane].into_si(),
                );
                let (bx, by, bz) = (
                    b.x[lane].into_si(),
                    b.y[lane].into_si(),
                    b.z[lane].into_si(),
                );

                dst.x[lane] = <Q as CrossProduct<R>>::Output::from_si(ay * bz - az * by);
                dst.y[lane] = <Q as CrossProduct<R>>::Output::from_si(az * bx - ax * bz);
                dst.z[lane] = <Q as CrossProduct<R>>::Output::from_si(ax * by - ay * bx);
            }
        }

        out.clear_tail_padding();
        Ok(())
    }
}
