use super::{QuantityVectorViewExt, ShapeError, VectorView, VectorViewMut};
use alloc::{boxed::Box, sync::Arc, vec::Vec};
use core::marker::PhantomData;
use core::ops::{Add, Deref, Div, DivAssign, Index, IndexMut, Mul, MulAssign, Neg, Range, Sub};
use thaum::Vector;
use thaum::Zero;

/// An owned fixed-length runtime vector. The default buffer is `Box<[Q]>`;
/// [`SharedVector`] uses `Arc<Box<[Q]>>`. Storage imposes no arithmetic bounds on `Q`.
/// Traversal and numerical operations live on [`VectorView`] and [`VectorViewMut`].
///
/// Numerical methods borrow their input; products validate lengths before work.
/// ```
/// use thaum::assert_close;
/// use thaum_arrays::f64::*;
/// let displacement = DynamicVector::from_vec(vec![3.0 * meter, 4.0 * meter]);
/// let force = DynamicVector::from_vec(vec![2.0 * newton, -1.0 * newton]);
/// assert_eq!(displacement.view().norm(), 5.0 * meter);
/// let work: Energy = displacement.view().dot_accurate(force.view())?;
/// assert_eq!(work, 2.0 * joule);
/// let tolerance = Tolerance::from_absolute(1.0 * millimeter)?;
/// assert_close!(&displacement, &displacement, tolerance);
/// let direction = displacement.view().try_normalized()?;
/// assert!((direction.view().norm() - 1.0).abs() < 1e-14);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// Tolerance units must match the components:
/// ```compile_fail
/// use thaum::assert_close;
/// use thaum_arrays::f64::*;
/// let lengths = DynamicVector::from_vec(vec![1.0 * meter]);
/// let tolerance = Tolerance::from_absolute(1.0 * second).unwrap();
/// assert_close!(&lengths, &lengths, tolerance);
/// ```
#[derive(PartialEq, Eq)]
pub struct DynamicVector<Q, B = Box<[Q]>> {
    data: B,
    component: PhantomData<Q>,
}

/// A fixed-length vector with shared ownership. Cloning shares its allocation
/// without cloning components. Numerical operations live on borrowed views.
///
/// Shared ownership retains Arc's thread-safety requirements:
/// ```compile_fail
/// use std::{cell::Cell, sync::Arc};
/// use thaum_arrays::SharedVector;
/// let shared = SharedVector::from_arc(Arc::new(vec![Cell::new(1)].into_boxed_slice()));
/// std::thread::spawn(move || drop(shared));
/// ```
pub type SharedVector<Q> = DynamicVector<Q, Arc<Box<[Q]>>>;

impl<Q, B: core::fmt::Debug> core::fmt::Debug for DynamicVector<Q, B> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DynamicVector")
            .field("data", &self.data)
            .finish()
    }
}

impl<Q, B: Clone> Clone for DynamicVector<Q, B> {
    fn clone(&self) -> Self {
        Self {
            data: self.data.clone(),
            component: PhantomData,
        }
    }
}

impl<Q> DynamicVector<Q> {
    /// Construct components in index order. The closure selects the component
    /// type; annotate bare floats when a precision is needed.
    pub fn from_fn(len: usize, f: impl FnMut(usize) -> Q) -> Self {
        Self::try_from_fn(len, f).expect("vector allocation failed")
    }

    /// Reserve storage before calling the initializer.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::AllocationFailed`] if reserving `len` elements fails.
    pub fn try_from_fn(len: usize, f: impl FnMut(usize) -> Q) -> Result<Self, thaum::ShapeError> {
        let mut data = crate::reserved(len)?;
        data.extend((0..len).map(f));
        Ok(Self::from(data))
    }

    /// Convert this vector into a standard `Vec<Q>`.
    pub fn into_vec(self) -> Vec<Q> {
        self.data.into_vec()
    }

    /// Adopt an owned boxed slice as a [`DynamicVector`] without copying.
    pub fn from_boxed_slice(data: Box<[Q]>) -> Self {
        Self {
            data,
            component: PhantomData,
        }
    }

    /// Transfer the fixed-length buffer without allocating or moving components.
    pub fn into_boxed_slice(self) -> Box<[Q]> {
        self.data
    }

    /// Share the buffer descriptor without moving or cloning components.
    /// Only the Arc control allocation is new.
    pub fn into_shared(self) -> SharedVector<Q> {
        SharedVector::from_arc(Arc::new(self.data))
    }

    /// Borrow the elements as a mutable contiguous slice.
    pub fn as_mut_slice(&mut self) -> &mut [Q] {
        &mut self.data
    }

    /// Borrow a mutable view of this vector.
    pub fn view_mut(&mut self) -> VectorViewMut<'_, Q> {
        VectorViewMut::from_slice(&mut self.data)
    }

    /// Borrow a mutable contiguous sub-range of this vector.
    ///
    /// # Errors
    ///
    /// Returns a [`ShapeError`] if `range` is inverted or out of bounds.
    pub fn slice_mut(&mut self, range: Range<usize>) -> Result<VectorViewMut<'_, Q>, ShapeError> {
        self.view_mut().into_slice(range)
    }

    /// Add `rhs` elementwise into `self`. Rejects length mismatches before mutating.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::LengthMismatch`] if `self.len() != rhs.len()`.
    pub fn try_add_assign<R, C>(&mut self, rhs: &DynamicVector<R, C>) -> Result<(), ShapeError>
    where
        Q: Copy + Add<R, Output = Q>,
        R: Copy,
        C: Deref,
        C::Target: AsRef<[R]>,
    {
        if self.len() != rhs.len() {
            return Err(ShapeError::LengthMismatch {
                expected: self.len(),
                actual: rhs.len(),
            });
        }
        for (dst, &src) in self.data.iter_mut().zip(rhs.as_slice()) {
            *dst = *dst + src;
        }
        Ok(())
    }

    /// Subtract `rhs` elementwise from `self`. Rejects length mismatches before mutating.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::LengthMismatch`] if `self.len() != rhs.len()`.
    pub fn try_sub_assign<R, C>(&mut self, rhs: &DynamicVector<R, C>) -> Result<(), ShapeError>
    where
        Q: Copy + Sub<R, Output = Q>,
        R: Copy,
        C: Deref,
        C::Target: AsRef<[R]>,
    {
        if self.len() != rhs.len() {
            return Err(ShapeError::LengthMismatch {
                expected: self.len(),
                actual: rhs.len(),
            });
        }
        for (dst, &src) in self.data.iter_mut().zip(rhs.as_slice()) {
            *dst = *dst - src;
        }
        Ok(())
    }

    /// Compute `self += alpha * rhs` in place. Rejects length mismatches before mutating.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::LengthMismatch`] if `self.len() != rhs.len()`.
    pub fn axpy<S, R, C>(&mut self, alpha: S, rhs: &DynamicVector<R, C>) -> Result<(), ShapeError>
    where
        S: Copy + Mul<R>,
        R: Copy,
        Q: Copy + Add<S::Output, Output = Q>,
        C: Deref,
        C::Target: AsRef<[R]>,
    {
        if self.len() != rhs.len() {
            return Err(ShapeError::LengthMismatch {
                expected: self.len(),
                actual: rhs.len(),
            });
        }
        for (dst, &src) in self.data.iter_mut().zip(rhs.as_slice()) {
            *dst = *dst + alpha * src;
        }
        Ok(())
    }

    /// Scale every element of `self` in place by `factor`.
    pub fn scale<S>(&mut self, factor: S)
    where
        S: Copy,
        Q: Copy + Mul<S, Output = Q>,
    {
        for dst in &mut self.data {
            *dst = *dst * factor;
        }
    }

    /// SIMD-accelerated in-place elementwise addition `self += rhs` via `thaum-simd`.
    /// Rejects length mismatches before mutating `self`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::LengthMismatch`] if `self.len() != rhs.len()`.
    pub fn try_add_assign_simd<C>(&mut self, rhs: &DynamicVector<Q, C>) -> Result<(), ShapeError>
    where
        Q: thaum_simd::SimdElement
            + thaum::Coordinate<Scalar = <Q as thaum_simd::SimdElement>::Scalar>,
        C: Deref,
        C::Target: AsRef<[Q]>,
    {
        thaum_simd::add_assign_slice(&mut self.data, rhs.as_slice())
    }

    /// SIMD-accelerated in-place elementwise subtraction `self -= rhs` via `thaum-simd`.
    /// Rejects length mismatches before mutating `self`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::LengthMismatch`] if `self.len() != rhs.len()`.
    pub fn try_sub_assign_simd<C>(&mut self, rhs: &DynamicVector<Q, C>) -> Result<(), ShapeError>
    where
        Q: thaum_simd::SimdElement
            + thaum::Coordinate<Scalar = <Q as thaum_simd::SimdElement>::Scalar>,
        C: Deref,
        C::Target: AsRef<[Q]>,
    {
        thaum_simd::sub_assign_slice(&mut self.data, rhs.as_slice())
    }

    /// SIMD-accelerated in-place AXPY `self += alpha * rhs` via `thaum-simd`.
    /// Rejects length mismatches before mutating `self`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::LengthMismatch`] if `self.len() != rhs.len()`.
    pub fn axpy_simd<C>(
        &mut self,
        alpha: <Q as thaum::Coordinate>::Scalar,
        rhs: &DynamicVector<Q, C>,
    ) -> Result<(), ShapeError>
    where
        Q: thaum_simd::SimdElement
            + thaum::Coordinate<Scalar = <Q as thaum_simd::SimdElement>::Scalar>,
        C: Deref,
        C::Target: AsRef<[Q]>,
    {
        thaum_simd::axpy_slice(alpha, rhs.as_slice(), &mut self.data)
    }

    /// SIMD-accelerated in-place scaling `self *= factor` via `thaum-simd`.
    pub fn scale_simd(&mut self, factor: f64)
    where
        Q: thaum_simd::SimdElement
            + thaum::Coordinate<Scalar = <Q as thaum_simd::SimdElement>::Scalar>,
    {
        thaum_simd::scale_in_place(&mut self.data, factor);
    }

    /// SIMD-accelerated compensated dot product via `thaum-simd`, preserving registered
    /// [`thaum::DotProduct`] output units.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::LengthMismatch`] if `self.len() != rhs.len()`.
    pub fn dot_simd<R, C>(
        &self,
        rhs: &DynamicVector<R, C>,
    ) -> Result<<Q as thaum::DotProduct<R>>::Output, ShapeError>
    where
        Q: thaum_simd::SimdElement
            + thaum::Coordinate<Scalar = <Q as thaum_simd::SimdElement>::Scalar>
            + thaum::DotProduct<R>,
        R: thaum_simd::SimdElement<Scalar = <Q as thaum::Coordinate>::Scalar>
            + thaum::Coordinate<Scalar = <Q as thaum::Coordinate>::Scalar>,
        <Q as thaum::DotProduct<R>>::Output:
            thaum::Coordinate<Scalar = <Q as thaum::Coordinate>::Scalar>,
        C: Deref,
        C::Target: AsRef<[R]>,
    {
        thaum_simd::dot_blocked_neumaier(&self.data, rhs.as_slice())
    }

    /// SIMD-accelerated overflow-safe compensated Euclidean `L2` norm via `thaum-simd`.
    #[must_use]
    pub fn norm_l2_simd(&self) -> Q
    where
        Q: thaum_simd::SimdElement
            + thaum::Coordinate<Scalar = <Q as thaum_simd::SimdElement>::Scalar>,
    {
        thaum_simd::norm_l2(&self.data)
    }

    /// Transform each component by `f`, returning a new vector.
    pub fn map<T>(self, f: impl FnMut(Q) -> T) -> DynamicVector<T> {
        DynamicVector::from(self.data.into_iter().map(f).collect::<Vec<_>>())
    }
}

impl<Q: Zero + Clone> DynamicVector<Q> {
    /// Allocate a vector of `len` zeros.
    pub fn zeros(len: usize) -> Self {
        Self::try_zeros(len).expect("vector allocation failed")
    }

    /// Allocate a zero vector, reporting capacity and reservation failures.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::AllocationFailed`] if reserving `len` elements fails.
    pub fn try_zeros(len: usize) -> Result<Self, thaum::ShapeError> {
        let mut data = crate::reserved(len)?;
        data.resize(len, Q::zero());
        Ok(Self::from(data))
    }
}

impl<Q: Copy, B: Deref> DynamicVector<Q, B>
where
    B::Target: AsRef<[Q]>,
{
    /// Copy this vector into a fixed-size [`Vector`] when its length matches `N`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::LengthMismatch`] if `self.len() != N`.
    pub fn try_to_fixed<const N: usize>(&self) -> Result<Vector<Q, N>, ShapeError> {
        self.view().try_to_fixed()
    }
}

impl<Q, const N: usize> From<Vector<Q, N>> for DynamicVector<Q> {
    fn from(value: Vector<Q, N>) -> Self {
        Self::from(Vec::from(value.into_array()))
    }
}

impl<Q: Copy, B: Deref, const N: usize> TryFrom<&DynamicVector<Q, B>> for Vector<Q, N>
where
    B::Target: AsRef<[Q]>,
{
    type Error = ShapeError;

    fn try_from(value: &DynamicVector<Q, B>) -> Result<Self, ShapeError> {
        value.try_to_fixed()
    }
}

impl<Q, B: Deref> Index<usize> for DynamicVector<Q, B>
where
    B::Target: AsRef<[Q]>,
{
    type Output = Q;

    fn index(&self, index: usize) -> &Q {
        &self.as_slice()[index]
    }
}

impl<Q> IndexMut<usize> for DynamicVector<Q> {
    fn index_mut(&mut self, index: usize) -> &mut Q {
        &mut self.data[index]
    }
}

impl<Q> From<Vec<Q>> for DynamicVector<Q> {
    fn from(data: Vec<Q>) -> Self {
        Self::from_boxed_slice(data.into_boxed_slice())
    }
}

impl<Q> FromIterator<Q> for DynamicVector<Q> {
    fn from_iter<I: IntoIterator<Item = Q>>(iter: I) -> Self {
        Self::from(iter.into_iter().collect::<Vec<_>>())
    }
}

impl<Q, B: Deref> DynamicVector<Q, B>
where
    B::Target: AsRef<[Q]>,
{
    /// Borrow the elements as a contiguous slice.
    pub fn as_slice(&self) -> &[Q] {
        self.data.deref().as_ref()
    }

    /// Number of elements in the vector.
    pub fn len(&self) -> usize {
        self.as_slice().len()
    }

    /// Returns `true` if the vector contains no elements.
    pub fn is_empty(&self) -> bool {
        self.as_slice().is_empty()
    }

    /// Borrow an immutable view of this vector.
    pub fn view(&self) -> VectorView<'_, Q> {
        VectorView::from_slice(self.as_slice())
    }

    /// Borrow a contiguous sub-range of this vector.
    ///
    /// # Errors
    ///
    /// Returns a [`ShapeError`] if `range` is inverted or out of bounds.
    pub fn slice(&self, range: Range<usize>) -> Result<VectorView<'_, Q>, ShapeError> {
        self.view().slice(range)
    }

    /// Elementwise sum `self + rhs`, validating lengths before allocating.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::LengthMismatch`] if `self.len() != rhs.len()`, or
    /// [`ShapeError::AllocationFailed`] if output reservation fails.
    pub fn try_add<R, C>(
        &self,
        rhs: &DynamicVector<R, C>,
    ) -> Result<DynamicVector<Q::Output>, ShapeError>
    where
        Q: Copy + Add<R>,
        R: Copy,
        C: Deref,
        C::Target: AsRef<[R]>,
    {
        let left = self.as_slice();
        let right = rhs.as_slice();
        if left.len() != right.len() {
            return Err(ShapeError::LengthMismatch {
                expected: left.len(),
                actual: right.len(),
            });
        }
        let mut out = crate::reserved(left.len())?;
        out.extend(left.iter().zip(right).map(|(&a, &b)| a + b));
        Ok(DynamicVector::from(out))
    }

    /// Elementwise difference `self - rhs`, validating lengths before allocating.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::LengthMismatch`] if `self.len() != rhs.len()`, or
    /// [`ShapeError::AllocationFailed`] if output reservation fails.
    pub fn try_sub<R, C>(
        &self,
        rhs: &DynamicVector<R, C>,
    ) -> Result<DynamicVector<Q::Output>, ShapeError>
    where
        Q: Copy + Sub<R>,
        R: Copy,
        C: Deref,
        C::Target: AsRef<[R]>,
    {
        let left = self.as_slice();
        let right = rhs.as_slice();
        if left.len() != right.len() {
            return Err(ShapeError::LengthMismatch {
                expected: left.len(),
                actual: right.len(),
            });
        }
        let mut out = crate::reserved(left.len())?;
        out.extend(left.iter().zip(right).map(|(&a, &b)| a - b));
        Ok(DynamicVector::from(out))
    }
}

impl<Q: Neg> Neg for DynamicVector<Q> {
    type Output = DynamicVector<Q::Output>;

    fn neg(self) -> Self::Output {
        self.map(Neg::neg)
    }
}

impl<Q: Copy + Neg, B: Deref> Neg for &DynamicVector<Q, B>
where
    B::Target: AsRef<[Q]>,
{
    type Output = DynamicVector<Q::Output>;

    fn neg(self) -> Self::Output {
        DynamicVector::from(self.as_slice().iter().map(|&q| -q).collect::<Vec<_>>())
    }
}

macro_rules! vector_scalar_ops {
    ($scalar:ty) => {
        impl<Q: Mul<$scalar>> Mul<$scalar> for DynamicVector<Q> {
            type Output = DynamicVector<Q::Output>;

            fn mul(self, rhs: $scalar) -> Self::Output {
                self.map(|q| q * rhs)
            }
        }

        impl<Q: Copy + Mul<$scalar>, B: Deref> Mul<$scalar> for &DynamicVector<Q, B>
        where
            B::Target: AsRef<[Q]>,
        {
            type Output = DynamicVector<Q::Output>;

            fn mul(self, rhs: $scalar) -> Self::Output {
                DynamicVector::from(self.as_slice().iter().map(|&q| q * rhs).collect::<Vec<_>>())
            }
        }

        impl<Q> Mul<DynamicVector<Q>> for $scalar
        where
            $scalar: Mul<Q>,
        {
            type Output = DynamicVector<<$scalar as Mul<Q>>::Output>;

            fn mul(self, rhs: DynamicVector<Q>) -> Self::Output {
                rhs.map(|q| self * q)
            }
        }

        impl<Q: Copy, B: Deref> Mul<&DynamicVector<Q, B>> for $scalar
        where
            $scalar: Mul<Q>,
            B::Target: AsRef<[Q]>,
        {
            type Output = DynamicVector<<$scalar as Mul<Q>>::Output>;

            fn mul(self, rhs: &DynamicVector<Q, B>) -> Self::Output {
                DynamicVector::from(rhs.as_slice().iter().map(|&q| self * q).collect::<Vec<_>>())
            }
        }

        impl<Q: Div<$scalar>> Div<$scalar> for DynamicVector<Q> {
            type Output = DynamicVector<Q::Output>;

            fn div(self, rhs: $scalar) -> Self::Output {
                self.map(|q| q / rhs)
            }
        }

        impl<Q: Copy + Div<$scalar>, B: Deref> Div<$scalar> for &DynamicVector<Q, B>
        where
            B::Target: AsRef<[Q]>,
        {
            type Output = DynamicVector<Q::Output>;

            fn div(self, rhs: $scalar) -> Self::Output {
                DynamicVector::from(self.as_slice().iter().map(|&q| q / rhs).collect::<Vec<_>>())
            }
        }

        impl<Q: Copy + Mul<$scalar, Output = Q>> MulAssign<$scalar> for DynamicVector<Q> {
            fn mul_assign(&mut self, rhs: $scalar) {
                self.scale(rhs);
            }
        }

        impl<Q: Copy + Div<$scalar, Output = Q>> DivAssign<$scalar> for DynamicVector<Q> {
            fn div_assign(&mut self, rhs: $scalar) {
                for dst in &mut self.data {
                    *dst = *dst / rhs;
                }
            }
        }
    };
}
vector_scalar_ops!(f32);
vector_scalar_ops!(f64);

impl<Q> SharedVector<Q> {
    /// Wrap a shared boxed slice without copying components.
    pub fn from_arc(data: Arc<Box<[Q]>>) -> Self {
        Self {
            data,
            component: PhantomData,
        }
    }

    /// Unwrap the underlying shared buffer handle.
    pub fn into_arc(self) -> Arc<Box<[Q]>> {
        self.data
    }

    /// Recover exclusive ownership without moving elements. Other strong
    /// owners return the original shared handle; weak handles do not prevent it.
    ///
    /// # Errors
    ///
    /// Returns `Err(self)` if another strong `Arc` reference exists.
    pub fn try_into_owned(self) -> Result<DynamicVector<Q>, Self> {
        match Arc::try_unwrap(self.data) {
            Ok(data) => Ok(DynamicVector::from_boxed_slice(data)),
            Err(data) => Err(Self::from_arc(data)),
        }
    }

    /// Borrow mutably only when no other strong or weak handle exists.
    /// Never copies or allocates.
    pub fn try_view_mut(&mut self) -> Option<VectorViewMut<'_, Q>> {
        Arc::get_mut(&mut self.data).map(|buffer| VectorViewMut::from_slice(buffer))
    }

    /// Explicit copy-on-write. Shared components are cloned into a new buffer;
    /// weak-only references may be dissociated without cloning components.
    pub fn make_view_mut(&mut self) -> VectorViewMut<'_, Q>
    where
        Q: Clone,
    {
        let buffer = Arc::make_mut(&mut self.data);
        VectorViewMut::from_slice(buffer)
    }
}

impl<Q> From<Box<[Q]>> for DynamicVector<Q> {
    fn from(data: Box<[Q]>) -> Self {
        Self::from_boxed_slice(data)
    }
}

impl<Q> From<Arc<Box<[Q]>>> for SharedVector<Q> {
    fn from(data: Arc<Box<[Q]>>) -> Self {
        Self::from_arc(data)
    }
}
