//! Sealed `PhysicalQuantity` layout witness shared by wire formats, prefixed display,
//! and partitioned linear operators.
#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(feature = "linear")]
use crate::Complex;
use crate::Number;
use crate::dimension::Dimension;
#[cfg(feature = "alloc")]
use alloc::boxed::Box;
use broomstick_core::Arithmetic;

include!(concat!(env!("OUT_DIR"), "/physical_kinds.rs"));

pub(crate) mod sealed {
    pub trait Sealed {
        const DIMENSION_EXPONENTS: [i16; 8];
    }
}

/// Sealed trait marking physical quantities whose bit layout is guaranteed identical to
/// their backing numerical field `T` (`f32`, `f64`, `Complex<f32>`, `Complex<f64>`).
///
/// Intervals (`Enclosure`) deliberately do **not** implement this trait.
///
/// # Safety
/// Implementations must ensure `Self` and `T` have identical size, alignment, and valid
/// bit representation in canonical SI units, so `&[T]` <-> `&[Self]` and `&mut [T]` <-> `&mut [Self]`
/// reinterpret casts are sound.
pub unsafe trait PhysicalQuantity<T: Arithmetic>: sealed::Sealed + Copy + 'static {
    /// The nominal kind for checking arithmetic with runtime-selected operands.
    const KIND: PhysicalKind;
    /// Human-readable name of this quantity kind for diagnostics.
    const KIND_NAME: &'static str;

    /// Extract the underlying numerical field value in canonical SI units.
    fn into_field(self) -> T;

    /// Construct a quantity from a raw numerical field value in canonical SI units.
    fn from_field(value: T) -> Self;
}

macro_rules! impl_scalar_physical_quantity {
    ($ty:ty, $field:ty, $name:literal) => {
        impl sealed::Sealed for $ty {
            const DIMENSION_EXPONENTS: [i16; 8] = Dimension::DIMENSIONLESS.to_exponents();
        }

        // SAFETY: primitive float or repr(transparent) Number wrapper with identical layout.
        unsafe impl PhysicalQuantity<$field> for $ty {
            const KIND: PhysicalKind = PhysicalKind::Number;
            const KIND_NAME: &'static str = $name;

            #[inline(always)]
            fn into_field(self) -> $field {
                const {
                    assert!(core::mem::size_of::<$ty>() == core::mem::size_of::<$field>());
                    assert!(core::mem::align_of::<$ty>() == core::mem::align_of::<$field>());
                }
                self.into()
            }

            #[inline(always)]
            fn from_field(value: $field) -> Self {
                value.into()
            }
        }
    };
}

impl_scalar_physical_quantity!(f32, f32, "f32");
impl_scalar_physical_quantity!(f64, f64, "f64");
impl_scalar_physical_quantity!(Number<f32>, f32, "Number<f32>");
impl_scalar_physical_quantity!(Number<f64>, f64, "Number<f64>");

#[cfg(feature = "linear")]
impl<Q: sealed::Sealed> sealed::Sealed for Complex<Q> {
    const DIMENSION_EXPONENTS: [i16; 8] = Q::DIMENSION_EXPONENTS;
}

// SAFETY: `Complex<Q>` is `#[repr(C)] { re: Q, im: Q }` and `Q` has `f32`'s exact layout,
// so `Complex<Q>` has `Complex<f32>`'s exact size, alignment, and valid bit representation.
#[cfg(feature = "linear")]
unsafe impl<Q: PhysicalQuantity<f32>> PhysicalQuantity<Complex<f32>> for Complex<Q> {
    const KIND: PhysicalKind = Q::KIND;
    const KIND_NAME: &'static str = Q::KIND_NAME;

    #[inline(always)]
    fn into_field(self) -> Complex<f32> {
        const {
            assert!(
                core::mem::size_of::<Complex<Q>>() == core::mem::size_of::<Complex<f32>>()
                    && core::mem::align_of::<Complex<Q>>() == core::mem::align_of::<Complex<f32>>()
            );
        }
        Complex::from_cartesian(self.re.into_field(), self.im.into_field())
    }

    #[inline(always)]
    fn from_field(value: Complex<f32>) -> Self {
        Complex::from_cartesian(Q::from_field(value.re), Q::from_field(value.im))
    }
}

// SAFETY: `Complex<Q>` is `#[repr(C)] { re: Q, im: Q }` and `Q` has `f64`'s exact layout,
// so `Complex<Q>` has `Complex<f64>`'s exact size, alignment, and valid bit representation.
#[cfg(feature = "linear")]
unsafe impl<Q: PhysicalQuantity<f64>> PhysicalQuantity<Complex<f64>> for Complex<Q> {
    const KIND: PhysicalKind = Q::KIND;
    const KIND_NAME: &'static str = Q::KIND_NAME;

    #[inline(always)]
    fn into_field(self) -> Complex<f64> {
        const {
            assert!(
                core::mem::size_of::<Complex<Q>>() == core::mem::size_of::<Complex<f64>>()
                    && core::mem::align_of::<Complex<Q>>() == core::mem::align_of::<Complex<f64>>()
            );
        }
        Complex::from_cartesian(self.re.into_field(), self.im.into_field())
    }

    #[inline(always)]
    fn from_field(value: Complex<f64>) -> Self {
        Complex::from_cartesian(Q::from_field(value.re), Q::from_field(value.im))
    }
}

mod storage {
    pub trait Sealed<T> {}
    impl<T: crate::Arithmetic, Q: super::PhysicalQuantity<T>> Sealed<T> for Q {}
    impl Sealed<f32> for crate::Temperature<f32> {}
    impl Sealed<f64> for crate::Temperature<f64> {}
}

/// A sealed guarantee that `Self` stores exactly one canonical `T`.
///
/// This governs access to memory only. An absolute temperature stores kelvin
/// but does not support linear operations on temperature points.
///
/// # Safety
/// Both types must have identical alignment, size and validity in both directions.
/// No conversion, normalization or value-dependent invariant may be required.
pub unsafe trait ScalarStorage<T: Arithmetic>: storage::Sealed<T> + Copy + 'static {
    /// Compile-time witness that `Self` and `T` share identical size and alignment.
    #[doc(hidden)]
    const ASSERT_LAYOUT: () = {
        assert!(core::mem::size_of::<Self>() == core::mem::size_of::<T>());
        assert!(core::mem::align_of::<Self>() == core::mem::align_of::<T>());
    };

    /// Borrow the canonical scalar values.
    #[inline]
    fn scalars(values: &[Self]) -> &[T] {
        let () = Self::ASSERT_LAYOUT;

        // SAFETY: ScalarStorage preserves element layout, provenance and validity.
        unsafe { core::slice::from_raw_parts(values.as_ptr().cast(), values.len()) }
    }

    /// Borrow the canonical scalar values exclusively.
    #[inline]
    fn scalars_mut(values: &mut [Self]) -> &mut [T] {
        let () = Self::ASSERT_LAYOUT;

        // SAFETY: the exclusive slice is reborrowed for the result lifetime.
        unsafe { core::slice::from_raw_parts_mut(values.as_mut_ptr().cast(), values.len()) }
    }

    /// View canonical scalar storage as typed values.
    #[inline]
    fn from_scalars(values: &[T]) -> &[Self] {
        let () = Self::ASSERT_LAYOUT;

        // SAFETY: every scalar bit pattern is a valid typed value.
        unsafe { core::slice::from_raw_parts(values.as_ptr().cast(), values.len()) }
    }

    /// Reborrow canonical scalar storage as typed values exclusively.
    #[inline]
    fn from_scalars_mut(values: &mut [T]) -> &mut [Self] {
        let () = Self::ASSERT_LAYOUT;

        // SAFETY: every typed bit pattern is also valid scalar storage.
        unsafe { core::slice::from_raw_parts_mut(values.as_mut_ptr().cast(), values.len()) }
    }

    /// Transfer the canonical SI allocation without moving any elements.
    #[cfg(feature = "alloc")]
    fn into_scalar_box(values: Box<[Self]>) -> Box<[T]> {
        let () = Self::ASSERT_LAYOUT;

        // SAFETY: the sealed layout guarantee preserves allocation size, alignment,
        // length and validity. Both element types are Copy and ownership moves once.
        unsafe { Box::from_raw(Box::into_raw(values) as *mut [T]) }
    }

    /// Adopt an allocation whose elements are expressed in canonical SI units.
    #[cfg(feature = "alloc")]
    fn from_scalar_box(values: Box<[T]>) -> Box<[Self]> {
        let () = Self::ASSERT_LAYOUT;

        // SAFETY: the same layout guarantee applies in reverse, including all
        // scalar bit patterns. The original box relinquishes ownership.
        unsafe { Box::from_raw(Box::into_raw(values) as *mut [Self]) }
    }

    /// Read a matrix without changing its logical layout.
    #[cfg(feature = "views")]
    #[inline]
    fn scalar_view(
        values: broomstick_views::MatrixView<'_, Self>,
    ) -> broomstick_views::MatrixView<'_, T> {
        let () = Self::ASSERT_LAYOUT;

        // SAFETY: the element layout is identical, including for strided subsets.
        unsafe { values.cast::<T>() }
    }

    /// Reborrow an exclusive matrix in canonical scalar storage.
    #[cfg(feature = "views")]
    #[inline]
    fn scalar_view_mut(
        values: broomstick_views::MatrixViewMut<'_, Self>,
    ) -> broomstick_views::MatrixViewMut<'_, T> {
        let () = Self::ASSERT_LAYOUT;

        // SAFETY: the exclusive borrow is consumed and the layout is preserved.
        unsafe { values.cast::<T>() }
    }

    /// Read a vector without changing its logical layout.
    #[cfg(feature = "views")]
    #[inline]
    fn scalar_vector_view(
        values: broomstick_views::VectorView<'_, Self>,
    ) -> broomstick_views::VectorView<'_, T> {
        let () = Self::ASSERT_LAYOUT;

        // SAFETY: the element layout is identical, including for strided subsets.
        unsafe { values.cast::<T>() }
    }

    /// Reborrow an exclusive vector in canonical scalar storage.
    #[cfg(feature = "views")]
    #[inline]
    fn scalar_vector_view_mut(
        values: broomstick_views::VectorViewMut<'_, Self>,
    ) -> broomstick_views::VectorViewMut<'_, T> {
        let () = Self::ASSERT_LAYOUT;

        // SAFETY: the exclusive borrow is consumed and the layout is preserved.
        unsafe { values.cast::<T>() }
    }
}

// SAFETY: PhysicalQuantity already requires bidirectional layout equivalence.
unsafe impl<T: Arithmetic, Q: PhysicalQuantity<T>> ScalarStorage<T> for Q {}
// SAFETY: both temperature wrappers are transparent over a kelvin value.
// All bit patterns are valid, including NaNs and signed zeros.
unsafe impl ScalarStorage<f32> for crate::Temperature<f32> {}
// SAFETY: identical to the single-precision representation above.
unsafe impl ScalarStorage<f64> for crate::Temperature<f64> {}

/// Read-only view over contiguous `f64` or `f32` storage underlying a slice of
/// transparent [`crate::SampleValue`] elements.
#[doc(hidden)]
#[derive(Clone, Copy)]
pub enum RawSampleSlice<'a> {
    /// Contiguous `f64` sample coordinates.
    F64(&'a [f64]),
    /// Contiguous `f32` sample coordinates.
    F32(&'a [f32]),
}

/// Reinterpret a slice of a `#[repr(transparent)]` wrapper around `F` as a read-only
/// [`RawSampleSlice`].
///
/// # Safety
///
/// `T` must be `#[repr(transparent)]` over `F` so that `&[T]` has identical layout,
/// alignment, and valid read-only float representation to `&[F]`.
#[inline(always)]
unsafe fn transparent_sample_slice<T, F: crate::RealScalar>(
    values: &[T],
) -> Option<RawSampleSlice<'_>> {
    use core::any::TypeId;

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        debug_assert_eq!(core::mem::size_of::<T>(), core::mem::size_of::<f64>());
        debug_assert_eq!(core::mem::align_of::<T>(), core::mem::align_of::<f64>());
        // SAFETY: `TypeId` proves `F` is `f64`, and the caller guarantees `T` is
        // `#[repr(transparent)]` over `F`.
        let raw =
            unsafe { core::slice::from_raw_parts(values.as_ptr().cast::<f64>(), values.len()) };
        Some(RawSampleSlice::F64(raw))
    } else if TypeId::of::<F>() == TypeId::of::<f32>() {
        debug_assert_eq!(core::mem::size_of::<T>(), core::mem::size_of::<f32>());
        debug_assert_eq!(core::mem::align_of::<T>(), core::mem::align_of::<f32>());
        // SAFETY: `TypeId` proves `F` is `f32`, and the caller guarantees `T` is
        // `#[repr(transparent)]` over `F`.
        let raw =
            unsafe { core::slice::from_raw_parts(values.as_ptr().cast::<f32>(), values.len()) };
        Some(RawSampleSlice::F32(raw))
    } else {
        None
    }
}

#[inline(always)]
pub(crate) fn quantity_sample_slice<K, F: crate::RealScalar>(
    values: &[crate::Quantity<K, F>],
) -> Option<RawSampleSlice<'_>> {
    // SAFETY: `Quantity<K, F>` is `#[repr(transparent)]` over `F`.
    unsafe { transparent_sample_slice::<crate::Quantity<K, F>, F>(values) }
}

#[inline(always)]
pub(crate) fn temperature_sample_slice<F: crate::RealScalar>(
    values: &[crate::Temperature<F>],
) -> Option<RawSampleSlice<'_>> {
    // SAFETY: `Temperature<F>` is `#[repr(transparent)]` over `F`.
    unsafe { transparent_sample_slice::<crate::Temperature<F>, F>(values) }
}

#[inline(always)]
pub(crate) fn abs_pressure_sample_slice<F: crate::RealScalar>(
    values: &[crate::AbsolutePressure<F>],
) -> Option<RawSampleSlice<'_>> {
    // SAFETY: `AbsolutePressure<F>` is `#[repr(transparent)]` over `Quantity<Pressure, F>` over `F`.
    unsafe { transparent_sample_slice::<crate::AbsolutePressure<F>, F>(values) }
}

#[inline(always)]
pub(crate) fn gauge_pressure_sample_slice<F: crate::RealScalar>(
    values: &[crate::GaugePressure<F>],
) -> Option<RawSampleSlice<'_>> {
    // SAFETY: `GaugePressure<F>` is `#[repr(transparent)]` over `Quantity<Pressure, F>` over `F`.
    unsafe { transparent_sample_slice::<crate::GaugePressure<F>, F>(values) }
}

#[inline(always)]
pub(crate) fn reading_sample_slice<Q: crate::ReadingQuantity, S>(
    values: &[crate::Reading<Q, S>],
) -> Option<RawSampleSlice<'_>> {
    // SAFETY: `Reading<Q, S>` is `#[repr(transparent)]` over `Q::Raw`.
    unsafe { transparent_sample_slice::<crate::Reading<Q, S>, Q::Raw>(values) }
}

#[inline(always)]
pub(crate) fn number_sample_slice<F: crate::RealScalar>(
    values: &[Number<F>],
) -> Option<RawSampleSlice<'_>> {
    // SAFETY: `Number<F>` is `#[repr(transparent)]` over `F`.
    unsafe { transparent_sample_slice::<Number<F>, F>(values) }
}
