/// Floating-point classification without selecting a measurement unit.
///
/// Implemented by `f32`, `f64`, and all built-in quantity types, including
/// temperature points. Shape finiteness checks use this trait so custom
/// component types can participate without implementing linear coordinates.
pub trait FloatClassification {
    /// True for a value that is neither NaN nor positive or negative infinity.
    fn is_finite(&self) -> bool;
    /// True for a not-a-number value.
    fn is_nan(&self) -> bool;
    /// True for positive or negative infinity, excluding NaN.
    fn is_infinite(&self) -> bool;
}

/// The shared real scalar used by quantity coordinates and linear solvers.
/// Both `f32` and `f64` convert to and from `f64` with primitive cast semantics.
pub use broomstick_core::Float as RealScalar;

/// A linear quantity coordinate, represented numerically in canonical SI units.
/// Temperature points deliberately do not implement this trait.
/// `into_si(from_si(value))` must preserve the stored scalar representation
/// without additional rounding. Kernels can use this pair to store partial sums.
/// Backing arithmetic uses [`crate::RealScalar`]; the quantity itself need not
/// have closed multiplication or a multiplicative identity.
///
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::{f64::Length, One};
/// let _ = Length::one();
/// ```
///
/// Temperature points have neither linear coordinates nor additive zero:
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::{f64::Temperature, Zero};
/// let _ = Temperature::zero();
/// ```
pub trait Coordinate: broomstick_core::Coordinate<Repr = Self::Scalar> {
    /// Real precision used by the SI representation.
    type Scalar: RealScalar;

    /// Extract the canonical SI value.
    #[inline(always)]
    fn into_si(self) -> Self::Scalar {
        self.into_scalar()
    }

    /// Construct a coordinate from its canonical SI value.
    #[inline(always)]
    fn from_si(value: Self::Scalar) -> Self {
        Self::from_scalar(value)
    }

    /// Borrow contiguous raw float storage when `Self` is transparently backed by `f64` or `f32`.
    #[doc(hidden)]
    #[inline(always)]
    fn raw_coordinate_slice(
        _values: &[Self],
    ) -> Option<crate::physical_quantity::RawSampleSlice<'_>> {
        None
    }
}

macro_rules! scalar {
    ($ty:ty, $variant:ident) => {
        impl FloatClassification for $ty {
            #[inline(always)]
            fn is_finite(&self) -> bool {
                <$ty>::is_finite(*self)
            }

            #[inline(always)]
            fn is_nan(&self) -> bool {
                <$ty>::is_nan(*self)
            }

            #[inline(always)]
            fn is_infinite(&self) -> bool {
                <$ty>::is_infinite(*self)
            }
        }

        impl crate::Coordinate for $ty {
            type Scalar = Self;

            #[inline(always)]
            fn raw_coordinate_slice(
                values: &[Self],
            ) -> Option<crate::physical_quantity::RawSampleSlice<'_>> {
                Some(crate::physical_quantity::RawSampleSlice::$variant(values))
            }
        }
    };
}
scalar!(f32, F32);
scalar!(f64, F64);
