#![cfg_attr(not(feature = "std"), no_std)]
#![deny(missing_docs)]
//! SIMD bulk quantity slice kernels (`x86_64` runtime-detected AVX-512F + AVX2,
//! `aarch64` SVE/SVE2 + NEON, `wasm32` `simd128`, and portable fallback) and
//! [`BlockedNeumaier`](broomstick_sum::BlockedNeumaier) compensated reductions.
//!
//! All bulk kernels preserve `thaum` exact numeric and physical contracts:
//! - Linear unit conversions (`to_unit_slice`, `from_unit_slice`) use `Unit`'s exact
//!   `inv_scale` power-of-ten denominators where available and widen `f32` quantities
//!   through `f64` scaling so bulk conversions match scalar `q.in_unit(unit)` and
//!   `v * unit` bit-for-bit.
//! - Affine thermodynamic conversions (`kelvin_to_celsius_slice`,
//!   `celsius_to_kelvin_slice`, `temperatures_to_celsius_slice`,
//!   `temperatures_from_celsius_slice`) preserve the `273.15 K` origin offset without
//!   exposing linear addition on [`Temperature`](thaum::f64::Temperature) points.
//! - Bulk `all_finite` and `min_max` scans follow [`FloatClassification`] and quantity
//!   `min` / `max` rules: empty slices are finite and have `None` min/max; a single
//!   NaN operand is ignored in `min_max`; an all-NaN non-empty slice produces `(NaN, NaN)`;
//!   and signed zeros order `-0.0 < +0.0`.
//! - `sum_blocked_neumaier` and `dot_blocked_neumaier` match 4-lane
//!   [`BlockedNeumaier`](broomstick_sum::BlockedNeumaier) bit-for-bit and agree with sequential
//!   [`Neumaier`](thaum::Neumaier) within `<= 2 ULP` on compensated sums.
//! - Typed slice kernels (`axpy_into`, `prefix_sum_into`, `sum_abs`, `max_abs`,
//!   `norm_l2`, and `clamp_into`) operate zero-allocation in canonical SI coordinates,
//!   preserving unit multiplication and excluding affine temperature points from linear
//!   operations at compile time while still allowing `clamp_into` on temperature points.
//!
//! ```
//! use thaum::f64::*;
//! use thaum_simd as simd;
//!
//! let trace = [1.5 * millimeter, 2.5 * millimeter, 4.0 * millimeter, 8.0 * millimeter];
//! let mut in_mm = [0.0; 4];
//! simd::to_unit_slice(&trace, millimeter, &mut in_mm)?;
//! assert_eq!(in_mm, [1.5, 2.5, 4.0, 8.0]);
//!
//! assert!(simd::all_finite(&trace));
//! assert_eq!(simd::min_max(&trace), Some((1.5 * millimeter, 8.0 * millimeter)));
//!
//! let temps = [celsius.at(0.0), celsius.at(25.0), celsius.at(100.0)];
//! let mut kelvin_out = [0.0; 3];
//! simd::temperatures_to_kelvin_slice(&temps, &mut kelvin_out)?;
//! assert!((kelvin_out[1] - 298.15).abs() < 1e-12);
//!
//! let forces = [1e16 * newton, 1.0 * newton, -1e16 * newton, 2.0 * newton];
//! assert_eq!(simd::sum_blocked_neumaier(&forces), 3.0 * newton);
//! # Ok::<(), thaum::ShapeError>(())
//! ```
//!
//! Affine temperature points still cannot be summed through SIMD reductions:
//! ```compile_fail,E0277
//! use thaum::f64::*;
//! let temps = [celsius.at(20.0), celsius.at(30.0)];
//! let _ = thaum_simd::sum_blocked_neumaier(&temps);
//! ```
#![deny(unsafe_code)]

#[cfg(feature = "alloc")]
extern crate alloc;
#[cfg(all(test, not(feature = "std")))]
extern crate std;

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[allow(unsafe_code)]
mod aarch64;

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[allow(unsafe_code)]
mod x86_64;

#[cfg(feature = "alloc")]
use alloc::{vec, vec::Vec};
use thaum::conversion::LinearScale;
use thaum::{
    Arithmetic, Coordinate, FloatClassification, Magnitude, Number, ShapeError, TemperatureUnit,
    Unit, Zero,
};

#[cfg(feature = "views")]
use thaum::Float;

#[cfg(feature = "dot")]
use thaum::DotProduct;

mod sealed {
    pub trait Sealed {}
}

impl sealed::Sealed for f32 {}
impl sealed::Sealed for f64 {}
pub use broomstick_simd::SimdScalar;
const KELVIN_CELSIUS_OFFSET: f64 = 273.15;

enum ScalarSlice<'a> {
    F64(&'a [f64]),
    F32(&'a [f32]),
}

enum ScalarSliceMut<'a> {
    F64(&'a mut [f64]),
    F32(&'a mut [f32]),
}

/// Internal scalar dispatch bridging `SimdScalar` (`f32` / `f64`) to target-specific
/// AVX-512F / AVX2 kernels on `x86_64` and `broomstick-simd` / portable kernels elsewhere.
trait ScalarOps: SimdScalar {
    fn as_slice(s: &[Self]) -> ScalarSlice<'_>;
    fn as_slice_mut(s: &mut [Self]) -> ScalarSliceMut<'_>;
    fn simd_copy(src: &[Self], dst: &mut [Self]);
    fn simd_all_finite(values: &[Self]) -> bool;
    fn simd_add(a: &[Self], b: &[Self], out: &mut [Self]);
    fn simd_sub(a: &[Self], b: &[Self], out: &mut [Self]);
    fn simd_axpy_inplace(alpha: Self, x: &[Self], y: &mut [Self]);
    fn simd_axpy_out(alpha: Self, x: &[Self], y: &[Self], out: &mut [Self]);
    fn simd_abs(src: &[Self], dst: &mut [Self]);
    fn simd_clamp(src: &[Self], min: Self, max: Self, dst: &mut [Self]);
    fn simd_min_max(values: &[Self]) -> Option<(Self, Self)>;
    fn simd_max_abs(values: &[Self]) -> Option<Self>;
    fn simd_sum_abs(values: &[Self]) -> Self;
    fn simd_norm_l2(values: &[Self]) -> Self;
}

impl ScalarOps for f64 {
    #[inline(always)]
    fn as_slice(s: &[Self]) -> ScalarSlice<'_> {
        ScalarSlice::F64(s)
    }

    #[inline(always)]
    fn as_slice_mut(s: &mut [Self]) -> ScalarSliceMut<'_> {
        ScalarSliceMut::F64(s)
    }

    #[inline]
    fn simd_copy(src: &[Self], dst: &mut [Self]) {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            x86_64::copy_f64(src, dst);
        }
        #[cfg(not(all(target_arch = "x86_64", not(miri))))]
        {
            dst.copy_from_slice(src);
        }
    }

    #[inline]
    fn simd_all_finite(values: &[Self]) -> bool {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            x86_64::all_finite_f64(values)
        }
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            aarch64::all_finite_f64(values)
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", not(miri)),
            all(target_arch = "aarch64", not(miri))
        )))]
        {
            broomstick_simd::all_finite(values)
        }
    }

    #[inline]
    fn simd_add(a: &[Self], b: &[Self], out: &mut [Self]) {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            x86_64::add_f64(a, b, out);
        }
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            aarch64::add_f64(a, b, out);
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", not(miri)),
            all(target_arch = "aarch64", not(miri))
        )))]
        {
            for ((&lhs, &rhs), dst) in a.iter().zip(b).zip(out) {
                *dst = lhs + rhs;
            }
        }
    }

    #[inline]
    fn simd_sub(a: &[Self], b: &[Self], out: &mut [Self]) {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            x86_64::sub_f64(a, b, out);
        }
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            aarch64::sub_f64(a, b, out);
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", not(miri)),
            all(target_arch = "aarch64", not(miri))
        )))]
        {
            for ((&lhs, &rhs), dst) in a.iter().zip(b).zip(out) {
                *dst = lhs - rhs;
            }
        }
    }

    #[inline]
    fn simd_axpy_inplace(alpha: Self, x: &[Self], y: &mut [Self]) {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            x86_64::axpy_inplace_f64(alpha, x, y);
        }
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            aarch64::axpy_f64(alpha, x, y);
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", not(miri)),
            all(target_arch = "aarch64", not(miri))
        )))]
        {
            let _ = broomstick_simd::axpy_into(alpha, x, y);
        }
    }

    #[inline]
    fn simd_axpy_out(alpha: Self, x: &[Self], y: &[Self], out: &mut [Self]) {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            x86_64::axpy_out_f64(alpha, x, y, out);
        }
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            aarch64::axpy_out_f64(alpha, x, y, out);
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", not(miri)),
            all(target_arch = "aarch64", not(miri))
        )))]
        {
            for ((&xv, &yv), dst) in x.iter().zip(y).zip(out) {
                *dst = alpha * xv + yv;
            }
        }
    }

    #[inline]
    fn simd_abs(src: &[Self], dst: &mut [Self]) {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            x86_64::abs_f64(src, dst);
        }
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            aarch64::abs_f64(src, dst);
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", not(miri)),
            all(target_arch = "aarch64", not(miri))
        )))]
        {
            let _ = broomstick_simd::abs_into(src, dst);
        }
    }

    #[inline]
    fn simd_clamp(src: &[Self], min: Self, max: Self, dst: &mut [Self]) {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            x86_64::clamp_f64(src, min, max, dst);
        }
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            aarch64::clamp_f64(src, min, max, dst);
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", not(miri)),
            all(target_arch = "aarch64", not(miri))
        )))]
        {
            let _ = broomstick_simd::clamp_into(src, dst, min, max);
        }
    }

    #[inline]
    fn simd_min_max(values: &[Self]) -> Option<(Self, Self)> {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            x86_64::min_max_f64(values)
        }
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            aarch64::min_max_f64(values)
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", not(miri)),
            all(target_arch = "aarch64", not(miri))
        )))]
        {
            broomstick_simd::min_max(values)
        }
    }

    #[inline]
    fn simd_max_abs(values: &[Self]) -> Option<Self> {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            x86_64::max_abs_f64(values)
        }
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            aarch64::max_abs_f64(values)
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", not(miri)),
            all(target_arch = "aarch64", not(miri))
        )))]
        {
            broomstick_simd::max_abs(values)
        }
    }

    #[inline]
    fn simd_sum_abs(values: &[Self]) -> Self {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            x86_64::sum_abs_f64(values)
        }
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            aarch64::sum_abs_f64(values)
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", not(miri)),
            all(target_arch = "aarch64", not(miri))
        )))]
        {
            broomstick_simd::sum_abs(values)
        }
    }

    #[inline]
    fn simd_norm_l2(values: &[Self]) -> Self {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            x86_64::norm_l2_f64(values)
        }
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            aarch64::norm_l2_f64(values)
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", not(miri)),
            all(target_arch = "aarch64", not(miri))
        )))]
        {
            broomstick_simd::norm_l2(values)
        }
    }
}

impl ScalarOps for f32 {
    #[inline(always)]
    fn as_slice(s: &[Self]) -> ScalarSlice<'_> {
        ScalarSlice::F32(s)
    }

    #[inline(always)]
    fn as_slice_mut(s: &mut [Self]) -> ScalarSliceMut<'_> {
        ScalarSliceMut::F32(s)
    }

    #[inline]
    fn simd_copy(src: &[Self], dst: &mut [Self]) {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            x86_64::copy_f32(src, dst);
        }
        #[cfg(not(all(target_arch = "x86_64", not(miri))))]
        {
            dst.copy_from_slice(src);
        }
    }

    #[inline]
    fn simd_all_finite(values: &[Self]) -> bool {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            x86_64::all_finite_f32(values)
        }
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            aarch64::all_finite_f32(values)
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", not(miri)),
            all(target_arch = "aarch64", not(miri))
        )))]
        {
            broomstick_simd::all_finite(values)
        }
    }

    #[inline]
    fn simd_add(a: &[Self], b: &[Self], out: &mut [Self]) {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            x86_64::add_f32(a, b, out);
        }
        #[cfg(not(all(target_arch = "x86_64", not(miri))))]
        {
            for ((&lhs, &rhs), dst) in a.iter().zip(b).zip(out) {
                *dst = lhs + rhs;
            }
        }
    }

    #[inline]
    fn simd_sub(a: &[Self], b: &[Self], out: &mut [Self]) {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            x86_64::sub_f32(a, b, out);
        }
        #[cfg(not(all(target_arch = "x86_64", not(miri))))]
        {
            for ((&lhs, &rhs), dst) in a.iter().zip(b).zip(out) {
                *dst = lhs - rhs;
            }
        }
    }

    #[inline]
    fn simd_axpy_inplace(alpha: Self, x: &[Self], y: &mut [Self]) {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            x86_64::axpy_inplace_f32(alpha, x, y);
        }
        #[cfg(not(all(target_arch = "x86_64", not(miri))))]
        {
            let _ = broomstick_simd::axpy_into(alpha, x, y);
        }
    }

    #[inline]
    fn simd_axpy_out(alpha: Self, x: &[Self], y: &[Self], out: &mut [Self]) {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            x86_64::axpy_out_f32(alpha, x, y, out);
        }
        #[cfg(not(all(target_arch = "x86_64", not(miri))))]
        {
            for ((&xv, &yv), dst) in x.iter().zip(y).zip(out) {
                *dst = alpha * xv + yv;
            }
        }
    }

    #[inline]
    fn simd_abs(src: &[Self], dst: &mut [Self]) {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            x86_64::abs_f32(src, dst);
        }
        #[cfg(not(all(target_arch = "x86_64", not(miri))))]
        {
            let _ = broomstick_simd::abs_into(src, dst);
        }
    }

    #[inline]
    fn simd_clamp(src: &[Self], min: Self, max: Self, dst: &mut [Self]) {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            x86_64::clamp_f32(src, min, max, dst);
        }
        #[cfg(not(all(target_arch = "x86_64", not(miri))))]
        {
            let _ = broomstick_simd::clamp_into(src, dst, min, max);
        }
    }

    #[inline]
    fn simd_min_max(values: &[Self]) -> Option<(Self, Self)> {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            x86_64::min_max_f32(values)
        }
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            aarch64::min_max_f32(values)
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", not(miri)),
            all(target_arch = "aarch64", not(miri))
        )))]
        {
            broomstick_simd::min_max(values)
        }
    }

    #[inline]
    fn simd_max_abs(values: &[Self]) -> Option<Self> {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            x86_64::max_abs_f32(values)
        }
        #[cfg(not(all(target_arch = "x86_64", not(miri))))]
        {
            broomstick_simd::max_abs(values)
        }
    }

    #[inline]
    fn simd_sum_abs(values: &[Self]) -> Self {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            x86_64::sum_abs_f32(values)
        }
        #[cfg(not(all(target_arch = "x86_64", not(miri))))]
        {
            broomstick_simd::sum_abs(values)
        }
    }

    #[inline]
    fn simd_norm_l2(values: &[Self]) -> Self {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            x86_64::norm_l2_f32(values)
        }
        #[cfg(not(all(target_arch = "x86_64", not(miri))))]
        {
            broomstick_simd::norm_l2(values)
        }
    }
}

/// Real scalar storage supported by the bulk conversion kernels.
#[expect(
    private_bounds,
    reason = "internal SIMD dispatch stays sealed to f32 and f64"
)]
pub trait SimdElement:
    thaum::ScalarStorage<Self::Scalar> + sealed::Sealed + FloatClassification
{
    /// Backing floating-point scalar (`f32` or `f64`).
    type Scalar: SimdScalar + ScalarOps;

    #[doc(hidden)]
    fn from_raw_scalar(raw: Self::Scalar) -> Self;

    #[doc(hidden)]
    #[inline(always)]
    fn into_raw_scalar(self) -> Self::Scalar {
        Self::as_scalar_slice(core::slice::from_ref(&self))[0]
    }

    #[doc(hidden)]
    #[inline(always)]
    fn as_scalar_slice(slice: &[Self]) -> &[Self::Scalar] {
        Self::scalars(slice)
    }

    #[doc(hidden)]
    #[inline(always)]
    fn as_scalar_slice_mut(slice: &mut [Self]) -> &mut [Self::Scalar] {
        Self::scalars_mut(slice)
    }
}

impl SimdElement for f32 {
    type Scalar = f32;
    #[inline(always)]
    fn from_raw_scalar(raw: f32) -> Self {
        raw
    }
}

impl SimdElement for f64 {
    type Scalar = f64;
    #[inline(always)]
    fn from_raw_scalar(raw: f64) -> Self {
        raw
    }
}

impl sealed::Sealed for Number<f32> {}
impl SimdElement for Number<f32> {
    type Scalar = f32;
    #[inline(always)]
    fn from_raw_scalar(raw: f32) -> Self {
        Self::from_inner(raw)
    }
}

impl sealed::Sealed for Number<f64> {}
impl SimdElement for Number<f64> {
    type Scalar = f64;
    #[inline(always)]
    fn from_raw_scalar(raw: f64) -> Self {
        Self::from_inner(raw)
    }
}

macro_rules! impl_simd_linear_quantity {
    ($ty:ty, $scalar:ty) => {
        impl sealed::Sealed for $ty {}
        impl SimdElement for $ty {
            type Scalar = $scalar;
            #[inline(always)]
            fn from_raw_scalar(raw: $scalar) -> Self {
                <$ty as Coordinate>::from_si(raw)
            }
        }
    };
}
thaum::__thaum_linear_kinds!(f32, impl_simd_linear_quantity);
thaum::__thaum_linear_kinds!(f64, impl_simd_linear_quantity);

/// Sealed trait marking `f32::Temperature` and `f64::Temperature` for bulk affine
/// Kelvin <-> Celsius conversions.
pub trait SimdTemperature: SimdElement {}

macro_rules! impl_simd_temperature {
    ($prec:ident, $scalar:ty) => {
        impl sealed::Sealed for thaum::$prec::Temperature {}
        impl SimdElement for thaum::$prec::Temperature {
            type Scalar = $scalar;
            #[inline(always)]
            fn from_raw_scalar(raw: $scalar) -> Self {
                // `kelvin` has scale=1.0, offset=0.0; reinterpreting raw Kelvin bits preserves NaNs/signed zero.
                Self::from_kelvin(raw)
            }
        }
        impl SimdTemperature for thaum::$prec::Temperature {}
    };
}
impl_simd_temperature!(f32, f32);
impl_simd_temperature!(f64, f64);

#[inline]
fn check_lengths(expected: usize, actual: usize) -> Result<(), ShapeError> {
    if expected == actual {
        Ok(())
    } else {
        Err(ShapeError::LengthMismatch { expected, actual })
    }
}

fn mismatch(e: broomstick_simd::LengthMismatch) -> ShapeError {
    ShapeError::LengthMismatch {
        expected: e.expected,
        actual: e.actual,
    }
}

/// Apply a shared unit conversion to a slice, widening single-precision
/// inputs to f64 for scaling. Rejects length mismatches before writing.
///
/// # Errors
///
/// Returns [`ShapeError::LengthMismatch`] if `values.len() != out.len()`.
pub fn convert_slice<T: SimdScalar>(
    values: &[T],
    scale: LinearScale,
    out: &mut [T],
) -> Result<(), ShapeError> {
    match scale {
        LinearScale::Multiply(1.0) => {
            check_lengths(values.len(), out.len())?;
            out.copy_from_slice(values);
            Ok(())
        }
        LinearScale::Multiply(mul) => {
            broomstick_simd::scale_into(values, out, mul).map_err(mismatch)
        }
        LinearScale::Divide(div) => {
            broomstick_simd::divide_into(values, out, div).map_err(mismatch)
        }
    }
}

/// Convert a slice of linear quantities `values` into scalar readings in `unit`, writing
/// into `out` with zero heap allocations and exact bit parity with `q.in_unit(unit)`.
///
/// # Errors
///
/// Returns [`ShapeError::LengthMismatch`] if `values.len() != out.len()`.
pub fn to_unit_slice<Q>(
    values: &[Q],
    unit: Unit<Q, impl thaum::UnitSpec>,
    out: &mut [<Q as Coordinate>::Scalar],
) -> Result<(), ShapeError>
where
    Q: Coordinate + SimdElement<Scalar = <Q as Coordinate>::Scalar>,
    <Q as Coordinate>::Scalar: SimdScalar,
{
    convert_slice(Q::as_scalar_slice(values), unit.conversion().inverse(), out)
}

/// Convert a slice of scalar readings in `unit` into canonical SI quantities `out`
/// with zero heap allocations and exact bit parity with `v * unit`.
///
/// # Errors
///
/// Returns [`ShapeError::LengthMismatch`] if `raw.len() != out.len()`.
pub fn from_unit_slice<Q>(
    raw: &[<Q as Coordinate>::Scalar],
    unit: Unit<Q, impl thaum::UnitSpec>,
    out: &mut [Q],
) -> Result<(), ShapeError>
where
    Q: Coordinate + SimdElement<Scalar = <Q as Coordinate>::Scalar>,
    <Q as Coordinate>::Scalar: SimdScalar,
{
    convert_slice(raw, unit.conversion(), Q::as_scalar_slice_mut(out))
}

/// Allocate a `Vec` of scalar readings in `unit` from a slice of typed quantities.
#[cfg(feature = "alloc")]
pub fn to_unit_vec<Q>(
    values: &[Q],
    unit: Unit<Q, impl thaum::UnitSpec>,
) -> Vec<<Q as Coordinate>::Scalar>
where
    Q: Coordinate + SimdElement<Scalar = <Q as Coordinate>::Scalar>,
    <Q as Coordinate>::Scalar: SimdScalar,
{
    let mut out = vec![<<Q as Coordinate>::Scalar as thaum::Zero>::zero(); values.len()];
    to_unit_slice(values, unit, &mut out).expect("matching slice length");
    out
}

/// Allocate a `Vec` of typed quantities from scalar readings in `unit`.
#[cfg(feature = "alloc")]
pub fn from_unit_vec<Q>(
    raw: &[<Q as Coordinate>::Scalar],
    unit: Unit<Q, impl thaum::UnitSpec>,
) -> Vec<Q>
where
    Q: Coordinate + SimdElement<Scalar = <Q as Coordinate>::Scalar>,
    <Q as Coordinate>::Scalar: SimdScalar,
{
    let zero_q = Q::from_raw_scalar(<<Q as Coordinate>::Scalar as thaum::Zero>::zero());
    let mut out = vec![zero_q; raw.len()];
    from_unit_slice(raw, unit, &mut out).expect("matching slice length");
    out
}

/// Bulk affine conversion of numeric Kelvin readings into Celsius readings (`K - 273.15`).
///
/// # Errors
///
/// Returns [`ShapeError::LengthMismatch`] if `kelvin_readings.len() != celsius_out.len()`.
pub fn kelvin_to_celsius_slice<S: SimdScalar>(
    kelvin_readings: &[S],
    celsius_out: &mut [S],
) -> Result<(), ShapeError> {
    broomstick_simd::inverse_affine_into(kelvin_readings, celsius_out, 1., KELVIN_CELSIUS_OFFSET)
        .map_err(mismatch)
}

/// Bulk affine conversion of numeric Celsius readings into Kelvin readings (`°C + 273.15`).
///
/// # Errors
///
/// Returns [`ShapeError::LengthMismatch`] if `celsius_readings.len() != kelvin_out.len()`.
pub fn celsius_to_kelvin_slice<S: SimdScalar>(
    celsius_readings: &[S],
    kelvin_out: &mut [S],
) -> Result<(), ShapeError> {
    broomstick_simd::affine_into(celsius_readings, kelvin_out, 1., KELVIN_CELSIUS_OFFSET)
        .map_err(mismatch)
}

/// Extract Celsius readings from a slice of typed [`Temperature`](thaum::f64::Temperature) points.
///
/// # Errors
///
/// Returns [`ShapeError::LengthMismatch`] if `temps.len() != celsius_out.len()`.
pub fn temperatures_to_celsius_slice<T: SimdTemperature>(
    temps: &[T],
    celsius_out: &mut [T::Scalar],
) -> Result<(), ShapeError> {
    kelvin_to_celsius_slice(T::as_scalar_slice(temps), celsius_out)
}

/// Construct typed [`Temperature`](thaum::f64::Temperature) points from a slice of Celsius readings.
///
/// # Errors
///
/// Returns [`ShapeError::LengthMismatch`] if `celsius_readings.len() != temps_out.len()`.
pub fn temperatures_from_celsius_slice<T: SimdTemperature>(
    celsius_readings: &[T::Scalar],
    temps_out: &mut [T],
) -> Result<(), ShapeError> {
    celsius_to_kelvin_slice(celsius_readings, T::as_scalar_slice_mut(temps_out))
}

/// Extract Kelvin readings from a slice of typed [`Temperature`](thaum::f64::Temperature) points.
///
/// # Errors
///
/// Returns [`ShapeError::LengthMismatch`] if `temps.len() != kelvin_out.len()`.
pub fn temperatures_to_kelvin_slice<T: SimdTemperature>(
    temps: &[T],
    kelvin_out: &mut [T::Scalar],
) -> Result<(), ShapeError> {
    check_lengths(temps.len(), kelvin_out.len())?;
    T::Scalar::simd_copy(T::as_scalar_slice(temps), kelvin_out);
    Ok(())
}

/// Construct typed [`Temperature`](thaum::f64::Temperature) points from a slice of Kelvin readings.
///
/// # Errors
///
/// Returns [`ShapeError::LengthMismatch`] if `kelvin_readings.len() != temps_out.len()`.
pub fn temperatures_from_kelvin_slice<T: SimdTemperature>(
    kelvin_readings: &[T::Scalar],
    temps_out: &mut [T],
) -> Result<(), ShapeError> {
    check_lengths(kelvin_readings.len(), temps_out.len())?;
    T::Scalar::simd_copy(kelvin_readings, T::as_scalar_slice_mut(temps_out));
    Ok(())
}

/// Extract readings in an arbitrary [`TemperatureUnit`] from typed temperature points,
/// matching `t.in_unit(unit)` bit-for-bit.
///
/// # Errors
///
/// Returns [`ShapeError::LengthMismatch`] if `temps.len() != out.len()`.
pub fn temperatures_to_unit_slice<T: SimdTemperature>(
    temps: &[T],
    unit: TemperatureUnit<T, impl Copy>,
    out: &mut [T::Scalar],
) -> Result<(), ShapeError> {
    temperature_slice(T::as_scalar_slice(temps), out, unit.conversion(), true)
}

/// Construct typed temperature points from readings in an arbitrary [`TemperatureUnit`],
/// matching `unit.at(v)` bit-for-bit.
///
/// # Errors
///
/// Returns [`ShapeError::LengthMismatch`] if `readings.len() != out.len()`.
pub fn temperatures_from_unit_slice<T: SimdTemperature>(
    readings: &[T::Scalar],
    unit: TemperatureUnit<T, impl Copy>,
    out: &mut [T],
) -> Result<(), ShapeError> {
    temperature_slice(
        readings,
        T::as_scalar_slice_mut(out),
        unit.conversion(),
        false,
    )
}

fn temperature_slice<F: SimdScalar>(
    values: &[F],
    output: &mut [F],
    scale: thaum::conversion::AffineScale,
    inverse: bool,
) -> Result<(), ShapeError> {
    if scale.offset == 0.0 {
        let factor = if inverse {
            scale.linear.inverse()
        } else {
            scale.linear
        };
        return convert_slice(values, factor, output);
    }

    if let LinearScale::Multiply(mul) = scale.linear {
        return if inverse {
            broomstick_simd::inverse_affine_into(values, output, mul, scale.offset)
        } else {
            broomstick_simd::affine_into(values, output, mul, scale.offset)
        }
        .map_err(mismatch);
    }

    // Submultiples of Celsius need an explicit decimal divisor. Keep the
    // intermediate in f64 until the offset has also been applied.
    check_lengths(values.len(), output.len())?;
    for (&input, out) in values.iter().zip(output) {
        let raw = input.to_f64();
        *out = F::from_f64(if inverse {
            scale.from_si(raw)
        } else {
            scale.to_si(raw)
        });
    }
    Ok(())
}

/// Bulk SIMD finiteness check matching `values.iter().all(FloatClassification::is_finite)`.
/// Empty slices return `true`.
#[inline]
pub fn all_finite<Q: SimdElement>(values: &[Q]) -> bool {
    Q::Scalar::simd_all_finite(Q::as_scalar_slice(values))
}

/// Bulk SIMD `(min, max)` scan preserving `thaum` exact quantity `min` / `max` rules:
/// - Empty slices return `None`.
/// - Single NaN elements are ignored when at least one non-NaN value is present.
/// - Non-empty slices containing only NaNs return `Some((NaN, NaN))`.
/// - Signed zeros order `-0.0 < +0.0`.
#[inline]
pub fn min_max<Q: SimdElement>(values: &[Q]) -> Option<(Q, Q)> {
    Q::Scalar::simd_min_max(Q::as_scalar_slice(values))
        .map(|(lo, hi)| (Q::from_raw_scalar(lo), Q::from_raw_scalar(hi)))
}

/// Four-lane [`BlockedNeumaier`](broomstick_sum::BlockedNeumaier) compensated sum over a contiguous
/// slice of linear quantities or scalars.
#[inline]
pub fn sum_blocked_neumaier<Q>(values: &[Q]) -> Q
where
    Q: Coordinate + SimdElement<Scalar = <Q as Coordinate>::Scalar>,
    <Q as Coordinate>::Scalar: SimdScalar,
{
    let raw = broomstick_simd::sum_blocked_neumaier(Q::as_scalar_slice(values));
    Q::from_si(raw)
}

/// Four-lane [`BlockedNeumaier`](broomstick_sum::BlockedNeumaier) compensated dot product over two
/// contiguous slices using their registered [`DotProduct`] physical output kind.
///
/// # Errors
///
/// Returns [`ShapeError::LengthMismatch`] if `left.len() != right.len()`.
#[inline]
#[cfg(feature = "dot")]
pub fn dot_blocked_neumaier<Q, R>(
    left: &[Q],
    right: &[R],
) -> Result<<Q as DotProduct<R>>::Output, ShapeError>
where
    Q: Coordinate + DotProduct<R> + SimdElement<Scalar = <Q as Coordinate>::Scalar>,
    R: Coordinate<Scalar = <Q as Coordinate>::Scalar>
        + SimdElement<Scalar = <Q as Coordinate>::Scalar>,
    <Q as DotProduct<R>>::Output: Coordinate<Scalar = <Q as Coordinate>::Scalar>,
    <Q as Coordinate>::Scalar: SimdScalar,
{
    let raw =
        broomstick_simd::dot_blocked_neumaier(Q::as_scalar_slice(left), R::as_scalar_slice(right))
            .map_err(mismatch)?;
    Ok(<Q as DotProduct<R>>::Output::from_si(raw))
}

#[inline(always)]
fn simd_add_elem<Q: SimdElement>(a: &[Q], b: &[Q], out: &mut [Q]) {
    Q::Scalar::simd_add(
        Q::as_scalar_slice(a),
        Q::as_scalar_slice(b),
        Q::as_scalar_slice_mut(out),
    );
}

#[inline(always)]
fn simd_sub_elem<Q: SimdElement>(a: &[Q], b: &[Q], out: &mut [Q]) {
    Q::Scalar::simd_sub(
        Q::as_scalar_slice(a),
        Q::as_scalar_slice(b),
        Q::as_scalar_slice_mut(out),
    );
}

#[inline(always)]
fn simd_axpy_inplace_elem<Q: SimdElement>(alpha: Q::Scalar, x: &[Q], y: &mut [Q]) {
    Q::Scalar::simd_axpy_inplace(alpha, Q::as_scalar_slice(x), Q::as_scalar_slice_mut(y));
}

#[inline(always)]
fn simd_abs_elem<Q: SimdElement>(src: &[Q], dst: &mut [Q]) {
    Q::Scalar::simd_abs(Q::as_scalar_slice(src), Q::as_scalar_slice_mut(dst));
}

/// Elementwise slice addition `out[i] = a[i] + b[i]` for linear quantities.
/// Rejects length mismatches before modifying `out`.
///
/// # Errors
///
/// Returns [`ShapeError::LengthMismatch`] if `a`, `b`, and `out` do not all have the same length.
pub fn add_slice<Q>(a: &[Q], b: &[Q], out: &mut [Q]) -> Result<(), ShapeError>
where
    Q: Coordinate + SimdElement<Scalar = <Q as Coordinate>::Scalar>,
    <Q as Coordinate>::Scalar: SimdScalar,
{
    check_lengths(a.len(), b.len())?;
    check_lengths(a.len(), out.len())?;
    simd_add_elem(a, b, out);
    Ok(())
}

/// Elementwise slice subtraction `out[i] = a[i] - b[i]` for linear quantities.
/// Rejects length mismatches before modifying `out`.
///
/// # Errors
///
/// Returns [`ShapeError::LengthMismatch`] if `a`, `b`, and `out` do not all have the same length.
pub fn sub_slice<Q>(a: &[Q], b: &[Q], out: &mut [Q]) -> Result<(), ShapeError>
where
    Q: Coordinate + SimdElement<Scalar = <Q as Coordinate>::Scalar>,
    <Q as Coordinate>::Scalar: SimdScalar,
{
    check_lengths(a.len(), b.len())?;
    check_lengths(a.len(), out.len())?;
    simd_sub_elem(a, b, out);
    Ok(())
}

/// Bulk SIMD scaling `out[i] = values[i] * factor` using `f64` intermediate scaling.
/// Rejects length mismatches before modifying `out`.
///
/// # Errors
///
/// Returns [`ShapeError::LengthMismatch`] if `values.len() != out.len()`.
pub fn scale_slice<Q>(values: &[Q], factor: f64, out: &mut [Q]) -> Result<(), ShapeError>
where
    Q: Coordinate + SimdElement<Scalar = <Q as Coordinate>::Scalar>,
    <Q as Coordinate>::Scalar: SimdScalar,
{
    broomstick_simd::scale_into(
        Q::as_scalar_slice(values),
        Q::as_scalar_slice_mut(out),
        factor,
    )
    .map_err(mismatch)
}

/// In-place slice AXPY `y[i] += alpha * x[i]` for linear quantities.
/// Rejects length mismatches before modifying `y`.
///
/// # Errors
///
/// Returns [`ShapeError::LengthMismatch`] if `x.len() != y.len()`.
pub fn axpy_slice<Q>(
    alpha: <Q as Coordinate>::Scalar,
    x: &[Q],
    y: &mut [Q],
) -> Result<(), ShapeError>
where
    Q: Coordinate + SimdElement<Scalar = <Q as Coordinate>::Scalar>,
    <Q as Coordinate>::Scalar: SimdScalar,
{
    check_lengths(x.len(), y.len())?;
    simd_axpy_inplace_elem(alpha, x, y);
    Ok(())
}

/// Typed out-of-place AXPY `out[i] = a * x[i] + y[i]` in canonical SI coordinates.
///
/// Preserves compile-time physical unit multiplication (`A * X = Y`), such as
/// `ElectricalConductance * &[Voltage] + &[Current] -> &mut [Current]`,
/// `Frequency * &[Length] + &[Velocity] -> &mut [Velocity]`, or dimensionless
/// `f64 * &[Length] + &[Length] -> &mut [Length]`. Rejects length mismatches
/// atomically before modifying `out`, and rejects affine temperature points or
/// incompatible units at compile time.
///
/// # Errors
///
/// Returns [`ShapeError::LengthMismatch`] if `x`, `y`, and `out` do not all have the same length.
///
/// # Examples
///
/// ```
/// use thaum::f64::*;
/// use thaum_simd::axpy_into;
///
/// let g = 0.5 * siemens;
/// let v = [2.0 * volt, 4.0 * volt];
/// let i0 = [0.25 * ampere, -0.5 * ampere];
/// let mut out = [Current::ZERO; 2];
/// axpy_into(g, &v, &i0, &mut out)?;
/// assert_eq!(out, [1.25 * ampere, 1.5 * ampere]);
/// # Ok::<(), thaum::ShapeError>(())
/// ```
///
/// Affine temperature points are rejected at compile time:
///
/// ```compile_fail,E0277
/// use thaum::f64::*;
/// use thaum_simd::axpy_into;
///
/// let x = [celsius.at(20.0), celsius.at(30.0)];
/// let y = [celsius.at(10.0), celsius.at(15.0)];
/// let mut out = [celsius.at(0.0); 2];
/// let _ = axpy_into(2.0, &x, &y, &mut out);
/// ```
///
/// Incompatible physical units are rejected at compile time:
///
/// ```compile_fail
/// use thaum::f64::*;
/// use thaum_simd::axpy_into;
///
/// let g = 0.5 * siemens;
/// let v = [2.0 * volt, 4.0 * volt];
/// let lengths = [1.0 * meter, 2.0 * meter];
/// let mut out = [Length::ZERO; 2];
/// let _ = axpy_into(g, &v, &lengths, &mut out);
/// ```
pub fn axpy_into<A, X, Y>(a: A, x: &[X], y: &[Y], out: &mut [Y]) -> Result<(), ShapeError>
where
    X: SimdElement + Coordinate<Scalar = <X as SimdElement>::Scalar>,
    Y: SimdElement + Coordinate<Scalar = <X as SimdElement>::Scalar>,
    A: Coordinate<Scalar = <X as SimdElement>::Scalar> + core::ops::Mul<X, Output = Y>,
{
    check_lengths(x.len(), y.len())?;
    check_lengths(x.len(), out.len())?;

    let alpha = a.into_si();
    match (
        <X as SimdElement>::Scalar::as_slice(X::as_scalar_slice(x)),
        <Y as SimdElement>::Scalar::as_slice(Y::as_scalar_slice(y)),
        <Y as SimdElement>::Scalar::as_slice_mut(Y::as_scalar_slice_mut(out)),
    ) {
        (ScalarSlice::F64(xs), ScalarSlice::F64(ys), ScalarSliceMut::F64(outs)) => {
            f64::simd_axpy_out(thaum::Float::to_f64(alpha), xs, ys, outs);
        }
        (ScalarSlice::F32(xs), ScalarSlice::F32(ys), ScalarSliceMut::F32(outs)) => {
            f32::simd_axpy_out(thaum::Float::to_f64(alpha) as f32, xs, ys, outs);
        }
        _ => unreachable!("sealed SimdElement scalar types always match Coordinate::Scalar"),
    }

    Ok(())
}

/// Elementwise absolute value `out[i] = |values[i]|` for linear quantities.
/// Rejects length mismatches before modifying `out`.
///
/// # Errors
///
/// Returns [`ShapeError::LengthMismatch`] if `values.len() != out.len()`.
pub fn abs_slice<Q>(values: &[Q], out: &mut [Q]) -> Result<(), ShapeError>
where
    Q: Coordinate + SimdElement<Scalar = <Q as Coordinate>::Scalar>,
    <Q as Coordinate>::Scalar: SimdScalar,
{
    check_lengths(values.len(), out.len())?;
    simd_abs_elem(values, out);
    Ok(())
}

/// Elementwise negation `out[i] = -values[i]` for linear quantities.
/// Rejects length mismatches before modifying `out`.
///
/// # Errors
///
/// Returns [`ShapeError::LengthMismatch`] if `values.len() != out.len()`.
pub fn neg_slice<Q>(values: &[Q], out: &mut [Q]) -> Result<(), ShapeError>
where
    Q: SimdElement + Coordinate<Scalar = <Q as SimdElement>::Scalar>,
{
    check_lengths(values.len(), out.len())?;

    match (
        ScalarOps::as_slice(Q::as_scalar_slice(values)),
        ScalarOps::as_slice_mut(Q::as_scalar_slice_mut(out)),
    ) {
        (ScalarSlice::F64(src), ScalarSliceMut::F64(dst)) => {
            #[cfg(all(target_arch = "aarch64", not(miri)))]
            {
                aarch64::neg_f64(src, dst);
            }
            #[cfg(not(all(target_arch = "aarch64", not(miri))))]
            {
                for (&s, d) in src.iter().zip(dst) {
                    *d = -s;
                }
            }
        }
        (ScalarSlice::F32(src), ScalarSliceMut::F32(dst)) => {
            for (&s, d) in src.iter().zip(dst) {
                *d = -s;
            }
        }
        _ => unreachable!("sealed SimdElement scalar types always match"),
    }

    Ok(())
}

/// Elementwise minimum `out[i] = min(a[i], b[i])` for linear quantities,
/// matching IEEE-754 `f64::min` / `f32::min` semantics.
/// Rejects length mismatches before modifying `out`.
///
/// # Errors
///
/// Returns [`ShapeError::LengthMismatch`] if `a`, `b`, and `out` do not all have the same length.
pub fn min_slice<Q>(a: &[Q], b: &[Q], out: &mut [Q]) -> Result<(), ShapeError>
where
    Q: SimdElement + Coordinate<Scalar = <Q as SimdElement>::Scalar>,
{
    check_lengths(a.len(), b.len())?;
    check_lengths(a.len(), out.len())?;

    match (
        ScalarOps::as_slice(Q::as_scalar_slice(a)),
        ScalarOps::as_slice(Q::as_scalar_slice(b)),
        ScalarOps::as_slice_mut(Q::as_scalar_slice_mut(out)),
    ) {
        (ScalarSlice::F64(sa), ScalarSlice::F64(sb), ScalarSliceMut::F64(dst)) => {
            #[cfg(all(target_arch = "aarch64", not(miri)))]
            {
                aarch64::min_f64(sa, sb, dst);
            }
            #[cfg(not(all(target_arch = "aarch64", not(miri))))]
            {
                for ((&lhs, &rhs), d) in sa.iter().zip(sb).zip(dst) {
                    *d = thaum::Float::min(lhs, rhs);
                }
            }
        }
        (ScalarSlice::F32(sa), ScalarSlice::F32(sb), ScalarSliceMut::F32(dst)) => {
            for ((&lhs, &rhs), d) in sa.iter().zip(sb).zip(dst) {
                *d = thaum::Float::min(lhs, rhs);
            }
        }
        _ => unreachable!("sealed SimdElement scalar types always match"),
    }

    Ok(())
}

/// Elementwise maximum `out[i] = max(a[i], b[i])` for linear quantities,
/// matching IEEE-754 `f64::max` / `f32::max` semantics.
/// Rejects length mismatches before modifying `out`.
///
/// # Errors
///
/// Returns [`ShapeError::LengthMismatch`] if `a`, `b`, and `out` do not all have the same length.
pub fn max_slice<Q>(a: &[Q], b: &[Q], out: &mut [Q]) -> Result<(), ShapeError>
where
    Q: SimdElement + Coordinate<Scalar = <Q as SimdElement>::Scalar>,
{
    check_lengths(a.len(), b.len())?;
    check_lengths(a.len(), out.len())?;

    match (
        ScalarOps::as_slice(Q::as_scalar_slice(a)),
        ScalarOps::as_slice(Q::as_scalar_slice(b)),
        ScalarOps::as_slice_mut(Q::as_scalar_slice_mut(out)),
    ) {
        (ScalarSlice::F64(sa), ScalarSlice::F64(sb), ScalarSliceMut::F64(dst)) => {
            #[cfg(all(target_arch = "aarch64", not(miri)))]
            {
                aarch64::max_f64(sa, sb, dst);
            }
            #[cfg(not(all(target_arch = "aarch64", not(miri))))]
            {
                for ((&lhs, &rhs), d) in sa.iter().zip(sb).zip(dst) {
                    *d = thaum::Float::max(lhs, rhs);
                }
            }
        }
        (ScalarSlice::F32(sa), ScalarSlice::F32(sb), ScalarSliceMut::F32(dst)) => {
            for ((&lhs, &rhs), d) in sa.iter().zip(sb).zip(dst) {
                *d = thaum::Float::max(lhs, rhs);
            }
        }
        _ => unreachable!("sealed SimdElement scalar types always match"),
    }

    Ok(())
}

/// Elementwise multiplication `out[i] = a[i] * b[i]` in canonical SI coordinates,
/// preserving compile-time physical unit multiplication (`A * B = C`).
/// Rejects length mismatches before modifying `out`.
///
/// # Errors
///
/// Returns [`ShapeError::LengthMismatch`] if `a`, `b`, and `out` do not all have the same length.
pub fn mul_into<A, B, C>(a: &[A], b: &[B], out: &mut [C]) -> Result<(), ShapeError>
where
    A: SimdElement
        + Coordinate<Scalar = <A as SimdElement>::Scalar>
        + core::ops::Mul<B, Output = C>,
    B: SimdElement<Scalar = <A as SimdElement>::Scalar>
        + Coordinate<Scalar = <A as SimdElement>::Scalar>,
    C: SimdElement<Scalar = <A as SimdElement>::Scalar>
        + Coordinate<Scalar = <A as SimdElement>::Scalar>,
{
    check_lengths(a.len(), b.len())?;
    check_lengths(a.len(), out.len())?;

    match (
        ScalarOps::as_slice(A::as_scalar_slice(a)),
        ScalarOps::as_slice(B::as_scalar_slice(b)),
        ScalarOps::as_slice_mut(C::as_scalar_slice_mut(out)),
    ) {
        (ScalarSlice::F64(sa), ScalarSlice::F64(sb), ScalarSliceMut::F64(dst)) => {
            #[cfg(all(target_arch = "aarch64", not(miri)))]
            {
                aarch64::mul_f64(sa, sb, dst);
            }
            #[cfg(not(all(target_arch = "aarch64", not(miri))))]
            {
                for ((&lhs, &rhs), d) in sa.iter().zip(sb).zip(dst) {
                    *d = lhs * rhs;
                }
            }
        }
        (ScalarSlice::F32(sa), ScalarSlice::F32(sb), ScalarSliceMut::F32(dst)) => {
            for ((&lhs, &rhs), d) in sa.iter().zip(sb).zip(dst) {
                *d = lhs * rhs;
            }
        }
        _ => unreachable!("sealed SimdElement scalar types always match"),
    }

    Ok(())
}

/// Elementwise division `out[i] = a[i] / b[i]` in canonical SI coordinates,
/// preserving compile-time physical unit division (`A / B = C`).
/// Rejects length mismatches before modifying `out`.
///
/// # Errors
///
/// Returns [`ShapeError::LengthMismatch`] if `a`, `b`, and `out` do not all have the same length.
pub fn div_into<A, B, C>(a: &[A], b: &[B], out: &mut [C]) -> Result<(), ShapeError>
where
    A: SimdElement
        + Coordinate<Scalar = <A as SimdElement>::Scalar>
        + core::ops::Div<B, Output = C>,
    B: SimdElement<Scalar = <A as SimdElement>::Scalar>
        + Coordinate<Scalar = <A as SimdElement>::Scalar>,
    C: SimdElement<Scalar = <A as SimdElement>::Scalar>
        + Coordinate<Scalar = <A as SimdElement>::Scalar>,
{
    check_lengths(a.len(), b.len())?;
    check_lengths(a.len(), out.len())?;

    match (
        ScalarOps::as_slice(A::as_scalar_slice(a)),
        ScalarOps::as_slice(B::as_scalar_slice(b)),
        ScalarOps::as_slice_mut(C::as_scalar_slice_mut(out)),
    ) {
        (ScalarSlice::F64(sa), ScalarSlice::F64(sb), ScalarSliceMut::F64(dst)) => {
            #[cfg(all(target_arch = "aarch64", not(miri)))]
            {
                aarch64::div_f64(sa, sb, dst);
            }
            #[cfg(not(all(target_arch = "aarch64", not(miri))))]
            {
                for ((&lhs, &rhs), d) in sa.iter().zip(sb).zip(dst) {
                    *d = lhs / rhs;
                }
            }
        }
        (ScalarSlice::F32(sa), ScalarSlice::F32(sb), ScalarSliceMut::F32(dst)) => {
            for ((&lhs, &rhs), d) in sa.iter().zip(sb).zip(dst) {
                *d = lhs / rhs;
            }
        }
        _ => unreachable!("sealed SimdElement scalar types always match"),
    }

    Ok(())
}

/// Elementwise in-place addition `dst[i] += rhs[i]` over `f64` slices.
/// Dispatches to ARM64 NEON on `aarch64` and portable loops elsewhere.
///
/// # Errors
///
/// Returns [`ShapeError::LengthMismatch`] if `dst.len() != rhs.len()`.
pub fn add_assign_f64(dst: &mut [f64], rhs: &[f64]) -> Result<(), ShapeError> {
    check_lengths(dst.len(), rhs.len())?;

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        aarch64::add_assign_f64(dst, rhs);
    }
    #[cfg(not(all(target_arch = "aarch64", not(miri))))]
    {
        for (d, &r) in dst.iter_mut().zip(rhs) {
            *d += r;
        }
    }

    Ok(())
}

/// Elementwise in-place subtraction `dst[i] -= rhs[i]` over `f64` slices.
/// Dispatches to ARM64 NEON on `aarch64` and portable loops elsewhere.
///
/// # Errors
///
/// Returns [`ShapeError::LengthMismatch`] if `dst.len() != rhs.len()`.
pub fn sub_assign_f64(dst: &mut [f64], rhs: &[f64]) -> Result<(), ShapeError> {
    check_lengths(dst.len(), rhs.len())?;

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        aarch64::sub_assign_f64(dst, rhs);
    }
    #[cfg(not(all(target_arch = "aarch64", not(miri))))]
    {
        for (d, &r) in dst.iter_mut().zip(rhs) {
            *d -= r;
        }
    }

    Ok(())
}

/// Elementwise in-place scaling `values[i] *= factor` over `f64` slices.
/// Dispatches to ARM64 NEON on `aarch64` and portable loops elsewhere.
pub fn scale_f64(values: &mut [f64], factor: f64) {
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        aarch64::scale_f64(values, factor);
    }
    #[cfg(not(all(target_arch = "aarch64", not(miri))))]
    {
        for v in values {
            *v *= factor;
        }
    }
}

/// Elementwise in-place AXPY `y[i] += alpha * x[i]` over `f64` slices.
/// Dispatches to ARM64 NEON on `aarch64`, AVX-512F/AVX2 on `x86_64`, and portable fallback elsewhere.
///
/// # Errors
///
/// Returns [`ShapeError::LengthMismatch`] if `x.len() != y.len()`.
pub fn axpy_f64(alpha: f64, x: &[f64], y: &mut [f64]) -> Result<(), ShapeError> {
    check_lengths(x.len(), y.len())?;
    f64::simd_axpy_inplace(alpha, x, y);
    Ok(())
}

/// SIMD dot product `sum(a[i] * b[i])` over `f64` slices.
/// Dispatches to 8-way FMA ARM64 NEON on `aarch64` and portable/SIMD fallback elsewhere.
///
/// # Errors
///
/// Returns [`ShapeError::LengthMismatch`] if `a.len() != b.len()`.
pub fn dot_f64(a: &[f64], b: &[f64]) -> Result<f64, ShapeError> {
    check_lengths(a.len(), b.len())?;

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        Ok(aarch64::dot_f64(a, b))
    }
    #[cfg(not(all(target_arch = "aarch64", not(miri))))]
    {
        broomstick_simd::dot_blocked_neumaier(a, b).map_err(mismatch)
    }
}

/// SIMD squared Euclidean norm `sum(values[i]^2)` over an `f64` slice.
/// Dispatches to 8-way FMA ARM64 NEON on `aarch64` and scalar fallback elsewhere.
#[must_use]
pub fn norm_sq_f64(values: &[f64]) -> f64 {
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        aarch64::norm_sq_f64(values)
    }
    #[cfg(not(all(target_arch = "aarch64", not(miri))))]
    {
        values.iter().fold(0.0_f64, |acc, &x| acc + x * x)
    }
}

/// Zero-allocation Bresenham-bucketed min/max LOD decimation over `f64` `(xs, ys)` slices.
///
/// Dispatches to ARM64 NEON on `aarch64`, AVX-512F/AVX2 on `x86_64`, and scalar fallback elsewhere.
/// Returns the exact number of `(x, y)` pairs written into `out_x` and `out_y`.
///
/// # Errors
///
/// Returns [`ShapeError::LengthMismatch`] if `xs.len() != ys.len()`, `out_x.len() != out_y.len()`,
/// `buckets == 0`, or the output buffers are shorter than `xs.len().min(buckets.saturating_mul(2))`.
pub fn decimate_minmax_lod_f64(
    xs: &[f64],
    ys: &[f64],
    buckets: usize,
    out_x: &mut [f64],
    out_y: &mut [f64],
) -> Result<usize, ShapeError> {
    check_lengths(xs.len(), ys.len())?;
    check_lengths(out_x.len(), out_y.len())?;

    if buckets == 0 {
        return Err(ShapeError::LengthMismatch {
            expected: 1,
            actual: 0,
        });
    }

    let n = xs.len();
    let needed = n.min(buckets.saturating_mul(2));

    if out_x.len() < needed {
        return Err(ShapeError::LengthMismatch {
            expected: needed,
            actual: out_x.len(),
        });
    }

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        Ok(aarch64::decimate_minmax_lod_f64(
            xs, ys, buckets, out_x, out_y,
        ))
    }
    #[cfg(not(all(target_arch = "aarch64", not(miri))))]
    {
        if n <= buckets.saturating_mul(2) {
            out_x[..n].copy_from_slice(xs);
            out_y[..n].copy_from_slice(ys);

            return Ok(n);
        }

        let q = n / buckets;
        let r = n % buckets;
        let mut pos = 0usize;
        let mut rem = 0usize;
        let mut written = 0usize;

        for _ in 0..buckets {
            let start = pos;
            pos += q;
            rem += r;

            if rem >= buckets {
                pos += 1;
                rem -= buckets;
            }

            let end = pos;
            let (rel_min, rel_max) = __argmin_argmax_f64(&ys[start..end]).unwrap_or((0, 0));
            let min_idx = start + rel_min;
            let max_idx = start + rel_max;

            if min_idx == max_idx {
                out_x[written] = xs[min_idx];
                out_y[written] = ys[min_idx];
                written += 1;
            } else {
                let (first, second) = if min_idx < max_idx {
                    (min_idx, max_idx)
                } else {
                    (max_idx, min_idx)
                };

                out_x[written] = xs[first];
                out_y[written] = ys[first];
                out_x[written + 1] = xs[second];
                out_y[written + 1] = ys[second];
                written += 2;
            }
        }

        Ok(written)
    }
}

/// Elementwise in-place addition `dst[i] += rhs[i]` for linear quantities.
/// Rejects length mismatches before modifying `dst`.
///
/// # Errors
///
/// Returns [`ShapeError::LengthMismatch`] if `dst.len() != rhs.len()`.
pub fn add_assign_slice<Q>(dst: &mut [Q], rhs: &[Q]) -> Result<(), ShapeError>
where
    Q: SimdElement + Coordinate<Scalar = <Q as SimdElement>::Scalar>,
{
    check_lengths(dst.len(), rhs.len())?;

    match (
        ScalarOps::as_slice_mut(Q::as_scalar_slice_mut(dst)),
        ScalarOps::as_slice(Q::as_scalar_slice(rhs)),
    ) {
        (ScalarSliceMut::F64(d), ScalarSlice::F64(r)) => {
            add_assign_f64(d, r)?;
        }
        (ScalarSliceMut::F32(d), ScalarSlice::F32(r)) => {
            for (dv, &rv) in d.iter_mut().zip(r) {
                *dv += rv;
            }
        }
        _ => unreachable!("sealed SimdElement scalar types always match"),
    }

    Ok(())
}

/// Elementwise in-place subtraction `dst[i] -= rhs[i]` for linear quantities.
/// Rejects length mismatches before modifying `dst`.
///
/// # Errors
///
/// Returns [`ShapeError::LengthMismatch`] if `dst.len() != rhs.len()`.
pub fn sub_assign_slice<Q>(dst: &mut [Q], rhs: &[Q]) -> Result<(), ShapeError>
where
    Q: SimdElement + Coordinate<Scalar = <Q as SimdElement>::Scalar>,
{
    check_lengths(dst.len(), rhs.len())?;

    match (
        ScalarOps::as_slice_mut(Q::as_scalar_slice_mut(dst)),
        ScalarOps::as_slice(Q::as_scalar_slice(rhs)),
    ) {
        (ScalarSliceMut::F64(d), ScalarSlice::F64(r)) => {
            sub_assign_f64(d, r)?;
        }
        (ScalarSliceMut::F32(d), ScalarSlice::F32(r)) => {
            for (dv, &rv) in d.iter_mut().zip(r) {
                *dv -= rv;
            }
        }
        _ => unreachable!("sealed SimdElement scalar types always match"),
    }

    Ok(())
}

/// Elementwise in-place scaling `values[i] *= factor` for linear quantities.
pub fn scale_in_place<Q>(values: &mut [Q], factor: f64)
where
    Q: SimdElement + Coordinate<Scalar = <Q as SimdElement>::Scalar>,
{
    match ScalarOps::as_slice_mut(Q::as_scalar_slice_mut(values)) {
        ScalarSliceMut::F64(d) => scale_f64(d, factor),
        ScalarSliceMut::F32(d) => {
            for v in d {
                *v = (f64::from(*v) * factor) as f32;
            }
        }
    }
}

/// Elementwise fused multiply-add `out[i] = a[i] * b[i] + c[i]` in canonical SI coordinates,
/// preserving compile-time physical unit multiplication (`A * B = C`).
/// Delegates to [`broomstick_simd::fma_into`] with zero heap allocations.
///
/// # Errors
///
/// Returns [`ShapeError::LengthMismatch`] if `a`, `b`, `c`, and `out` do not all have the same length.
pub fn fma_into<A, B, C>(a: &[A], b: &[B], c: &[C], out: &mut [C]) -> Result<(), ShapeError>
where
    A: SimdElement
        + Coordinate<Scalar = <A as SimdElement>::Scalar>
        + core::ops::Mul<B, Output = C>,
    B: SimdElement<Scalar = <A as SimdElement>::Scalar>
        + Coordinate<Scalar = <A as SimdElement>::Scalar>,
    C: SimdElement<Scalar = <A as SimdElement>::Scalar>
        + Coordinate<Scalar = <A as SimdElement>::Scalar>,
{
    broomstick_simd::fma_into(
        A::as_scalar_slice(a),
        B::as_scalar_slice(b),
        C::as_scalar_slice(c),
        C::as_scalar_slice_mut(out),
    )
    .map_err(mismatch)
}

/// Elementwise IEEE-754 square root `out[i] = sqrt(src[i])` over `f64` slices.
/// Delegates to [`broomstick_simd::elem::sqrt_into`] with zero heap allocations.
///
/// # Errors
///
/// Returns [`ShapeError::LengthMismatch`] if `src.len() != out.len()`.
pub fn sqrt_slice_f64(src: &[f64], out: &mut [f64]) -> Result<(), ShapeError> {
    broomstick_simd::elem::sqrt_into(src, out).map_err(mismatch)
}

/// Clamp each element of `src` to the inclusive interval `[min, max]`, writing
/// into `dst` with zero heap allocations.
///
/// Works on both linear quantities and affine [`Temperature`](thaum::f64::Temperature)
/// points. `NaN` elements in `src` are preserved, matching [`f64::clamp`] and
/// [`Quantity::clamp`](thaum::Quantity::clamp). Rejects length mismatches atomically
/// before checking bounds or modifying `dst`.
///
/// # Errors
///
/// Returns [`ShapeError::LengthMismatch`] if `src.len() != dst.len()`.
///
/// # Panics
///
/// Panics if `!(min <= max)` (that is, `min > max` or either bound is `NaN`).
///
/// # Examples
///
/// ```
/// use thaum::f64::*;
/// use thaum_simd::clamp_into;
///
/// let temps = [celsius.at(-10.0), celsius.at(25.0), celsius.at(120.0)];
/// let mut clamped = [celsius.at(0.0); 3];
/// clamp_into(&temps, celsius.at(0.0), celsius.at(100.0), &mut clamped)?;
/// assert_eq!(clamped, [celsius.at(0.0), celsius.at(25.0), celsius.at(100.0)]);
/// # Ok::<(), thaum::ShapeError>(())
/// ```
pub fn clamp_into<Q>(src: &[Q], min: Q, max: Q, dst: &mut [Q]) -> Result<(), ShapeError>
where
    Q: SimdElement + PartialOrd,
{
    check_lengths(src.len(), dst.len())?;
    assert!(
        min <= max,
        "clamp bounds must satisfy min <= max and must not be NaN"
    );

    Q::Scalar::simd_clamp(
        Q::as_scalar_slice(src),
        min.into_raw_scalar(),
        max.into_raw_scalar(),
        Q::as_scalar_slice_mut(dst),
    );

    Ok(())
}

/// Compute compensated Neumaier inclusive prefix sums `dst[i] = sum(src[0..=i])`
/// with zero heap allocations.
///
/// Rejects length mismatches atomically before modifying `dst`. Affine
/// temperature points are rejected at compile time because they do not
/// implement [`Coordinate`].
///
/// # Errors
///
/// Returns [`ShapeError::LengthMismatch`] if `src.len() != dst.len()`.
///
/// # Examples
///
/// ```
/// use thaum::f64::*;
/// use thaum_simd::prefix_sum_into;
///
/// let steps = [1e16 * meter, 1.0 * meter, -1e16 * meter, 2.0 * meter];
/// let mut totals = [Length::ZERO; 4];
/// prefix_sum_into(&steps, &mut totals)?;
/// assert_eq!(totals, [1e16 * meter, 1e16 * meter, 1.0 * meter, 3.0 * meter]);
/// # Ok::<(), thaum::ShapeError>(())
/// ```
///
/// Affine temperature points cannot be prefix-summed:
///
/// ```compile_fail,E0277
/// use thaum::f64::*;
/// use thaum_simd::prefix_sum_into;
///
/// let temps = [celsius.at(20.0), celsius.at(30.0)];
/// let mut out = [celsius.at(0.0); 2];
/// let _ = prefix_sum_into(&temps, &mut out);
/// ```
pub fn prefix_sum_into<Q>(src: &[Q], dst: &mut [Q]) -> Result<(), ShapeError>
where
    Q: SimdElement + Coordinate<Scalar = <Q as SimdElement>::Scalar>,
{
    check_lengths(src.len(), dst.len())?;

    let mut sum = <Q as SimdElement>::Scalar::ZERO;
    let mut correction = <Q as SimdElement>::Scalar::ZERO;

    for (&value, out) in Q::as_scalar_slice(src)
        .iter()
        .zip(Q::as_scalar_slice_mut(dst))
    {
        let next = sum + value;

        if Arithmetic::is_finite(next) {
            if Magnitude::abs(sum) >= Magnitude::abs(value) {
                correction += (sum - next) + value;
            } else {
                correction += (value - next) + sum;
            }
        } else {
            correction = <Q as SimdElement>::Scalar::ZERO;
        }

        sum = next;
        *out = sum + correction;
    }

    Ok(())
}

/// Compensated `L1` norm (`sum |x_i|`) over a contiguous slice of linear quantities,
/// preserving physical units `Q`.
///
/// Empty slices return zero. Affine temperature points are rejected at compile time.
///
/// # Examples
///
/// ```
/// use thaum::f64::*;
/// use thaum_simd::sum_abs;
///
/// let displacements = [-2.5 * meter, 1.5 * meter, -4.0 * meter];
/// assert_eq!(sum_abs(&displacements), 8.0 * meter);
/// assert_eq!(sum_abs::<Length>(&[]), Length::ZERO);
/// ```
///
/// Affine temperature points cannot be summed:
///
/// ```compile_fail,E0277
/// use thaum::f64::*;
/// use thaum_simd::sum_abs;
///
/// let temps = [celsius.at(20.0), celsius.at(30.0)];
/// let _ = sum_abs(&temps);
/// ```
#[inline]
pub fn sum_abs<Q>(values: &[Q]) -> Q
where
    Q: SimdElement + Coordinate<Scalar = <Q as SimdElement>::Scalar>,
{
    Q::from_si(ScalarOps::simd_sum_abs(Q::as_scalar_slice(values)))
}

/// Maximum absolute value (`L∞` norm, `max |x_i|`) over a contiguous slice of
/// linear quantities, preserving physical units `Q`.
///
/// Follows [`min_max`] `NaN` semantics:
/// - Empty slices return `None`.
/// - Single `NaN` elements are ignored when at least one non-`NaN` value is present.
/// - Non-empty slices containing only `NaN`s return `Some(NaN)`.
///
/// Affine temperature points are rejected at compile time.
///
/// # Examples
///
/// ```
/// use thaum::f64::*;
/// use thaum_simd::max_abs;
///
/// let voltages = [-5.0 * volt, 2.0 * volt, f64::NAN * volt, 3.5 * volt];
/// assert_eq!(max_abs(&voltages), Some(5.0 * volt));
/// assert_eq!(max_abs::<Voltage>(&[]), None);
/// ```
///
/// Affine temperature points are rejected at compile time:
///
/// ```compile_fail,E0277
/// use thaum::f64::*;
/// use thaum_simd::max_abs;
///
/// let temps = [celsius.at(20.0), celsius.at(30.0)];
/// let _ = max_abs(&temps);
/// ```
#[inline]
pub fn max_abs<Q>(values: &[Q]) -> Option<Q>
where
    Q: SimdElement + Coordinate<Scalar = <Q as SimdElement>::Scalar>,
{
    ScalarOps::simd_max_abs(Q::as_scalar_slice(values)).map(Q::from_si)
}

/// Overflow- and underflow-safe compensated Euclidean (`L2`) norm `sqrt(sum(x_i^2))`
/// over a contiguous slice of linear quantities, preserving physical units `Q`.
///
/// Scales by `max |x_i|` before squaring and accumulates scaled squares with
/// Neumaier compensation in `f64` (widening `f32` inputs so no intermediate
/// precision is lost), with zero heap allocations.
///
/// - Empty slices return zero.
/// - Any `NaN` element returns `NaN` (taking precedence over infinity).
/// - Any infinite element (with no `NaN`) returns `+inf`.
///
/// Affine temperature points are rejected at compile time.
///
/// # Examples
///
/// ```
/// use thaum::f64::*;
/// use thaum_simd::norm_l2;
///
/// assert_eq!(norm_l2(&[3.0 * meter, -4.0 * meter]), 5.0 * meter);
/// assert_eq!(norm_l2::<Length>(&[]), Length::ZERO);
/// ```
///
/// Affine temperature points are rejected at compile time:
///
/// ```compile_fail,E0277
/// use thaum::f64::*;
/// use thaum_simd::norm_l2;
///
/// let temps = [celsius.at(20.0), celsius.at(30.0)];
/// let _ = norm_l2(&temps);
/// ```
pub fn norm_l2<Q>(values: &[Q]) -> Q
where
    Q: SimdElement + Coordinate<Scalar = <Q as SimdElement>::Scalar>,
{
    Q::from_si(ScalarOps::simd_norm_l2(Q::as_scalar_slice(values)))
}

/// Overflow-safe compensated Euclidean 2-norm over a contiguous slice of linear quantities.
#[inline]
pub fn norm2<Q>(values: &[Q]) -> Q
where
    Q: Coordinate + SimdElement<Scalar = <Q as Coordinate>::Scalar>,
    <Q as Coordinate>::Scalar: SimdScalar,
{
    let raw = broomstick_sum::norm2(
        || Q::as_scalar_slice(values).iter().copied(),
        broomstick_sum::Accuracy::Compensated,
    );
    Q::from_si(raw)
}

/// Overflow-safe compensated root-mean-square over a slice of linear quantities.
/// Returns `None` for an empty slice.
#[inline]
pub fn rms<Q>(values: &[Q]) -> Option<Q>
where
    Q: Coordinate + SimdElement<Scalar = <Q as Coordinate>::Scalar>,
    <Q as Coordinate>::Scalar: SimdScalar,
{
    broomstick_sum::rms(Q::as_scalar_slice(values).iter().copied()).map(Q::from_si)
}

/// Strided view overload of [`to_unit_slice`] enabled with the `views` feature.
///
/// # Errors
///
/// Returns [`ShapeError::LengthMismatch`] if `values.len() != out.len()`.
#[cfg(feature = "views")]
pub fn to_unit_view<Q>(
    values: broomstick_views::VectorView<'_, Q>,
    unit: Unit<Q, impl thaum::UnitSpec>,
    mut out: broomstick_views::VectorViewMut<'_, <Q as Coordinate>::Scalar>,
) -> Result<(), ShapeError>
where
    Q: Coordinate + SimdElement<Scalar = <Q as Coordinate>::Scalar>,
    <Q as Coordinate>::Scalar: SimdScalar,
{
    check_lengths(values.len(), out.len())?;
    if let (Some(src), Some(dst)) = (values.as_slice(), out.as_mut_slice()) {
        return to_unit_slice(src, unit, dst);
    }
    let inv = unit.conversion().inverse();
    for (&q, dst) in values.iter().zip(out.iter_mut()) {
        *dst = <Q as Coordinate>::Scalar::from_f64(inv.apply(q.into_si().to_f64()));
    }
    Ok(())
}

/// Strided view overload of [`from_unit_slice`] enabled with the `views` feature.
///
/// # Errors
///
/// Returns [`ShapeError::LengthMismatch`] if `raw.len() != out.len()`.
#[cfg(feature = "views")]
pub fn from_unit_view<Q>(
    raw: broomstick_views::VectorView<'_, <Q as Coordinate>::Scalar>,
    unit: Unit<Q, impl thaum::UnitSpec>,
    mut out: broomstick_views::VectorViewMut<'_, Q>,
) -> Result<(), ShapeError>
where
    Q: Coordinate + SimdElement<Scalar = <Q as Coordinate>::Scalar>,
    <Q as Coordinate>::Scalar: SimdScalar,
{
    check_lengths(raw.len(), out.len())?;
    if let (Some(src), Some(dst)) = (raw.as_slice(), out.as_mut_slice()) {
        return from_unit_slice(src, unit, dst);
    }
    let scale = unit.conversion();
    for (&v, dst) in raw.iter().zip(out.iter_mut()) {
        *dst = Q::from_si(<Q as Coordinate>::Scalar::from_f64(scale.apply(v.to_f64())));
    }
    Ok(())
}

/// Strided view overload of [`all_finite`] enabled with the `views` feature.
#[cfg(feature = "views")]
pub fn all_finite_view<Q: SimdElement>(values: broomstick_views::VectorView<'_, Q>) -> bool {
    if let Some(slice) = values.as_slice() {
        return all_finite(slice);
    }
    values.iter().all(FloatClassification::is_finite)
}

#[cfg(not(any(
    all(target_arch = "x86_64", not(miri)),
    all(target_arch = "aarch64", not(miri))
)))]
#[inline]
fn argmin_argmax_f64_portable(values: &[f64]) -> (usize, usize) {
    let mut min_idx = 0usize;
    let mut max_idx = 0usize;
    let mut min_val = values[0];
    let mut max_val = min_val;
    for (idx, &v) in values.iter().enumerate().skip(1) {
        if v < min_val {
            min_val = v;
            min_idx = idx;
        }
        if v > max_val {
            max_val = v;
            max_idx = idx;
        }
    }
    (min_idx, max_idx)
}

#[cfg(not(any(
    all(target_arch = "x86_64", not(miri)),
    all(target_arch = "aarch64", not(miri))
)))]
#[inline]
fn argmin_argmax_f32_portable(values: &[f32]) -> (usize, usize) {
    let mut min_idx = 0usize;
    let mut max_idx = 0usize;
    let mut min_val = values[0];
    let mut max_val = min_val;
    for (idx, &v) in values.iter().enumerate().skip(1) {
        if v < min_val {
            min_val = v;
            min_idx = idx;
        }
        if v > max_val {
            max_val = v;
            max_idx = idx;
        }
    }
    (min_idx, max_idx)
}

/// Internal SIMD `(argmin, argmax)` helper for `thaum-series` LOD and pyramid kernels (`f64`).
#[doc(hidden)]
#[inline]
pub fn __argmin_argmax_f64(values: &[f64]) -> Option<(usize, usize)> {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        x86_64::argmin_argmax_f64(values)
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        aarch64::argmin_argmax_f64(values)
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", not(miri)),
        all(target_arch = "aarch64", not(miri))
    )))]
    {
        if values.is_empty() {
            None
        } else {
            Some(argmin_argmax_f64_portable(values))
        }
    }
}

/// Internal SIMD `(argmin, argmax)` helper for `thaum-series` LOD and pyramid kernels (`f32`).
#[doc(hidden)]
#[inline]
pub fn __argmin_argmax_f32(values: &[f32]) -> Option<(usize, usize)> {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        x86_64::argmin_argmax_f32(values)
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        aarch64::argmin_argmax_f32(values)
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", not(miri)),
        all(target_arch = "aarch64", not(miri))
    )))]
    {
        if values.is_empty() {
            None
        } else {
            Some(argmin_argmax_f32_portable(values))
        }
    }
}

/// Internal batched SIMD `(argmin, argmax)` over explicit bucket ranges (`f64`).
#[doc(hidden)]
#[inline]
pub fn __argmin_argmax_ranges_f64(
    values: &[f64],
    ranges: &[(usize, usize)],
    out: &mut [(usize, usize)],
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        x86_64::argmin_argmax_ranges_f64(values, ranges, out);
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        aarch64::argmin_argmax_ranges_f64(values, ranges, out);
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", not(miri)),
        all(target_arch = "aarch64", not(miri))
    )))]
    {
        for (&(start, end), dst) in ranges.iter().zip(out) {
            let (mi, ma) = argmin_argmax_f64_portable(&values[start..end]);
            *dst = (start + mi, start + ma);
        }
    }
}

/// Internal batched SIMD `(argmin, argmax)` over explicit bucket ranges (`f32`).
#[doc(hidden)]
#[inline]
pub fn __argmin_argmax_ranges_f32(
    values: &[f32],
    ranges: &[(usize, usize)],
    out: &mut [(usize, usize)],
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        x86_64::argmin_argmax_ranges_f32(values, ranges, out);
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        aarch64::argmin_argmax_ranges_f32(values, ranges, out);
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", not(miri)),
        all(target_arch = "aarch64", not(miri))
    )))]
    {
        for (&(start, end), dst) in ranges.iter().zip(out) {
            let (mi, ma) = argmin_argmax_f32_portable(&values[start..end]);
            *dst = (start + mi, start + ma);
        }
    }
}

/// Internal batched SIMD `(argmin, argmax)` over fixed-fanout chunks (`f64`).
#[doc(hidden)]
#[inline]
pub fn __argmin_argmax_chunks_f64(
    values: &[f64],
    chunk_size: usize,
    base_offset: usize,
    out: &mut [(usize, usize)],
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        x86_64::argmin_argmax_chunks_f64(values, chunk_size, base_offset, out);
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        aarch64::argmin_argmax_chunks_f64(values, chunk_size, base_offset, out);
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", not(miri)),
        all(target_arch = "aarch64", not(miri))
    )))]
    {
        for (c, dst) in out.iter_mut().enumerate() {
            let start = c * chunk_size;
            let end = (start + chunk_size).min(values.len());
            let (mi, ma) = argmin_argmax_f64_portable(&values[start..end]);
            *dst = (base_offset + start + mi, base_offset + start + ma);
        }
    }
}

/// Internal batched SIMD `(argmin, argmax)` over fixed-fanout chunks (`f32`).
#[doc(hidden)]
#[inline]
pub fn __argmin_argmax_chunks_f32(
    values: &[f32],
    chunk_size: usize,
    base_offset: usize,
    out: &mut [(usize, usize)],
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        x86_64::argmin_argmax_chunks_f32(values, chunk_size, base_offset, out);
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        aarch64::argmin_argmax_chunks_f32(values, chunk_size, base_offset, out);
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", not(miri)),
        all(target_arch = "aarch64", not(miri))
    )))]
    {
        for (c, dst) in out.iter_mut().enumerate() {
            let start = c * chunk_size;
            let end = (start + chunk_size).min(values.len());
            let (mi, ma) = argmin_argmax_f32_portable(&values[start..end]);
            *dst = (base_offset + start + mi, base_offset + start + ma);
        }
    }
}

/// Internal fused single-pass finiteness + chunked `(argmin, argmax)` (`f64`).
#[doc(hidden)]
#[inline]
pub fn __argmin_argmax_chunks_f64_checked(
    values: &[f64],
    chunk_size: usize,
    base_offset: usize,
    out: &mut [(usize, usize)],
) -> bool {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        x86_64::argmin_argmax_chunks_f64_checked(values, chunk_size, base_offset, out)
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        aarch64::argmin_argmax_chunks_f64_checked(values, chunk_size, base_offset, out)
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", not(miri)),
        all(target_arch = "aarch64", not(miri))
    )))]
    {
        if !all_finite(values) {
            return false;
        }
        __argmin_argmax_chunks_f64(values, chunk_size, base_offset, out);
        true
    }
}

/// Internal fused single-pass finiteness + chunked `(argmin, argmax)` (`f32`).
#[doc(hidden)]
#[inline]
pub fn __argmin_argmax_chunks_f32_checked(
    values: &[f32],
    chunk_size: usize,
    base_offset: usize,
    out: &mut [(usize, usize)],
) -> bool {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        x86_64::argmin_argmax_chunks_f32_checked(values, chunk_size, base_offset, out)
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        aarch64::argmin_argmax_chunks_f32_checked(values, chunk_size, base_offset, out)
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", not(miri)),
        all(target_arch = "aarch64", not(miri))
    )))]
    {
        if !all_finite(values) {
            return false;
        }
        __argmin_argmax_chunks_f32(values, chunk_size, base_offset, out);
        true
    }
}

/// Internal SIMD strictly-increasing + finite-span axis validator (`f64`).
#[doc(hidden)]
#[inline]
pub fn __is_strictly_increasing_finite_f64(axis: &[f64]) -> bool {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        x86_64::is_strictly_increasing_finite_f64(axis)
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        aarch64::is_strictly_increasing_finite_f64(axis)
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", not(miri)),
        all(target_arch = "aarch64", not(miri))
    )))]
    {
        let n = axis.len();
        n >= 2
            && axis[0].is_finite()
            && axis[n - 1].is_finite()
            && (axis[n - 1] - axis[0]).is_finite()
            && axis.windows(2).all(|w| w[0] < w[1])
    }
}

/// Internal SIMD strictly-increasing + finite-span axis validator (`f32`).
#[doc(hidden)]
#[inline]
pub fn __is_strictly_increasing_finite_f32(axis: &[f32]) -> bool {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        x86_64::is_strictly_increasing_finite_f32(axis)
    }
    #[cfg(not(all(target_arch = "x86_64", not(miri))))]
    {
        let n = axis.len();
        n >= 2
            && axis[0].is_finite()
            && axis[n - 1].is_finite()
            && (f64::from(axis[n - 1]) - f64::from(axis[0])).is_finite()
            && axis.windows(2).all(|w| w[0] < w[1])
    }
}

/// Safe 64-byte/cycle (`AVX-512BW` + `AVX-512VL` / `AVX2` / portable) ASCII lexing
/// and delimiter-scanning kernels for zero-allocation SPICE, UCUM, and D-SI streams.
pub mod lex {
    /// Return `true` iff every byte in `bytes` is 7-bit ASCII (`<= 0x7F`).
    ///
    /// Dispatches to runtime-detected `AVX-512BW` (`vpmovb2m`, 64 bytes/register) and
    /// `AVX2` on `x86_64`, falling back to `bytes.is_ascii()` elsewhere.
    #[inline]
    pub fn is_ascii(bytes: &[u8]) -> bool {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            crate::x86_64::lex_is_ascii(bytes)
        }
        #[cfg(not(all(target_arch = "x86_64", not(miri))))]
        {
            bytes.is_ascii()
        }
    }

    /// Return the byte offset of the first non-whitespace byte in `bytes` (skipping
    /// ASCII space, `\t`, `\r`, and `\n`), or `bytes.len()` if all bytes are whitespace.
    #[inline]
    pub fn skip_ascii_whitespace(bytes: &[u8]) -> usize {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            crate::x86_64::lex_skip_ascii_whitespace(bytes)
        }
        #[cfg(not(all(target_arch = "x86_64", not(miri))))]
        {
            let mut i = 0usize;
            while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\r' | b'\n') {
                i += 1;
            }
            i
        }
    }

    /// Return the index of the first occurrence of `needle` in `bytes`, or `None`.
    #[inline]
    pub fn find_byte(bytes: &[u8], needle: u8) -> Option<usize> {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            crate::x86_64::lex_find_byte(bytes, needle)
        }
        #[cfg(not(all(target_arch = "x86_64", not(miri))))]
        {
            bytes.iter().position(|&b| b == needle)
        }
    }

    /// Return the index of the earliest byte in `bytes` equal to any of the four
    /// target bytes in `needles`, or `None`.
    ///
    /// Useful for scanning XML markup boundaries (`[b'<', b'&', b']', b'>']`),
    /// UCUM operators (`[b'.', b'/', b'(', b')']`), or SPICE delimiters at 64 bytes/cycle.
    #[inline]
    pub fn find_any_byte4(bytes: &[u8], needles: [u8; 4]) -> Option<usize> {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            crate::x86_64::lex_find_any_byte4(bytes, needles)
        }
        #[cfg(not(all(target_arch = "x86_64", not(miri))))]
        {
            let [n0, n1, n2, n3] = needles;
            bytes
                .iter()
                .position(|&b| b == n0 || b == n1 || b == n2 || b == n3)
        }
    }

    /// Return the length of the leading contiguous run of ASCII decimal digits (`b'0'..=b'9'`).
    #[inline]
    pub fn scan_ascii_digits(bytes: &[u8]) -> usize {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            crate::x86_64::lex_scan_ascii_digits(bytes)
        }
        #[cfg(not(all(target_arch = "x86_64", not(miri))))]
        {
            let mut i = 0usize;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            i
        }
    }

    /// Split `bytes` on ASCII whitespace (` `, `\t`, `\r`, `\n`), writing up to `out.len()`
    /// contiguous non-whitespace `(start, end)` byte index pairs into `out` with zero heap
    /// allocations. Returns the number of token ranges written.
    #[inline]
    pub fn split_whitespace_ranges(bytes: &[u8], out: &mut [(usize, usize)]) -> usize {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            crate::x86_64::lex_split_whitespace_ranges(bytes, out)
        }
        #[cfg(not(all(target_arch = "x86_64", not(miri))))]
        {
            let mut count = 0usize;
            let mut i = 0usize;
            let n = bytes.len();
            while i < n && count < out.len() {
                while i < n && matches!(bytes[i], b' ' | b'\t' | b'\r' | b'\n') {
                    i += 1;
                }
                if i >= n {
                    break;
                }
                let start = i;
                while i < n && !matches!(bytes[i], b' ' | b'\t' | b'\r' | b'\n') {
                    i += 1;
                }
                out[count] = (start, i);
                count += 1;
            }
            count
        }
    }
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
mod readme {}
