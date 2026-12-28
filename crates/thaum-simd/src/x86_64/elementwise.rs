//! Runtime dispatchers for elementwise `add`, `sub`, `axpy`, `abs`, and `clamp` kernels.

use thaum::Magnitude;

use super::elementwise_avx2::{
    abs_f32_avx2, abs_f64_avx2, add_f32_avx2, add_f64_avx2, axpy_inplace_f32_avx2,
    axpy_inplace_f64_avx2, axpy_out_f32_avx2, axpy_out_f64_avx2, clamp_f32_avx2, clamp_f64_avx2,
    sub_f32_avx2, sub_f64_avx2,
};
use super::elementwise_avx512::{
    abs_f32_avx512, abs_f64_avx512, add_f32_avx512, add_f64_avx512, axpy_inplace_f32_avx512,
    axpy_inplace_f64_avx512, axpy_out_f32_avx512, axpy_out_f64_avx512, clamp_f32_avx512,
    clamp_f64_avx512, sub_f32_avx512, sub_f64_avx512,
};
use super::{has_avx2, has_avx512f};

// ---------------------------------------------------------------------------
// Elementwise add / sub / axpy / abs / clamp (with k-masked tails & NT stores)
// ---------------------------------------------------------------------------

pub(crate) fn add_f64(a: &[f64], b: &[f64], out: &mut [f64]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), out.len());
    if has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F support and all slices have equal length.
        unsafe { add_f64_avx512(a, b, out) };
    } else if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support and all slices have equal length.
        unsafe { add_f64_avx2(a, b, out) };
    } else {
        for ((&lhs, &rhs), dst) in a.iter().zip(b).zip(out) {
            *dst = lhs + rhs;
        }
    }
}

pub(crate) fn add_f32(a: &[f32], b: &[f32], out: &mut [f32]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), out.len());
    if has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F support and all slices have equal length.
        unsafe { add_f32_avx512(a, b, out) };
    } else if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support and all slices have equal length.
        unsafe { add_f32_avx2(a, b, out) };
    } else {
        for ((&lhs, &rhs), dst) in a.iter().zip(b).zip(out) {
            *dst = lhs + rhs;
        }
    }
}

pub(crate) fn sub_f64(a: &[f64], b: &[f64], out: &mut [f64]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), out.len());
    if has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F support and all slices have equal length.
        unsafe { sub_f64_avx512(a, b, out) };
    } else if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support and all slices have equal length.
        unsafe { sub_f64_avx2(a, b, out) };
    } else {
        for ((&lhs, &rhs), dst) in a.iter().zip(b).zip(out) {
            *dst = lhs - rhs;
        }
    }
}

pub(crate) fn sub_f32(a: &[f32], b: &[f32], out: &mut [f32]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), out.len());
    if has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F support and all slices have equal length.
        unsafe { sub_f32_avx512(a, b, out) };
    } else if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support and all slices have equal length.
        unsafe { sub_f32_avx2(a, b, out) };
    } else {
        for ((&lhs, &rhs), dst) in a.iter().zip(b).zip(out) {
            *dst = lhs - rhs;
        }
    }
}

pub(crate) fn axpy_inplace_f64(alpha: f64, x: &[f64], y: &mut [f64]) {
    debug_assert_eq!(x.len(), y.len());
    if has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F support and slices have equal length.
        unsafe { axpy_inplace_f64_avx512(alpha, x, y) };
    } else if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support and slices have equal length.
        unsafe { axpy_inplace_f64_avx2(alpha, x, y) };
    } else {
        for (&xv, yv) in x.iter().zip(y) {
            *yv += alpha * xv;
        }
    }
}

pub(crate) fn axpy_inplace_f32(alpha: f32, x: &[f32], y: &mut [f32]) {
    debug_assert_eq!(x.len(), y.len());
    if has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F support and slices have equal length.
        unsafe { axpy_inplace_f32_avx512(alpha, x, y) };
    } else if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support and slices have equal length.
        unsafe { axpy_inplace_f32_avx2(alpha, x, y) };
    } else {
        for (&xv, yv) in x.iter().zip(y) {
            *yv += alpha * xv;
        }
    }
}

pub(crate) fn axpy_out_f64(alpha: f64, x: &[f64], y: &[f64], out: &mut [f64]) {
    debug_assert_eq!(x.len(), y.len());
    debug_assert_eq!(x.len(), out.len());
    if has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F support and all slices have equal length.
        unsafe { axpy_out_f64_avx512(alpha, x, y, out) };
    } else if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support and all slices have equal length.
        unsafe { axpy_out_f64_avx2(alpha, x, y, out) };
    } else {
        for ((&xv, &yv), dst) in x.iter().zip(y).zip(out) {
            *dst = alpha * xv + yv;
        }
    }
}

pub(crate) fn axpy_out_f32(alpha: f32, x: &[f32], y: &[f32], out: &mut [f32]) {
    debug_assert_eq!(x.len(), y.len());
    debug_assert_eq!(x.len(), out.len());
    if has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F support and all slices have equal length.
        unsafe { axpy_out_f32_avx512(alpha, x, y, out) };
    } else if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support and all slices have equal length.
        unsafe { axpy_out_f32_avx2(alpha, x, y, out) };
    } else {
        for ((&xv, &yv), dst) in x.iter().zip(y).zip(out) {
            *dst = alpha * xv + yv;
        }
    }
}

pub(crate) fn abs_f64(src: &[f64], dst: &mut [f64]) {
    debug_assert_eq!(src.len(), dst.len());
    if has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F support and slices have equal length.
        unsafe { abs_f64_avx512(src, dst) };
    } else if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support and slices have equal length.
        unsafe { abs_f64_avx2(src, dst) };
    } else {
        for (&s, d) in src.iter().zip(dst) {
            *d = Magnitude::abs(s);
        }
    }
}

pub(crate) fn abs_f32(src: &[f32], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    if has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F support and slices have equal length.
        unsafe { abs_f32_avx512(src, dst) };
    } else if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support and slices have equal length.
        unsafe { abs_f32_avx2(src, dst) };
    } else {
        for (&s, d) in src.iter().zip(dst) {
            *d = Magnitude::abs(s);
        }
    }
}

pub(crate) fn clamp_f64(src: &[f64], min: f64, max: f64, dst: &mut [f64]) {
    debug_assert_eq!(src.len(), dst.len());
    debug_assert!(min <= max);
    if has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F support and slices have equal length.
        unsafe { clamp_f64_avx512(src, min, max, dst) };
    } else if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support and slices have equal length.
        unsafe { clamp_f64_avx2(src, min, max, dst) };
    } else {
        for (&v, d) in src.iter().zip(dst) {
            *d = if v < min {
                min
            } else if v > max {
                max
            } else {
                v
            };
        }
    }
}

pub(crate) fn clamp_f32(src: &[f32], min: f32, max: f32, dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    debug_assert!(min <= max);
    if has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F support and slices have equal length.
        unsafe { clamp_f32_avx512(src, min, max, dst) };
    } else if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support and slices have equal length.
        unsafe { clamp_f32_avx2(src, min, max, dst) };
    } else {
        for (&v, d) in src.iter().zip(dst) {
            *d = if v < min {
                min
            } else if v > max {
                max
            } else {
                v
            };
        }
    }
}
