//! Runtime-dispatched `x86_64` AVX-512F and AVX2 SIMD kernels for `thaum-simd` and
//! `thaum-series` waveform decimation.
//!
//! All `unsafe` intrinsics in `thaum-simd` are strictly quarantined inside this module
//! with `#![deny(unsafe_op_in_unsafe_fn)]`, pure `avx512f` / `avx2` instruction sets
//! (no `avx512dq`/`avx512bw`/`avx512vl` assumptions), zero heap allocations, and exact
//! IEEE-754 bit / `NaN` / signed-zero parity with scalar reference implementations.

#![deny(unsafe_op_in_unsafe_fn)]

use core::arch::x86_64::*;

use thaum::Magnitude;

// Safe unscaled magnitude bounds for single-pass f64 L2 norm:
// - HI_SAFE = 2^480 => HI_SAFE^2 = 2^960 (safe against overflow even for huge slices)
// - LO_SAFE = 2^-400 => any term < 2^-511 contributes < 2^-222 relative to LO_SAFE^2
const F64_NORM_HI_SAFE: f64 = f64::from_bits((1023 + 480) << 52);
const F64_NORM_LO_SAFE: f64 = f64::from_bits((1023 - 400) << 52);

const F64_ABS_MASK: i64 = 0x7FFF_FFFF_FFFF_FFFF_u64 as i64;
const F32_ABS_MASK: i32 = 0x7FFF_FFFF_u32 as i32;

#[inline(always)]
fn has_avx512f() -> bool {
    #[cfg(target_feature = "avx512f")]
    {
        true
    }
    #[cfg(all(not(target_feature = "avx512f"), feature = "std"))]
    {
        std::arch::is_x86_feature_detected!("avx512f")
    }
    #[cfg(all(not(target_feature = "avx512f"), not(feature = "std")))]
    {
        false
    }
}

#[inline(always)]
fn has_avx2() -> bool {
    #[cfg(target_feature = "avx2")]
    {
        true
    }
    #[cfg(all(not(target_feature = "avx2"), feature = "std"))]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(all(not(target_feature = "avx2"), not(feature = "std")))]
    {
        false
    }
}

#[inline(always)]
fn scalar_min_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        b
    } else if b.is_nan() {
        a
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_negative() || b.is_sign_negative() {
            -0.0
        } else {
            0.0
        }
    } else if a < b {
        a
    } else {
        b
    }
}

#[inline(always)]
fn scalar_max_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        b
    } else if b.is_nan() {
        a
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_positive() || b.is_sign_positive() {
            0.0
        } else {
            -0.0
        }
    } else if a > b {
        a
    } else {
        b
    }
}

#[inline(always)]
fn scalar_min_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        b
    } else if b.is_nan() {
        a
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_negative() || b.is_sign_negative() {
            -0.0
        } else {
            0.0
        }
    } else if a < b {
        a
    } else {
        b
    }
}

#[inline(always)]
fn scalar_max_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        b
    } else if b.is_nan() {
        a
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_positive() || b.is_sign_positive() {
            0.0
        } else {
            -0.0
        }
    } else if a > b {
        a
    } else {
        b
    }
}

// ---------------------------------------------------------------------------
// Elementwise add / sub / axpy / abs / clamp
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

// --- AVX-512F elementwise implementations ---

#[target_feature(enable = "avx512f")]
unsafe fn add_f64_avx512(a: &[f64], b: &[f64], out: &mut [f64]) {
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let po = out.as_mut_ptr();
    let mut i = 0usize;

    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` guarantees all 4 unrolled 8-lane loads and stores are in-bounds.
        unsafe {
            let a0 = _mm512_loadu_pd(pa.add(i));
            let b0 = _mm512_loadu_pd(pb.add(i));
            let a1 = _mm512_loadu_pd(pa.add(i + 8));
            let b1 = _mm512_loadu_pd(pb.add(i + 8));
            let a2 = _mm512_loadu_pd(pa.add(i + 16));
            let b2 = _mm512_loadu_pd(pb.add(i + 16));
            let a3 = _mm512_loadu_pd(pa.add(i + 24));
            let b3 = _mm512_loadu_pd(pb.add(i + 24));
            _mm512_storeu_pd(po.add(i), _mm512_add_pd(a0, b0));
            _mm512_storeu_pd(po.add(i + 8), _mm512_add_pd(a1, b1));
            _mm512_storeu_pd(po.add(i + 16), _mm512_add_pd(a2, b2));
            _mm512_storeu_pd(po.add(i + 24), _mm512_add_pd(a3, b3));
        }
        i += 32;
    }

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8-lane load and store are in-bounds.
        unsafe {
            let va = _mm512_loadu_pd(pa.add(i));
            let vb = _mm512_loadu_pd(pb.add(i));
            _mm512_storeu_pd(po.add(i), _mm512_add_pd(va, vb));
        }
        i += 8;
    }

    while i < n {
        out[i] = a[i] + b[i];
        i += 1;
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn add_f32_avx512(a: &[f32], b: &[f32], out: &mut [f32]) {
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let po = out.as_mut_ptr();
    let mut i = 0usize;

    while i + 64 <= n {
        // SAFETY: `i + 64 <= n` guarantees all 4 unrolled 16-lane loads and stores are in-bounds.
        unsafe {
            let a0 = _mm512_loadu_ps(pa.add(i));
            let b0 = _mm512_loadu_ps(pb.add(i));
            let a1 = _mm512_loadu_ps(pa.add(i + 16));
            let b1 = _mm512_loadu_ps(pb.add(i + 16));
            let a2 = _mm512_loadu_ps(pa.add(i + 32));
            let b2 = _mm512_loadu_ps(pb.add(i + 32));
            let a3 = _mm512_loadu_ps(pa.add(i + 48));
            let b3 = _mm512_loadu_ps(pb.add(i + 48));
            _mm512_storeu_ps(po.add(i), _mm512_add_ps(a0, b0));
            _mm512_storeu_ps(po.add(i + 16), _mm512_add_ps(a1, b1));
            _mm512_storeu_ps(po.add(i + 32), _mm512_add_ps(a2, b2));
            _mm512_storeu_ps(po.add(i + 48), _mm512_add_ps(a3, b3));
        }
        i += 64;
    }

    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` guarantees 16-lane load and store are in-bounds.
        unsafe {
            let va = _mm512_loadu_ps(pa.add(i));
            let vb = _mm512_loadu_ps(pb.add(i));
            _mm512_storeu_ps(po.add(i), _mm512_add_ps(va, vb));
        }
        i += 16;
    }

    while i < n {
        out[i] = a[i] + b[i];
        i += 1;
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn sub_f64_avx512(a: &[f64], b: &[f64], out: &mut [f64]) {
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let po = out.as_mut_ptr();
    let mut i = 0usize;

    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` guarantees all 4 unrolled 8-lane loads and stores are in-bounds.
        unsafe {
            let a0 = _mm512_loadu_pd(pa.add(i));
            let b0 = _mm512_loadu_pd(pb.add(i));
            let a1 = _mm512_loadu_pd(pa.add(i + 8));
            let b1 = _mm512_loadu_pd(pb.add(i + 8));
            let a2 = _mm512_loadu_pd(pa.add(i + 16));
            let b2 = _mm512_loadu_pd(pb.add(i + 16));
            let a3 = _mm512_loadu_pd(pa.add(i + 24));
            let b3 = _mm512_loadu_pd(pb.add(i + 24));
            _mm512_storeu_pd(po.add(i), _mm512_sub_pd(a0, b0));
            _mm512_storeu_pd(po.add(i + 8), _mm512_sub_pd(a1, b1));
            _mm512_storeu_pd(po.add(i + 16), _mm512_sub_pd(a2, b2));
            _mm512_storeu_pd(po.add(i + 24), _mm512_sub_pd(a3, b3));
        }
        i += 32;
    }

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8-lane load and store are in-bounds.
        unsafe {
            let va = _mm512_loadu_pd(pa.add(i));
            let vb = _mm512_loadu_pd(pb.add(i));
            _mm512_storeu_pd(po.add(i), _mm512_sub_pd(va, vb));
        }
        i += 8;
    }

    while i < n {
        out[i] = a[i] - b[i];
        i += 1;
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn sub_f32_avx512(a: &[f32], b: &[f32], out: &mut [f32]) {
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let po = out.as_mut_ptr();
    let mut i = 0usize;

    while i + 64 <= n {
        // SAFETY: `i + 64 <= n` guarantees all 4 unrolled 16-lane loads and stores are in-bounds.
        unsafe {
            let a0 = _mm512_loadu_ps(pa.add(i));
            let b0 = _mm512_loadu_ps(pb.add(i));
            let a1 = _mm512_loadu_ps(pa.add(i + 16));
            let b1 = _mm512_loadu_ps(pb.add(i + 16));
            let a2 = _mm512_loadu_ps(pa.add(i + 32));
            let b2 = _mm512_loadu_ps(pb.add(i + 32));
            let a3 = _mm512_loadu_ps(pa.add(i + 48));
            let b3 = _mm512_loadu_ps(pb.add(i + 48));
            _mm512_storeu_ps(po.add(i), _mm512_sub_ps(a0, b0));
            _mm512_storeu_ps(po.add(i + 16), _mm512_sub_ps(a1, b1));
            _mm512_storeu_ps(po.add(i + 32), _mm512_sub_ps(a2, b2));
            _mm512_storeu_ps(po.add(i + 48), _mm512_sub_ps(a3, b3));
        }
        i += 64;
    }

    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` guarantees 16-lane load and store are in-bounds.
        unsafe {
            let va = _mm512_loadu_ps(pa.add(i));
            let vb = _mm512_loadu_ps(pb.add(i));
            _mm512_storeu_ps(po.add(i), _mm512_sub_ps(va, vb));
        }
        i += 16;
    }

    while i < n {
        out[i] = a[i] - b[i];
        i += 1;
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn axpy_inplace_f64_avx512(alpha: f64, x: &[f64], y: &mut [f64]) {
    let n = x.len();
    let px = x.as_ptr();
    let py = y.as_mut_ptr();
    let va = _mm512_set1_pd(alpha);
    let mut i = 0usize;

    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` guarantees 32 elements of `x` and `y` are in-bounds.
        unsafe {
            let x0 = _mm512_loadu_pd(px.add(i));
            let y0 = _mm512_loadu_pd(py.add(i));
            let x1 = _mm512_loadu_pd(px.add(i + 8));
            let y1 = _mm512_loadu_pd(py.add(i + 8));
            let x2 = _mm512_loadu_pd(px.add(i + 16));
            let y2 = _mm512_loadu_pd(py.add(i + 16));
            let x3 = _mm512_loadu_pd(px.add(i + 24));
            let y3 = _mm512_loadu_pd(py.add(i + 24));
            _mm512_storeu_pd(py.add(i), _mm512_add_pd(_mm512_mul_pd(va, x0), y0));
            _mm512_storeu_pd(py.add(i + 8), _mm512_add_pd(_mm512_mul_pd(va, x1), y1));
            _mm512_storeu_pd(py.add(i + 16), _mm512_add_pd(_mm512_mul_pd(va, x2), y2));
            _mm512_storeu_pd(py.add(i + 24), _mm512_add_pd(_mm512_mul_pd(va, x3), y3));
        }
        i += 32;
    }

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 elements are in-bounds.
        unsafe {
            let vx = _mm512_loadu_pd(px.add(i));
            let vy = _mm512_loadu_pd(py.add(i));
            _mm512_storeu_pd(py.add(i), _mm512_add_pd(_mm512_mul_pd(va, vx), vy));
        }
        i += 8;
    }

    while i < n {
        y[i] += alpha * x[i];
        i += 1;
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn axpy_inplace_f32_avx512(alpha: f32, x: &[f32], y: &mut [f32]) {
    let n = x.len();
    let px = x.as_ptr();
    let py = y.as_mut_ptr();
    let va = _mm512_set1_ps(alpha);
    let mut i = 0usize;

    while i + 64 <= n {
        // SAFETY: `i + 64 <= n` guarantees 64 elements of `x` and `y` are in-bounds.
        unsafe {
            let x0 = _mm512_loadu_ps(px.add(i));
            let y0 = _mm512_loadu_ps(py.add(i));
            let x1 = _mm512_loadu_ps(px.add(i + 16));
            let y1 = _mm512_loadu_ps(py.add(i + 16));
            let x2 = _mm512_loadu_ps(px.add(i + 32));
            let y2 = _mm512_loadu_ps(py.add(i + 32));
            let x3 = _mm512_loadu_ps(px.add(i + 48));
            let y3 = _mm512_loadu_ps(py.add(i + 48));
            _mm512_storeu_ps(py.add(i), _mm512_add_ps(_mm512_mul_ps(va, x0), y0));
            _mm512_storeu_ps(py.add(i + 16), _mm512_add_ps(_mm512_mul_ps(va, x1), y1));
            _mm512_storeu_ps(py.add(i + 32), _mm512_add_ps(_mm512_mul_ps(va, x2), y2));
            _mm512_storeu_ps(py.add(i + 48), _mm512_add_ps(_mm512_mul_ps(va, x3), y3));
        }
        i += 64;
    }

    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` guarantees 16 elements are in-bounds.
        unsafe {
            let vx = _mm512_loadu_ps(px.add(i));
            let vy = _mm512_loadu_ps(py.add(i));
            _mm512_storeu_ps(py.add(i), _mm512_add_ps(_mm512_mul_ps(va, vx), vy));
        }
        i += 16;
    }

    while i < n {
        y[i] += alpha * x[i];
        i += 1;
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn axpy_out_f64_avx512(alpha: f64, x: &[f64], y: &[f64], out: &mut [f64]) {
    let n = x.len();
    let px = x.as_ptr();
    let py = y.as_ptr();
    let po = out.as_mut_ptr();
    let va = _mm512_set1_pd(alpha);
    let mut i = 0usize;

    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` guarantees 32 elements of `x`, `y`, and `out` are in-bounds.
        unsafe {
            let x0 = _mm512_loadu_pd(px.add(i));
            let y0 = _mm512_loadu_pd(py.add(i));
            let x1 = _mm512_loadu_pd(px.add(i + 8));
            let y1 = _mm512_loadu_pd(py.add(i + 8));
            let x2 = _mm512_loadu_pd(px.add(i + 16));
            let y2 = _mm512_loadu_pd(py.add(i + 16));
            let x3 = _mm512_loadu_pd(px.add(i + 24));
            let y3 = _mm512_loadu_pd(py.add(i + 24));
            _mm512_storeu_pd(po.add(i), _mm512_add_pd(_mm512_mul_pd(va, x0), y0));
            _mm512_storeu_pd(po.add(i + 8), _mm512_add_pd(_mm512_mul_pd(va, x1), y1));
            _mm512_storeu_pd(po.add(i + 16), _mm512_add_pd(_mm512_mul_pd(va, x2), y2));
            _mm512_storeu_pd(po.add(i + 24), _mm512_add_pd(_mm512_mul_pd(va, x3), y3));
        }
        i += 32;
    }

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 elements are in-bounds.
        unsafe {
            let vx = _mm512_loadu_pd(px.add(i));
            let vy = _mm512_loadu_pd(py.add(i));
            _mm512_storeu_pd(po.add(i), _mm512_add_pd(_mm512_mul_pd(va, vx), vy));
        }
        i += 8;
    }

    while i < n {
        out[i] = alpha * x[i] + y[i];
        i += 1;
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn axpy_out_f32_avx512(alpha: f32, x: &[f32], y: &[f32], out: &mut [f32]) {
    let n = x.len();
    let px = x.as_ptr();
    let py = y.as_ptr();
    let po = out.as_mut_ptr();
    let va = _mm512_set1_ps(alpha);
    let mut i = 0usize;

    while i + 64 <= n {
        // SAFETY: `i + 64 <= n` guarantees 64 elements of `x`, `y`, and `out` are in-bounds.
        unsafe {
            let x0 = _mm512_loadu_ps(px.add(i));
            let y0 = _mm512_loadu_ps(py.add(i));
            let x1 = _mm512_loadu_ps(px.add(i + 16));
            let y1 = _mm512_loadu_ps(py.add(i + 16));
            let x2 = _mm512_loadu_ps(px.add(i + 32));
            let y2 = _mm512_loadu_ps(py.add(i + 32));
            let x3 = _mm512_loadu_ps(px.add(i + 48));
            let y3 = _mm512_loadu_ps(py.add(i + 48));
            _mm512_storeu_ps(po.add(i), _mm512_add_ps(_mm512_mul_ps(va, x0), y0));
            _mm512_storeu_ps(po.add(i + 16), _mm512_add_ps(_mm512_mul_ps(va, x1), y1));
            _mm512_storeu_ps(po.add(i + 32), _mm512_add_ps(_mm512_mul_ps(va, x2), y2));
            _mm512_storeu_ps(po.add(i + 48), _mm512_add_ps(_mm512_mul_ps(va, x3), y3));
        }
        i += 64;
    }

    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` guarantees 16 elements are in-bounds.
        unsafe {
            let vx = _mm512_loadu_ps(px.add(i));
            let vy = _mm512_loadu_ps(py.add(i));
            _mm512_storeu_ps(po.add(i), _mm512_add_ps(_mm512_mul_ps(va, vx), vy));
        }
        i += 16;
    }

    while i < n {
        out[i] = alpha * x[i] + y[i];
        i += 1;
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn abs_f64_avx512(src: &[f64], dst: &mut [f64]) {
    let n = src.len();
    let ps = src.as_ptr();
    let pd = dst.as_mut_ptr();
    let mask = _mm512_set1_epi64(F64_ABS_MASK);
    let mut i = 0usize;

    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` guarantees 32 elements of `src` and `dst` are in-bounds.
        unsafe {
            let v0 = _mm512_castsi512_pd(_mm512_and_si512(
                _mm512_castpd_si512(_mm512_loadu_pd(ps.add(i))),
                mask,
            ));
            let v1 = _mm512_castsi512_pd(_mm512_and_si512(
                _mm512_castpd_si512(_mm512_loadu_pd(ps.add(i + 8))),
                mask,
            ));
            let v2 = _mm512_castsi512_pd(_mm512_and_si512(
                _mm512_castpd_si512(_mm512_loadu_pd(ps.add(i + 16))),
                mask,
            ));
            let v3 = _mm512_castsi512_pd(_mm512_and_si512(
                _mm512_castpd_si512(_mm512_loadu_pd(ps.add(i + 24))),
                mask,
            ));
            _mm512_storeu_pd(pd.add(i), v0);
            _mm512_storeu_pd(pd.add(i + 8), v1);
            _mm512_storeu_pd(pd.add(i + 16), v2);
            _mm512_storeu_pd(pd.add(i + 24), v3);
        }
        i += 32;
    }

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 elements are in-bounds.
        unsafe {
            let v = _mm512_castsi512_pd(_mm512_and_si512(
                _mm512_castpd_si512(_mm512_loadu_pd(ps.add(i))),
                mask,
            ));
            _mm512_storeu_pd(pd.add(i), v);
        }
        i += 8;
    }

    while i < n {
        dst[i] = Magnitude::abs(src[i]);
        i += 1;
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn abs_f32_avx512(src: &[f32], dst: &mut [f32]) {
    let n = src.len();
    let ps = src.as_ptr();
    let pd = dst.as_mut_ptr();
    let mask = _mm512_set1_epi32(F32_ABS_MASK);
    let mut i = 0usize;

    while i + 64 <= n {
        // SAFETY: `i + 64 <= n` guarantees 64 elements of `src` and `dst` are in-bounds.
        unsafe {
            let v0 = _mm512_castsi512_ps(_mm512_and_si512(
                _mm512_castps_si512(_mm512_loadu_ps(ps.add(i))),
                mask,
            ));
            let v1 = _mm512_castsi512_ps(_mm512_and_si512(
                _mm512_castps_si512(_mm512_loadu_ps(ps.add(i + 16))),
                mask,
            ));
            let v2 = _mm512_castsi512_ps(_mm512_and_si512(
                _mm512_castps_si512(_mm512_loadu_ps(ps.add(i + 32))),
                mask,
            ));
            let v3 = _mm512_castsi512_ps(_mm512_and_si512(
                _mm512_castps_si512(_mm512_loadu_ps(ps.add(i + 48))),
                mask,
            ));
            _mm512_storeu_ps(pd.add(i), v0);
            _mm512_storeu_ps(pd.add(i + 16), v1);
            _mm512_storeu_ps(pd.add(i + 32), v2);
            _mm512_storeu_ps(pd.add(i + 48), v3);
        }
        i += 64;
    }

    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` guarantees 16 elements are in-bounds.
        unsafe {
            let v = _mm512_castsi512_ps(_mm512_and_si512(
                _mm512_castps_si512(_mm512_loadu_ps(ps.add(i))),
                mask,
            ));
            _mm512_storeu_ps(pd.add(i), v);
        }
        i += 16;
    }

    while i < n {
        dst[i] = Magnitude::abs(src[i]);
        i += 1;
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn clamp_f64_avx512(src: &[f64], min: f64, max: f64, dst: &mut [f64]) {
    let n = src.len();
    let ps = src.as_ptr();
    let pd = dst.as_mut_ptr();
    let vmin = _mm512_set1_pd(min);
    let vmax = _mm512_set1_pd(max);
    let mut i = 0usize;

    // Operand order (`vmin` / `vmax` first, value second) guarantees x86 `vmaxpd`/`vminpd`
    // return `v` verbatim on `NaN` and preserve signed zero bit-for-bit with scalar `clamp`.
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` guarantees 32 elements of `src` and `dst` are in-bounds.
        unsafe {
            let v0 = _mm512_loadu_pd(ps.add(i));
            let v1 = _mm512_loadu_pd(ps.add(i + 8));
            let v2 = _mm512_loadu_pd(ps.add(i + 16));
            let v3 = _mm512_loadu_pd(ps.add(i + 24));
            _mm512_storeu_pd(pd.add(i), _mm512_min_pd(vmax, _mm512_max_pd(vmin, v0)));
            _mm512_storeu_pd(pd.add(i + 8), _mm512_min_pd(vmax, _mm512_max_pd(vmin, v1)));
            _mm512_storeu_pd(pd.add(i + 16), _mm512_min_pd(vmax, _mm512_max_pd(vmin, v2)));
            _mm512_storeu_pd(pd.add(i + 24), _mm512_min_pd(vmax, _mm512_max_pd(vmin, v3)));
        }
        i += 32;
    }

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 elements are in-bounds.
        unsafe {
            let v = _mm512_loadu_pd(ps.add(i));
            _mm512_storeu_pd(pd.add(i), _mm512_min_pd(vmax, _mm512_max_pd(vmin, v)));
        }
        i += 8;
    }

    while i < n {
        let v = src[i];
        dst[i] = if v < min {
            min
        } else if v > max {
            max
        } else {
            v
        };
        i += 1;
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn clamp_f32_avx512(src: &[f32], min: f32, max: f32, dst: &mut [f32]) {
    let n = src.len();
    let ps = src.as_ptr();
    let pd = dst.as_mut_ptr();
    let vmin = _mm512_set1_ps(min);
    let vmax = _mm512_set1_ps(max);
    let mut i = 0usize;

    while i + 64 <= n {
        // SAFETY: `i + 64 <= n` guarantees 64 elements of `src` and `dst` are in-bounds.
        unsafe {
            let v0 = _mm512_loadu_ps(ps.add(i));
            let v1 = _mm512_loadu_ps(ps.add(i + 16));
            let v2 = _mm512_loadu_ps(ps.add(i + 32));
            let v3 = _mm512_loadu_ps(ps.add(i + 48));
            _mm512_storeu_ps(pd.add(i), _mm512_min_ps(vmax, _mm512_max_ps(vmin, v0)));
            _mm512_storeu_ps(pd.add(i + 16), _mm512_min_ps(vmax, _mm512_max_ps(vmin, v1)));
            _mm512_storeu_ps(pd.add(i + 32), _mm512_min_ps(vmax, _mm512_max_ps(vmin, v2)));
            _mm512_storeu_ps(pd.add(i + 48), _mm512_min_ps(vmax, _mm512_max_ps(vmin, v3)));
        }
        i += 64;
    }

    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` guarantees 16 elements are in-bounds.
        unsafe {
            let v = _mm512_loadu_ps(ps.add(i));
            _mm512_storeu_ps(pd.add(i), _mm512_min_ps(vmax, _mm512_max_ps(vmin, v)));
        }
        i += 16;
    }

    while i < n {
        let v = src[i];
        dst[i] = if v < min {
            min
        } else if v > max {
            max
        } else {
            v
        };
        i += 1;
    }
}

// --- AVX2 elementwise fallbacks ---

#[target_feature(enable = "avx2")]
unsafe fn add_f64_avx2(a: &[f64], b: &[f64], out: &mut [f64]) {
    let n = a.len();
    let (pa, pb, po) = (a.as_ptr(), b.as_ptr(), out.as_mut_ptr());
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` guarantees 16 elements are in-bounds.
        unsafe {
            _mm256_storeu_pd(
                po.add(i),
                _mm256_add_pd(_mm256_loadu_pd(pa.add(i)), _mm256_loadu_pd(pb.add(i))),
            );
            _mm256_storeu_pd(
                po.add(i + 4),
                _mm256_add_pd(
                    _mm256_loadu_pd(pa.add(i + 4)),
                    _mm256_loadu_pd(pb.add(i + 4)),
                ),
            );
            _mm256_storeu_pd(
                po.add(i + 8),
                _mm256_add_pd(
                    _mm256_loadu_pd(pa.add(i + 8)),
                    _mm256_loadu_pd(pb.add(i + 8)),
                ),
            );
            _mm256_storeu_pd(
                po.add(i + 12),
                _mm256_add_pd(
                    _mm256_loadu_pd(pa.add(i + 12)),
                    _mm256_loadu_pd(pb.add(i + 12)),
                ),
            );
        }
        i += 16;
    }
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` guarantees 4 elements are in-bounds.
        unsafe {
            _mm256_storeu_pd(
                po.add(i),
                _mm256_add_pd(_mm256_loadu_pd(pa.add(i)), _mm256_loadu_pd(pb.add(i))),
            );
        }
        i += 4;
    }
    while i < n {
        out[i] = a[i] + b[i];
        i += 1;
    }
}

#[target_feature(enable = "avx2")]
unsafe fn add_f32_avx2(a: &[f32], b: &[f32], out: &mut [f32]) {
    let n = a.len();
    let (pa, pb, po) = (a.as_ptr(), b.as_ptr(), out.as_mut_ptr());
    let mut i = 0usize;
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` guarantees 32 elements are in-bounds.
        unsafe {
            _mm256_storeu_ps(
                po.add(i),
                _mm256_add_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i))),
            );
            _mm256_storeu_ps(
                po.add(i + 8),
                _mm256_add_ps(
                    _mm256_loadu_ps(pa.add(i + 8)),
                    _mm256_loadu_ps(pb.add(i + 8)),
                ),
            );
            _mm256_storeu_ps(
                po.add(i + 16),
                _mm256_add_ps(
                    _mm256_loadu_ps(pa.add(i + 16)),
                    _mm256_loadu_ps(pb.add(i + 16)),
                ),
            );
            _mm256_storeu_ps(
                po.add(i + 24),
                _mm256_add_ps(
                    _mm256_loadu_ps(pa.add(i + 24)),
                    _mm256_loadu_ps(pb.add(i + 24)),
                ),
            );
        }
        i += 32;
    }
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 elements are in-bounds.
        unsafe {
            _mm256_storeu_ps(
                po.add(i),
                _mm256_add_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i))),
            );
        }
        i += 8;
    }
    while i < n {
        out[i] = a[i] + b[i];
        i += 1;
    }
}

#[target_feature(enable = "avx2")]
unsafe fn sub_f64_avx2(a: &[f64], b: &[f64], out: &mut [f64]) {
    let n = a.len();
    let (pa, pb, po) = (a.as_ptr(), b.as_ptr(), out.as_mut_ptr());
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` guarantees 16 elements are in-bounds.
        unsafe {
            _mm256_storeu_pd(
                po.add(i),
                _mm256_sub_pd(_mm256_loadu_pd(pa.add(i)), _mm256_loadu_pd(pb.add(i))),
            );
            _mm256_storeu_pd(
                po.add(i + 4),
                _mm256_sub_pd(
                    _mm256_loadu_pd(pa.add(i + 4)),
                    _mm256_loadu_pd(pb.add(i + 4)),
                ),
            );
            _mm256_storeu_pd(
                po.add(i + 8),
                _mm256_sub_pd(
                    _mm256_loadu_pd(pa.add(i + 8)),
                    _mm256_loadu_pd(pb.add(i + 8)),
                ),
            );
            _mm256_storeu_pd(
                po.add(i + 12),
                _mm256_sub_pd(
                    _mm256_loadu_pd(pa.add(i + 12)),
                    _mm256_loadu_pd(pb.add(i + 12)),
                ),
            );
        }
        i += 16;
    }
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` guarantees 4 elements are in-bounds.
        unsafe {
            _mm256_storeu_pd(
                po.add(i),
                _mm256_sub_pd(_mm256_loadu_pd(pa.add(i)), _mm256_loadu_pd(pb.add(i))),
            );
        }
        i += 4;
    }
    while i < n {
        out[i] = a[i] - b[i];
        i += 1;
    }
}

#[target_feature(enable = "avx2")]
unsafe fn sub_f32_avx2(a: &[f32], b: &[f32], out: &mut [f32]) {
    let n = a.len();
    let (pa, pb, po) = (a.as_ptr(), b.as_ptr(), out.as_mut_ptr());
    let mut i = 0usize;
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` guarantees 32 elements are in-bounds.
        unsafe {
            _mm256_storeu_ps(
                po.add(i),
                _mm256_sub_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i))),
            );
            _mm256_storeu_ps(
                po.add(i + 8),
                _mm256_sub_ps(
                    _mm256_loadu_ps(pa.add(i + 8)),
                    _mm256_loadu_ps(pb.add(i + 8)),
                ),
            );
            _mm256_storeu_ps(
                po.add(i + 16),
                _mm256_sub_ps(
                    _mm256_loadu_ps(pa.add(i + 16)),
                    _mm256_loadu_ps(pb.add(i + 16)),
                ),
            );
            _mm256_storeu_ps(
                po.add(i + 24),
                _mm256_sub_ps(
                    _mm256_loadu_ps(pa.add(i + 24)),
                    _mm256_loadu_ps(pb.add(i + 24)),
                ),
            );
        }
        i += 32;
    }
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 elements are in-bounds.
        unsafe {
            _mm256_storeu_ps(
                po.add(i),
                _mm256_sub_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i))),
            );
        }
        i += 8;
    }
    while i < n {
        out[i] = a[i] - b[i];
        i += 1;
    }
}

#[target_feature(enable = "avx2")]
unsafe fn axpy_inplace_f64_avx2(alpha: f64, x: &[f64], y: &mut [f64]) {
    let n = x.len();
    let (px, py) = (x.as_ptr(), y.as_mut_ptr());
    let va = _mm256_set1_pd(alpha);
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` guarantees 16 elements are in-bounds.
        unsafe {
            _mm256_storeu_pd(
                py.add(i),
                _mm256_add_pd(
                    _mm256_mul_pd(va, _mm256_loadu_pd(px.add(i))),
                    _mm256_loadu_pd(py.add(i)),
                ),
            );
            _mm256_storeu_pd(
                py.add(i + 4),
                _mm256_add_pd(
                    _mm256_mul_pd(va, _mm256_loadu_pd(px.add(i + 4))),
                    _mm256_loadu_pd(py.add(i + 4)),
                ),
            );
            _mm256_storeu_pd(
                py.add(i + 8),
                _mm256_add_pd(
                    _mm256_mul_pd(va, _mm256_loadu_pd(px.add(i + 8))),
                    _mm256_loadu_pd(py.add(i + 8)),
                ),
            );
            _mm256_storeu_pd(
                py.add(i + 12),
                _mm256_add_pd(
                    _mm256_mul_pd(va, _mm256_loadu_pd(px.add(i + 12))),
                    _mm256_loadu_pd(py.add(i + 12)),
                ),
            );
        }
        i += 16;
    }
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` guarantees 4 elements are in-bounds.
        unsafe {
            _mm256_storeu_pd(
                py.add(i),
                _mm256_add_pd(
                    _mm256_mul_pd(va, _mm256_loadu_pd(px.add(i))),
                    _mm256_loadu_pd(py.add(i)),
                ),
            );
        }
        i += 4;
    }
    while i < n {
        y[i] += alpha * x[i];
        i += 1;
    }
}

#[target_feature(enable = "avx2")]
unsafe fn axpy_inplace_f32_avx2(alpha: f32, x: &[f32], y: &mut [f32]) {
    let n = x.len();
    let (px, py) = (x.as_ptr(), y.as_mut_ptr());
    let va = _mm256_set1_ps(alpha);
    let mut i = 0usize;
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` guarantees 32 elements are in-bounds.
        unsafe {
            _mm256_storeu_ps(
                py.add(i),
                _mm256_add_ps(
                    _mm256_mul_ps(va, _mm256_loadu_ps(px.add(i))),
                    _mm256_loadu_ps(py.add(i)),
                ),
            );
            _mm256_storeu_ps(
                py.add(i + 8),
                _mm256_add_ps(
                    _mm256_mul_ps(va, _mm256_loadu_ps(px.add(i + 8))),
                    _mm256_loadu_ps(py.add(i + 8)),
                ),
            );
            _mm256_storeu_ps(
                py.add(i + 16),
                _mm256_add_ps(
                    _mm256_mul_ps(va, _mm256_loadu_ps(px.add(i + 16))),
                    _mm256_loadu_ps(py.add(i + 16)),
                ),
            );
            _mm256_storeu_ps(
                py.add(i + 24),
                _mm256_add_ps(
                    _mm256_mul_ps(va, _mm256_loadu_ps(px.add(i + 24))),
                    _mm256_loadu_ps(py.add(i + 24)),
                ),
            );
        }
        i += 32;
    }
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 elements are in-bounds.
        unsafe {
            _mm256_storeu_ps(
                py.add(i),
                _mm256_add_ps(
                    _mm256_mul_ps(va, _mm256_loadu_ps(px.add(i))),
                    _mm256_loadu_ps(py.add(i)),
                ),
            );
        }
        i += 8;
    }
    while i < n {
        y[i] += alpha * x[i];
        i += 1;
    }
}

#[target_feature(enable = "avx2")]
unsafe fn axpy_out_f64_avx2(alpha: f64, x: &[f64], y: &[f64], out: &mut [f64]) {
    let n = x.len();
    let (px, py, po) = (x.as_ptr(), y.as_ptr(), out.as_mut_ptr());
    let va = _mm256_set1_pd(alpha);
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` guarantees 16 elements are in-bounds.
        unsafe {
            _mm256_storeu_pd(
                po.add(i),
                _mm256_add_pd(
                    _mm256_mul_pd(va, _mm256_loadu_pd(px.add(i))),
                    _mm256_loadu_pd(py.add(i)),
                ),
            );
            _mm256_storeu_pd(
                po.add(i + 4),
                _mm256_add_pd(
                    _mm256_mul_pd(va, _mm256_loadu_pd(px.add(i + 4))),
                    _mm256_loadu_pd(py.add(i + 4)),
                ),
            );
            _mm256_storeu_pd(
                po.add(i + 8),
                _mm256_add_pd(
                    _mm256_mul_pd(va, _mm256_loadu_pd(px.add(i + 8))),
                    _mm256_loadu_pd(py.add(i + 8)),
                ),
            );
            _mm256_storeu_pd(
                po.add(i + 12),
                _mm256_add_pd(
                    _mm256_mul_pd(va, _mm256_loadu_pd(px.add(i + 12))),
                    _mm256_loadu_pd(py.add(i + 12)),
                ),
            );
        }
        i += 16;
    }
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` guarantees 4 elements are in-bounds.
        unsafe {
            _mm256_storeu_pd(
                po.add(i),
                _mm256_add_pd(
                    _mm256_mul_pd(va, _mm256_loadu_pd(px.add(i))),
                    _mm256_loadu_pd(py.add(i)),
                ),
            );
        }
        i += 4;
    }
    while i < n {
        out[i] = alpha * x[i] + y[i];
        i += 1;
    }
}

#[target_feature(enable = "avx2")]
unsafe fn axpy_out_f32_avx2(alpha: f32, x: &[f32], y: &[f32], out: &mut [f32]) {
    let n = x.len();
    let (px, py, po) = (x.as_ptr(), y.as_ptr(), out.as_mut_ptr());
    let va = _mm256_set1_ps(alpha);
    let mut i = 0usize;
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` guarantees 32 elements are in-bounds.
        unsafe {
            _mm256_storeu_ps(
                po.add(i),
                _mm256_add_ps(
                    _mm256_mul_ps(va, _mm256_loadu_ps(px.add(i))),
                    _mm256_loadu_ps(py.add(i)),
                ),
            );
            _mm256_storeu_ps(
                po.add(i + 8),
                _mm256_add_ps(
                    _mm256_mul_ps(va, _mm256_loadu_ps(px.add(i + 8))),
                    _mm256_loadu_ps(py.add(i + 8)),
                ),
            );
            _mm256_storeu_ps(
                po.add(i + 16),
                _mm256_add_ps(
                    _mm256_mul_ps(va, _mm256_loadu_ps(px.add(i + 16))),
                    _mm256_loadu_ps(py.add(i + 16)),
                ),
            );
            _mm256_storeu_ps(
                po.add(i + 24),
                _mm256_add_ps(
                    _mm256_mul_ps(va, _mm256_loadu_ps(px.add(i + 24))),
                    _mm256_loadu_ps(py.add(i + 24)),
                ),
            );
        }
        i += 32;
    }
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 elements are in-bounds.
        unsafe {
            _mm256_storeu_ps(
                po.add(i),
                _mm256_add_ps(
                    _mm256_mul_ps(va, _mm256_loadu_ps(px.add(i))),
                    _mm256_loadu_ps(py.add(i)),
                ),
            );
        }
        i += 8;
    }
    while i < n {
        out[i] = alpha * x[i] + y[i];
        i += 1;
    }
}

#[target_feature(enable = "avx2")]
unsafe fn abs_f64_avx2(src: &[f64], dst: &mut [f64]) {
    let n = src.len();
    let (ps, pd) = (src.as_ptr(), dst.as_mut_ptr());
    let mask = _mm256_castsi256_pd(_mm256_set1_epi64x(F64_ABS_MASK));
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` guarantees 16 elements are in-bounds.
        unsafe {
            _mm256_storeu_pd(pd.add(i), _mm256_and_pd(_mm256_loadu_pd(ps.add(i)), mask));
            _mm256_storeu_pd(
                pd.add(i + 4),
                _mm256_and_pd(_mm256_loadu_pd(ps.add(i + 4)), mask),
            );
            _mm256_storeu_pd(
                pd.add(i + 8),
                _mm256_and_pd(_mm256_loadu_pd(ps.add(i + 8)), mask),
            );
            _mm256_storeu_pd(
                pd.add(i + 12),
                _mm256_and_pd(_mm256_loadu_pd(ps.add(i + 12)), mask),
            );
        }
        i += 16;
    }
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` guarantees 4 elements are in-bounds.
        unsafe {
            _mm256_storeu_pd(pd.add(i), _mm256_and_pd(_mm256_loadu_pd(ps.add(i)), mask));
        }
        i += 4;
    }
    while i < n {
        dst[i] = Magnitude::abs(src[i]);
        i += 1;
    }
}

#[target_feature(enable = "avx2")]
unsafe fn abs_f32_avx2(src: &[f32], dst: &mut [f32]) {
    let n = src.len();
    let (ps, pd) = (src.as_ptr(), dst.as_mut_ptr());
    let mask = _mm256_castsi256_ps(_mm256_set1_epi32(F32_ABS_MASK));
    let mut i = 0usize;
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` guarantees 32 elements are in-bounds.
        unsafe {
            _mm256_storeu_ps(pd.add(i), _mm256_and_ps(_mm256_loadu_ps(ps.add(i)), mask));
            _mm256_storeu_ps(
                pd.add(i + 8),
                _mm256_and_ps(_mm256_loadu_ps(ps.add(i + 8)), mask),
            );
            _mm256_storeu_ps(
                pd.add(i + 16),
                _mm256_and_ps(_mm256_loadu_ps(ps.add(i + 16)), mask),
            );
            _mm256_storeu_ps(
                pd.add(i + 24),
                _mm256_and_ps(_mm256_loadu_ps(ps.add(i + 24)), mask),
            );
        }
        i += 32;
    }
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 elements are in-bounds.
        unsafe {
            _mm256_storeu_ps(pd.add(i), _mm256_and_ps(_mm256_loadu_ps(ps.add(i)), mask));
        }
        i += 8;
    }
    while i < n {
        dst[i] = Magnitude::abs(src[i]);
        i += 1;
    }
}

#[target_feature(enable = "avx2")]
unsafe fn clamp_f64_avx2(src: &[f64], min: f64, max: f64, dst: &mut [f64]) {
    let n = src.len();
    let (ps, pd) = (src.as_ptr(), dst.as_mut_ptr());
    let vmin = _mm256_set1_pd(min);
    let vmax = _mm256_set1_pd(max);
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` guarantees 16 elements are in-bounds.
        unsafe {
            _mm256_storeu_pd(
                pd.add(i),
                _mm256_min_pd(vmax, _mm256_max_pd(vmin, _mm256_loadu_pd(ps.add(i)))),
            );
            _mm256_storeu_pd(
                pd.add(i + 4),
                _mm256_min_pd(vmax, _mm256_max_pd(vmin, _mm256_loadu_pd(ps.add(i + 4)))),
            );
            _mm256_storeu_pd(
                pd.add(i + 8),
                _mm256_min_pd(vmax, _mm256_max_pd(vmin, _mm256_loadu_pd(ps.add(i + 8)))),
            );
            _mm256_storeu_pd(
                pd.add(i + 12),
                _mm256_min_pd(vmax, _mm256_max_pd(vmin, _mm256_loadu_pd(ps.add(i + 12)))),
            );
        }
        i += 16;
    }
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` guarantees 4 elements are in-bounds.
        unsafe {
            _mm256_storeu_pd(
                pd.add(i),
                _mm256_min_pd(vmax, _mm256_max_pd(vmin, _mm256_loadu_pd(ps.add(i)))),
            );
        }
        i += 4;
    }
    while i < n {
        let v = src[i];
        dst[i] = if v < min {
            min
        } else if v > max {
            max
        } else {
            v
        };
        i += 1;
    }
}

#[target_feature(enable = "avx2")]
unsafe fn clamp_f32_avx2(src: &[f32], min: f32, max: f32, dst: &mut [f32]) {
    let n = src.len();
    let (ps, pd) = (src.as_ptr(), dst.as_mut_ptr());
    let vmin = _mm256_set1_ps(min);
    let vmax = _mm256_set1_ps(max);
    let mut i = 0usize;
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` guarantees 32 elements are in-bounds.
        unsafe {
            _mm256_storeu_ps(
                pd.add(i),
                _mm256_min_ps(vmax, _mm256_max_ps(vmin, _mm256_loadu_ps(ps.add(i)))),
            );
            _mm256_storeu_ps(
                pd.add(i + 8),
                _mm256_min_ps(vmax, _mm256_max_ps(vmin, _mm256_loadu_ps(ps.add(i + 8)))),
            );
            _mm256_storeu_ps(
                pd.add(i + 16),
                _mm256_min_ps(vmax, _mm256_max_ps(vmin, _mm256_loadu_ps(ps.add(i + 16)))),
            );
            _mm256_storeu_ps(
                pd.add(i + 24),
                _mm256_min_ps(vmax, _mm256_max_ps(vmin, _mm256_loadu_ps(ps.add(i + 24)))),
            );
        }
        i += 32;
    }
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 elements are in-bounds.
        unsafe {
            _mm256_storeu_ps(
                pd.add(i),
                _mm256_min_ps(vmax, _mm256_max_ps(vmin, _mm256_loadu_ps(ps.add(i)))),
            );
        }
        i += 8;
    }
    while i < n {
        let v = src[i];
        dst[i] = if v < min {
            min
        } else if v > max {
            max
        } else {
            v
        };
        i += 1;
    }
}

// ---------------------------------------------------------------------------
// min_max & max_abs (exact NaN ignoring + signed-zero ordering)
// ---------------------------------------------------------------------------

pub(crate) fn min_max_f64(values: &[f64]) -> Option<(f64, f64)> {
    if values.is_empty() {
        return None;
    }
    if has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F support and `values` is non-empty.
        Some(unsafe { min_max_f64_avx512(values) })
    } else if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support and `values` is non-empty.
        Some(unsafe { min_max_f64_avx2(values) })
    } else {
        broomstick_simd::min_max(values)
    }
}

pub(crate) fn min_max_f32(values: &[f32]) -> Option<(f32, f32)> {
    if values.is_empty() {
        return None;
    }
    if has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F support and `values` is non-empty.
        Some(unsafe { min_max_f32_avx512(values) })
    } else if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support and `values` is non-empty.
        Some(unsafe { min_max_f32_avx2(values) })
    } else {
        broomstick_simd::min_max(values)
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn has_bits_f64_avx512(values: &[f64], target_bits: i64) -> bool {
    let n = values.len();
    let ptr = values.as_ptr();
    let target = _mm512_set1_epi64(target_bits);
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8-lane load is in-bounds.
        let v = unsafe { _mm512_castpd_si512(_mm512_loadu_pd(ptr.add(i))) };
        if _mm512_cmpeq_epi64_mask(v, target) != 0 {
            return true;
        }
        i += 8;
    }
    let tb = target_bits as u64;
    while i < n {
        if values[i].to_bits() == tb {
            return true;
        }
        i += 1;
    }
    false
}

#[target_feature(enable = "avx512f")]
unsafe fn has_bits_f32_avx512(values: &[f32], target_bits: i32) -> bool {
    let n = values.len();
    let ptr = values.as_ptr();
    let target = _mm512_set1_epi32(target_bits);
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` guarantees 16-lane load is in-bounds.
        let v = unsafe { _mm512_castps_si512(_mm512_loadu_ps(ptr.add(i))) };
        if _mm512_cmpeq_epi32_mask(v, target) != 0 {
            return true;
        }
        i += 16;
    }
    let tb = target_bits as u32;
    while i < n {
        if values[i].to_bits() == tb {
            return true;
        }
        i += 1;
    }
    false
}

#[target_feature(enable = "avx512f")]
unsafe fn min_max_f64_avx512(values: &[f64]) -> (f64, f64) {
    let n = values.len();
    let ptr = values.as_ptr();
    let mut vmin0 = _mm512_set1_pd(f64::INFINITY);
    let mut vmax0 = _mm512_set1_pd(f64::NEG_INFINITY);
    let mut vmin1 = vmin0;
    let mut vmax1 = vmax0;
    let mut vmin2 = vmin0;
    let mut vmax2 = vmax0;
    let mut vmin3 = vmin0;
    let mut vmax3 = vmax0;

    let mut i = 0usize;
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` guarantees 32 elements are in-bounds.
        // Putting the loaded vector first makes x86 `vminpd`/`vmaxpd` return the non-NaN accumulator
        // whenever an input lane is `NaN`.
        unsafe {
            let v0 = _mm512_loadu_pd(ptr.add(i));
            let v1 = _mm512_loadu_pd(ptr.add(i + 8));
            let v2 = _mm512_loadu_pd(ptr.add(i + 16));
            let v3 = _mm512_loadu_pd(ptr.add(i + 24));
            vmin0 = _mm512_min_pd(v0, vmin0);
            vmax0 = _mm512_max_pd(v0, vmax0);
            vmin1 = _mm512_min_pd(v1, vmin1);
            vmax1 = _mm512_max_pd(v1, vmax1);
            vmin2 = _mm512_min_pd(v2, vmin2);
            vmax2 = _mm512_max_pd(v2, vmax2);
            vmin3 = _mm512_min_pd(v3, vmin3);
            vmax3 = _mm512_max_pd(v3, vmax3);
        }
        i += 32;
    }

    vmin0 = _mm512_min_pd(_mm512_min_pd(vmin0, vmin1), _mm512_min_pd(vmin2, vmin3));
    vmax0 = _mm512_max_pd(_mm512_max_pd(vmax0, vmax1), _mm512_max_pd(vmax2, vmax3));

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 elements are in-bounds.
        unsafe {
            let v = _mm512_loadu_pd(ptr.add(i));
            vmin0 = _mm512_min_pd(v, vmin0);
            vmax0 = _mm512_max_pd(v, vmax0);
        }
        i += 8;
    }

    let mut min_lanes = [0.0_f64; 8];
    let mut max_lanes = [0.0_f64; 8];
    // SAFETY: stack arrays hold 8 `f64` lanes matching 512-bit stores.
    unsafe {
        _mm512_storeu_pd(min_lanes.as_mut_ptr(), vmin0);
        _mm512_storeu_pd(max_lanes.as_mut_ptr(), vmax0);
    }

    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for lane in 0..8 {
        lo = scalar_min_f64(lo, min_lanes[lane]);
        hi = scalar_max_f64(hi, max_lanes[lane]);
    }
    while i < n {
        let v = values[i];
        if !v.is_nan() {
            lo = scalar_min_f64(lo, v);
            hi = scalar_max_f64(hi, v);
        }
        i += 1;
    }

    if lo > hi {
        return (f64::NAN, f64::NAN);
    }

    // Exact signed-zero tie-break (`-0.0 < +0.0`) only when an extremum equals zero.
    if lo == 0.0 && lo.is_sign_positive() {
        // SAFETY: AVX-512F enabled in this function.
        if unsafe { has_bits_f64_avx512(values, (-0.0_f64).to_bits() as i64) } {
            lo = -0.0;
        }
    }
    if hi == 0.0 && hi.is_sign_negative() {
        // SAFETY: AVX-512F enabled in this function.
        if unsafe { has_bits_f64_avx512(values, 0.0_f64.to_bits() as i64) } {
            hi = 0.0;
        }
    }

    (lo, hi)
}

#[target_feature(enable = "avx512f")]
unsafe fn min_max_f32_avx512(values: &[f32]) -> (f32, f32) {
    let n = values.len();
    let ptr = values.as_ptr();
    let mut vmin0 = _mm512_set1_ps(f32::INFINITY);
    let mut vmax0 = _mm512_set1_ps(f32::NEG_INFINITY);
    let mut vmin1 = vmin0;
    let mut vmax1 = vmax0;
    let mut vmin2 = vmin0;
    let mut vmax2 = vmax0;
    let mut vmin3 = vmin0;
    let mut vmax3 = vmax0;

    let mut i = 0usize;
    while i + 64 <= n {
        // SAFETY: `i + 64 <= n` guarantees 64 elements are in-bounds.
        unsafe {
            let v0 = _mm512_loadu_ps(ptr.add(i));
            let v1 = _mm512_loadu_ps(ptr.add(i + 16));
            let v2 = _mm512_loadu_ps(ptr.add(i + 32));
            let v3 = _mm512_loadu_ps(ptr.add(i + 48));
            vmin0 = _mm512_min_ps(v0, vmin0);
            vmax0 = _mm512_max_ps(v0, vmax0);
            vmin1 = _mm512_min_ps(v1, vmin1);
            vmax1 = _mm512_max_ps(v1, vmax1);
            vmin2 = _mm512_min_ps(v2, vmin2);
            vmax2 = _mm512_max_ps(v2, vmax2);
            vmin3 = _mm512_min_ps(v3, vmin3);
            vmax3 = _mm512_max_ps(v3, vmax3);
        }
        i += 64;
    }

    vmin0 = _mm512_min_ps(_mm512_min_ps(vmin0, vmin1), _mm512_min_ps(vmin2, vmin3));
    vmax0 = _mm512_max_ps(_mm512_max_ps(vmax0, vmax1), _mm512_max_ps(vmax2, vmax3));

    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` guarantees 16 elements are in-bounds.
        unsafe {
            let v = _mm512_loadu_ps(ptr.add(i));
            vmin0 = _mm512_min_ps(v, vmin0);
            vmax0 = _mm512_max_ps(v, vmax0);
        }
        i += 16;
    }

    let mut min_lanes = [0.0_f32; 16];
    let mut max_lanes = [0.0_f32; 16];
    // SAFETY: stack arrays hold 16 `f32` lanes matching 512-bit stores.
    unsafe {
        _mm512_storeu_ps(min_lanes.as_mut_ptr(), vmin0);
        _mm512_storeu_ps(max_lanes.as_mut_ptr(), vmax0);
    }

    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for lane in 0..16 {
        lo = scalar_min_f32(lo, min_lanes[lane]);
        hi = scalar_max_f32(hi, max_lanes[lane]);
    }
    while i < n {
        let v = values[i];
        if !v.is_nan() {
            lo = scalar_min_f32(lo, v);
            hi = scalar_max_f32(hi, v);
        }
        i += 1;
    }

    if lo > hi {
        return (f32::NAN, f32::NAN);
    }

    if lo == 0.0 && lo.is_sign_positive() {
        // SAFETY: AVX-512F enabled in this function.
        if unsafe { has_bits_f32_avx512(values, (-0.0_f32).to_bits() as i32) } {
            lo = -0.0;
        }
    }
    if hi == 0.0 && hi.is_sign_negative() {
        // SAFETY: AVX-512F enabled in this function.
        if unsafe { has_bits_f32_avx512(values, 0.0_f32.to_bits() as i32) } {
            hi = 0.0;
        }
    }

    (lo, hi)
}

#[target_feature(enable = "avx2")]
unsafe fn min_max_f64_avx2(values: &[f64]) -> (f64, f64) {
    let n = values.len();
    let ptr = values.as_ptr();
    let mut vmin0 = _mm256_set1_pd(f64::INFINITY);
    let mut vmax0 = _mm256_set1_pd(f64::NEG_INFINITY);
    let mut vmin1 = vmin0;
    let mut vmax1 = vmax0;
    let mut vmin2 = vmin0;
    let mut vmax2 = vmax0;
    let mut vmin3 = vmin0;
    let mut vmax3 = vmax0;

    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` guarantees 16 elements are in-bounds.
        unsafe {
            let v0 = _mm256_loadu_pd(ptr.add(i));
            let v1 = _mm256_loadu_pd(ptr.add(i + 4));
            let v2 = _mm256_loadu_pd(ptr.add(i + 8));
            let v3 = _mm256_loadu_pd(ptr.add(i + 12));
            vmin0 = _mm256_min_pd(v0, vmin0);
            vmax0 = _mm256_max_pd(v0, vmax0);
            vmin1 = _mm256_min_pd(v1, vmin1);
            vmax1 = _mm256_max_pd(v1, vmax1);
            vmin2 = _mm256_min_pd(v2, vmin2);
            vmax2 = _mm256_max_pd(v2, vmax2);
            vmin3 = _mm256_min_pd(v3, vmin3);
            vmax3 = _mm256_max_pd(v3, vmax3);
        }
        i += 16;
    }

    vmin0 = _mm256_min_pd(_mm256_min_pd(vmin0, vmin1), _mm256_min_pd(vmin2, vmin3));
    vmax0 = _mm256_max_pd(_mm256_max_pd(vmax0, vmax1), _mm256_max_pd(vmax2, vmax3));

    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` guarantees 4 elements are in-bounds.
        unsafe {
            let v = _mm256_loadu_pd(ptr.add(i));
            vmin0 = _mm256_min_pd(v, vmin0);
            vmax0 = _mm256_max_pd(v, vmax0);
        }
        i += 4;
    }

    let mut min_lanes = [0.0_f64; 4];
    let mut max_lanes = [0.0_f64; 4];
    // SAFETY: stack arrays hold 4 `f64` lanes.
    unsafe {
        _mm256_storeu_pd(min_lanes.as_mut_ptr(), vmin0);
        _mm256_storeu_pd(max_lanes.as_mut_ptr(), vmax0);
    }

    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for lane in 0..4 {
        lo = scalar_min_f64(lo, min_lanes[lane]);
        hi = scalar_max_f64(hi, max_lanes[lane]);
    }
    while i < n {
        let v = values[i];
        if !v.is_nan() {
            lo = scalar_min_f64(lo, v);
            hi = scalar_max_f64(hi, v);
        }
        i += 1;
    }

    if lo > hi {
        return (f64::NAN, f64::NAN);
    }
    if lo == 0.0
        && lo.is_sign_positive()
        && values.iter().any(|x| x.to_bits() == (-0.0_f64).to_bits())
    {
        lo = -0.0;
    }
    if hi == 0.0 && hi.is_sign_negative() && values.iter().any(|x| x.to_bits() == 0.0_f64.to_bits())
    {
        hi = 0.0;
    }
    (lo, hi)
}

#[target_feature(enable = "avx2")]
unsafe fn min_max_f32_avx2(values: &[f32]) -> (f32, f32) {
    let n = values.len();
    let ptr = values.as_ptr();
    let mut vmin0 = _mm256_set1_ps(f32::INFINITY);
    let mut vmax0 = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut vmin1 = vmin0;
    let mut vmax1 = vmax0;
    let mut vmin2 = vmin0;
    let mut vmax2 = vmax0;
    let mut vmin3 = vmin0;
    let mut vmax3 = vmax0;

    let mut i = 0usize;
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` guarantees 32 elements are in-bounds.
        unsafe {
            let v0 = _mm256_loadu_ps(ptr.add(i));
            let v1 = _mm256_loadu_ps(ptr.add(i + 8));
            let v2 = _mm256_loadu_ps(ptr.add(i + 16));
            let v3 = _mm256_loadu_ps(ptr.add(i + 24));
            vmin0 = _mm256_min_ps(v0, vmin0);
            vmax0 = _mm256_max_ps(v0, vmax0);
            vmin1 = _mm256_min_ps(v1, vmin1);
            vmax1 = _mm256_max_ps(v1, vmax1);
            vmin2 = _mm256_min_ps(v2, vmin2);
            vmax2 = _mm256_max_ps(v2, vmax2);
            vmin3 = _mm256_min_ps(v3, vmin3);
            vmax3 = _mm256_max_ps(v3, vmax3);
        }
        i += 32;
    }

    vmin0 = _mm256_min_ps(_mm256_min_ps(vmin0, vmin1), _mm256_min_ps(vmin2, vmin3));
    vmax0 = _mm256_max_ps(_mm256_max_ps(vmax0, vmax1), _mm256_max_ps(vmax2, vmax3));

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 elements are in-bounds.
        unsafe {
            let v = _mm256_loadu_ps(ptr.add(i));
            vmin0 = _mm256_min_ps(v, vmin0);
            vmax0 = _mm256_max_ps(v, vmax0);
        }
        i += 8;
    }

    let mut min_lanes = [0.0_f32; 8];
    let mut max_lanes = [0.0_f32; 8];
    // SAFETY: stack arrays hold 8 `f32` lanes.
    unsafe {
        _mm256_storeu_ps(min_lanes.as_mut_ptr(), vmin0);
        _mm256_storeu_ps(max_lanes.as_mut_ptr(), vmax0);
    }

    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for lane in 0..8 {
        lo = scalar_min_f32(lo, min_lanes[lane]);
        hi = scalar_max_f32(hi, max_lanes[lane]);
    }
    while i < n {
        let v = values[i];
        if !v.is_nan() {
            lo = scalar_min_f32(lo, v);
            hi = scalar_max_f32(hi, v);
        }
        i += 1;
    }

    if lo > hi {
        return (f32::NAN, f32::NAN);
    }
    if lo == 0.0
        && lo.is_sign_positive()
        && values.iter().any(|x| x.to_bits() == (-0.0_f32).to_bits())
    {
        lo = -0.0;
    }
    if hi == 0.0 && hi.is_sign_negative() && values.iter().any(|x| x.to_bits() == 0.0_f32.to_bits())
    {
        hi = 0.0;
    }
    (lo, hi)
}

pub(crate) fn max_abs_f64(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    if has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F support and `values` is non-empty.
        Some(unsafe { max_abs_f64_avx512(values) })
    } else if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support and `values` is non-empty.
        Some(unsafe { max_abs_f64_avx2(values) })
    } else {
        broomstick_simd::max_abs(values)
    }
}

pub(crate) fn max_abs_f32(values: &[f32]) -> Option<f32> {
    if values.is_empty() {
        return None;
    }
    if has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F support and `values` is non-empty.
        Some(unsafe { max_abs_f32_avx512(values) })
    } else if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support and `values` is non-empty.
        Some(unsafe { max_abs_f32_avx2(values) })
    } else {
        broomstick_simd::max_abs(values)
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn max_abs_f64_avx512(values: &[f64]) -> f64 {
    let n = values.len();
    let ptr = values.as_ptr();
    let mask = _mm512_set1_epi64(F64_ABS_MASK);
    let mut vmax0 = _mm512_set1_pd(-1.0);
    let mut vmax1 = vmax0;
    let mut vmax2 = vmax0;
    let mut vmax3 = vmax0;

    let mut i = 0usize;
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` guarantees 32 elements are in-bounds.
        unsafe {
            let a0 = _mm512_castsi512_pd(_mm512_and_si512(
                _mm512_castpd_si512(_mm512_loadu_pd(ptr.add(i))),
                mask,
            ));
            let a1 = _mm512_castsi512_pd(_mm512_and_si512(
                _mm512_castpd_si512(_mm512_loadu_pd(ptr.add(i + 8))),
                mask,
            ));
            let a2 = _mm512_castsi512_pd(_mm512_and_si512(
                _mm512_castpd_si512(_mm512_loadu_pd(ptr.add(i + 16))),
                mask,
            ));
            let a3 = _mm512_castsi512_pd(_mm512_and_si512(
                _mm512_castpd_si512(_mm512_loadu_pd(ptr.add(i + 24))),
                mask,
            ));
            vmax0 = _mm512_max_pd(a0, vmax0);
            vmax1 = _mm512_max_pd(a1, vmax1);
            vmax2 = _mm512_max_pd(a2, vmax2);
            vmax3 = _mm512_max_pd(a3, vmax3);
        }
        i += 32;
    }

    vmax0 = _mm512_max_pd(_mm512_max_pd(vmax0, vmax1), _mm512_max_pd(vmax2, vmax3));

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 elements are in-bounds.
        unsafe {
            let a = _mm512_castsi512_pd(_mm512_and_si512(
                _mm512_castpd_si512(_mm512_loadu_pd(ptr.add(i))),
                mask,
            ));
            vmax0 = _mm512_max_pd(a, vmax0);
        }
        i += 8;
    }

    let mut lanes = [0.0_f64; 8];
    // SAFETY: stack array holds 8 `f64` lanes.
    unsafe { _mm512_storeu_pd(lanes.as_mut_ptr(), vmax0) };
    let mut best = -1.0_f64;
    for v in lanes {
        if v > best {
            best = v;
        }
    }
    while i < n {
        let a = Magnitude::abs(values[i]);
        if a > best {
            best = a;
        }
        i += 1;
    }
    if best < 0.0 { f64::NAN } else { best }
}

#[target_feature(enable = "avx512f")]
unsafe fn max_abs_f32_avx512(values: &[f32]) -> f32 {
    let n = values.len();
    let ptr = values.as_ptr();
    let mask = _mm512_set1_epi32(F32_ABS_MASK);
    let mut vmax0 = _mm512_set1_ps(-1.0);
    let mut vmax1 = vmax0;
    let mut vmax2 = vmax0;
    let mut vmax3 = vmax0;

    let mut i = 0usize;
    while i + 64 <= n {
        // SAFETY: `i + 64 <= n` guarantees 64 elements are in-bounds.
        unsafe {
            let a0 = _mm512_castsi512_ps(_mm512_and_si512(
                _mm512_castps_si512(_mm512_loadu_ps(ptr.add(i))),
                mask,
            ));
            let a1 = _mm512_castsi512_ps(_mm512_and_si512(
                _mm512_castps_si512(_mm512_loadu_ps(ptr.add(i + 16))),
                mask,
            ));
            let a2 = _mm512_castsi512_ps(_mm512_and_si512(
                _mm512_castps_si512(_mm512_loadu_ps(ptr.add(i + 32))),
                mask,
            ));
            let a3 = _mm512_castsi512_ps(_mm512_and_si512(
                _mm512_castps_si512(_mm512_loadu_ps(ptr.add(i + 48))),
                mask,
            ));
            vmax0 = _mm512_max_ps(a0, vmax0);
            vmax1 = _mm512_max_ps(a1, vmax1);
            vmax2 = _mm512_max_ps(a2, vmax2);
            vmax3 = _mm512_max_ps(a3, vmax3);
        }
        i += 64;
    }

    vmax0 = _mm512_max_ps(_mm512_max_ps(vmax0, vmax1), _mm512_max_ps(vmax2, vmax3));

    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` guarantees 16 elements are in-bounds.
        unsafe {
            let a = _mm512_castsi512_ps(_mm512_and_si512(
                _mm512_castps_si512(_mm512_loadu_ps(ptr.add(i))),
                mask,
            ));
            vmax0 = _mm512_max_ps(a, vmax0);
        }
        i += 16;
    }

    let mut lanes = [0.0_f32; 16];
    // SAFETY: stack array holds 16 `f32` lanes.
    unsafe { _mm512_storeu_ps(lanes.as_mut_ptr(), vmax0) };
    let mut best = -1.0_f32;
    for v in lanes {
        if v > best {
            best = v;
        }
    }
    while i < n {
        let a = Magnitude::abs(values[i]);
        if a > best {
            best = a;
        }
        i += 1;
    }
    if best < 0.0 { f32::NAN } else { best }
}

#[target_feature(enable = "avx2")]
unsafe fn max_abs_f64_avx2(values: &[f64]) -> f64 {
    let n = values.len();
    let ptr = values.as_ptr();
    let mask = _mm256_castsi256_pd(_mm256_set1_epi64x(F64_ABS_MASK));
    let mut vmax0 = _mm256_set1_pd(-1.0);
    let mut vmax1 = vmax0;
    let mut vmax2 = vmax0;
    let mut vmax3 = vmax0;
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` guarantees 16 elements are in-bounds.
        unsafe {
            vmax0 = _mm256_max_pd(_mm256_and_pd(_mm256_loadu_pd(ptr.add(i)), mask), vmax0);
            vmax1 = _mm256_max_pd(_mm256_and_pd(_mm256_loadu_pd(ptr.add(i + 4)), mask), vmax1);
            vmax2 = _mm256_max_pd(_mm256_and_pd(_mm256_loadu_pd(ptr.add(i + 8)), mask), vmax2);
            vmax3 = _mm256_max_pd(_mm256_and_pd(_mm256_loadu_pd(ptr.add(i + 12)), mask), vmax3);
        }
        i += 16;
    }
    vmax0 = _mm256_max_pd(_mm256_max_pd(vmax0, vmax1), _mm256_max_pd(vmax2, vmax3));
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` guarantees 4 elements are in-bounds.
        unsafe {
            vmax0 = _mm256_max_pd(_mm256_and_pd(_mm256_loadu_pd(ptr.add(i)), mask), vmax0);
        }
        i += 4;
    }
    let mut lanes = [0.0_f64; 4];
    // SAFETY: stack array holds 4 `f64` lanes.
    unsafe { _mm256_storeu_pd(lanes.as_mut_ptr(), vmax0) };
    let mut best = -1.0_f64;
    for v in lanes {
        if v > best {
            best = v;
        }
    }
    while i < n {
        let a = Magnitude::abs(values[i]);
        if a > best {
            best = a;
        }
        i += 1;
    }
    if best < 0.0 { f64::NAN } else { best }
}

#[target_feature(enable = "avx2")]
unsafe fn max_abs_f32_avx2(values: &[f32]) -> f32 {
    let n = values.len();
    let ptr = values.as_ptr();
    let mask = _mm256_castsi256_ps(_mm256_set1_epi32(F32_ABS_MASK));
    let mut vmax0 = _mm256_set1_ps(-1.0);
    let mut vmax1 = vmax0;
    let mut vmax2 = vmax0;
    let mut vmax3 = vmax0;
    let mut i = 0usize;
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` guarantees 32 elements are in-bounds.
        unsafe {
            vmax0 = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(ptr.add(i)), mask), vmax0);
            vmax1 = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(ptr.add(i + 8)), mask), vmax1);
            vmax2 = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(ptr.add(i + 16)), mask), vmax2);
            vmax3 = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(ptr.add(i + 24)), mask), vmax3);
        }
        i += 32;
    }
    vmax0 = _mm256_max_ps(_mm256_max_ps(vmax0, vmax1), _mm256_max_ps(vmax2, vmax3));
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 elements are in-bounds.
        unsafe {
            vmax0 = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(ptr.add(i)), mask), vmax0);
        }
        i += 8;
    }
    let mut lanes = [0.0_f32; 8];
    // SAFETY: stack array holds 8 `f32` lanes.
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), vmax0) };
    let mut best = -1.0_f32;
    for v in lanes {
        if v > best {
            best = v;
        }
    }
    while i < n {
        let a = Magnitude::abs(values[i]);
        if a > best {
            best = a;
        }
        i += 1;
    }
    if best < 0.0 { f32::NAN } else { best }
}

// ---------------------------------------------------------------------------
// Compensated L1 norm (`sum_abs`) & overflow/underflow-safe L2 norm (`norm_l2`)
// ---------------------------------------------------------------------------

#[inline(always)]
fn neumaier_add_f64(sum: &mut f64, comp: &mut f64, x: f64) {
    let t = *sum + x;
    if t.is_finite() {
        if Magnitude::abs(*sum) >= Magnitude::abs(x) {
            *comp += (*sum - t) + x;
        } else {
            *comp += (x - t) + *sum;
        }
    } else {
        *comp = 0.0;
    }
    *sum = t;
}

#[inline(always)]
fn neumaier_add_f32(sum: &mut f32, comp: &mut f32, x: f32) {
    let t = *sum + x;
    if t.is_finite() {
        if Magnitude::abs(*sum) >= Magnitude::abs(x) {
            *comp += (*sum - t) + x;
        } else {
            *comp += (x - t) + *sum;
        }
    } else {
        *comp = 0.0;
    }
    *sum = t;
}

fn sum_abs_f64_scalar(values: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for &x in values {
        neumaier_add_f64(&mut sum, &mut comp, Magnitude::abs(x));
    }
    sum + comp
}

fn sum_abs_f32_scalar(values: &[f32]) -> f32 {
    let mut sum = 0.0_f32;
    let mut comp = 0.0_f32;
    for &x in values {
        neumaier_add_f32(&mut sum, &mut comp, Magnitude::abs(x));
    }
    sum + comp
}

pub(crate) fn sum_abs_f64(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    if has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F support.
        unsafe { sum_abs_f64_avx512(values) }
    } else {
        broomstick_simd::sum_abs(values)
    }
}

pub(crate) fn sum_abs_f32(values: &[f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    if has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F support.
        unsafe { sum_abs_f32_avx512(values) }
    } else {
        broomstick_simd::sum_abs(values)
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn sum_abs_f64_avx512(values: &[f64]) -> f64 {
    let n = values.len();
    let ptr = values.as_ptr();
    let abs_mask = _mm512_set1_epi64(F64_ABS_MASK);
    let mut sum0 = _mm512_setzero_pd();
    let mut comp0 = _mm512_setzero_pd();
    let mut sum1 = _mm512_setzero_pd();
    let mut comp1 = _mm512_setzero_pd();

    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` guarantees 16 elements are in-bounds.
        unsafe {
            let a0 = _mm512_castsi512_pd(_mm512_and_si512(
                _mm512_castpd_si512(_mm512_loadu_pd(ptr.add(i))),
                abs_mask,
            ));
            let a1 = _mm512_castsi512_pd(_mm512_and_si512(
                _mm512_castpd_si512(_mm512_loadu_pd(ptr.add(i + 8))),
                abs_mask,
            ));

            let t0 = _mm512_add_pd(sum0, a0);
            let m0 = _mm512_cmp_pd_mask(sum0, a0, _CMP_GE_OQ);
            let hi0 = _mm512_mask_blend_pd(m0, a0, sum0);
            let lo0 = _mm512_mask_blend_pd(m0, sum0, a0);
            comp0 = _mm512_add_pd(comp0, _mm512_add_pd(_mm512_sub_pd(hi0, t0), lo0));
            sum0 = t0;

            let t1 = _mm512_add_pd(sum1, a1);
            let m1 = _mm512_cmp_pd_mask(sum1, a1, _CMP_GE_OQ);
            let hi1 = _mm512_mask_blend_pd(m1, a1, sum1);
            let lo1 = _mm512_mask_blend_pd(m1, sum1, a1);
            comp1 = _mm512_add_pd(comp1, _mm512_add_pd(_mm512_sub_pd(hi1, t1), lo1));
            sum1 = t1;
        }
        i += 16;
    }

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 elements are in-bounds.
        unsafe {
            let a0 = _mm512_castsi512_pd(_mm512_and_si512(
                _mm512_castpd_si512(_mm512_loadu_pd(ptr.add(i))),
                abs_mask,
            ));
            let t0 = _mm512_add_pd(sum0, a0);
            let m0 = _mm512_cmp_pd_mask(sum0, a0, _CMP_GE_OQ);
            let hi0 = _mm512_mask_blend_pd(m0, a0, sum0);
            let lo0 = _mm512_mask_blend_pd(m0, sum0, a0);
            comp0 = _mm512_add_pd(comp0, _mm512_add_pd(_mm512_sub_pd(hi0, t0), lo0));
            sum0 = t0;
        }
        i += 8;
    }

    let mut s0 = [0.0_f64; 8];
    let mut c0 = [0.0_f64; 8];
    let mut s1 = [0.0_f64; 8];
    let mut c1 = [0.0_f64; 8];
    // SAFETY: stack arrays hold 8 `f64` lanes.
    unsafe {
        _mm512_storeu_pd(s0.as_mut_ptr(), sum0);
        _mm512_storeu_pd(c0.as_mut_ptr(), comp0);
        _mm512_storeu_pd(s1.as_mut_ptr(), sum1);
        _mm512_storeu_pd(c1.as_mut_ptr(), comp1);
    }

    // Because every term `|x| >= 0`, `sum` is monotonically non-decreasing; any non-finite
    // input or overflow leaves at least one lane non-finite.
    for lane in 0..8 {
        if !s0[lane].is_finite() || !s1[lane].is_finite() {
            return sum_abs_f64_scalar(values);
        }
    }

    let mut total = 0.0_f64;
    let mut corr = 0.0_f64;
    for lane in 0..8 {
        neumaier_add_f64(&mut total, &mut corr, s0[lane]);
        neumaier_add_f64(&mut total, &mut corr, c0[lane]);
        neumaier_add_f64(&mut total, &mut corr, s1[lane]);
        neumaier_add_f64(&mut total, &mut corr, c1[lane]);
    }
    while i < n {
        neumaier_add_f64(&mut total, &mut corr, Magnitude::abs(values[i]));
        i += 1;
    }
    total + corr
}

#[target_feature(enable = "avx512f")]
unsafe fn sum_abs_f32_avx512(values: &[f32]) -> f32 {
    let n = values.len();
    let ptr = values.as_ptr();
    let abs_mask = _mm512_set1_epi32(F32_ABS_MASK);
    let mut sum0 = _mm512_setzero_ps();
    let mut comp0 = _mm512_setzero_ps();
    let mut sum1 = _mm512_setzero_ps();
    let mut comp1 = _mm512_setzero_ps();

    let mut i = 0usize;
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` guarantees 32 elements are in-bounds.
        unsafe {
            let a0 = _mm512_castsi512_ps(_mm512_and_si512(
                _mm512_castps_si512(_mm512_loadu_ps(ptr.add(i))),
                abs_mask,
            ));
            let a1 = _mm512_castsi512_ps(_mm512_and_si512(
                _mm512_castps_si512(_mm512_loadu_ps(ptr.add(i + 16))),
                abs_mask,
            ));

            let t0 = _mm512_add_ps(sum0, a0);
            let m0 = _mm512_cmp_ps_mask(sum0, a0, _CMP_GE_OQ);
            let hi0 = _mm512_mask_blend_ps(m0, a0, sum0);
            let lo0 = _mm512_mask_blend_ps(m0, sum0, a0);
            comp0 = _mm512_add_ps(comp0, _mm512_add_ps(_mm512_sub_ps(hi0, t0), lo0));
            sum0 = t0;

            let t1 = _mm512_add_ps(sum1, a1);
            let m1 = _mm512_cmp_ps_mask(sum1, a1, _CMP_GE_OQ);
            let hi1 = _mm512_mask_blend_ps(m1, a1, sum1);
            let lo1 = _mm512_mask_blend_ps(m1, sum1, a1);
            comp1 = _mm512_add_ps(comp1, _mm512_add_ps(_mm512_sub_ps(hi1, t1), lo1));
            sum1 = t1;
        }
        i += 32;
    }

    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` guarantees 16 elements are in-bounds.
        unsafe {
            let a0 = _mm512_castsi512_ps(_mm512_and_si512(
                _mm512_castps_si512(_mm512_loadu_ps(ptr.add(i))),
                abs_mask,
            ));
            let t0 = _mm512_add_ps(sum0, a0);
            let m0 = _mm512_cmp_ps_mask(sum0, a0, _CMP_GE_OQ);
            let hi0 = _mm512_mask_blend_ps(m0, a0, sum0);
            let lo0 = _mm512_mask_blend_ps(m0, sum0, a0);
            comp0 = _mm512_add_ps(comp0, _mm512_add_ps(_mm512_sub_ps(hi0, t0), lo0));
            sum0 = t0;
        }
        i += 16;
    }

    let mut s0 = [0.0_f32; 16];
    let mut c0 = [0.0_f32; 16];
    let mut s1 = [0.0_f32; 16];
    let mut c1 = [0.0_f32; 16];
    // SAFETY: stack arrays hold 16 `f32` lanes.
    unsafe {
        _mm512_storeu_ps(s0.as_mut_ptr(), sum0);
        _mm512_storeu_ps(c0.as_mut_ptr(), comp0);
        _mm512_storeu_ps(s1.as_mut_ptr(), sum1);
        _mm512_storeu_ps(c1.as_mut_ptr(), comp1);
    }

    for lane in 0..16 {
        if !s0[lane].is_finite() || !s1[lane].is_finite() {
            return sum_abs_f32_scalar(values);
        }
    }

    let mut total = 0.0_f32;
    let mut corr = 0.0_f32;
    for lane in 0..16 {
        neumaier_add_f32(&mut total, &mut corr, s0[lane]);
        neumaier_add_f32(&mut total, &mut corr, c0[lane]);
        neumaier_add_f32(&mut total, &mut corr, s1[lane]);
        neumaier_add_f32(&mut total, &mut corr, c1[lane]);
    }
    while i < n {
        neumaier_add_f32(&mut total, &mut corr, Magnitude::abs(values[i]));
        i += 1;
    }
    total + corr
}

fn norm_l2_f64_scaled_fallback(values: &[f64]) -> f64 {
    let mut scale = 0.0_f64;
    let mut has_inf = false;
    for &x in values {
        if x.is_nan() {
            return f64::NAN;
        }
        if x.is_infinite() {
            has_inf = true;
            continue;
        }
        let a = Magnitude::abs(x);
        if a > scale {
            scale = a;
        }
    }
    if has_inf {
        return f64::INFINITY;
    }
    if scale == 0.0 {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for &x in values {
        let s = x / scale;
        neumaier_add_f64(&mut sum, &mut comp, s * s);
    }
    scale * thaum::Elementary::sqrt(sum + comp)
}

pub(crate) fn norm_l2_f64(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    if has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F support.
        unsafe { norm_l2_f64_avx512(values) }
    } else {
        broomstick_simd::norm_l2(values)
    }
}

pub(crate) fn norm_l2_f32(values: &[f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    if has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F support.
        unsafe { norm_l2_f32_avx512(values) }
    } else {
        broomstick_simd::norm_l2(values)
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn norm_l2_f64_avx512(values: &[f64]) -> f64 {
    let n = values.len();
    let ptr = values.as_ptr();
    let abs_mask = _mm512_set1_epi64(F64_ABS_MASK);
    let mut vmax0 = _mm512_setzero_pd();
    let mut vmax1 = _mm512_setzero_pd();
    let mut sum0 = _mm512_setzero_pd();
    let mut comp0 = _mm512_setzero_pd();
    let mut sum1 = _mm512_setzero_pd();
    let mut comp1 = _mm512_setzero_pd();

    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` guarantees 16 elements are in-bounds.
        unsafe {
            let x0 = _mm512_loadu_pd(ptr.add(i));
            let x1 = _mm512_loadu_pd(ptr.add(i + 8));

            let a0 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(x0), abs_mask));
            let a1 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(x1), abs_mask));
            vmax0 = _mm512_max_pd(a0, vmax0);
            vmax1 = _mm512_max_pd(a1, vmax1);

            let sq0 = _mm512_mul_pd(x0, x0);
            let t0 = _mm512_add_pd(sum0, sq0);
            let m0 = _mm512_cmp_pd_mask(sum0, sq0, _CMP_GE_OQ);
            let hi0 = _mm512_mask_blend_pd(m0, sq0, sum0);
            let lo0 = _mm512_mask_blend_pd(m0, sum0, sq0);
            comp0 = _mm512_add_pd(comp0, _mm512_add_pd(_mm512_sub_pd(hi0, t0), lo0));
            sum0 = t0;

            let sq1 = _mm512_mul_pd(x1, x1);
            let t1 = _mm512_add_pd(sum1, sq1);
            let m1 = _mm512_cmp_pd_mask(sum1, sq1, _CMP_GE_OQ);
            let hi1 = _mm512_mask_blend_pd(m1, sq1, sum1);
            let lo1 = _mm512_mask_blend_pd(m1, sum1, sq1);
            comp1 = _mm512_add_pd(comp1, _mm512_add_pd(_mm512_sub_pd(hi1, t1), lo1));
            sum1 = t1;
        }
        i += 16;
    }

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 elements are in-bounds.
        unsafe {
            let x0 = _mm512_loadu_pd(ptr.add(i));
            let a0 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(x0), abs_mask));
            vmax0 = _mm512_max_pd(a0, vmax0);
            let sq0 = _mm512_mul_pd(x0, x0);
            let t0 = _mm512_add_pd(sum0, sq0);
            let m0 = _mm512_cmp_pd_mask(sum0, sq0, _CMP_GE_OQ);
            let hi0 = _mm512_mask_blend_pd(m0, sq0, sum0);
            let lo0 = _mm512_mask_blend_pd(m0, sum0, sq0);
            comp0 = _mm512_add_pd(comp0, _mm512_add_pd(_mm512_sub_pd(hi0, t0), lo0));
            sum0 = t0;
        }
        i += 8;
    }

    let vmax = _mm512_max_pd(vmax0, vmax1);
    let mut ml = [0.0_f64; 8];
    let mut s0 = [0.0_f64; 8];
    let mut c0 = [0.0_f64; 8];
    let mut s1 = [0.0_f64; 8];
    let mut c1 = [0.0_f64; 8];
    // SAFETY: stack arrays hold 8 `f64` lanes.
    unsafe {
        _mm512_storeu_pd(ml.as_mut_ptr(), vmax);
        _mm512_storeu_pd(s0.as_mut_ptr(), sum0);
        _mm512_storeu_pd(c0.as_mut_ptr(), comp0);
        _mm512_storeu_pd(s1.as_mut_ptr(), sum1);
        _mm512_storeu_pd(c1.as_mut_ptr(), comp1);
    }

    let mut max_abs = 0.0_f64;
    for lane in 0..8 {
        if !s0[lane].is_finite() || !s1[lane].is_finite() {
            return norm_l2_f64_scaled_fallback(values);
        }
        if ml[lane] > max_abs {
            max_abs = ml[lane];
        }
    }

    let mut total = 0.0_f64;
    let mut corr = 0.0_f64;
    for lane in 0..8 {
        neumaier_add_f64(&mut total, &mut corr, s0[lane]);
        neumaier_add_f64(&mut total, &mut corr, c0[lane]);
        neumaier_add_f64(&mut total, &mut corr, s1[lane]);
        neumaier_add_f64(&mut total, &mut corr, c1[lane]);
    }
    while i < n {
        let x = values[i];
        if !x.is_finite() {
            return norm_l2_f64_scaled_fallback(values);
        }
        let a = Magnitude::abs(x);
        if a > max_abs {
            max_abs = a;
        }
        neumaier_add_f64(&mut total, &mut corr, x * x);
        i += 1;
    }

    if max_abs == 0.0 {
        return 0.0;
    }
    let sum_sq = total + corr;
    if (F64_NORM_LO_SAFE..=F64_NORM_HI_SAFE).contains(&max_abs) && sum_sq.is_finite() {
        thaum::Elementary::sqrt(sum_sq)
    } else {
        norm_l2_f64_scaled_fallback(values)
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn norm_l2_f32_avx512(values: &[f32]) -> f32 {
    // Every finite `f32` (including subnormal `1.4e-45` and `f32::MAX = 3.4e38`) squares in
    // `f64` with zero overflow and zero underflow, enabling a single-pass widened AVX-512F sum.
    let n = values.len();
    let ptr = values.as_ptr();
    let mut sum0 = _mm512_setzero_pd();
    let mut comp0 = _mm512_setzero_pd();
    let mut sum1 = _mm512_setzero_pd();
    let mut comp1 = _mm512_setzero_pd();

    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` guarantees two 8-lane `f32` loads are in-bounds.
        unsafe {
            let x0 = _mm512_cvtps_pd(_mm256_loadu_ps(ptr.add(i)));
            let x1 = _mm512_cvtps_pd(_mm256_loadu_ps(ptr.add(i + 8)));

            let sq0 = _mm512_mul_pd(x0, x0);
            let t0 = _mm512_add_pd(sum0, sq0);
            let m0 = _mm512_cmp_pd_mask(sum0, sq0, _CMP_GE_OQ);
            let hi0 = _mm512_mask_blend_pd(m0, sq0, sum0);
            let lo0 = _mm512_mask_blend_pd(m0, sum0, sq0);
            comp0 = _mm512_add_pd(comp0, _mm512_add_pd(_mm512_sub_pd(hi0, t0), lo0));
            sum0 = t0;

            let sq1 = _mm512_mul_pd(x1, x1);
            let t1 = _mm512_add_pd(sum1, sq1);
            let m1 = _mm512_cmp_pd_mask(sum1, sq1, _CMP_GE_OQ);
            let hi1 = _mm512_mask_blend_pd(m1, sq1, sum1);
            let lo1 = _mm512_mask_blend_pd(m1, sum1, sq1);
            comp1 = _mm512_add_pd(comp1, _mm512_add_pd(_mm512_sub_pd(hi1, t1), lo1));
            sum1 = t1;
        }
        i += 16;
    }

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees an 8-lane `f32` load is in-bounds.
        unsafe {
            let x0 = _mm512_cvtps_pd(_mm256_loadu_ps(ptr.add(i)));
            let sq0 = _mm512_mul_pd(x0, x0);
            let t0 = _mm512_add_pd(sum0, sq0);
            let m0 = _mm512_cmp_pd_mask(sum0, sq0, _CMP_GE_OQ);
            let hi0 = _mm512_mask_blend_pd(m0, sq0, sum0);
            let lo0 = _mm512_mask_blend_pd(m0, sum0, sq0);
            comp0 = _mm512_add_pd(comp0, _mm512_add_pd(_mm512_sub_pd(hi0, t0), lo0));
            sum0 = t0;
        }
        i += 8;
    }

    let mut s0 = [0.0_f64; 8];
    let mut c0 = [0.0_f64; 8];
    let mut s1 = [0.0_f64; 8];
    let mut c1 = [0.0_f64; 8];
    // SAFETY: stack arrays hold 8 `f64` lanes.
    unsafe {
        _mm512_storeu_pd(s0.as_mut_ptr(), sum0);
        _mm512_storeu_pd(c0.as_mut_ptr(), comp0);
        _mm512_storeu_pd(s1.as_mut_ptr(), sum1);
        _mm512_storeu_pd(c1.as_mut_ptr(), comp1);
    }

    let mut non_finite = false;
    for lane in 0..8 {
        if !s0[lane].is_finite() || !s1[lane].is_finite() {
            non_finite = true;
            break;
        }
    }

    if !non_finite {
        let mut total = 0.0_f64;
        let mut corr = 0.0_f64;
        for lane in 0..8 {
            neumaier_add_f64(&mut total, &mut corr, s0[lane]);
            neumaier_add_f64(&mut total, &mut corr, c0[lane]);
            neumaier_add_f64(&mut total, &mut corr, s1[lane]);
            neumaier_add_f64(&mut total, &mut corr, c1[lane]);
        }
        while i < n {
            let x = f64::from(values[i]);
            if !x.is_finite() {
                non_finite = true;
                break;
            }
            neumaier_add_f64(&mut total, &mut corr, x * x);
            i += 1;
        }
        if !non_finite {
            let sum_sq = total + corr;
            if sum_sq.is_finite() {
                let res = thaum::Elementary::sqrt(sum_sq) as f32;
                return if res == 0.0 { 0.0 } else { res };
            }
        }
    }

    // Non-finite fallback: NaN takes precedence over infinity.
    for &x in values {
        if x.is_nan() {
            return f32::NAN;
        }
    }
    f32::INFINITY
}

// ---------------------------------------------------------------------------
// argmin_argmax & batched LOD / Pyramid bucket decimation
// ---------------------------------------------------------------------------

#[inline]
pub(crate) fn argmin_argmax_f64_scalar(values: &[f64]) -> (usize, usize) {
    debug_assert!(!values.is_empty());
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

#[inline]
pub(crate) fn argmin_argmax_f32_scalar(values: &[f32]) -> (usize, usize) {
    debug_assert!(!values.is_empty());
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

pub(crate) fn argmin_argmax_f64(values: &[f64]) -> Option<(usize, usize)> {
    if values.is_empty() {
        return None;
    }
    if has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F support and `values` is non-empty.
        Some(unsafe { argmin_argmax_f64_avx512(values) })
    } else if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support and `values` is non-empty.
        Some(unsafe { argmin_argmax_f64_avx2(values) })
    } else {
        Some(argmin_argmax_f64_scalar(values))
    }
}

pub(crate) fn argmin_argmax_f32(values: &[f32]) -> Option<(usize, usize)> {
    if values.is_empty() {
        return None;
    }
    if has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F support and `values` is non-empty.
        Some(unsafe { argmin_argmax_f32_avx512(values) })
    } else if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support and `values` is non-empty.
        Some(unsafe { argmin_argmax_f32_avx2(values) })
    } else {
        Some(argmin_argmax_f32_scalar(values))
    }
}

/// Compute exact `(min_idx, max_idx)` (relative to `values`, earliest index on ties) for
/// a batch of contiguous bucket index ranges `ranges` in a single SIMD dispatch.
pub(crate) fn argmin_argmax_ranges_f64(
    values: &[f64],
    ranges: &[(usize, usize)],
    out: &mut [(usize, usize)],
) {
    debug_assert_eq!(ranges.len(), out.len());
    if has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F support.
        unsafe { argmin_argmax_ranges_f64_avx512(values, ranges, out) };
    } else if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support.
        unsafe { argmin_argmax_ranges_f64_avx2(values, ranges, out) };
    } else {
        for (&(start, end), dst) in ranges.iter().zip(out) {
            let (mi, ma) = argmin_argmax_f64_scalar(&values[start..end]);
            *dst = (start + mi, start + ma);
        }
    }
}

/// Compute exact `(min_idx, max_idx)` (relative to `values`, earliest index on ties) for
/// a batch of contiguous bucket index ranges `ranges` in a single SIMD dispatch (`f32`).
pub(crate) fn argmin_argmax_ranges_f32(
    values: &[f32],
    ranges: &[(usize, usize)],
    out: &mut [(usize, usize)],
) {
    debug_assert_eq!(ranges.len(), out.len());
    if has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F support.
        unsafe { argmin_argmax_ranges_f32_avx512(values, ranges, out) };
    } else if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support.
        unsafe { argmin_argmax_ranges_f32_avx2(values, ranges, out) };
    } else {
        for (&(start, end), dst) in ranges.iter().zip(out) {
            let (mi, ma) = argmin_argmax_f32_scalar(&values[start..end]);
            *dst = (start + mi, start + ma);
        }
    }
}

/// Fast-path chunked `(min_idx, max_idx)` (indices relative to `chunk_base`) for fixed
/// `chunk_size` chunks (used by `WaveformPyramid` level-1 construction).
pub(crate) fn argmin_argmax_chunks_f64(
    values: &[f64],
    chunk_size: usize,
    base_offset: usize,
    out: &mut [(usize, usize)],
) {
    if has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F support.
        unsafe { argmin_argmax_chunks_f64_avx512(values, chunk_size, base_offset, out) };
    } else if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support.
        unsafe { argmin_argmax_chunks_f64_avx2(values, chunk_size, base_offset, out) };
    } else {
        for (c, dst) in out.iter_mut().enumerate() {
            let start = c * chunk_size;
            let end = (start + chunk_size).min(values.len());
            let (mi, ma) = argmin_argmax_f64_scalar(&values[start..end]);
            *dst = (base_offset + start + mi, base_offset + start + ma);
        }
    }
}

/// Fast-path chunked `(min_idx, max_idx)` for `f32` `WaveformPyramid` level-1 construction.
pub(crate) fn argmin_argmax_chunks_f32(
    values: &[f32],
    chunk_size: usize,
    base_offset: usize,
    out: &mut [(usize, usize)],
) {
    if has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F support.
        unsafe { argmin_argmax_chunks_f32_avx512(values, chunk_size, base_offset, out) };
    } else if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support.
        unsafe { argmin_argmax_chunks_f32_avx2(values, chunk_size, base_offset, out) };
    } else {
        for (c, dst) in out.iter_mut().enumerate() {
            let start = c * chunk_size;
            let end = (start + chunk_size).min(values.len());
            let (mi, ma) = argmin_argmax_f32_scalar(&values[start..end]);
            *dst = (base_offset + start + mi, base_offset + start + ma);
        }
    }
}

/// Horizontal minimum and maximum of an 8-lane `f64` AVX-512F register (finite inputs).
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn hminmax_8_f64_avx512(vmin_vec: __m512d, vmax_vec: __m512d) -> (f64, f64) {
    let min4 = _mm256_min_pd(
        _mm512_castpd512_pd256(vmin_vec),
        _mm512_extractf64x4_pd(vmin_vec, 1),
    );
    let max4 = _mm256_max_pd(
        _mm512_castpd512_pd256(vmax_vec),
        _mm512_extractf64x4_pd(vmax_vec, 1),
    );

    let min2 = _mm_min_pd(_mm256_castpd256_pd128(min4), _mm256_extractf128_pd(min4, 1));
    let max2 = _mm_max_pd(_mm256_castpd256_pd128(max4), _mm256_extractf128_pd(max4, 1));

    let min1 = _mm_min_sd(min2, _mm_unpackhi_pd(min2, min2));
    let max1 = _mm_max_sd(max2, _mm_unpackhi_pd(max2, max2));
    (_mm_cvtsd_f64(min1), _mm_cvtsd_f64(max1))
}

/// Horizontal minimum and maximum of a 16-lane `f32` AVX-512F register (finite inputs).
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn hminmax_16_f32_avx512(vmin_vec: __m512, vmax_vec: __m512) -> (f32, f32) {
    let min_hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(vmin_vec), 1));
    let max_hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(vmax_vec), 1));
    let min8 = _mm256_min_ps(_mm512_castps512_ps256(vmin_vec), min_hi);
    let max8 = _mm256_max_ps(_mm512_castps512_ps256(vmax_vec), max_hi);

    let min4 = _mm_min_ps(_mm256_castps256_ps128(min8), _mm256_extractf128_ps(min8, 1));
    let max4 = _mm_max_ps(_mm256_castps256_ps128(max8), _mm256_extractf128_ps(max8, 1));

    let min2 = _mm_min_ps(min4, _mm_movehl_ps(min4, min4));
    let max2 = _mm_max_ps(max4, _mm_movehl_ps(max4, max4));

    let min1 = _mm_min_ss(min2, _mm_shuffle_ps(min2, min2, 1));
    let max1 = _mm_max_ss(max2, _mm_shuffle_ps(max2, max2, 1));
    (_mm_cvtss_f32(min1), _mm_cvtss_f32(max1))
}

/// Single-register 8-lane `f64` horizontal argmin/argmax (pure AVX-512F, zero branches on finite inputs).
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn argmin_argmax_8_f64_avx512(ptr: *const f64) -> (usize, usize) {
    // SAFETY: Caller guarantees at least 8 readable `f64` elements at `ptr`.
    let v = unsafe { _mm512_loadu_pd(ptr) };
    // SAFETY: AVX-512F enabled in this function.
    let (min_s, max_s) = unsafe { hminmax_8_f64_avx512(v, v) };

    let k_min = _mm512_cmp_pd_mask(v, _mm512_set1_pd(min_s), _CMP_EQ_OQ);
    let k_max = _mm512_cmp_pd_mask(v, _mm512_set1_pd(max_s), _CMP_EQ_OQ);

    if k_min != 0 && k_max != 0 {
        (
            k_min.trailing_zeros() as usize,
            k_max.trailing_zeros() as usize,
        )
    } else {
        // SAFETY: `ptr` points to 8 readable `f64` elements.
        argmin_argmax_f64_scalar(unsafe { core::slice::from_raw_parts(ptr, 8) })
    }
}

/// Single-register 4-lane `f64` horizontal argmin/argmax (AVX2).
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn argmin_argmax_4_f64_avx2(ptr: *const f64) -> (usize, usize) {
    // SAFETY: Caller guarantees at least 4 readable `f64` elements at `ptr`.
    let v = unsafe { _mm256_loadu_pd(ptr) };
    let lo2 = _mm256_castpd256_pd128(v);
    let hi2 = _mm256_extractf128_pd(v, 1);

    let min2 = _mm_min_pd(lo2, hi2);
    let max2 = _mm_max_pd(lo2, hi2);

    let min1 = _mm_min_sd(min2, _mm_unpackhi_pd(min2, min2));
    let max1 = _mm_max_sd(max2, _mm_unpackhi_pd(max2, max2));

    let vmin = _mm256_set1_pd(_mm_cvtsd_f64(min1));
    let vmax = _mm256_set1_pd(_mm_cvtsd_f64(max1));

    let k_min = _mm256_movemask_pd(_mm256_cmp_pd(v, vmin, _CMP_EQ_OQ));
    let k_max = _mm256_movemask_pd(_mm256_cmp_pd(v, vmax, _CMP_EQ_OQ));

    if k_min != 0 && k_max != 0 {
        (
            k_min.trailing_zeros() as usize,
            k_max.trailing_zeros() as usize,
        )
    } else {
        // SAFETY: `ptr` points to 4 readable `f64` elements.
        argmin_argmax_f64_scalar(unsafe { core::slice::from_raw_parts(ptr, 4) })
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn argmin_argmax_f64_avx512(values: &[f64]) -> (usize, usize) {
    let n = values.len();
    let ptr = values.as_ptr();

    if n < 4 {
        return argmin_argmax_f64_scalar(values);
    }
    if n == 4 {
        // SAFETY: AVX-512F implies AVX2, and `n == 4`.
        return unsafe { argmin_argmax_4_f64_avx2(ptr) };
    }
    if n < 8 {
        // Overlapping two 4-lane loads (`0..4` and `n-4..n`): zero loops, zero stack spill.
        // SAFETY: `5 <= n <= 7` guarantees both `ptr[0..4]` and `ptr[n-4..n]` are in-bounds.
        let (v0, v1) = unsafe { (_mm256_loadu_pd(ptr), _mm256_loadu_pd(ptr.add(n - 4))) };
        let min4 = _mm256_min_pd(v0, v1);
        let max4 = _mm256_max_pd(v0, v1);
        let min2 = _mm_min_pd(_mm256_castpd256_pd128(min4), _mm256_extractf128_pd(min4, 1));
        let max2 = _mm_max_pd(_mm256_castpd256_pd128(max4), _mm256_extractf128_pd(max4, 1));
        let vmin = _mm256_set1_pd(_mm_cvtsd_f64(_mm_min_sd(min2, _mm_unpackhi_pd(min2, min2))));
        let vmax = _mm256_set1_pd(_mm_cvtsd_f64(_mm_max_sd(max2, _mm_unpackhi_pd(max2, max2))));

        let km0 = _mm256_movemask_pd(_mm256_cmp_pd(v0, vmin, _CMP_EQ_OQ));
        let min_idx = if km0 != 0 {
            km0.trailing_zeros() as usize
        } else {
            let km1 = _mm256_movemask_pd(_mm256_cmp_pd(v1, vmin, _CMP_EQ_OQ));
            if km1 == 0 {
                return argmin_argmax_f64_scalar(values);
            }
            (n - 4) + km1.trailing_zeros() as usize
        };

        let kx0 = _mm256_movemask_pd(_mm256_cmp_pd(v0, vmax, _CMP_EQ_OQ));
        let max_idx = if kx0 != 0 {
            kx0.trailing_zeros() as usize
        } else {
            let kx1 = _mm256_movemask_pd(_mm256_cmp_pd(v1, vmax, _CMP_EQ_OQ));
            if kx1 == 0 {
                return argmin_argmax_f64_scalar(values);
            }
            (n - 4) + kx1.trailing_zeros() as usize
        };

        return (min_idx, max_idx);
    }
    if n == 8 {
        // SAFETY: `n == 8` guarantees 8 readable elements.
        return unsafe { argmin_argmax_8_f64_avx512(ptr) };
    }
    if n <= 16 {
        // Overlapping two 8-lane loads (`0..8` and `n-8..n`): zero loops, zero stack spill.
        // SAFETY: `9 <= n <= 16` guarantees both `ptr[0..8]` and `ptr[n-8..n]` are in-bounds.
        let (v0, v1) = unsafe { (_mm512_loadu_pd(ptr), _mm512_loadu_pd(ptr.add(n - 8))) };
        // SAFETY: AVX-512F enabled in this function.
        let (min_s, max_s) =
            unsafe { hminmax_8_f64_avx512(_mm512_min_pd(v0, v1), _mm512_max_pd(v0, v1)) };
        let vmin = _mm512_set1_pd(min_s);
        let vmax = _mm512_set1_pd(max_s);

        let km0 = _mm512_cmp_pd_mask(v0, vmin, _CMP_EQ_OQ);
        let min_idx = if km0 != 0 {
            km0.trailing_zeros() as usize
        } else {
            let km1 = _mm512_cmp_pd_mask(v1, vmin, _CMP_EQ_OQ);
            if km1 == 0 {
                return argmin_argmax_f64_scalar(values);
            }
            (n - 8) + km1.trailing_zeros() as usize
        };

        let kx0 = _mm512_cmp_pd_mask(v0, vmax, _CMP_EQ_OQ);
        let max_idx = if kx0 != 0 {
            kx0.trailing_zeros() as usize
        } else {
            let kx1 = _mm512_cmp_pd_mask(v1, vmax, _CMP_EQ_OQ);
            if kx1 == 0 {
                return argmin_argmax_f64_scalar(values);
            }
            (n - 8) + kx1.trailing_zeros() as usize
        };

        return (min_idx, max_idx);
    }

    // Two-stage AVX-512F scan for `n > 16`:
    // Stage 1: 4x-unrolled pure `vminpd` / `vmaxpd` (no index vectors in inner loop).
    // SAFETY: `n > 16` guarantees offset 0..8 and `n-8..n` are readable.
    let v_init = unsafe { _mm512_loadu_pd(ptr) };
    let mut vmin0 = v_init;
    let mut vmax0 = v_init;
    let mut vmin1 = v_init;
    let mut vmax1 = v_init;
    let mut vmin2 = v_init;
    let mut vmax2 = v_init;
    let mut vmin3 = v_init;
    let mut vmax3 = v_init;

    let mut i = 8usize;
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` guarantees 32 elements are readable.
        unsafe {
            let x0 = _mm512_loadu_pd(ptr.add(i));
            let x1 = _mm512_loadu_pd(ptr.add(i + 8));
            let x2 = _mm512_loadu_pd(ptr.add(i + 16));
            let x3 = _mm512_loadu_pd(ptr.add(i + 24));
            vmin0 = _mm512_min_pd(x0, vmin0);
            vmax0 = _mm512_max_pd(x0, vmax0);
            vmin1 = _mm512_min_pd(x1, vmin1);
            vmax1 = _mm512_max_pd(x1, vmax1);
            vmin2 = _mm512_min_pd(x2, vmin2);
            vmax2 = _mm512_max_pd(x2, vmax2);
            vmin3 = _mm512_min_pd(x3, vmin3);
            vmax3 = _mm512_max_pd(x3, vmax3);
        }
        i += 32;
    }

    vmin0 = _mm512_min_pd(_mm512_min_pd(vmin0, vmin1), _mm512_min_pd(vmin2, vmin3));
    vmax0 = _mm512_max_pd(_mm512_max_pd(vmax0, vmax1), _mm512_max_pd(vmax2, vmax3));

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 elements are readable.
        unsafe {
            let x = _mm512_loadu_pd(ptr.add(i));
            vmin0 = _mm512_min_pd(x, vmin0);
            vmax0 = _mm512_max_pd(x, vmax0);
        }
        i += 8;
    }

    if i < n {
        // Overlapping tail load `n-8..n` avoids any scalar tail in Stage 1.
        // SAFETY: `n > 16` guarantees `ptr[n-8..n]` is in-bounds.
        let tail = unsafe { _mm512_loadu_pd(ptr.add(n - 8)) };
        vmin0 = _mm512_min_pd(tail, vmin0);
        vmax0 = _mm512_max_pd(tail, vmax0);
    }

    // SAFETY: AVX-512F enabled in this function.
    let (min_s, max_s) = unsafe { hminmax_8_f64_avx512(vmin0, vmax0) };
    if min_s.is_nan() || max_s.is_nan() {
        return argmin_argmax_f64_scalar(values);
    }

    // Stage 2: find exact earliest index matching `min_s` and `max_s` with early exit.
    let vmin_b = _mm512_set1_pd(min_s);
    let vmax_b = _mm512_set1_pd(max_s);
    let mut min_idx = usize::MAX;
    let mut max_idx = usize::MAX;
    let mut j = 0usize;

    while j + 8 <= n {
        // SAFETY: `j + 8 <= n` guarantees 8 elements are readable.
        let x = unsafe { _mm512_loadu_pd(ptr.add(j)) };
        let km = _mm512_cmp_pd_mask(x, vmin_b, _CMP_EQ_OQ);
        let kx = _mm512_cmp_pd_mask(x, vmax_b, _CMP_EQ_OQ);
        if (km | kx) != 0 {
            if min_idx == usize::MAX && km != 0 {
                min_idx = j + km.trailing_zeros() as usize;
            }
            if max_idx == usize::MAX && kx != 0 {
                max_idx = j + kx.trailing_zeros() as usize;
            }
            if min_idx != usize::MAX && max_idx != usize::MAX {
                return (min_idx, max_idx);
            }
        }
        j += 8;
    }

    while j < n {
        let v = values[j];
        if min_idx == usize::MAX && v == min_s {
            min_idx = j;
        }
        if max_idx == usize::MAX && v == max_s {
            max_idx = j;
        }
        if min_idx != usize::MAX && max_idx != usize::MAX {
            return (min_idx, max_idx);
        }
        j += 1;
    }

    argmin_argmax_f64_scalar(values)
}

#[target_feature(enable = "avx512f")]
unsafe fn argmin_argmax_f32_avx512(values: &[f32]) -> (usize, usize) {
    let n = values.len();
    let ptr = values.as_ptr();

    if n < 16 {
        return argmin_argmax_f32_scalar(values);
    }
    if n == 16 {
        // SAFETY: `n == 16` guarantees 16 readable elements.
        let v = unsafe { _mm512_loadu_ps(ptr) };
        // SAFETY: AVX-512F enabled in this function.
        let (min_s, max_s) = unsafe { hminmax_16_f32_avx512(v, v) };
        let km = _mm512_cmp_ps_mask(v, _mm512_set1_ps(min_s), _CMP_EQ_OQ);
        let kx = _mm512_cmp_ps_mask(v, _mm512_set1_ps(max_s), _CMP_EQ_OQ);
        if km != 0 && kx != 0 {
            return (km.trailing_zeros() as usize, kx.trailing_zeros() as usize);
        }
        return argmin_argmax_f32_scalar(values);
    }

    // Two-stage AVX-512F scan for `n > 16`:
    // SAFETY: `n > 16` guarantees offset 0..16 is readable.
    let v_init = unsafe { _mm512_loadu_ps(ptr) };
    let mut vmin0 = v_init;
    let mut vmax0 = v_init;
    let mut vmin1 = v_init;
    let mut vmax1 = v_init;
    let mut vmin2 = v_init;
    let mut vmax2 = v_init;
    let mut vmin3 = v_init;
    let mut vmax3 = v_init;

    let mut i = 16usize;
    while i + 64 <= n {
        // SAFETY: `i + 64 <= n` guarantees 64 elements are readable.
        unsafe {
            let x0 = _mm512_loadu_ps(ptr.add(i));
            let x1 = _mm512_loadu_ps(ptr.add(i + 16));
            let x2 = _mm512_loadu_ps(ptr.add(i + 32));
            let x3 = _mm512_loadu_ps(ptr.add(i + 48));
            vmin0 = _mm512_min_ps(x0, vmin0);
            vmax0 = _mm512_max_ps(x0, vmax0);
            vmin1 = _mm512_min_ps(x1, vmin1);
            vmax1 = _mm512_max_ps(x1, vmax1);
            vmin2 = _mm512_min_ps(x2, vmin2);
            vmax2 = _mm512_max_ps(x2, vmax2);
            vmin3 = _mm512_min_ps(x3, vmin3);
            vmax3 = _mm512_max_ps(x3, vmax3);
        }
        i += 64;
    }

    vmin0 = _mm512_min_ps(_mm512_min_ps(vmin0, vmin1), _mm512_min_ps(vmin2, vmin3));
    vmax0 = _mm512_max_ps(_mm512_max_ps(vmax0, vmax1), _mm512_max_ps(vmax2, vmax3));

    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` guarantees 16 elements are readable.
        unsafe {
            let x = _mm512_loadu_ps(ptr.add(i));
            vmin0 = _mm512_min_ps(x, vmin0);
            vmax0 = _mm512_max_ps(x, vmax0);
        }
        i += 16;
    }

    if i < n {
        // SAFETY: `n > 16` guarantees `ptr[n-16..n]` is in-bounds.
        let tail = unsafe { _mm512_loadu_ps(ptr.add(n - 16)) };
        vmin0 = _mm512_min_ps(tail, vmin0);
        vmax0 = _mm512_max_ps(tail, vmax0);
    }

    // SAFETY: AVX-512F enabled in this function.
    let (min_s, max_s) = unsafe { hminmax_16_f32_avx512(vmin0, vmax0) };
    if min_s.is_nan() || max_s.is_nan() {
        return argmin_argmax_f32_scalar(values);
    }

    let vmin_b = _mm512_set1_ps(min_s);
    let vmax_b = _mm512_set1_ps(max_s);
    let mut min_idx = usize::MAX;
    let mut max_idx = usize::MAX;
    let mut j = 0usize;

    while j + 16 <= n {
        // SAFETY: `j + 16 <= n` guarantees 16 elements are readable.
        let x = unsafe { _mm512_loadu_ps(ptr.add(j)) };
        let km = _mm512_cmp_ps_mask(x, vmin_b, _CMP_EQ_OQ);
        let kx = _mm512_cmp_ps_mask(x, vmax_b, _CMP_EQ_OQ);
        if (km | kx) != 0 {
            if min_idx == usize::MAX && km != 0 {
                min_idx = j + km.trailing_zeros() as usize;
            }
            if max_idx == usize::MAX && kx != 0 {
                max_idx = j + kx.trailing_zeros() as usize;
            }
            if min_idx != usize::MAX && max_idx != usize::MAX {
                return (min_idx, max_idx);
            }
        }
        j += 16;
    }

    while j < n {
        let v = values[j];
        if min_idx == usize::MAX && v == min_s {
            min_idx = j;
        }
        if max_idx == usize::MAX && v == max_s {
            max_idx = j;
        }
        if min_idx != usize::MAX && max_idx != usize::MAX {
            return (min_idx, max_idx);
        }
        j += 1;
    }

    argmin_argmax_f32_scalar(values)
}

#[target_feature(enable = "avx2")]
unsafe fn argmin_argmax_f64_avx2(values: &[f64]) -> (usize, usize) {
    let n = values.len();
    if n < 4 {
        return argmin_argmax_f64_scalar(values);
    }
    if n == 4 {
        // SAFETY: `n == 4` guarantees 4 readable elements.
        return unsafe { argmin_argmax_4_f64_avx2(values.as_ptr()) };
    }

    let ptr = values.as_ptr();
    // SAFETY: `n > 4` guarantees elements 0..4 are readable.
    let v0 = unsafe { _mm256_loadu_pd(ptr) };
    let mut vmin0 = v0;
    let mut vmax0 = v0;
    let mut vidx_min0 = _mm256_setr_epi64x(0, 1, 2, 3);
    let mut vidx_max0 = vidx_min0;
    let step4 = _mm256_set1_epi64x(4);
    let mut idx = _mm256_add_epi64(vidx_min0, step4);
    let mut i = 4usize;

    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` guarantees 4 elements are readable.
        unsafe {
            let x = _mm256_loadu_pd(ptr.add(i));
            let lt = _mm256_cmp_pd(x, vmin0, _CMP_LT_OQ);
            let gt = _mm256_cmp_pd(x, vmax0, _CMP_GT_OQ);
            vmin0 = _mm256_blendv_pd(vmin0, x, lt);
            vidx_min0 = _mm256_blendv_epi8(vidx_min0, idx, _mm256_castpd_si256(lt));
            vmax0 = _mm256_blendv_pd(vmax0, x, gt);
            vidx_max0 = _mm256_blendv_epi8(vidx_max0, idx, _mm256_castpd_si256(gt));
            idx = _mm256_add_epi64(idx, step4);
        }
        i += 4;
    }

    let mut min_vals = [0.0_f64; 4];
    let mut max_vals = [0.0_f64; 4];
    let mut min_idxs = [0_u64; 4];
    let mut max_idxs = [0_u64; 4];
    // SAFETY: stack arrays hold 4 64-bit lanes each.
    unsafe {
        _mm256_storeu_pd(min_vals.as_mut_ptr(), vmin0);
        _mm256_storeu_pd(max_vals.as_mut_ptr(), vmax0);
        _mm256_storeu_si256(min_idxs.as_mut_ptr().cast(), vidx_min0);
        _mm256_storeu_si256(max_idxs.as_mut_ptr().cast(), vidx_max0);
    }

    let mut best_min_val = min_vals[0];
    let mut best_min_idx = min_idxs[0] as usize;
    let mut best_max_val = max_vals[0];
    let mut best_max_idx = max_idxs[0] as usize;

    for lane in 1..4 {
        let mv = min_vals[lane];
        let mi = min_idxs[lane] as usize;
        if mv < best_min_val || (mv == best_min_val && mi < best_min_idx) {
            best_min_val = mv;
            best_min_idx = mi;
        }
        let xv = max_vals[lane];
        let xi = max_idxs[lane] as usize;
        if xv > best_max_val || (xv == best_max_val && xi < best_max_idx) {
            best_max_val = xv;
            best_max_idx = xi;
        }
    }

    while i < n {
        let v = values[i];
        if v < best_min_val {
            best_min_val = v;
            best_min_idx = i;
        }
        if v > best_max_val {
            best_max_val = v;
            best_max_idx = i;
        }
        i += 1;
    }

    (best_min_idx, best_max_idx)
}

#[target_feature(enable = "avx2")]
unsafe fn argmin_argmax_f32_avx2(values: &[f32]) -> (usize, usize) {
    let n = values.len();
    if n < 8 || n > i32::MAX as usize {
        return argmin_argmax_f32_scalar(values);
    }

    let ptr = values.as_ptr();
    // SAFETY: `n >= 8` guarantees elements 0..8 are readable.
    let v0 = unsafe { _mm256_loadu_ps(ptr) };
    let mut vmin0 = v0;
    let mut vmax0 = v0;
    let mut vidx_min0 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let mut vidx_max0 = vidx_min0;
    let step8 = _mm256_set1_epi32(8);
    let mut idx = _mm256_add_epi32(vidx_min0, step8);
    let mut i = 8usize;

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 elements are readable.
        unsafe {
            let x = _mm256_loadu_ps(ptr.add(i));
            let lt = _mm256_cmp_ps(x, vmin0, _CMP_LT_OQ);
            let gt = _mm256_cmp_ps(x, vmax0, _CMP_GT_OQ);
            vmin0 = _mm256_blendv_ps(vmin0, x, lt);
            vidx_min0 = _mm256_blendv_epi8(vidx_min0, idx, _mm256_castps_si256(lt));
            vmax0 = _mm256_blendv_ps(vmax0, x, gt);
            vidx_max0 = _mm256_blendv_epi8(vidx_max0, idx, _mm256_castps_si256(gt));
            idx = _mm256_add_epi32(idx, step8);
        }
        i += 8;
    }

    let mut min_vals = [0.0_f32; 8];
    let mut max_vals = [0.0_f32; 8];
    let mut min_idxs = [0_u32; 8];
    let mut max_idxs = [0_u32; 8];
    // SAFETY: stack arrays hold 8 32-bit lanes each.
    unsafe {
        _mm256_storeu_ps(min_vals.as_mut_ptr(), vmin0);
        _mm256_storeu_ps(max_vals.as_mut_ptr(), vmax0);
        _mm256_storeu_si256(min_idxs.as_mut_ptr().cast(), vidx_min0);
        _mm256_storeu_si256(max_idxs.as_mut_ptr().cast(), vidx_max0);
    }

    let mut best_min_val = min_vals[0];
    let mut best_min_idx = min_idxs[0] as usize;
    let mut best_max_val = max_vals[0];
    let mut best_max_idx = max_idxs[0] as usize;

    for lane in 1..8 {
        let mv = min_vals[lane];
        let mi = min_idxs[lane] as usize;
        if mv < best_min_val || (mv == best_min_val && mi < best_min_idx) {
            best_min_val = mv;
            best_min_idx = mi;
        }
        let xv = max_vals[lane];
        let xi = max_idxs[lane] as usize;
        if xv > best_max_val || (xv == best_max_val && xi < best_max_idx) {
            best_max_val = xv;
            best_max_idx = xi;
        }
    }

    while i < n {
        let v = values[i];
        if v < best_min_val {
            best_min_val = v;
            best_min_idx = i;
        }
        if v > best_max_val {
            best_max_val = v;
            best_max_idx = i;
        }
        i += 1;
    }

    (best_min_idx, best_max_idx)
}

#[target_feature(enable = "avx512f")]
unsafe fn argmin_argmax_ranges_f64_avx512(
    values: &[f64],
    ranges: &[(usize, usize)],
    out: &mut [(usize, usize)],
) {
    for (&(start, end), dst) in ranges.iter().zip(out) {
        // SAFETY: AVX-512F enabled in this function; `values[start..end]` is non-empty.
        let (mi, ma) = unsafe { argmin_argmax_f64_avx512(&values[start..end]) };
        *dst = (start + mi, start + ma);
    }
}

#[target_feature(enable = "avx2")]
unsafe fn argmin_argmax_ranges_f64_avx2(
    values: &[f64],
    ranges: &[(usize, usize)],
    out: &mut [(usize, usize)],
) {
    for (&(start, end), dst) in ranges.iter().zip(out) {
        // SAFETY: AVX2 enabled in this function; `values[start..end]` is non-empty.
        let (mi, ma) = unsafe { argmin_argmax_f64_avx2(&values[start..end]) };
        *dst = (start + mi, start + ma);
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn argmin_argmax_ranges_f32_avx512(
    values: &[f32],
    ranges: &[(usize, usize)],
    out: &mut [(usize, usize)],
) {
    for (&(start, end), dst) in ranges.iter().zip(out) {
        // SAFETY: AVX-512F enabled in this function; `values[start..end]` is non-empty.
        let (mi, ma) = unsafe { argmin_argmax_f32_avx512(&values[start..end]) };
        *dst = (start + mi, start + ma);
    }
}

#[target_feature(enable = "avx2")]
unsafe fn argmin_argmax_ranges_f32_avx2(
    values: &[f32],
    ranges: &[(usize, usize)],
    out: &mut [(usize, usize)],
) {
    for (&(start, end), dst) in ranges.iter().zip(out) {
        // SAFETY: AVX2 enabled in this function; `values[start..end]` is non-empty.
        let (mi, ma) = unsafe { argmin_argmax_f32_avx2(&values[start..end]) };
        *dst = (start + mi, start + ma);
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn argmin_argmax_chunks_f64_avx512(
    values: &[f64],
    chunk_size: usize,
    base_offset: usize,
    out: &mut [(usize, usize)],
) {
    let n = values.len();
    let ptr = values.as_ptr();
    if chunk_size == 8 {
        for (c, dst) in out.iter_mut().enumerate() {
            let start = c * 8;
            if start + 8 <= n {
                // SAFETY: `start + 8 <= n` guarantees 8 readable elements.
                let (mi, ma) = unsafe { argmin_argmax_8_f64_avx512(ptr.add(start)) };
                *dst = (base_offset + start + mi, base_offset + start + ma);
            } else {
                let (mi, ma) = argmin_argmax_f64_scalar(&values[start..n]);
                *dst = (base_offset + start + mi, base_offset + start + ma);
            }
        }
        return;
    }
    if chunk_size == 4 {
        for (c, dst) in out.iter_mut().enumerate() {
            let start = c * 4;
            if start + 4 <= n {
                // SAFETY: AVX-512F implies AVX2, and `start + 4 <= n` guarantees 4 readable elements.
                let (mi, ma) = unsafe { argmin_argmax_4_f64_avx2(ptr.add(start)) };
                *dst = (base_offset + start + mi, base_offset + start + ma);
            } else {
                let (mi, ma) = argmin_argmax_f64_scalar(&values[start..n]);
                *dst = (base_offset + start + mi, base_offset + start + ma);
            }
        }
        return;
    }
    for (c, dst) in out.iter_mut().enumerate() {
        let start = c * chunk_size;
        let end = (start + chunk_size).min(n);
        // SAFETY: AVX-512F enabled in this function.
        let (mi, ma) = unsafe { argmin_argmax_f64_avx512(&values[start..end]) };
        *dst = (base_offset + start + mi, base_offset + start + ma);
    }
}

#[target_feature(enable = "avx2")]
unsafe fn argmin_argmax_chunks_f64_avx2(
    values: &[f64],
    chunk_size: usize,
    base_offset: usize,
    out: &mut [(usize, usize)],
) {
    let n = values.len();
    let ptr = values.as_ptr();
    if chunk_size == 4 {
        for (c, dst) in out.iter_mut().enumerate() {
            let start = c * 4;
            if start + 4 <= n {
                // SAFETY: `start + 4 <= n` guarantees 4 readable elements.
                let (mi, ma) = unsafe { argmin_argmax_4_f64_avx2(ptr.add(start)) };
                *dst = (base_offset + start + mi, base_offset + start + ma);
            } else {
                let (mi, ma) = argmin_argmax_f64_scalar(&values[start..n]);
                *dst = (base_offset + start + mi, base_offset + start + ma);
            }
        }
        return;
    }
    for (c, dst) in out.iter_mut().enumerate() {
        let start = c * chunk_size;
        let end = (start + chunk_size).min(n);
        // SAFETY: AVX2 enabled in this function.
        let (mi, ma) = unsafe { argmin_argmax_f64_avx2(&values[start..end]) };
        *dst = (base_offset + start + mi, base_offset + start + ma);
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn argmin_argmax_chunks_f32_avx512(
    values: &[f32],
    chunk_size: usize,
    base_offset: usize,
    out: &mut [(usize, usize)],
) {
    let n = values.len();
    for (c, dst) in out.iter_mut().enumerate() {
        let start = c * chunk_size;
        let end = (start + chunk_size).min(n);
        // SAFETY: AVX-512F enabled in this function.
        let (mi, ma) = unsafe { argmin_argmax_f32_avx512(&values[start..end]) };
        *dst = (base_offset + start + mi, base_offset + start + ma);
    }
}

#[target_feature(enable = "avx2")]
unsafe fn argmin_argmax_chunks_f32_avx2(
    values: &[f32],
    chunk_size: usize,
    base_offset: usize,
    out: &mut [(usize, usize)],
) {
    let n = values.len();
    for (c, dst) in out.iter_mut().enumerate() {
        let start = c * chunk_size;
        let end = (start + chunk_size).min(n);
        // SAFETY: AVX2 enabled in this function.
        let (mi, ma) = unsafe { argmin_argmax_f32_avx2(&values[start..end]) };
        *dst = (base_offset + start + mi, base_offset + start + ma);
    }
}
