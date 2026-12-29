//! ARM64 (`aarch64`) NEON SIMD kernels mirroring `x86_64` for `thaum-simd`,
//! `thaum-arrays`, `thaum-expr`, and `thaum-series`.
//!
//! All `unsafe` intrinsics in this module are strictly quarantined with
//! `#![deny(unsafe_op_in_unsafe_fn)]`, zero heap allocations, and exact
//! IEEE-754 `NaN` / signed-zero / tie-break parity with the portable scalar
//! reference implementations.

#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(target_feature = "neon")]
use core::arch::aarch64::*;

use thaum::{Elementary, Float, Magnitude};

// Safe unscaled magnitude bounds for single-pass f64 L2 norm:
// - HI_SAFE = 2^480 => HI_SAFE^2 = 2^960 (safe against overflow even for huge slices)
// - LO_SAFE = 2^-400 => any term < 2^-511 contributes < 2^-222 relative to LO_SAFE^2
const F64_NORM_HI_SAFE: f64 = f64::from_bits((1023 + 480) << 52);
const F64_NORM_LO_SAFE: f64 = f64::from_bits((1023 - 400) << 52);

const F64_EXP_MASK: u64 = 0x7FF0_0000_0000_0000;
const F32_EXP_MASK: u32 = 0x7F80_0000;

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

fn sum_abs_f64_scalar(values: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;

    for &x in values {
        neumaier_add_f64(&mut sum, &mut comp, Magnitude::abs(x));
    }

    sum + comp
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

    scale * Elementary::sqrt(sum + comp)
}

#[inline]
fn argmin_argmax_f64_scalar(values: &[f64]) -> (usize, usize) {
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
fn argmin_argmax_f32_scalar(values: &[f32]) -> (usize, usize) {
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

// ---------------------------------------------------------------------------
// Core in-place & elementwise f64 NEON kernels
// ---------------------------------------------------------------------------

/// Elementwise in-place addition `dst[i] += rhs[i]`.
pub(crate) fn add_assign_f64(dst: &mut [f64], rhs: &[f64]) {
    debug_assert_eq!(dst.len(), rhs.len());

    #[cfg(target_feature = "neon")]
    {
        // SAFETY: `neon` target feature is enabled and both slices have equal length.
        unsafe { add_assign_f64_neon(dst, rhs) };
    }
    #[cfg(not(target_feature = "neon"))]
    {
        for (d, &r) in dst.iter_mut().zip(rhs) {
            *d += r;
        }
    }
}

#[cfg(target_feature = "neon")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn add_assign_f64_neon(dst: &mut [f64], rhs: &[f64]) {
    let n = dst.len();
    let pd = dst.as_mut_ptr();
    let pr = rhs.as_ptr();
    let mut i = 0usize;

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 4 x 2-lane loads and stores are in-bounds.
        unsafe {
            let d0 = vaddq_f64(vld1q_f64(pd.add(i)), vld1q_f64(pr.add(i)));
            let d1 = vaddq_f64(vld1q_f64(pd.add(i + 2)), vld1q_f64(pr.add(i + 2)));
            let d2 = vaddq_f64(vld1q_f64(pd.add(i + 4)), vld1q_f64(pr.add(i + 4)));
            let d3 = vaddq_f64(vld1q_f64(pd.add(i + 6)), vld1q_f64(pr.add(i + 6)));
            vst1q_f64(pd.add(i), d0);
            vst1q_f64(pd.add(i + 2), d1);
            vst1q_f64(pd.add(i + 4), d2);
            vst1q_f64(pd.add(i + 6), d3);
        }
        i += 8;
    }

    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` guarantees 2-lane load and store are in-bounds.
        unsafe {
            let d = vaddq_f64(vld1q_f64(pd.add(i)), vld1q_f64(pr.add(i)));
            vst1q_f64(pd.add(i), d);
        }
        i += 2;
    }

    if i < n {
        dst[i] += rhs[i];
    }
}

/// Elementwise in-place subtraction `dst[i] -= rhs[i]`.
pub(crate) fn sub_assign_f64(dst: &mut [f64], rhs: &[f64]) {
    debug_assert_eq!(dst.len(), rhs.len());

    #[cfg(target_feature = "neon")]
    {
        // SAFETY: `neon` target feature is enabled and both slices have equal length.
        unsafe { sub_assign_f64_neon(dst, rhs) };
    }
    #[cfg(not(target_feature = "neon"))]
    {
        for (d, &r) in dst.iter_mut().zip(rhs) {
            *d -= r;
        }
    }
}

#[cfg(target_feature = "neon")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn sub_assign_f64_neon(dst: &mut [f64], rhs: &[f64]) {
    let n = dst.len();
    let pd = dst.as_mut_ptr();
    let pr = rhs.as_ptr();
    let mut i = 0usize;

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 4 x 2-lane loads and stores are in-bounds.
        unsafe {
            let d0 = vsubq_f64(vld1q_f64(pd.add(i)), vld1q_f64(pr.add(i)));
            let d1 = vsubq_f64(vld1q_f64(pd.add(i + 2)), vld1q_f64(pr.add(i + 2)));
            let d2 = vsubq_f64(vld1q_f64(pd.add(i + 4)), vld1q_f64(pr.add(i + 4)));
            let d3 = vsubq_f64(vld1q_f64(pd.add(i + 6)), vld1q_f64(pr.add(i + 6)));
            vst1q_f64(pd.add(i), d0);
            vst1q_f64(pd.add(i + 2), d1);
            vst1q_f64(pd.add(i + 4), d2);
            vst1q_f64(pd.add(i + 6), d3);
        }
        i += 8;
    }

    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` guarantees 2-lane load and store are in-bounds.
        unsafe {
            let d = vsubq_f64(vld1q_f64(pd.add(i)), vld1q_f64(pr.add(i)));
            vst1q_f64(pd.add(i), d);
        }
        i += 2;
    }

    if i < n {
        dst[i] -= rhs[i];
    }
}

/// Elementwise in-place scaling `values[i] *= factor`.
pub(crate) fn scale_f64(values: &mut [f64], factor: f64) {
    #[cfg(target_feature = "neon")]
    {
        // SAFETY: `neon` target feature is enabled.
        unsafe { scale_f64_neon(values, factor) };
    }
    #[cfg(not(target_feature = "neon"))]
    {
        for v in values {
            *v *= factor;
        }
    }
}

#[cfg(target_feature = "neon")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn scale_f64_neon(values: &mut [f64], factor: f64) {
    let n = values.len();
    let ptr = values.as_mut_ptr();
    let vf = vdupq_n_f64(factor);
    let mut i = 0usize;

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 elements are in-bounds.
        unsafe {
            let v0 = vmulq_f64(vld1q_f64(ptr.add(i)), vf);
            let v1 = vmulq_f64(vld1q_f64(ptr.add(i + 2)), vf);
            let v2 = vmulq_f64(vld1q_f64(ptr.add(i + 4)), vf);
            let v3 = vmulq_f64(vld1q_f64(ptr.add(i + 6)), vf);
            vst1q_f64(ptr.add(i), v0);
            vst1q_f64(ptr.add(i + 2), v1);
            vst1q_f64(ptr.add(i + 4), v2);
            vst1q_f64(ptr.add(i + 6), v3);
        }
        i += 8;
    }

    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` guarantees 2 elements are in-bounds.
        unsafe {
            let v = vmulq_f64(vld1q_f64(ptr.add(i)), vf);
            vst1q_f64(ptr.add(i), v);
        }
        i += 2;
    }

    if i < n {
        values[i] *= factor;
    }
}

/// Elementwise in-place AXPY `y[i] += alpha * x[i]`.
pub(crate) fn axpy_f64(alpha: f64, x: &[f64], y: &mut [f64]) {
    debug_assert_eq!(x.len(), y.len());

    #[cfg(target_feature = "neon")]
    {
        // SAFETY: `neon` target feature is enabled and slices have equal length.
        unsafe { axpy_f64_neon(alpha, x, y) };
    }
    #[cfg(not(target_feature = "neon"))]
    {
        for (&xv, yv) in x.iter().zip(y) {
            *yv += alpha * xv;
        }
    }
}

#[cfg(target_feature = "neon")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn axpy_f64_neon(alpha: f64, x: &[f64], y: &mut [f64]) {
    let n = x.len();
    let px = x.as_ptr();
    let py = y.as_mut_ptr();
    let va = vdupq_n_f64(alpha);
    let mut i = 0usize;

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 elements are in-bounds.
        unsafe {
            let y0 = vaddq_f64(vld1q_f64(py.add(i)), vmulq_f64(va, vld1q_f64(px.add(i))));
            let y1 = vaddq_f64(
                vld1q_f64(py.add(i + 2)),
                vmulq_f64(va, vld1q_f64(px.add(i + 2))),
            );
            let y2 = vaddq_f64(
                vld1q_f64(py.add(i + 4)),
                vmulq_f64(va, vld1q_f64(px.add(i + 4))),
            );
            let y3 = vaddq_f64(
                vld1q_f64(py.add(i + 6)),
                vmulq_f64(va, vld1q_f64(px.add(i + 6))),
            );
            vst1q_f64(py.add(i), y0);
            vst1q_f64(py.add(i + 2), y1);
            vst1q_f64(py.add(i + 4), y2);
            vst1q_f64(py.add(i + 6), y3);
        }
        i += 8;
    }

    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` guarantees 2 elements are in-bounds.
        unsafe {
            let v = vaddq_f64(vld1q_f64(py.add(i)), vmulq_f64(va, vld1q_f64(px.add(i))));
            vst1q_f64(py.add(i), v);
        }
        i += 2;
    }

    if i < n {
        y[i] += alpha * x[i];
    }
}

/// Elementwise out-of-place AXPY `out[i] = alpha * x[i] + y[i]`.
pub(crate) fn axpy_out_f64(alpha: f64, x: &[f64], y: &[f64], out: &mut [f64]) {
    debug_assert_eq!(x.len(), y.len());
    debug_assert_eq!(x.len(), out.len());

    #[cfg(target_feature = "neon")]
    {
        // SAFETY: `neon` target feature is enabled and all slices have equal length.
        unsafe { axpy_out_f64_neon(alpha, x, y, out) };
    }
    #[cfg(not(target_feature = "neon"))]
    {
        for ((&xv, &yv), dst) in x.iter().zip(y).zip(out) {
            *dst = alpha * xv + yv;
        }
    }
}

#[cfg(target_feature = "neon")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn axpy_out_f64_neon(alpha: f64, x: &[f64], y: &[f64], out: &mut [f64]) {
    let n = x.len();
    let (px, py, po) = (x.as_ptr(), y.as_ptr(), out.as_mut_ptr());
    let va = vdupq_n_f64(alpha);
    let mut i = 0usize;

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 elements are in-bounds.
        unsafe {
            let o0 = vaddq_f64(vmulq_f64(va, vld1q_f64(px.add(i))), vld1q_f64(py.add(i)));
            let o1 = vaddq_f64(
                vmulq_f64(va, vld1q_f64(px.add(i + 2))),
                vld1q_f64(py.add(i + 2)),
            );
            let o2 = vaddq_f64(
                vmulq_f64(va, vld1q_f64(px.add(i + 4))),
                vld1q_f64(py.add(i + 4)),
            );
            let o3 = vaddq_f64(
                vmulq_f64(va, vld1q_f64(px.add(i + 6))),
                vld1q_f64(py.add(i + 6)),
            );
            vst1q_f64(po.add(i), o0);
            vst1q_f64(po.add(i + 2), o1);
            vst1q_f64(po.add(i + 4), o2);
            vst1q_f64(po.add(i + 6), o3);
        }
        i += 8;
    }

    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` guarantees 2 elements are in-bounds.
        unsafe {
            let o = vaddq_f64(vmulq_f64(va, vld1q_f64(px.add(i))), vld1q_f64(py.add(i)));
            vst1q_f64(po.add(i), o);
        }
        i += 2;
    }

    if i < n {
        out[i] = alpha * x[i] + y[i];
    }
}

pub(crate) fn add_f64(a: &[f64], b: &[f64], out: &mut [f64]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), out.len());

    #[cfg(target_feature = "neon")]
    {
        // SAFETY: `neon` target feature is enabled and all slices have equal length.
        unsafe { add_f64_neon(a, b, out) };
    }
    #[cfg(not(target_feature = "neon"))]
    {
        for ((&lhs, &rhs), dst) in a.iter().zip(b).zip(out) {
            *dst = lhs + rhs;
        }
    }
}

#[cfg(target_feature = "neon")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn add_f64_neon(a: &[f64], b: &[f64], out: &mut [f64]) {
    let n = a.len();
    let (pa, pb, po) = (a.as_ptr(), b.as_ptr(), out.as_mut_ptr());
    let mut i = 0usize;

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 elements are in-bounds.
        unsafe {
            vst1q_f64(
                po.add(i),
                vaddq_f64(vld1q_f64(pa.add(i)), vld1q_f64(pb.add(i))),
            );
            vst1q_f64(
                po.add(i + 2),
                vaddq_f64(vld1q_f64(pa.add(i + 2)), vld1q_f64(pb.add(i + 2))),
            );
            vst1q_f64(
                po.add(i + 4),
                vaddq_f64(vld1q_f64(pa.add(i + 4)), vld1q_f64(pb.add(i + 4))),
            );
            vst1q_f64(
                po.add(i + 6),
                vaddq_f64(vld1q_f64(pa.add(i + 6)), vld1q_f64(pb.add(i + 6))),
            );
        }
        i += 8;
    }

    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` guarantees 2 elements are in-bounds.
        unsafe {
            vst1q_f64(
                po.add(i),
                vaddq_f64(vld1q_f64(pa.add(i)), vld1q_f64(pb.add(i))),
            );
        }
        i += 2;
    }

    if i < n {
        out[i] = a[i] + b[i];
    }
}

pub(crate) fn sub_f64(a: &[f64], b: &[f64], out: &mut [f64]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), out.len());

    #[cfg(target_feature = "neon")]
    {
        // SAFETY: `neon` target feature is enabled and all slices have equal length.
        unsafe { sub_f64_neon(a, b, out) };
    }
    #[cfg(not(target_feature = "neon"))]
    {
        for ((&lhs, &rhs), dst) in a.iter().zip(b).zip(out) {
            *dst = lhs - rhs;
        }
    }
}

#[cfg(target_feature = "neon")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn sub_f64_neon(a: &[f64], b: &[f64], out: &mut [f64]) {
    let n = a.len();
    let (pa, pb, po) = (a.as_ptr(), b.as_ptr(), out.as_mut_ptr());
    let mut i = 0usize;

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 elements are in-bounds.
        unsafe {
            vst1q_f64(
                po.add(i),
                vsubq_f64(vld1q_f64(pa.add(i)), vld1q_f64(pb.add(i))),
            );
            vst1q_f64(
                po.add(i + 2),
                vsubq_f64(vld1q_f64(pa.add(i + 2)), vld1q_f64(pb.add(i + 2))),
            );
            vst1q_f64(
                po.add(i + 4),
                vsubq_f64(vld1q_f64(pa.add(i + 4)), vld1q_f64(pb.add(i + 4))),
            );
            vst1q_f64(
                po.add(i + 6),
                vsubq_f64(vld1q_f64(pa.add(i + 6)), vld1q_f64(pb.add(i + 6))),
            );
        }
        i += 8;
    }

    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` guarantees 2 elements are in-bounds.
        unsafe {
            vst1q_f64(
                po.add(i),
                vsubq_f64(vld1q_f64(pa.add(i)), vld1q_f64(pb.add(i))),
            );
        }
        i += 2;
    }

    if i < n {
        out[i] = a[i] - b[i];
    }
}

pub(crate) fn mul_f64(a: &[f64], b: &[f64], out: &mut [f64]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), out.len());

    #[cfg(target_feature = "neon")]
    {
        // SAFETY: `neon` target feature is enabled and all slices have equal length.
        unsafe { mul_f64_neon(a, b, out) };
    }
    #[cfg(not(target_feature = "neon"))]
    {
        for ((&lhs, &rhs), dst) in a.iter().zip(b).zip(out) {
            *dst = lhs * rhs;
        }
    }
}

#[cfg(target_feature = "neon")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn mul_f64_neon(a: &[f64], b: &[f64], out: &mut [f64]) {
    let n = a.len();
    let (pa, pb, po) = (a.as_ptr(), b.as_ptr(), out.as_mut_ptr());
    let mut i = 0usize;

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 elements are in-bounds.
        unsafe {
            vst1q_f64(
                po.add(i),
                vmulq_f64(vld1q_f64(pa.add(i)), vld1q_f64(pb.add(i))),
            );
            vst1q_f64(
                po.add(i + 2),
                vmulq_f64(vld1q_f64(pa.add(i + 2)), vld1q_f64(pb.add(i + 2))),
            );
            vst1q_f64(
                po.add(i + 4),
                vmulq_f64(vld1q_f64(pa.add(i + 4)), vld1q_f64(pb.add(i + 4))),
            );
            vst1q_f64(
                po.add(i + 6),
                vmulq_f64(vld1q_f64(pa.add(i + 6)), vld1q_f64(pb.add(i + 6))),
            );
        }
        i += 8;
    }

    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` guarantees 2 elements are in-bounds.
        unsafe {
            vst1q_f64(
                po.add(i),
                vmulq_f64(vld1q_f64(pa.add(i)), vld1q_f64(pb.add(i))),
            );
        }
        i += 2;
    }

    if i < n {
        out[i] = a[i] * b[i];
    }
}

pub(crate) fn div_f64(a: &[f64], b: &[f64], out: &mut [f64]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), out.len());

    #[cfg(target_feature = "neon")]
    {
        // SAFETY: `neon` target feature is enabled and all slices have equal length.
        unsafe { div_f64_neon(a, b, out) };
    }
    #[cfg(not(target_feature = "neon"))]
    {
        for ((&lhs, &rhs), dst) in a.iter().zip(b).zip(out) {
            *dst = lhs / rhs;
        }
    }
}

#[cfg(target_feature = "neon")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn div_f64_neon(a: &[f64], b: &[f64], out: &mut [f64]) {
    let n = a.len();
    let (pa, pb, po) = (a.as_ptr(), b.as_ptr(), out.as_mut_ptr());
    let mut i = 0usize;

    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` guarantees 4 elements are in-bounds.
        unsafe {
            vst1q_f64(
                po.add(i),
                vdivq_f64(vld1q_f64(pa.add(i)), vld1q_f64(pb.add(i))),
            );
            vst1q_f64(
                po.add(i + 2),
                vdivq_f64(vld1q_f64(pa.add(i + 2)), vld1q_f64(pb.add(i + 2))),
            );
        }
        i += 4;
    }

    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` guarantees 2 elements are in-bounds.
        unsafe {
            vst1q_f64(
                po.add(i),
                vdivq_f64(vld1q_f64(pa.add(i)), vld1q_f64(pb.add(i))),
            );
        }
        i += 2;
    }

    if i < n {
        out[i] = a[i] / b[i];
    }
}

pub(crate) fn neg_f64(src: &[f64], dst: &mut [f64]) {
    debug_assert_eq!(src.len(), dst.len());

    #[cfg(target_feature = "neon")]
    {
        // SAFETY: `neon` target feature is enabled and slices have equal length.
        unsafe { neg_f64_neon(src, dst) };
    }
    #[cfg(not(target_feature = "neon"))]
    {
        for (&s, d) in src.iter().zip(dst) {
            *d = -s;
        }
    }
}

#[cfg(target_feature = "neon")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn neg_f64_neon(src: &[f64], dst: &mut [f64]) {
    let n = src.len();
    let (ps, pd) = (src.as_ptr(), dst.as_mut_ptr());
    let mut i = 0usize;

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 elements are in-bounds.
        unsafe {
            vst1q_f64(pd.add(i), vnegq_f64(vld1q_f64(ps.add(i))));
            vst1q_f64(pd.add(i + 2), vnegq_f64(vld1q_f64(ps.add(i + 2))));
            vst1q_f64(pd.add(i + 4), vnegq_f64(vld1q_f64(ps.add(i + 4))));
            vst1q_f64(pd.add(i + 6), vnegq_f64(vld1q_f64(ps.add(i + 6))));
        }
        i += 8;
    }

    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` guarantees 2 elements are in-bounds.
        unsafe {
            vst1q_f64(pd.add(i), vnegq_f64(vld1q_f64(ps.add(i))));
        }
        i += 2;
    }

    if i < n {
        dst[i] = -src[i];
    }
}

pub(crate) fn abs_f64(src: &[f64], dst: &mut [f64]) {
    debug_assert_eq!(src.len(), dst.len());

    #[cfg(target_feature = "neon")]
    {
        // SAFETY: `neon` target feature is enabled and slices have equal length.
        unsafe { abs_f64_neon(src, dst) };
    }
    #[cfg(not(target_feature = "neon"))]
    {
        for (&s, d) in src.iter().zip(dst) {
            *d = Magnitude::abs(s);
        }
    }
}

#[cfg(target_feature = "neon")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn abs_f64_neon(src: &[f64], dst: &mut [f64]) {
    let n = src.len();
    let (ps, pd) = (src.as_ptr(), dst.as_mut_ptr());
    let mut i = 0usize;

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 elements are in-bounds.
        unsafe {
            vst1q_f64(pd.add(i), vabsq_f64(vld1q_f64(ps.add(i))));
            vst1q_f64(pd.add(i + 2), vabsq_f64(vld1q_f64(ps.add(i + 2))));
            vst1q_f64(pd.add(i + 4), vabsq_f64(vld1q_f64(ps.add(i + 4))));
            vst1q_f64(pd.add(i + 6), vabsq_f64(vld1q_f64(ps.add(i + 6))));
        }
        i += 8;
    }

    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` guarantees 2 elements are in-bounds.
        unsafe {
            vst1q_f64(pd.add(i), vabsq_f64(vld1q_f64(ps.add(i))));
        }
        i += 2;
    }

    if i < n {
        dst[i] = Magnitude::abs(src[i]);
    }
}

pub(crate) fn min_f64(a: &[f64], b: &[f64], out: &mut [f64]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), out.len());

    #[cfg(target_feature = "neon")]
    {
        // SAFETY: `neon` target feature is enabled and slices have equal length.
        unsafe { min_f64_neon(a, b, out) };
    }
    #[cfg(not(target_feature = "neon"))]
    {
        for ((&lhs, &rhs), dst) in a.iter().zip(b).zip(out) {
            *dst = Float::min(lhs, rhs);
        }
    }
}

#[cfg(target_feature = "neon")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn min_f64_neon(a: &[f64], b: &[f64], out: &mut [f64]) {
    let n = a.len();
    let (pa, pb, po) = (a.as_ptr(), b.as_ptr(), out.as_mut_ptr());
    let mut i = 0usize;

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 elements are in-bounds.
        unsafe {
            vst1q_f64(
                po.add(i),
                vminnmq_f64(vld1q_f64(pa.add(i)), vld1q_f64(pb.add(i))),
            );
            vst1q_f64(
                po.add(i + 2),
                vminnmq_f64(vld1q_f64(pa.add(i + 2)), vld1q_f64(pb.add(i + 2))),
            );
            vst1q_f64(
                po.add(i + 4),
                vminnmq_f64(vld1q_f64(pa.add(i + 4)), vld1q_f64(pb.add(i + 4))),
            );
            vst1q_f64(
                po.add(i + 6),
                vminnmq_f64(vld1q_f64(pa.add(i + 6)), vld1q_f64(pb.add(i + 6))),
            );
        }
        i += 8;
    }

    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` guarantees 2 elements are in-bounds.
        unsafe {
            vst1q_f64(
                po.add(i),
                vminnmq_f64(vld1q_f64(pa.add(i)), vld1q_f64(pb.add(i))),
            );
        }
        i += 2;
    }

    if i < n {
        out[i] = Float::min(a[i], b[i]);
    }
}

pub(crate) fn max_f64(a: &[f64], b: &[f64], out: &mut [f64]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), out.len());

    #[cfg(target_feature = "neon")]
    {
        // SAFETY: `neon` target feature is enabled and slices have equal length.
        unsafe { max_f64_neon(a, b, out) };
    }
    #[cfg(not(target_feature = "neon"))]
    {
        for ((&lhs, &rhs), dst) in a.iter().zip(b).zip(out) {
            *dst = Float::max(lhs, rhs);
        }
    }
}

#[cfg(target_feature = "neon")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn max_f64_neon(a: &[f64], b: &[f64], out: &mut [f64]) {
    let n = a.len();
    let (pa, pb, po) = (a.as_ptr(), b.as_ptr(), out.as_mut_ptr());
    let mut i = 0usize;

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 elements are in-bounds.
        unsafe {
            vst1q_f64(
                po.add(i),
                vmaxnmq_f64(vld1q_f64(pa.add(i)), vld1q_f64(pb.add(i))),
            );
            vst1q_f64(
                po.add(i + 2),
                vmaxnmq_f64(vld1q_f64(pa.add(i + 2)), vld1q_f64(pb.add(i + 2))),
            );
            vst1q_f64(
                po.add(i + 4),
                vmaxnmq_f64(vld1q_f64(pa.add(i + 4)), vld1q_f64(pb.add(i + 4))),
            );
            vst1q_f64(
                po.add(i + 6),
                vmaxnmq_f64(vld1q_f64(pa.add(i + 6)), vld1q_f64(pb.add(i + 6))),
            );
        }
        i += 8;
    }

    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` guarantees 2 elements are in-bounds.
        unsafe {
            vst1q_f64(
                po.add(i),
                vmaxnmq_f64(vld1q_f64(pa.add(i)), vld1q_f64(pb.add(i))),
            );
        }
        i += 2;
    }

    if i < n {
        out[i] = Float::max(a[i], b[i]);
    }
}

pub(crate) fn clamp_f64(src: &[f64], min: f64, max: f64, dst: &mut [f64]) {
    debug_assert_eq!(src.len(), dst.len());
    debug_assert!(min <= max);

    #[cfg(target_feature = "neon")]
    {
        // SAFETY: `neon` target feature is enabled and slices have equal length.
        unsafe { clamp_f64_neon(src, min, max, dst) };
    }
    #[cfg(not(target_feature = "neon"))]
    {
        let _ = broomstick_simd::clamp_into(src, dst, min, max);
    }
}

#[cfg(target_feature = "neon")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn clamp_f64_neon(src: &[f64], min: f64, max: f64, dst: &mut [f64]) {
    let n = src.len();
    let (ps, pd) = (src.as_ptr(), dst.as_mut_ptr());
    let vmin = vdupq_n_f64(min);
    let vmax = vdupq_n_f64(max);
    let mut i = 0usize;

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 elements are in-bounds; `vminq`/`vmaxq` preserve NaN.
        unsafe {
            vst1q_f64(
                pd.add(i),
                vminq_f64(vmaxq_f64(vld1q_f64(ps.add(i)), vmin), vmax),
            );
            vst1q_f64(
                pd.add(i + 2),
                vminq_f64(vmaxq_f64(vld1q_f64(ps.add(i + 2)), vmin), vmax),
            );
            vst1q_f64(
                pd.add(i + 4),
                vminq_f64(vmaxq_f64(vld1q_f64(ps.add(i + 4)), vmin), vmax),
            );
            vst1q_f64(
                pd.add(i + 6),
                vminq_f64(vmaxq_f64(vld1q_f64(ps.add(i + 6)), vmin), vmax),
            );
        }
        i += 8;
    }

    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` guarantees 2 elements are in-bounds.
        unsafe {
            vst1q_f64(
                pd.add(i),
                vminq_f64(vmaxq_f64(vld1q_f64(ps.add(i)), vmin), vmax),
            );
        }
        i += 2;
    }

    if i < n {
        let v = src[i];
        dst[i] = if v < min {
            min
        } else if v > max {
            max
        } else {
            v
        };
    }
}

// ---------------------------------------------------------------------------
// Dot product, squared norm, L2 norm, L1 norm, extrema, and classification
// ---------------------------------------------------------------------------

/// 8-way FMA NEON dot product `sum(a[i] * b[i])`.
pub(crate) fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());

    #[cfg(target_feature = "neon")]
    {
        // SAFETY: `neon` target feature is enabled and slices have equal length.
        unsafe { dot_f64_neon(a, b) }
    }
    #[cfg(not(target_feature = "neon"))]
    {
        a.iter().zip(b).fold(0.0_f64, |acc, (&x, &y)| acc + x * y)
    }
}

#[cfg(target_feature = "neon")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn dot_f64_neon(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len();
    let (pa, pb) = (a.as_ptr(), b.as_ptr());
    let mut acc0 = vdupq_n_f64(0.0);
    let mut acc1 = vdupq_n_f64(0.0);
    let mut acc2 = vdupq_n_f64(0.0);
    let mut acc3 = vdupq_n_f64(0.0);
    let mut i = 0usize;

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 elements are readable from both slices.
        unsafe {
            acc0 = vfmaq_f64(acc0, vld1q_f64(pa.add(i)), vld1q_f64(pb.add(i)));
            acc1 = vfmaq_f64(acc1, vld1q_f64(pa.add(i + 2)), vld1q_f64(pb.add(i + 2)));
            acc2 = vfmaq_f64(acc2, vld1q_f64(pa.add(i + 4)), vld1q_f64(pb.add(i + 4)));
            acc3 = vfmaq_f64(acc3, vld1q_f64(pa.add(i + 6)), vld1q_f64(pb.add(i + 6)));
        }
        i += 8;
    }

    acc0 = vaddq_f64(vaddq_f64(acc0, acc1), vaddq_f64(acc2, acc3));

    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` guarantees 2 elements are readable from both slices.
        unsafe {
            acc0 = vfmaq_f64(acc0, vld1q_f64(pa.add(i)), vld1q_f64(pb.add(i)));
        }
        i += 2;
    }

    let mut total = vgetq_lane_f64::<0>(acc0) + vgetq_lane_f64::<1>(acc0);

    if i < n {
        total += a[i] * b[i];
    }

    total
}

/// 8-way FMA NEON squared Euclidean norm `sum(values[i]^2)`.
pub(crate) fn norm_sq_f64(values: &[f64]) -> f64 {
    #[cfg(target_feature = "neon")]
    {
        // SAFETY: `neon` target feature is enabled.
        unsafe { norm_sq_f64_neon(values) }
    }
    #[cfg(not(target_feature = "neon"))]
    {
        values.iter().fold(0.0_f64, |acc, &x| acc + x * x)
    }
}

#[cfg(target_feature = "neon")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn norm_sq_f64_neon(values: &[f64]) -> f64 {
    let n = values.len();
    let ptr = values.as_ptr();
    let mut acc0 = vdupq_n_f64(0.0);
    let mut acc1 = vdupq_n_f64(0.0);
    let mut acc2 = vdupq_n_f64(0.0);
    let mut acc3 = vdupq_n_f64(0.0);
    let mut i = 0usize;

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 elements are readable.
        unsafe {
            let v0 = vld1q_f64(ptr.add(i));
            let v1 = vld1q_f64(ptr.add(i + 2));
            let v2 = vld1q_f64(ptr.add(i + 4));
            let v3 = vld1q_f64(ptr.add(i + 6));
            acc0 = vfmaq_f64(acc0, v0, v0);
            acc1 = vfmaq_f64(acc1, v1, v1);
            acc2 = vfmaq_f64(acc2, v2, v2);
            acc3 = vfmaq_f64(acc3, v3, v3);
        }
        i += 8;
    }

    acc0 = vaddq_f64(vaddq_f64(acc0, acc1), vaddq_f64(acc2, acc3));

    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` guarantees 2 elements are readable.
        unsafe {
            let v = vld1q_f64(ptr.add(i));
            acc0 = vfmaq_f64(acc0, v, v);
        }
        i += 2;
    }

    let mut total = vgetq_lane_f64::<0>(acc0) + vgetq_lane_f64::<1>(acc0);

    if i < n {
        let v = values[i];
        total += v * v;
    }

    total
}

#[cfg(target_feature = "neon")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn neumaier_step_neon(sum: &mut float64x2_t, comp: &mut float64x2_t, x: float64x2_t) {
    let t = vaddq_f64(*sum, x);
    let mask = vcgeq_f64(*sum, x);
    let hi = vbslq_f64(mask, *sum, x);
    let lo = vbslq_f64(mask, x, *sum);
    *comp = vaddq_f64(*comp, vaddq_f64(vsubq_f64(hi, t), lo));
    *sum = t;
}

/// Compensated `L1` norm (`sum |x_i|`) on NEON with scalar fallback on non-finite lanes.
pub(crate) fn sum_abs_f64(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }

    #[cfg(target_feature = "neon")]
    {
        // SAFETY: `neon` target feature is enabled.
        unsafe { sum_abs_f64_neon(values) }
    }
    #[cfg(not(target_feature = "neon"))]
    {
        broomstick_simd::sum_abs(values)
    }
}

#[cfg(target_feature = "neon")]
#[target_feature(enable = "neon")]
unsafe fn sum_abs_f64_neon(values: &[f64]) -> f64 {
    let n = values.len();
    let ptr = values.as_ptr();
    let mut sum0 = vdupq_n_f64(0.0);
    let mut comp0 = vdupq_n_f64(0.0);
    let mut sum1 = vdupq_n_f64(0.0);
    let mut comp1 = vdupq_n_f64(0.0);
    let mut i = 0usize;

    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` guarantees 4 elements are readable.
        unsafe {
            let a0 = vabsq_f64(vld1q_f64(ptr.add(i)));
            let a1 = vabsq_f64(vld1q_f64(ptr.add(i + 2)));
            neumaier_step_neon(&mut sum0, &mut comp0, a0);
            neumaier_step_neon(&mut sum1, &mut comp1, a1);
        }
        i += 4;
    }

    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` guarantees 2 elements are readable.
        unsafe {
            let a = vabsq_f64(vld1q_f64(ptr.add(i)));
            neumaier_step_neon(&mut sum0, &mut comp0, a);
        }
        i += 2;
    }

    let lanes_s = [
        vgetq_lane_f64::<0>(sum0),
        vgetq_lane_f64::<1>(sum0),
        vgetq_lane_f64::<0>(sum1),
        vgetq_lane_f64::<1>(sum1),
    ];
    let lanes_c = [
        vgetq_lane_f64::<0>(comp0),
        vgetq_lane_f64::<1>(comp0),
        vgetq_lane_f64::<0>(comp1),
        vgetq_lane_f64::<1>(comp1),
    ];

    if lanes_s.iter().any(|v| !v.is_finite()) {
        return sum_abs_f64_scalar(values);
    }

    let mut total = 0.0_f64;
    let mut corr = 0.0_f64;

    for lane in 0..4 {
        neumaier_add_f64(&mut total, &mut corr, lanes_s[lane]);
        neumaier_add_f64(&mut total, &mut corr, lanes_c[lane]);
    }

    if i < n {
        neumaier_add_f64(&mut total, &mut corr, Magnitude::abs(values[i]));
    }

    let res = total + corr;

    if res.is_finite() {
        res
    } else {
        sum_abs_f64_scalar(values)
    }
}

/// Overflow- and underflow-safe compensated Euclidean `L2` norm on NEON.
pub(crate) fn norm_l2_f64(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }

    #[cfg(target_feature = "neon")]
    {
        // SAFETY: `neon` target feature is enabled.
        unsafe { norm_l2_f64_neon(values) }
    }
    #[cfg(not(target_feature = "neon"))]
    {
        broomstick_simd::norm_l2(values)
    }
}

#[cfg(target_feature = "neon")]
#[target_feature(enable = "neon")]
unsafe fn norm_l2_f64_neon(values: &[f64]) -> f64 {
    let n = values.len();
    let ptr = values.as_ptr();
    let mut vmax0 = vdupq_n_f64(0.0);
    let mut vmax1 = vdupq_n_f64(0.0);
    let mut sum0 = vdupq_n_f64(0.0);
    let mut comp0 = vdupq_n_f64(0.0);
    let mut sum1 = vdupq_n_f64(0.0);
    let mut comp1 = vdupq_n_f64(0.0);
    let mut i = 0usize;

    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` guarantees 4 elements are readable.
        unsafe {
            let x0 = vld1q_f64(ptr.add(i));
            let x1 = vld1q_f64(ptr.add(i + 2));
            vmax0 = vmaxnmq_f64(vabsq_f64(x0), vmax0);
            vmax1 = vmaxnmq_f64(vabsq_f64(x1), vmax1);
            neumaier_step_neon(&mut sum0, &mut comp0, vmulq_f64(x0, x0));
            neumaier_step_neon(&mut sum1, &mut comp1, vmulq_f64(x1, x1));
        }
        i += 4;
    }

    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` guarantees 2 elements are readable.
        unsafe {
            let x = vld1q_f64(ptr.add(i));
            vmax0 = vmaxnmq_f64(vabsq_f64(x), vmax0);
            neumaier_step_neon(&mut sum0, &mut comp0, vmulq_f64(x, x));
        }
        i += 2;
    }

    vmax0 = vmaxnmq_f64(vmax0, vmax1);
    let mut max_abs = Float::max(vgetq_lane_f64::<0>(vmax0), vgetq_lane_f64::<1>(vmax0));

    let lanes_s = [
        vgetq_lane_f64::<0>(sum0),
        vgetq_lane_f64::<1>(sum0),
        vgetq_lane_f64::<0>(sum1),
        vgetq_lane_f64::<1>(sum1),
    ];
    let lanes_c = [
        vgetq_lane_f64::<0>(comp0),
        vgetq_lane_f64::<1>(comp0),
        vgetq_lane_f64::<0>(comp1),
        vgetq_lane_f64::<1>(comp1),
    ];

    if lanes_s.iter().any(|v| !v.is_finite()) {
        return norm_l2_f64_scaled_fallback(values);
    }

    let mut total = 0.0_f64;
    let mut corr = 0.0_f64;

    for lane in 0..4 {
        neumaier_add_f64(&mut total, &mut corr, lanes_s[lane]);
        neumaier_add_f64(&mut total, &mut corr, lanes_c[lane]);
    }

    if i < n {
        let x = values[i];
        if !x.is_finite() {
            return norm_l2_f64_scaled_fallback(values);
        }
        max_abs = Float::max(max_abs, Magnitude::abs(x));
        neumaier_add_f64(&mut total, &mut corr, x * x);
    }

    if max_abs == 0.0 {
        return 0.0;
    }

    if !(F64_NORM_LO_SAFE..=F64_NORM_HI_SAFE).contains(&max_abs) {
        return norm_l2_f64_scaled_fallback(values);
    }

    let sum_sq = total + corr;

    if sum_sq.is_finite() {
        Elementary::sqrt(sum_sq)
    } else {
        norm_l2_f64_scaled_fallback(values)
    }
}

/// Bulk finiteness scan on NEON checking the IEEE-754 exponent bits for NaN/Inf.
pub(crate) fn all_finite_f64(values: &[f64]) -> bool {
    #[cfg(target_feature = "neon")]
    {
        // SAFETY: `neon` target feature is enabled.
        unsafe { all_finite_f64_neon(values) }
    }
    #[cfg(not(target_feature = "neon"))]
    {
        broomstick_simd::all_finite(values)
    }
}

#[cfg(target_feature = "neon")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn all_finite_f64_neon(values: &[f64]) -> bool {
    let n = values.len();
    let ptr = values.as_ptr();
    let exp_mask = vdupq_n_u64(F64_EXP_MASK);
    let mut bad0 = vdupq_n_u64(0);
    let mut bad1 = vdupq_n_u64(0);
    let mut i = 0usize;

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 elements are readable.
        unsafe {
            let b0 = vreinterpretq_u64_f64(vld1q_f64(ptr.add(i)));
            let b1 = vreinterpretq_u64_f64(vld1q_f64(ptr.add(i + 2)));
            let b2 = vreinterpretq_u64_f64(vld1q_f64(ptr.add(i + 4)));
            let b3 = vreinterpretq_u64_f64(vld1q_f64(ptr.add(i + 6)));
            bad0 = vorrq_u64(bad0, vceqq_u64(vandq_u64(b0, exp_mask), exp_mask));
            bad1 = vorrq_u64(bad1, vceqq_u64(vandq_u64(b1, exp_mask), exp_mask));
            bad0 = vorrq_u64(bad0, vceqq_u64(vandq_u64(b2, exp_mask), exp_mask));
            bad1 = vorrq_u64(bad1, vceqq_u64(vandq_u64(b3, exp_mask), exp_mask));
        }
        i += 8;
    }

    bad0 = vorrq_u64(bad0, bad1);

    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` guarantees 2 elements are readable.
        unsafe {
            let b = vreinterpretq_u64_f64(vld1q_f64(ptr.add(i)));
            bad0 = vorrq_u64(bad0, vceqq_u64(vandq_u64(b, exp_mask), exp_mask));
        }
        i += 2;
    }

    if (vgetq_lane_u64::<0>(bad0) | vgetq_lane_u64::<1>(bad0)) != 0 {
        return false;
    }

    if i < n {
        return values[i].is_finite();
    }

    true
}

/// Bulk finiteness scan on NEON for `f32` slices.
pub(crate) fn all_finite_f32(values: &[f32]) -> bool {
    #[cfg(target_feature = "neon")]
    {
        // SAFETY: `neon` target feature is enabled.
        unsafe { all_finite_f32_neon(values) }
    }
    #[cfg(not(target_feature = "neon"))]
    {
        broomstick_simd::all_finite(values)
    }
}

#[cfg(target_feature = "neon")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn all_finite_f32_neon(values: &[f32]) -> bool {
    let n = values.len();
    let ptr = values.as_ptr();
    let exp_mask = vdupq_n_u32(F32_EXP_MASK);
    let mut bad0 = vdupq_n_u32(0);
    let mut bad1 = vdupq_n_u32(0);
    let mut i = 0usize;

    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` guarantees 16 elements are readable.
        unsafe {
            let b0 = vreinterpretq_u32_f32(vld1q_f32(ptr.add(i)));
            let b1 = vreinterpretq_u32_f32(vld1q_f32(ptr.add(i + 4)));
            let b2 = vreinterpretq_u32_f32(vld1q_f32(ptr.add(i + 8)));
            let b3 = vreinterpretq_u32_f32(vld1q_f32(ptr.add(i + 12)));
            bad0 = vorrq_u32(bad0, vceqq_u32(vandq_u32(b0, exp_mask), exp_mask));
            bad1 = vorrq_u32(bad1, vceqq_u32(vandq_u32(b1, exp_mask), exp_mask));
            bad0 = vorrq_u32(bad0, vceqq_u32(vandq_u32(b2, exp_mask), exp_mask));
            bad1 = vorrq_u32(bad1, vceqq_u32(vandq_u32(b3, exp_mask), exp_mask));
        }
        i += 16;
    }

    bad0 = vorrq_u32(bad0, bad1);

    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` guarantees 4 elements are readable.
        unsafe {
            let b = vreinterpretq_u32_f32(vld1q_f32(ptr.add(i)));
            bad0 = vorrq_u32(bad0, vceqq_u32(vandq_u32(b, exp_mask), exp_mask));
        }
        i += 4;
    }

    if vmaxvq_u32(bad0) != 0 {
        return false;
    }

    while i < n {
        if !values[i].is_finite() {
            return false;
        }
        i += 1;
    }

    true
}

/// Exact NaN-ignoring, signed-zero-ordered `min_max` on NEON (`f64`).
pub(crate) fn min_max_f64(values: &[f64]) -> Option<(f64, f64)> {
    if values.is_empty() {
        return None;
    }

    #[cfg(target_feature = "neon")]
    {
        // SAFETY: `neon` target feature is enabled and `values` is non-empty.
        Some(unsafe { min_max_f64_neon(values) })
    }
    #[cfg(not(target_feature = "neon"))]
    {
        broomstick_simd::min_max(values)
    }
}

#[cfg(target_feature = "neon")]
#[target_feature(enable = "neon")]
unsafe fn min_max_f64_neon(values: &[f64]) -> (f64, f64) {
    let n = values.len();
    let ptr = values.as_ptr();
    let mut vmin0 = vdupq_n_f64(f64::INFINITY);
    let mut vmax0 = vdupq_n_f64(f64::NEG_INFINITY);
    let mut vmin1 = vmin0;
    let mut vmax1 = vmax0;
    let mut vmin2 = vmin0;
    let mut vmax2 = vmax0;
    let mut vmin3 = vmin0;
    let mut vmax3 = vmax0;
    let mut i = 0usize;

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 elements are readable.
        unsafe {
            let v0 = vld1q_f64(ptr.add(i));
            let v1 = vld1q_f64(ptr.add(i + 2));
            let v2 = vld1q_f64(ptr.add(i + 4));
            let v3 = vld1q_f64(ptr.add(i + 6));
            vmin0 = vminnmq_f64(v0, vmin0);
            vmax0 = vmaxnmq_f64(v0, vmax0);
            vmin1 = vminnmq_f64(v1, vmin1);
            vmax1 = vmaxnmq_f64(v1, vmax1);
            vmin2 = vminnmq_f64(v2, vmin2);
            vmax2 = vmaxnmq_f64(v2, vmax2);
            vmin3 = vminnmq_f64(v3, vmin3);
            vmax3 = vmaxnmq_f64(v3, vmax3);
        }
        i += 8;
    }

    vmin0 = vminnmq_f64(vminnmq_f64(vmin0, vmin1), vminnmq_f64(vmin2, vmin3));
    vmax0 = vmaxnmq_f64(vmaxnmq_f64(vmax0, vmax1), vmaxnmq_f64(vmax2, vmax3));

    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` guarantees 2 elements are readable.
        unsafe {
            let v = vld1q_f64(ptr.add(i));
            vmin0 = vminnmq_f64(v, vmin0);
            vmax0 = vmaxnmq_f64(v, vmax0);
        }
        i += 2;
    }

    let mut lo = scalar_min_f64(vgetq_lane_f64::<0>(vmin0), vgetq_lane_f64::<1>(vmin0));
    let mut hi = scalar_max_f64(vgetq_lane_f64::<0>(vmax0), vgetq_lane_f64::<1>(vmax0));

    if i < n {
        let v = values[i];
        if !v.is_nan() {
            lo = scalar_min_f64(lo, v);
            hi = scalar_max_f64(hi, v);
        }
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

/// Exact NaN-ignoring, signed-zero-ordered `min_max` on NEON (`f32`).
pub(crate) fn min_max_f32(values: &[f32]) -> Option<(f32, f32)> {
    if values.is_empty() {
        return None;
    }

    #[cfg(target_feature = "neon")]
    {
        // SAFETY: `neon` target feature is enabled and `values` is non-empty.
        Some(unsafe { min_max_f32_neon(values) })
    }
    #[cfg(not(target_feature = "neon"))]
    {
        broomstick_simd::min_max(values)
    }
}

#[cfg(target_feature = "neon")]
#[target_feature(enable = "neon")]
unsafe fn min_max_f32_neon(values: &[f32]) -> (f32, f32) {
    let n = values.len();
    let ptr = values.as_ptr();
    let mut vmin0 = vdupq_n_f32(f32::INFINITY);
    let mut vmax0 = vdupq_n_f32(f32::NEG_INFINITY);
    let mut vmin1 = vmin0;
    let mut vmax1 = vmax0;
    let mut i = 0usize;

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 elements are readable.
        unsafe {
            let v0 = vld1q_f32(ptr.add(i));
            let v1 = vld1q_f32(ptr.add(i + 4));
            vmin0 = vminnmq_f32(v0, vmin0);
            vmax0 = vmaxnmq_f32(v0, vmax0);
            vmin1 = vminnmq_f32(v1, vmin1);
            vmax1 = vmaxnmq_f32(v1, vmax1);
        }
        i += 8;
    }

    vmin0 = vminnmq_f32(vmin0, vmin1);
    vmax0 = vmaxnmq_f32(vmax0, vmax1);

    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` guarantees 4 elements are readable.
        unsafe {
            let v = vld1q_f32(ptr.add(i));
            vmin0 = vminnmq_f32(v, vmin0);
            vmax0 = vmaxnmq_f32(v, vmax0);
        }
        i += 4;
    }

    let mut min_lanes = [0.0_f32; 4];
    let mut max_lanes = [0.0_f32; 4];
    // SAFETY: stack arrays hold 4 `f32` lanes.
    unsafe {
        vst1q_f32(min_lanes.as_mut_ptr(), vmin0);
        vst1q_f32(max_lanes.as_mut_ptr(), vmax0);
    }

    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;

    for lane in 0..4 {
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

/// Exact NaN-ignoring `max_abs` (`L∞` norm) on NEON (`f64`).
pub(crate) fn max_abs_f64(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }

    #[cfg(target_feature = "neon")]
    {
        // SAFETY: `neon` target feature is enabled and `values` is non-empty.
        Some(unsafe { max_abs_f64_neon(values) })
    }
    #[cfg(not(target_feature = "neon"))]
    {
        broomstick_simd::max_abs(values)
    }
}

#[cfg(target_feature = "neon")]
#[target_feature(enable = "neon")]
unsafe fn max_abs_f64_neon(values: &[f64]) -> f64 {
    let n = values.len();
    let ptr = values.as_ptr();
    let mut vmax0 = vdupq_n_f64(-1.0);
    let mut vmax1 = vmax0;
    let mut vmax2 = vmax0;
    let mut vmax3 = vmax0;
    let mut i = 0usize;

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 elements are readable.
        unsafe {
            vmax0 = vmaxnmq_f64(vabsq_f64(vld1q_f64(ptr.add(i))), vmax0);
            vmax1 = vmaxnmq_f64(vabsq_f64(vld1q_f64(ptr.add(i + 2))), vmax1);
            vmax2 = vmaxnmq_f64(vabsq_f64(vld1q_f64(ptr.add(i + 4))), vmax2);
            vmax3 = vmaxnmq_f64(vabsq_f64(vld1q_f64(ptr.add(i + 6))), vmax3);
        }
        i += 8;
    }

    vmax0 = vmaxnmq_f64(vmaxnmq_f64(vmax0, vmax1), vmaxnmq_f64(vmax2, vmax3));

    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` guarantees 2 elements are readable.
        unsafe {
            vmax0 = vmaxnmq_f64(vabsq_f64(vld1q_f64(ptr.add(i))), vmax0);
        }
        i += 2;
    }

    let mut best = Float::max(vgetq_lane_f64::<0>(vmax0), vgetq_lane_f64::<1>(vmax0));

    if i < n {
        let v = values[i];
        if !v.is_nan() {
            best = Float::max(best, Magnitude::abs(v));
        }
    }

    if best < 0.0 { f64::NAN } else { best }
}

/// Strictly-increasing + finite-span axis validation on NEON (`f64`).
pub(crate) fn is_strictly_increasing_finite_f64(axis: &[f64]) -> bool {
    let n = axis.len();

    if n < 2 {
        return false;
    }

    let first = axis[0];
    let last = axis[n - 1];

    if !first.is_finite() || !last.is_finite() || !(last - first).is_finite() {
        return false;
    }

    #[cfg(target_feature = "neon")]
    {
        // SAFETY: `neon` target feature is enabled and `n >= 2`.
        unsafe { is_strictly_increasing_f64_neon(axis) }
    }
    #[cfg(not(target_feature = "neon"))]
    {
        axis.windows(2).all(|w| w[0] < w[1])
    }
}

#[cfg(target_feature = "neon")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn is_strictly_increasing_f64_neon(axis: &[f64]) -> bool {
    let n = axis.len();
    let ptr = axis.as_ptr();
    let mut all_lt = vdupq_n_u64(u64::MAX);
    let mut i = 0usize;

    while i + 5 <= n {
        // SAFETY: `i + 5 <= n` guarantees `ptr[i..i+5]` is readable.
        unsafe {
            let a0 = vld1q_f64(ptr.add(i));
            let b0 = vld1q_f64(ptr.add(i + 1));
            let a1 = vld1q_f64(ptr.add(i + 2));
            let b1 = vld1q_f64(ptr.add(i + 3));
            all_lt = vandq_u64(all_lt, vcltq_f64(a0, b0));
            all_lt = vandq_u64(all_lt, vcltq_f64(a1, b1));
        }
        i += 4;
    }

    if (vgetq_lane_u64::<0>(all_lt) & vgetq_lane_u64::<1>(all_lt)) != u64::MAX {
        return false;
    }

    while i + 1 < n {
        if !matches!(
            axis[i].partial_cmp(&axis[i + 1]),
            Some(core::cmp::Ordering::Less)
        ) {
            return false;
        }
        i += 1;
    }

    true
}

// ---------------------------------------------------------------------------
// argmin_argmax & min/max LOD bucket decimation on NEON
// ---------------------------------------------------------------------------

/// Two-stage NEON `(argmin, argmax)` preserving earliest-index tie-breaking and
/// scalar NaN parity (`f64`).
pub(crate) fn argmin_argmax_f64(values: &[f64]) -> Option<(usize, usize)> {
    if values.is_empty() {
        return None;
    }

    #[cfg(target_feature = "neon")]
    {
        // SAFETY: `neon` target feature is enabled and `values` is non-empty.
        Some(unsafe { argmin_argmax_f64_neon(values) })
    }
    #[cfg(not(target_feature = "neon"))]
    {
        Some(argmin_argmax_f64_scalar(values))
    }
}

#[cfg(target_feature = "neon")]
#[target_feature(enable = "neon")]
unsafe fn argmin_argmax_f64_neon(values: &[f64]) -> (usize, usize) {
    let n = values.len();

    if n < 8 {
        return argmin_argmax_f64_scalar(values);
    }

    let ptr = values.as_ptr();
    // SAFETY: `n >= 8` guarantees elements `0..2` are readable.
    let v_init = unsafe { vld1q_f64(ptr) };
    let mut vmin0 = v_init;
    let mut vmax0 = v_init;
    let mut vmin1 = v_init;
    let mut vmax1 = v_init;
    let mut vmin2 = v_init;
    let mut vmax2 = v_init;
    let mut vmin3 = v_init;
    let mut vmax3 = v_init;
    let mut i = 2usize;

    // Stage 1: 4x-unrolled NaN-propagating `vminq_f64` / `vmaxq_f64`.
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 elements are readable.
        unsafe {
            let x0 = vld1q_f64(ptr.add(i));
            let x1 = vld1q_f64(ptr.add(i + 2));
            let x2 = vld1q_f64(ptr.add(i + 4));
            let x3 = vld1q_f64(ptr.add(i + 6));
            vmin0 = vminq_f64(vmin0, x0);
            vmax0 = vmaxq_f64(vmax0, x0);
            vmin1 = vminq_f64(vmin1, x1);
            vmax1 = vmaxq_f64(vmax1, x1);
            vmin2 = vminq_f64(vmin2, x2);
            vmax2 = vmaxq_f64(vmax2, x2);
            vmin3 = vminq_f64(vmin3, x3);
            vmax3 = vmaxq_f64(vmax3, x3);
        }
        i += 8;
    }

    vmin0 = vminq_f64(vminq_f64(vmin0, vmin1), vminq_f64(vmin2, vmin3));
    vmax0 = vmaxq_f64(vmaxq_f64(vmax0, vmax1), vmaxq_f64(vmax2, vmax3));

    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` guarantees 2 elements are readable.
        unsafe {
            let x = vld1q_f64(ptr.add(i));
            vmin0 = vminq_f64(vmin0, x);
            vmax0 = vmaxq_f64(vmax0, x);
        }
        i += 2;
    }

    if i < n {
        // Overlapping tail load `n - 2..n` avoids scalar tail branch in Stage 1.
        // SAFETY: `n >= 8` guarantees `ptr[n - 2..n]` is readable.
        let tail = unsafe { vld1q_f64(ptr.add(n - 2)) };
        vmin0 = vminq_f64(vmin0, tail);
        vmax0 = vmaxq_f64(vmax0, tail);
    }

    let min0 = vgetq_lane_f64::<0>(vmin0);
    let min1 = vgetq_lane_f64::<1>(vmin0);
    let max0 = vgetq_lane_f64::<0>(vmax0);
    let max1 = vgetq_lane_f64::<1>(vmax0);

    if min0.is_nan() || min1.is_nan() || max0.is_nan() || max1.is_nan() {
        return argmin_argmax_f64_scalar(values);
    }

    let min_s = if min0 < min1 { min0 } else { min1 };
    let max_s = if max0 > max1 { max0 } else { max1 };

    // Stage 2: find earliest index matching `min_s` and `max_s` with early exit.
    let vmin_b = vdupq_n_f64(min_s);
    let vmax_b = vdupq_n_f64(max_s);
    let mut min_idx = usize::MAX;
    let mut max_idx = usize::MAX;
    let mut j = 0usize;

    while j + 2 <= n {
        // SAFETY: `j + 2 <= n` guarantees 2 elements are readable.
        let x = unsafe { vld1q_f64(ptr.add(j)) };

        if min_idx == usize::MAX {
            let km = vceqq_f64(x, vmin_b);
            if vgetq_lane_u64::<0>(km) != 0 {
                min_idx = j;
            } else if vgetq_lane_u64::<1>(km) != 0 {
                min_idx = j + 1;
            }
        }

        if max_idx == usize::MAX {
            let kx = vceqq_f64(x, vmax_b);
            if vgetq_lane_u64::<0>(kx) != 0 {
                max_idx = j;
            } else if vgetq_lane_u64::<1>(kx) != 0 {
                max_idx = j + 1;
            }
        }

        if min_idx != usize::MAX && max_idx != usize::MAX {
            return (min_idx, max_idx);
        }

        j += 2;
    }

    if j < n {
        if min_idx == usize::MAX && values[j] == min_s {
            min_idx = j;
        }
        if max_idx == usize::MAX && values[j] == max_s {
            max_idx = j;
        }
    }

    if min_idx != usize::MAX && max_idx != usize::MAX {
        (min_idx, max_idx)
    } else {
        argmin_argmax_f64_scalar(values)
    }
}

pub(crate) fn argmin_argmax_f32(values: &[f32]) -> Option<(usize, usize)> {
    if values.is_empty() {
        return None;
    }

    #[cfg(target_feature = "neon")]
    {
        // SAFETY: `neon` target feature is enabled and `values` is non-empty.
        Some(unsafe { argmin_argmax_f32_neon(values) })
    }
    #[cfg(not(target_feature = "neon"))]
    {
        Some(argmin_argmax_f32_scalar(values))
    }
}

#[cfg(target_feature = "neon")]
#[target_feature(enable = "neon")]
unsafe fn argmin_argmax_f32_neon(values: &[f32]) -> (usize, usize) {
    let n = values.len();

    if n < 16 {
        return argmin_argmax_f32_scalar(values);
    }

    let ptr = values.as_ptr();
    // SAFETY: `n >= 16` guarantees elements `0..4` are readable.
    let v_init = unsafe { vld1q_f32(ptr) };
    let mut vmin0 = v_init;
    let mut vmax0 = v_init;
    let mut vmin1 = v_init;
    let mut vmax1 = v_init;
    let mut i = 4usize;

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 elements are readable.
        unsafe {
            let x0 = vld1q_f32(ptr.add(i));
            let x1 = vld1q_f32(ptr.add(i + 4));
            vmin0 = vminq_f32(vmin0, x0);
            vmax0 = vmaxq_f32(vmax0, x0);
            vmin1 = vminq_f32(vmin1, x1);
            vmax1 = vmaxq_f32(vmax1, x1);
        }
        i += 8;
    }

    vmin0 = vminq_f32(vmin0, vmin1);
    vmax0 = vmaxq_f32(vmax0, vmax1);

    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` guarantees 4 elements are readable.
        unsafe {
            let x = vld1q_f32(ptr.add(i));
            vmin0 = vminq_f32(vmin0, x);
            vmax0 = vmaxq_f32(vmax0, x);
        }
        i += 4;
    }

    if i < n {
        // SAFETY: `n >= 16` guarantees `ptr[n - 4..n]` is readable.
        let tail = unsafe { vld1q_f32(ptr.add(n - 4)) };
        vmin0 = vminq_f32(vmin0, tail);
        vmax0 = vmaxq_f32(vmax0, tail);
    }

    let min_s = vminvq_f32(vmin0);
    let max_s = vmaxvq_f32(vmax0);

    if min_s.is_nan() || max_s.is_nan() {
        return argmin_argmax_f32_scalar(values);
    }

    let vmin_b = vdupq_n_f32(min_s);
    let vmax_b = vdupq_n_f32(max_s);
    let mut min_idx = usize::MAX;
    let mut max_idx = usize::MAX;
    let mut j = 0usize;

    while j + 4 <= n {
        // SAFETY: `j + 4 <= n` guarantees 4 elements are readable.
        let x = unsafe { vld1q_f32(ptr.add(j)) };

        if min_idx == usize::MAX {
            let km = vceqq_f32(x, vmin_b);
            if vmaxvq_u32(km) != 0 {
                for lane in 0..4 {
                    if values[j + lane] == min_s {
                        min_idx = j + lane;
                        break;
                    }
                }
            }
        }

        if max_idx == usize::MAX {
            let kx = vceqq_f32(x, vmax_b);
            if vmaxvq_u32(kx) != 0 {
                for lane in 0..4 {
                    if values[j + lane] == max_s {
                        max_idx = j + lane;
                        break;
                    }
                }
            }
        }

        if min_idx != usize::MAX && max_idx != usize::MAX {
            return (min_idx, max_idx);
        }

        j += 4;
    }

    while j < n {
        if min_idx == usize::MAX && values[j] == min_s {
            min_idx = j;
        }
        if max_idx == usize::MAX && values[j] == max_s {
            max_idx = j;
        }
        j += 1;
    }

    if min_idx != usize::MAX && max_idx != usize::MAX {
        (min_idx, max_idx)
    } else {
        argmin_argmax_f32_scalar(values)
    }
}

pub(crate) fn argmin_argmax_ranges_f64(
    values: &[f64],
    ranges: &[(usize, usize)],
    out: &mut [(usize, usize)],
) {
    debug_assert_eq!(ranges.len(), out.len());

    for (&(start, end), dst) in ranges.iter().zip(out) {
        let (mi, ma) = argmin_argmax_f64(&values[start..end]).unwrap_or((0, 0));
        *dst = (start + mi, start + ma);
    }
}

pub(crate) fn argmin_argmax_ranges_f32(
    values: &[f32],
    ranges: &[(usize, usize)],
    out: &mut [(usize, usize)],
) {
    debug_assert_eq!(ranges.len(), out.len());

    for (&(start, end), dst) in ranges.iter().zip(out) {
        let (mi, ma) = argmin_argmax_f32(&values[start..end]).unwrap_or((0, 0));
        *dst = (start + mi, start + ma);
    }
}

pub(crate) fn argmin_argmax_chunks_f64(
    values: &[f64],
    chunk_size: usize,
    base_offset: usize,
    out: &mut [(usize, usize)],
) {
    for (c, dst) in out.iter_mut().enumerate() {
        let start = c * chunk_size;
        let end = (start + chunk_size).min(values.len());
        let (mi, ma) = argmin_argmax_f64(&values[start..end]).unwrap_or((0, 0));
        *dst = (base_offset + start + mi, base_offset + start + ma);
    }
}

pub(crate) fn argmin_argmax_chunks_f32(
    values: &[f32],
    chunk_size: usize,
    base_offset: usize,
    out: &mut [(usize, usize)],
) {
    for (c, dst) in out.iter_mut().enumerate() {
        let start = c * chunk_size;
        let end = (start + chunk_size).min(values.len());
        let (mi, ma) = argmin_argmax_f32(&values[start..end]).unwrap_or((0, 0));
        *dst = (base_offset + start + mi, base_offset + start + ma);
    }
}

pub(crate) fn argmin_argmax_chunks_f64_checked(
    values: &[f64],
    chunk_size: usize,
    base_offset: usize,
    out: &mut [(usize, usize)],
) -> bool {
    if !all_finite_f64(values) {
        return false;
    }

    argmin_argmax_chunks_f64(values, chunk_size, base_offset, out);
    true
}

pub(crate) fn argmin_argmax_chunks_f32_checked(
    values: &[f32],
    chunk_size: usize,
    base_offset: usize,
    out: &mut [(usize, usize)],
) -> bool {
    if !all_finite_f32(values) {
        return false;
    }

    argmin_argmax_chunks_f32(values, chunk_size, base_offset, out);
    true
}

/// Zero-allocation Bresenham-bucketed min/max LOD decimation over `(xs, ys)` slices
/// using NEON `argmin_argmax_f64`. Returns the exact number of `(x, y)` pairs written.
pub(crate) fn decimate_minmax_lod_f64(
    xs: &[f64],
    ys: &[f64],
    buckets: usize,
    out_x: &mut [f64],
    out_y: &mut [f64],
) -> usize {
    let n = xs.len();

    if n <= buckets.saturating_mul(2) {
        out_x[..n].copy_from_slice(xs);
        out_y[..n].copy_from_slice(ys);

        return n;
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
        let (rel_min, rel_max) = argmin_argmax_f64(&ys[start..end]).unwrap_or((0, 0));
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

    written
}
