//! Exact IEEE-754 `min_max` and `max_abs` SIMD reductions with NaN ignoring and signed-zero ordering.

use core::arch::x86_64::*;

use thaum::Magnitude;

use super::classify::{has_fpclass_f32_avx512dq, has_fpclass_f64_avx512dq};
use super::{
    F32_ABS_MASK, F64_ABS_MASK, FPCLASS_NEG_ZERO, FPCLASS_POS_ZERO, has_avx2, has_avx512_dq_vl,
    has_avx512f, scalar_max_f32, scalar_max_f64, scalar_min_f32, scalar_min_f64,
};

/// Horizontal minimum and maximum of an 8-lane `f64` AVX-512F register (finite inputs).
#[target_feature(enable = "avx512f")]
#[inline]
pub(super) unsafe fn hminmax_8_f64_avx512(vmin_vec: __m512d, vmax_vec: __m512d) -> (f64, f64) {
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
pub(super) unsafe fn hminmax_16_f32_avx512(vmin_vec: __m512, vmax_vec: __m512) -> (f32, f32) {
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

// ---------------------------------------------------------------------------
// min_max & max_abs (exact NaN ignoring + signed-zero ordering)
// ---------------------------------------------------------------------------

#[target_feature(enable = "avx512f")]
#[inline]
pub(super) unsafe fn hmax_8_f64_avx512(v: __m512d) -> f64 {
    let m4 = _mm256_max_pd(_mm512_castpd512_pd256(v), _mm512_extractf64x4_pd(v, 1));
    let m2 = _mm_max_pd(_mm256_castpd256_pd128(m4), _mm256_extractf128_pd(m4, 1));
    _mm_cvtsd_f64(_mm_max_sd(m2, _mm_unpackhi_pd(m2, m2)))
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn hmax_16_f32_avx512(v: __m512) -> f32 {
    let hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v), 1));
    let m8 = _mm256_max_ps(_mm512_castps512_ps256(v), hi);
    let m4 = _mm_max_ps(_mm256_castps256_ps128(m8), _mm256_extractf128_ps(m8, 1));
    let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    _mm_cvtss_f32(_mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1)))
}

pub(crate) fn min_max_f64(values: &[f64]) -> Option<(f64, f64)> {
    if values.is_empty() {
        return None;
    }
    if has_avx512_dq_vl() {
        // SAFETY: `has_avx512_dq_vl()` verified AVX-512F + DQ + VL and `values` is non-empty.
        Some(unsafe { min_max_f64_avx512dq(values) })
    } else if has_avx512f() {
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
    if has_avx512_dq_vl() {
        // SAFETY: `has_avx512_dq_vl()` verified AVX-512F + DQ + VL and `values` is non-empty.
        Some(unsafe { min_max_f32_avx512dq(values) })
    } else if has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F support and `values` is non-empty.
        Some(unsafe { min_max_f32_avx512(values) })
    } else if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support and `values` is non-empty.
        Some(unsafe { min_max_f32_avx2(values) })
    } else {
        broomstick_simd::min_max(values)
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn min_max_f64_avx512dq(values: &[f64]) -> (f64, f64) {
    let n = values.len();
    let ptr = values.as_ptr();
    let mut vmin0 = _mm512_set1_pd(f64::INFINITY);
    let mut vmax0 = _mm512_set1_pd(f64::NEG_INFINITY);
    let mut i = 0usize;

    if n >= 32 {
        let mut vmin1 = vmin0;
        let mut vmax1 = vmax0;
        let mut vmin2 = vmin0;
        let mut vmax2 = vmax0;
        let mut vmin3 = vmin0;
        let mut vmax3 = vmax0;

        while i + 32 <= n {
            // SAFETY: `i + 32 <= n` guarantees 32 elements are in-bounds.
            // Putting the loaded vector first makes x86 `vminpd`/`vmaxpd` return the non-NaN
            // accumulator whenever an input lane is `NaN`.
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
    }

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 elements are in-bounds.
        unsafe {
            let v = _mm512_loadu_pd(ptr.add(i));
            vmin0 = _mm512_min_pd(v, vmin0);
            vmax0 = _mm512_max_pd(v, vmax0);
        }
        i += 8;
    }

    let rem = n - i;
    if rem > 0 {
        let k = ((1u16 << rem) - 1) as __mmask8;
        // SAFETY: zero-masked load reads only `i..n`; merge-masked min/max preserves inactive lanes.
        unsafe {
            let v = _mm512_maskz_loadu_pd(k, ptr.add(i));
            vmin0 = _mm512_mask_min_pd(vmin0, k, v, vmin0);
            vmax0 = _mm512_mask_max_pd(vmax0, k, v, vmax0);
        }
    }

    // SAFETY: `vmin0`/`vmax0` never contain `NaN`, so in-register horizontal min/max is exact.
    let (mut lo, mut hi) = unsafe { hminmax_8_f64_avx512(vmin0, vmax0) };
    if lo > hi {
        return (f64::NAN, f64::NAN);
    }

    // Exact signed-zero tie-break (`-0.0 < +0.0`) using 1-instruction `vfpclasspd`.
    if lo == 0.0 && lo.is_sign_positive() {
        // SAFETY: AVX-512F + DQ + VL enabled in this function.
        if unsafe { has_fpclass_f64_avx512dq::<FPCLASS_NEG_ZERO>(values) } {
            lo = -0.0;
        }
    }
    if hi == 0.0 && hi.is_sign_negative() {
        // SAFETY: AVX-512F + DQ + VL enabled in this function.
        if unsafe { has_fpclass_f64_avx512dq::<FPCLASS_POS_ZERO>(values) } {
            hi = 0.0;
        }
    }

    (lo, hi)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn min_max_f32_avx512dq(values: &[f32]) -> (f32, f32) {
    let n = values.len();
    let ptr = values.as_ptr();
    let mut vmin0 = _mm512_set1_ps(f32::INFINITY);
    let mut vmax0 = _mm512_set1_ps(f32::NEG_INFINITY);
    let mut i = 0usize;

    if n >= 64 {
        let mut vmin1 = vmin0;
        let mut vmax1 = vmax0;
        let mut vmin2 = vmin0;
        let mut vmax2 = vmax0;
        let mut vmin3 = vmin0;
        let mut vmax3 = vmax0;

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
    }

    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` guarantees 16 elements are in-bounds.
        unsafe {
            let v = _mm512_loadu_ps(ptr.add(i));
            vmin0 = _mm512_min_ps(v, vmin0);
            vmax0 = _mm512_max_ps(v, vmax0);
        }
        i += 16;
    }

    let rem = n - i;
    if rem > 0 {
        let k = ((1u32 << rem) - 1) as __mmask16;
        // SAFETY: zero-masked load reads only `i..n`; merge-masked min/max preserves inactive lanes.
        unsafe {
            let v = _mm512_maskz_loadu_ps(k, ptr.add(i));
            vmin0 = _mm512_mask_min_ps(vmin0, k, v, vmin0);
            vmax0 = _mm512_mask_max_ps(vmax0, k, v, vmax0);
        }
    }

    // SAFETY: `vmin0`/`vmax0` never contain `NaN`, so in-register horizontal min/max is exact.
    let (mut lo, mut hi) = unsafe { hminmax_16_f32_avx512(vmin0, vmax0) };
    if lo > hi {
        return (f32::NAN, f32::NAN);
    }

    if lo == 0.0 && lo.is_sign_positive() {
        // SAFETY: AVX-512F + DQ + VL enabled in this function.
        if unsafe { has_fpclass_f32_avx512dq::<FPCLASS_NEG_ZERO>(values) } {
            lo = -0.0;
        }
    }
    if hi == 0.0 && hi.is_sign_negative() {
        // SAFETY: AVX-512F + DQ + VL enabled in this function.
        if unsafe { has_fpclass_f32_avx512dq::<FPCLASS_POS_ZERO>(values) } {
            hi = 0.0;
        }
    }

    (lo, hi)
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
pub(super) unsafe fn min_max_f64_avx512(values: &[f64]) -> (f64, f64) {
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
pub(super) unsafe fn min_max_f32_avx512(values: &[f32]) -> (f32, f32) {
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
pub(super) unsafe fn min_max_f64_avx2(values: &[f64]) -> (f64, f64) {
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
pub(super) unsafe fn min_max_f32_avx2(values: &[f32]) -> (f32, f32) {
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
    if has_avx512_dq_vl() {
        // SAFETY: `has_avx512_dq_vl()` verified AVX-512F + DQ + VL and `values` is non-empty.
        Some(unsafe { max_abs_f64_avx512dq(values) })
    } else if has_avx512f() {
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
    if has_avx512_dq_vl() {
        // SAFETY: `has_avx512_dq_vl()` verified AVX-512F + DQ + VL and `values` is non-empty.
        Some(unsafe { max_abs_f32_avx512dq(values) })
    } else if has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F support and `values` is non-empty.
        Some(unsafe { max_abs_f32_avx512(values) })
    } else if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support and `values` is non-empty.
        Some(unsafe { max_abs_f32_avx2(values) })
    } else {
        broomstick_simd::max_abs(values)
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn max_abs_f64_avx512dq(values: &[f64]) -> f64 {
    let n = values.len();
    let ptr = values.as_ptr();
    let abs_mask = _mm512_castsi512_pd(_mm512_set1_epi64(F64_ABS_MASK));
    let mut vmax0 = _mm512_set1_pd(-1.0);
    let mut i = 0usize;

    if n >= 32 {
        let mut vmax1 = vmax0;
        let mut vmax2 = vmax0;
        let mut vmax3 = vmax0;

        while i + 32 <= n {
            // SAFETY: `i + 32 <= n` guarantees 32 elements are in-bounds.
            unsafe {
                let a0 = _mm512_and_pd(_mm512_loadu_pd(ptr.add(i)), abs_mask);
                let a1 = _mm512_and_pd(_mm512_loadu_pd(ptr.add(i + 8)), abs_mask);
                let a2 = _mm512_and_pd(_mm512_loadu_pd(ptr.add(i + 16)), abs_mask);
                let a3 = _mm512_and_pd(_mm512_loadu_pd(ptr.add(i + 24)), abs_mask);
                vmax0 = _mm512_max_pd(a0, vmax0);
                vmax1 = _mm512_max_pd(a1, vmax1);
                vmax2 = _mm512_max_pd(a2, vmax2);
                vmax3 = _mm512_max_pd(a3, vmax3);
            }
            i += 32;
        }

        vmax0 = _mm512_max_pd(_mm512_max_pd(vmax0, vmax1), _mm512_max_pd(vmax2, vmax3));
    }

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 elements are in-bounds.
        unsafe {
            let a = _mm512_and_pd(_mm512_loadu_pd(ptr.add(i)), abs_mask);
            vmax0 = _mm512_max_pd(a, vmax0);
        }
        i += 8;
    }

    let rem = n - i;
    if rem > 0 {
        let k = ((1u16 << rem) - 1) as __mmask8;
        // SAFETY: zero-masked load reads only `i..n`; merge-masked max preserves `-1.0` on inactive lanes.
        unsafe {
            let a = _mm512_and_pd(_mm512_maskz_loadu_pd(k, ptr.add(i)), abs_mask);
            vmax0 = _mm512_mask_max_pd(vmax0, k, a, vmax0);
        }
    }

    // SAFETY: `vmax0` never contains `NaN` (`-1.0` sentinel is non-NaN second operand).
    let best = unsafe { hmax_8_f64_avx512(vmax0) };
    if best < 0.0 { f64::NAN } else { best }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn max_abs_f32_avx512dq(values: &[f32]) -> f32 {
    let n = values.len();
    let ptr = values.as_ptr();
    let abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(F32_ABS_MASK));
    let mut vmax0 = _mm512_set1_ps(-1.0);
    let mut i = 0usize;

    if n >= 64 {
        let mut vmax1 = vmax0;
        let mut vmax2 = vmax0;
        let mut vmax3 = vmax0;

        while i + 64 <= n {
            // SAFETY: `i + 64 <= n` guarantees 64 elements are in-bounds.
            unsafe {
                let a0 = _mm512_and_ps(_mm512_loadu_ps(ptr.add(i)), abs_mask);
                let a1 = _mm512_and_ps(_mm512_loadu_ps(ptr.add(i + 16)), abs_mask);
                let a2 = _mm512_and_ps(_mm512_loadu_ps(ptr.add(i + 32)), abs_mask);
                let a3 = _mm512_and_ps(_mm512_loadu_ps(ptr.add(i + 48)), abs_mask);
                vmax0 = _mm512_max_ps(a0, vmax0);
                vmax1 = _mm512_max_ps(a1, vmax1);
                vmax2 = _mm512_max_ps(a2, vmax2);
                vmax3 = _mm512_max_ps(a3, vmax3);
            }
            i += 64;
        }

        vmax0 = _mm512_max_ps(_mm512_max_ps(vmax0, vmax1), _mm512_max_ps(vmax2, vmax3));
    }

    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` guarantees 16 elements are in-bounds.
        unsafe {
            let a = _mm512_and_ps(_mm512_loadu_ps(ptr.add(i)), abs_mask);
            vmax0 = _mm512_max_ps(a, vmax0);
        }
        i += 16;
    }

    let rem = n - i;
    if rem > 0 {
        let k = ((1u32 << rem) - 1) as __mmask16;
        // SAFETY: zero-masked load reads only `i..n`; merge-masked max preserves `-1.0` on inactive lanes.
        unsafe {
            let a = _mm512_and_ps(_mm512_maskz_loadu_ps(k, ptr.add(i)), abs_mask);
            vmax0 = _mm512_mask_max_ps(vmax0, k, a, vmax0);
        }
    }

    // SAFETY: `vmax0` never contains `NaN`.
    let best = unsafe { hmax_16_f32_avx512(vmax0) };
    if best < 0.0 { f32::NAN } else { best }
}

#[target_feature(enable = "avx512f")]
pub(super) unsafe fn max_abs_f64_avx512(values: &[f64]) -> f64 {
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
pub(super) unsafe fn max_abs_f32_avx512(values: &[f32]) -> f32 {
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
pub(super) unsafe fn max_abs_f64_avx2(values: &[f64]) -> f64 {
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
pub(super) unsafe fn max_abs_f32_avx2(values: &[f32]) -> f32 {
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
