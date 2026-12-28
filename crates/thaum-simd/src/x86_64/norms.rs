//! Compensated `L1` (`sum_abs`) and overflow/underflow-safe `L2` (`norm_l2`) SIMD norms.

use core::arch::x86_64::*;

use thaum::Magnitude;

use super::extrema::hmax_8_f64_avx512;
use super::{
    F32_ABS_MASK, F64_ABS_MASK, F64_NORM_HI_SAFE, F64_NORM_LO_SAFE, FPCLASS_NON_FINITE,
    has_avx512_dq_vl, has_avx512f,
};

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

pub(super) fn sum_abs_f64_scalar(values: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for &x in values {
        neumaier_add_f64(&mut sum, &mut comp, Magnitude::abs(x));
    }
    sum + comp
}

pub(super) fn sum_abs_f32_scalar(values: &[f32]) -> f32 {
    let mut sum = 0.0_f32;
    let mut comp = 0.0_f32;
    for &x in values {
        neumaier_add_f32(&mut sum, &mut comp, Magnitude::abs(x));
    }
    sum + comp
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline]
unsafe fn neumaier_step_512_pd(sum: &mut __m512d, comp: &mut __m512d, x: __m512d) {
    let t = _mm512_add_pd(*sum, x);
    let m = _mm512_cmp_pd_mask(*sum, x, _CMP_GE_OQ);
    let hi = _mm512_mask_blend_pd(m, x, *sum);
    let lo = _mm512_mask_blend_pd(m, *sum, x);
    *comp = _mm512_add_pd(*comp, _mm512_add_pd(_mm512_sub_pd(hi, t), lo));
    *sum = t;
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline]
unsafe fn neumaier_merge_512_pd(
    s0: __m512d,
    c0: __m512d,
    s1: __m512d,
    c1: __m512d,
) -> (__m512d, __m512d) {
    let t = _mm512_add_pd(s0, s1);
    let m = _mm512_cmp_pd_mask(s0, s1, _CMP_GE_OQ);
    let hi = _mm512_mask_blend_pd(m, s1, s0);
    let lo = _mm512_mask_blend_pd(m, s0, s1);
    let c = _mm512_add_pd(
        _mm512_add_pd(c0, c1),
        _mm512_add_pd(_mm512_sub_pd(hi, t), lo),
    );
    (t, c)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline]
unsafe fn hsum_neumaier_512_pd(sum: __m512d, comp: __m512d) -> f64 {
    // 8 -> 4 lanes using AVX-512VL 256-bit masked ops.
    let s_lo4 = _mm512_castpd512_pd256(sum);
    let s_hi4 = _mm512_extractf64x4_pd(sum, 1);
    let c_lo4 = _mm512_castpd512_pd256(comp);
    let c_hi4 = _mm512_extractf64x4_pd(comp, 1);
    let t4 = _mm256_add_pd(s_lo4, s_hi4);
    let m4 = _mm256_cmp_pd_mask(s_lo4, s_hi4, _CMP_GE_OQ);
    let hi4 = _mm256_mask_blend_pd(m4, s_hi4, s_lo4);
    let lo4 = _mm256_mask_blend_pd(m4, s_lo4, s_hi4);
    let c4 = _mm256_add_pd(
        _mm256_add_pd(c_lo4, c_hi4),
        _mm256_add_pd(_mm256_sub_pd(hi4, t4), lo4),
    );

    // 4 -> 2 lanes using AVX-512VL 128-bit masked ops.
    let s_lo2 = _mm256_castpd256_pd128(t4);
    let s_hi2 = _mm256_extractf128_pd(t4, 1);
    let c_lo2 = _mm256_castpd256_pd128(c4);
    let c_hi2 = _mm256_extractf128_pd(c4, 1);
    let t2 = _mm_add_pd(s_lo2, s_hi2);
    let m2 = _mm_cmp_pd_mask(s_lo2, s_hi2, _CMP_GE_OQ);
    let hi2 = _mm_mask_blend_pd(m2, s_hi2, s_lo2);
    let lo2 = _mm_mask_blend_pd(m2, s_lo2, s_hi2);
    let c2 = _mm_add_pd(
        _mm_add_pd(c_lo2, c_hi2),
        _mm_add_pd(_mm_sub_pd(hi2, t2), lo2),
    );

    // 2 -> 1 scalar Neumaier combine.
    let mut total = _mm_cvtsd_f64(t2);
    let mut corr = _mm_cvtsd_f64(c2);
    let s_top = _mm_cvtsd_f64(_mm_unpackhi_pd(t2, t2));
    let c_top = _mm_cvtsd_f64(_mm_unpackhi_pd(c2, c2));
    neumaier_add_f64(&mut total, &mut corr, s_top);
    corr += c_top;
    total + corr
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline]
unsafe fn neumaier_step_512_ps(sum: &mut __m512, comp: &mut __m512, x: __m512) {
    let t = _mm512_add_ps(*sum, x);
    let m = _mm512_cmp_ps_mask(*sum, x, _CMP_GE_OQ);
    let hi = _mm512_mask_blend_ps(m, x, *sum);
    let lo = _mm512_mask_blend_ps(m, *sum, x);
    *comp = _mm512_add_ps(*comp, _mm512_add_ps(_mm512_sub_ps(hi, t), lo));
    *sum = t;
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline]
unsafe fn neumaier_merge_512_ps(
    s0: __m512,
    c0: __m512,
    s1: __m512,
    c1: __m512,
) -> (__m512, __m512) {
    let t = _mm512_add_ps(s0, s1);
    let m = _mm512_cmp_ps_mask(s0, s1, _CMP_GE_OQ);
    let hi = _mm512_mask_blend_ps(m, s1, s0);
    let lo = _mm512_mask_blend_ps(m, s0, s1);
    let c = _mm512_add_ps(
        _mm512_add_ps(c0, c1),
        _mm512_add_ps(_mm512_sub_ps(hi, t), lo),
    );
    (t, c)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline]
unsafe fn hsum_neumaier_512_ps(sum: __m512, comp: __m512) -> f32 {
    // 16 -> 8 lanes using AVX-512DQ `vextractf32x8` + AVX-512VL 256-bit masked ops.
    let s_lo8 = _mm512_castps512_ps256(sum);
    let s_hi8 = _mm512_extractf32x8_ps(sum, 1);
    let c_lo8 = _mm512_castps512_ps256(comp);
    let c_hi8 = _mm512_extractf32x8_ps(comp, 1);
    let t8 = _mm256_add_ps(s_lo8, s_hi8);
    let m8 = _mm256_cmp_ps_mask(s_lo8, s_hi8, _CMP_GE_OQ);
    let hi8 = _mm256_mask_blend_ps(m8, s_hi8, s_lo8);
    let lo8 = _mm256_mask_blend_ps(m8, s_lo8, s_hi8);
    let c8 = _mm256_add_ps(
        _mm256_add_ps(c_lo8, c_hi8),
        _mm256_add_ps(_mm256_sub_ps(hi8, t8), lo8),
    );

    // 8 -> 4 lanes using AVX-512VL 128-bit masked ops.
    let s_lo4 = _mm256_castps256_ps128(t8);
    let s_hi4 = _mm256_extractf128_ps(t8, 1);
    let c_lo4 = _mm256_castps256_ps128(c8);
    let c_hi4 = _mm256_extractf128_ps(c8, 1);
    let t4 = _mm_add_ps(s_lo4, s_hi4);
    let m4 = _mm_cmp_ps_mask(s_lo4, s_hi4, _CMP_GE_OQ);
    let hi4 = _mm_mask_blend_ps(m4, s_hi4, s_lo4);
    let lo4 = _mm_mask_blend_ps(m4, s_lo4, s_hi4);
    let c4 = _mm_add_ps(
        _mm_add_ps(c_lo4, c_hi4),
        _mm_add_ps(_mm_sub_ps(hi4, t4), lo4),
    );

    // 4 -> 2 lanes.
    let s_hi2 = _mm_movehl_ps(t4, t4);
    let c_hi2 = _mm_movehl_ps(c4, c4);
    let t2 = _mm_add_ps(t4, s_hi2);
    let m2 = _mm_cmp_ps_mask(t4, s_hi2, _CMP_GE_OQ);
    let hi2 = _mm_mask_blend_ps(m2, s_hi2, t4);
    let lo2 = _mm_mask_blend_ps(m2, t4, s_hi2);
    let c2 = _mm_add_ps(_mm_add_ps(c4, c_hi2), _mm_add_ps(_mm_sub_ps(hi2, t2), lo2));

    // 2 -> 1 scalar Neumaier combine.
    let mut total = _mm_cvtss_f32(t2);
    let mut corr = _mm_cvtss_f32(c2);
    let s_top = _mm_cvtss_f32(_mm_shuffle_ps(t2, t2, 1));
    let c_top = _mm_cvtss_f32(_mm_shuffle_ps(c2, c2, 1));
    neumaier_add_f32(&mut total, &mut corr, s_top);
    corr += c_top;
    total + corr
}

pub(crate) fn sum_abs_f64(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    if has_avx512_dq_vl() {
        // SAFETY: `has_avx512_dq_vl()` verified AVX-512F + DQ + VL support.
        unsafe { sum_abs_f64_avx512dq(values) }
    } else if has_avx512f() {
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
    if has_avx512_dq_vl() {
        // SAFETY: `has_avx512_dq_vl()` verified AVX-512F + DQ + VL support.
        unsafe { sum_abs_f32_avx512dq(values) }
    } else if has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F support.
        unsafe { sum_abs_f32_avx512(values) }
    } else {
        broomstick_simd::sum_abs(values)
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn sum_abs_f64_avx512dq(values: &[f64]) -> f64 {
    let n = values.len();
    let ptr = values.as_ptr();
    let abs_mask = _mm512_castsi512_pd(_mm512_set1_epi64(F64_ABS_MASK));
    let mut sum0 = _mm512_setzero_pd();
    let mut comp0 = _mm512_setzero_pd();
    let mut i = 0usize;

    if n >= 32 {
        let mut sum1 = _mm512_setzero_pd();
        let mut comp1 = _mm512_setzero_pd();
        let mut sum2 = _mm512_setzero_pd();
        let mut comp2 = _mm512_setzero_pd();
        let mut sum3 = _mm512_setzero_pd();
        let mut comp3 = _mm512_setzero_pd();

        while i + 32 <= n {
            // SAFETY: `i + 32 <= n` guarantees 32 elements are in-bounds.
            unsafe {
                let a0 = _mm512_and_pd(_mm512_loadu_pd(ptr.add(i)), abs_mask);
                let a1 = _mm512_and_pd(_mm512_loadu_pd(ptr.add(i + 8)), abs_mask);
                let a2 = _mm512_and_pd(_mm512_loadu_pd(ptr.add(i + 16)), abs_mask);
                let a3 = _mm512_and_pd(_mm512_loadu_pd(ptr.add(i + 24)), abs_mask);
                neumaier_step_512_pd(&mut sum0, &mut comp0, a0);
                neumaier_step_512_pd(&mut sum1, &mut comp1, a1);
                neumaier_step_512_pd(&mut sum2, &mut comp2, a2);
                neumaier_step_512_pd(&mut sum3, &mut comp3, a3);
            }
            i += 32;
        }

        let nf = _mm512_fpclass_pd_mask(sum0, FPCLASS_NON_FINITE)
            | _mm512_fpclass_pd_mask(sum1, FPCLASS_NON_FINITE)
            | _mm512_fpclass_pd_mask(sum2, FPCLASS_NON_FINITE)
            | _mm512_fpclass_pd_mask(sum3, FPCLASS_NON_FINITE);
        if nf != 0 {
            return sum_abs_f64_scalar(values);
        }

        // SAFETY: AVX-512F + DQ + VL enabled in this function.
        unsafe {
            let (s01, c01) = neumaier_merge_512_pd(sum0, comp0, sum1, comp1);
            let (s23, c23) = neumaier_merge_512_pd(sum2, comp2, sum3, comp3);
            let (s, c) = neumaier_merge_512_pd(s01, c01, s23, c23);
            sum0 = s;
            comp0 = c;
        }
    }

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 elements are in-bounds.
        unsafe {
            let a = _mm512_and_pd(_mm512_loadu_pd(ptr.add(i)), abs_mask);
            neumaier_step_512_pd(&mut sum0, &mut comp0, a);
        }
        i += 8;
    }

    let rem = n - i;
    if rem > 0 {
        let k = ((1u16 << rem) - 1) as __mmask8;
        // SAFETY: zero-masked load fills inactive lanes with `+0.0` (exact Neumaier additive identity).
        unsafe {
            let a = _mm512_and_pd(_mm512_maskz_loadu_pd(k, ptr.add(i)), abs_mask);
            neumaier_step_512_pd(&mut sum0, &mut comp0, a);
        }
    }

    if _mm512_fpclass_pd_mask(sum0, FPCLASS_NON_FINITE) != 0 {
        return sum_abs_f64_scalar(values);
    }

    // SAFETY: AVX-512F + DQ + VL enabled in this function.
    let res = unsafe { hsum_neumaier_512_pd(sum0, comp0) };
    if res.is_finite() {
        res
    } else {
        sum_abs_f64_scalar(values)
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn sum_abs_f32_avx512dq(values: &[f32]) -> f32 {
    let n = values.len();
    let ptr = values.as_ptr();
    let abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(F32_ABS_MASK));
    let mut sum0 = _mm512_setzero_ps();
    let mut comp0 = _mm512_setzero_ps();
    let mut i = 0usize;

    if n >= 64 {
        let mut sum1 = _mm512_setzero_ps();
        let mut comp1 = _mm512_setzero_ps();
        let mut sum2 = _mm512_setzero_ps();
        let mut comp2 = _mm512_setzero_ps();
        let mut sum3 = _mm512_setzero_ps();
        let mut comp3 = _mm512_setzero_ps();

        while i + 64 <= n {
            // SAFETY: `i + 64 <= n` guarantees 64 elements are in-bounds.
            unsafe {
                let a0 = _mm512_and_ps(_mm512_loadu_ps(ptr.add(i)), abs_mask);
                let a1 = _mm512_and_ps(_mm512_loadu_ps(ptr.add(i + 16)), abs_mask);
                let a2 = _mm512_and_ps(_mm512_loadu_ps(ptr.add(i + 32)), abs_mask);
                let a3 = _mm512_and_ps(_mm512_loadu_ps(ptr.add(i + 48)), abs_mask);
                neumaier_step_512_ps(&mut sum0, &mut comp0, a0);
                neumaier_step_512_ps(&mut sum1, &mut comp1, a1);
                neumaier_step_512_ps(&mut sum2, &mut comp2, a2);
                neumaier_step_512_ps(&mut sum3, &mut comp3, a3);
            }
            i += 64;
        }

        let nf = _mm512_fpclass_ps_mask(sum0, FPCLASS_NON_FINITE)
            | _mm512_fpclass_ps_mask(sum1, FPCLASS_NON_FINITE)
            | _mm512_fpclass_ps_mask(sum2, FPCLASS_NON_FINITE)
            | _mm512_fpclass_ps_mask(sum3, FPCLASS_NON_FINITE);
        if nf != 0 {
            return sum_abs_f32_scalar(values);
        }

        // SAFETY: AVX-512F + DQ + VL enabled in this function.
        unsafe {
            let (s01, c01) = neumaier_merge_512_ps(sum0, comp0, sum1, comp1);
            let (s23, c23) = neumaier_merge_512_ps(sum2, comp2, sum3, comp3);
            let (s, c) = neumaier_merge_512_ps(s01, c01, s23, c23);
            sum0 = s;
            comp0 = c;
        }
    }

    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` guarantees 16 elements are in-bounds.
        unsafe {
            let a = _mm512_and_ps(_mm512_loadu_ps(ptr.add(i)), abs_mask);
            neumaier_step_512_ps(&mut sum0, &mut comp0, a);
        }
        i += 16;
    }

    let rem = n - i;
    if rem > 0 {
        let k = ((1u32 << rem) - 1) as __mmask16;
        // SAFETY: zero-masked load fills inactive lanes with `+0.0`.
        unsafe {
            let a = _mm512_and_ps(_mm512_maskz_loadu_ps(k, ptr.add(i)), abs_mask);
            neumaier_step_512_ps(&mut sum0, &mut comp0, a);
        }
    }

    if _mm512_fpclass_ps_mask(sum0, FPCLASS_NON_FINITE) != 0 {
        return sum_abs_f32_scalar(values);
    }

    // SAFETY: AVX-512F + DQ + VL enabled in this function.
    let res = unsafe { hsum_neumaier_512_ps(sum0, comp0) };
    if res.is_finite() {
        res
    } else {
        sum_abs_f32_scalar(values)
    }
}

#[target_feature(enable = "avx512f")]
pub(super) unsafe fn sum_abs_f64_avx512(values: &[f64]) -> f64 {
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
pub(super) unsafe fn sum_abs_f32_avx512(values: &[f32]) -> f32 {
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

pub(super) fn norm_l2_f64_scaled_fallback(values: &[f64]) -> f64 {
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
    if has_avx512_dq_vl() {
        // SAFETY: `has_avx512_dq_vl()` verified AVX-512F + DQ + VL support.
        unsafe { norm_l2_f64_avx512dq(values) }
    } else if has_avx512f() {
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
    if has_avx512_dq_vl() {
        // SAFETY: `has_avx512_dq_vl()` verified AVX-512F + DQ + VL support.
        unsafe { norm_l2_f32_avx512dq(values) }
    } else if has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F support.
        unsafe { norm_l2_f32_avx512(values) }
    } else {
        broomstick_simd::norm_l2(values)
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn norm_l2_f64_avx512dq(values: &[f64]) -> f64 {
    let n = values.len();
    let ptr = values.as_ptr();
    let abs_mask = _mm512_castsi512_pd(_mm512_set1_epi64(F64_ABS_MASK));
    let mut vmax0 = _mm512_setzero_pd();
    let mut sum0 = _mm512_setzero_pd();
    let mut comp0 = _mm512_setzero_pd();
    let mut i = 0usize;

    if n >= 32 {
        let mut vmax1 = _mm512_setzero_pd();
        let mut vmax2 = _mm512_setzero_pd();
        let mut vmax3 = _mm512_setzero_pd();
        let mut sum1 = _mm512_setzero_pd();
        let mut comp1 = _mm512_setzero_pd();
        let mut sum2 = _mm512_setzero_pd();
        let mut comp2 = _mm512_setzero_pd();
        let mut sum3 = _mm512_setzero_pd();
        let mut comp3 = _mm512_setzero_pd();

        while i + 32 <= n {
            // SAFETY: `i + 32 <= n` guarantees 32 elements are in-bounds.
            unsafe {
                let x0 = _mm512_loadu_pd(ptr.add(i));
                let x1 = _mm512_loadu_pd(ptr.add(i + 8));
                let x2 = _mm512_loadu_pd(ptr.add(i + 16));
                let x3 = _mm512_loadu_pd(ptr.add(i + 24));
                vmax0 = _mm512_max_pd(_mm512_and_pd(x0, abs_mask), vmax0);
                vmax1 = _mm512_max_pd(_mm512_and_pd(x1, abs_mask), vmax1);
                vmax2 = _mm512_max_pd(_mm512_and_pd(x2, abs_mask), vmax2);
                vmax3 = _mm512_max_pd(_mm512_and_pd(x3, abs_mask), vmax3);
                neumaier_step_512_pd(&mut sum0, &mut comp0, _mm512_mul_pd(x0, x0));
                neumaier_step_512_pd(&mut sum1, &mut comp1, _mm512_mul_pd(x1, x1));
                neumaier_step_512_pd(&mut sum2, &mut comp2, _mm512_mul_pd(x2, x2));
                neumaier_step_512_pd(&mut sum3, &mut comp3, _mm512_mul_pd(x3, x3));
            }
            i += 32;
        }

        let nf = _mm512_fpclass_pd_mask(sum0, FPCLASS_NON_FINITE)
            | _mm512_fpclass_pd_mask(sum1, FPCLASS_NON_FINITE)
            | _mm512_fpclass_pd_mask(sum2, FPCLASS_NON_FINITE)
            | _mm512_fpclass_pd_mask(sum3, FPCLASS_NON_FINITE);
        if nf != 0 {
            return norm_l2_f64_scaled_fallback(values);
        }

        vmax0 = _mm512_max_pd(_mm512_max_pd(vmax0, vmax1), _mm512_max_pd(vmax2, vmax3));
        // SAFETY: AVX-512F + DQ + VL enabled in this function.
        unsafe {
            let (s01, c01) = neumaier_merge_512_pd(sum0, comp0, sum1, comp1);
            let (s23, c23) = neumaier_merge_512_pd(sum2, comp2, sum3, comp3);
            let (s, c) = neumaier_merge_512_pd(s01, c01, s23, c23);
            sum0 = s;
            comp0 = c;
        }
    }

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 elements are in-bounds.
        unsafe {
            let x = _mm512_loadu_pd(ptr.add(i));
            vmax0 = _mm512_max_pd(_mm512_and_pd(x, abs_mask), vmax0);
            neumaier_step_512_pd(&mut sum0, &mut comp0, _mm512_mul_pd(x, x));
        }
        i += 8;
    }

    let rem = n - i;
    if rem > 0 {
        let k = ((1u16 << rem) - 1) as __mmask8;
        // SAFETY: zero-masked load fills inactive lanes with `0.0` (exact identity for both max and sq-sum).
        unsafe {
            let x = _mm512_maskz_loadu_pd(k, ptr.add(i));
            vmax0 = _mm512_max_pd(_mm512_and_pd(x, abs_mask), vmax0);
            neumaier_step_512_pd(&mut sum0, &mut comp0, _mm512_mul_pd(x, x));
        }
    }

    if _mm512_fpclass_pd_mask(sum0, FPCLASS_NON_FINITE) != 0 {
        return norm_l2_f64_scaled_fallback(values);
    }

    // SAFETY: `vmax0` contains finite non-negative magnitudes.
    let max_abs = unsafe { hmax_8_f64_avx512(vmax0) };
    if max_abs == 0.0 {
        return 0.0;
    }
    if !(F64_NORM_LO_SAFE..=F64_NORM_HI_SAFE).contains(&max_abs) {
        return norm_l2_f64_scaled_fallback(values);
    }

    // SAFETY: AVX-512F + DQ + VL enabled in this function.
    let sum_sq = unsafe { hsum_neumaier_512_pd(sum0, comp0) };
    if sum_sq.is_finite() {
        thaum::Elementary::sqrt(sum_sq)
    } else {
        norm_l2_f64_scaled_fallback(values)
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn norm_l2_f32_avx512dq(values: &[f32]) -> f32 {
    // Every finite `f32` squares in `f64` with zero overflow/underflow and zero rounding error
    // (24-bit mantissa squared fits in 48 bits <= 53-bit `f64` mantissa). Accumulating 4-way
    // `vfmadd231pd` into local `f64` block accumulators (32 iters = 1024 `f32` per block) and
    // folding each block into compensated Neumaier `(sum, comp)` gives >47 bits of precision
    // (>23 extra bits beyond `f32`) while saturating Zen 5's dual 512-bit FMA pipes.
    let n = values.len();
    let ptr = values.as_ptr();
    let mut sum0 = _mm512_setzero_pd();
    let mut comp0 = _mm512_setzero_pd();
    let mut i = 0usize;

    while i + 32 <= n {
        let block_end = (i + 1024).min(n - ((n - i) & 31));
        let mut b0 = _mm512_setzero_pd();
        let mut b1 = _mm512_setzero_pd();
        let mut b2 = _mm512_setzero_pd();
        let mut b3 = _mm512_setzero_pd();

        while i < block_end {
            // SAFETY: `i + 32 <= block_end <= n` guarantees 4 x 8-lane `f32` loads are in-bounds.
            unsafe {
                let x0 = _mm512_cvtps_pd(_mm256_loadu_ps(ptr.add(i)));
                let x1 = _mm512_cvtps_pd(_mm256_loadu_ps(ptr.add(i + 8)));
                let x2 = _mm512_cvtps_pd(_mm256_loadu_ps(ptr.add(i + 16)));
                let x3 = _mm512_cvtps_pd(_mm256_loadu_ps(ptr.add(i + 24)));
                b0 = _mm512_fmadd_pd(x0, x0, b0);
                b1 = _mm512_fmadd_pd(x1, x1, b1);
                b2 = _mm512_fmadd_pd(x2, x2, b2);
                b3 = _mm512_fmadd_pd(x3, x3, b3);
            }
            i += 32;
        }

        let b01 = _mm512_add_pd(b0, b1);
        let b23 = _mm512_add_pd(b2, b3);
        let b_all = _mm512_add_pd(b01, b23);
        if _mm512_fpclass_pd_mask(b_all, FPCLASS_NON_FINITE) != 0 {
            for &x in values {
                if x.is_nan() {
                    return f32::NAN;
                }
            }
            return f32::INFINITY;
        }
        // SAFETY: AVX-512F + DQ + VL enabled in this function.
        unsafe { neumaier_step_512_pd(&mut sum0, &mut comp0, b_all) };
    }

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees an 8-lane `f32` load is in-bounds.
        unsafe {
            let x = _mm512_cvtps_pd(_mm256_loadu_ps(ptr.add(i)));
            neumaier_step_512_pd(&mut sum0, &mut comp0, _mm512_mul_pd(x, x));
        }
        i += 8;
    }

    let rem = n - i;
    if rem > 0 {
        let k = ((1u16 << rem) - 1) as __mmask8;
        // SAFETY: AVX-512VL zero-masked 256-bit load reads only `i..n`; inactive lanes are `0.0`.
        unsafe {
            let x = _mm512_cvtps_pd(_mm256_maskz_loadu_ps(k, ptr.add(i)));
            neumaier_step_512_pd(&mut sum0, &mut comp0, _mm512_mul_pd(x, x));
        }
    }

    if _mm512_fpclass_pd_mask(sum0, FPCLASS_NON_FINITE) == 0 {
        // SAFETY: AVX-512F + DQ + VL enabled in this function.
        let sum_sq = unsafe { hsum_neumaier_512_pd(sum0, comp0) };
        if sum_sq.is_finite() {
            let res = thaum::Elementary::sqrt(sum_sq) as f32;
            return if res == 0.0 { 0.0 } else { res };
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

#[target_feature(enable = "avx512f")]
pub(super) unsafe fn norm_l2_f64_avx512(values: &[f64]) -> f64 {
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
pub(super) unsafe fn norm_l2_f32_avx512(values: &[f32]) -> f32 {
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
