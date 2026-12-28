//! AVX-512DQ / AVX-512F / AVX2 floating-point classification and axis monotonicity kernels.

use core::arch::x86_64::*;

use super::{FPCLASS_NON_FINITE, has_avx2, has_avx512_dq_vl, has_avx512f};

// ---------------------------------------------------------------------------
// AVX-512DQ 1-instruction FP classification (`all_finite` / NaN / signed-zero)
// ---------------------------------------------------------------------------

pub(crate) fn all_finite_f64(values: &[f64]) -> bool {
    if values.is_empty() {
        return true;
    }
    if has_avx512_dq_vl() {
        // SAFETY: `has_avx512_dq_vl()` verified AVX-512F + DQ + VL support.
        !unsafe { has_fpclass_f64_avx512dq::<FPCLASS_NON_FINITE>(values) }
    } else if has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F support.
        unsafe { all_finite_f64_avx512f(values) }
    } else if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support.
        unsafe { all_finite_f64_avx2(values) }
    } else {
        broomstick_simd::all_finite(values)
    }
}

pub(crate) fn all_finite_f32(values: &[f32]) -> bool {
    if values.is_empty() {
        return true;
    }
    if has_avx512_dq_vl() {
        // SAFETY: `has_avx512_dq_vl()` verified AVX-512F + DQ + VL support.
        !unsafe { has_fpclass_f32_avx512dq::<FPCLASS_NON_FINITE>(values) }
    } else if has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F support.
        unsafe { all_finite_f32_avx512f(values) }
    } else if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support.
        unsafe { all_finite_f32_avx2(values) }
    } else {
        broomstick_simd::all_finite(values)
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
pub(super) unsafe fn has_fpclass_f64_avx512dq<const CLASS: i32>(values: &[f64]) -> bool {
    let n = values.len();
    let ptr = values.as_ptr();
    let mut i = 0usize;

    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` guarantees 32 `f64` elements are readable.
        let m = unsafe {
            let m0 = _mm512_fpclass_pd_mask(_mm512_loadu_pd(ptr.add(i)), CLASS);
            let m1 = _mm512_fpclass_pd_mask(_mm512_loadu_pd(ptr.add(i + 8)), CLASS);
            let m2 = _mm512_fpclass_pd_mask(_mm512_loadu_pd(ptr.add(i + 16)), CLASS);
            let m3 = _mm512_fpclass_pd_mask(_mm512_loadu_pd(ptr.add(i + 24)), CLASS);
            m0 | m1 | m2 | m3
        };
        if m != 0 {
            return true;
        }
        i += 32;
    }

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 `f64` elements are readable.
        let m = unsafe { _mm512_fpclass_pd_mask(_mm512_loadu_pd(ptr.add(i)), CLASS) };
        if m != 0 {
            return true;
        }
        i += 8;
    }

    let rem = n - i;
    if rem > 0 {
        let k = ((1u16 << rem) - 1) as __mmask8;
        // SAFETY: zero-masked load reads only `i..n`; masked `fpclass` ignores inactive lanes.
        let v = unsafe { _mm512_maskz_loadu_pd(k, ptr.add(i)) };
        if _mm512_mask_fpclass_pd_mask(k, v, CLASS) != 0 {
            return true;
        }
    }

    false
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
pub(super) unsafe fn has_fpclass_f32_avx512dq<const CLASS: i32>(values: &[f32]) -> bool {
    let n = values.len();
    let ptr = values.as_ptr();
    let mut i = 0usize;

    while i + 64 <= n {
        // SAFETY: `i + 64 <= n` guarantees 64 `f32` elements are readable.
        let m = unsafe {
            let m0 = _mm512_fpclass_ps_mask(_mm512_loadu_ps(ptr.add(i)), CLASS);
            let m1 = _mm512_fpclass_ps_mask(_mm512_loadu_ps(ptr.add(i + 16)), CLASS);
            let m2 = _mm512_fpclass_ps_mask(_mm512_loadu_ps(ptr.add(i + 32)), CLASS);
            let m3 = _mm512_fpclass_ps_mask(_mm512_loadu_ps(ptr.add(i + 48)), CLASS);
            m0 | m1 | m2 | m3
        };
        if m != 0 {
            return true;
        }
        i += 64;
    }

    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` guarantees 16 `f32` elements are readable.
        let m = unsafe { _mm512_fpclass_ps_mask(_mm512_loadu_ps(ptr.add(i)), CLASS) };
        if m != 0 {
            return true;
        }
        i += 16;
    }

    let rem = n - i;
    if rem > 0 {
        let k = ((1u32 << rem) - 1) as __mmask16;
        // SAFETY: zero-masked load reads only `i..n`; masked `fpclass` ignores inactive lanes.
        let v = unsafe { _mm512_maskz_loadu_ps(k, ptr.add(i)) };
        if _mm512_mask_fpclass_ps_mask(k, v, CLASS) != 0 {
            return true;
        }
    }

    false
}

#[target_feature(enable = "avx512f")]
pub(super) unsafe fn all_finite_f64_avx512f(values: &[f64]) -> bool {
    let n = values.len();
    let ptr = values.as_ptr();
    let exp_mask = _mm512_set1_epi64(0x7FF0_0000_0000_0000_u64 as i64);
    let mut i = 0usize;

    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` guarantees 32 `f64` elements are readable.
        let m = unsafe {
            let v0 = _mm512_castpd_si512(_mm512_loadu_pd(ptr.add(i)));
            let v1 = _mm512_castpd_si512(_mm512_loadu_pd(ptr.add(i + 8)));
            let v2 = _mm512_castpd_si512(_mm512_loadu_pd(ptr.add(i + 16)));
            let v3 = _mm512_castpd_si512(_mm512_loadu_pd(ptr.add(i + 24)));
            _mm512_cmpeq_epi64_mask(_mm512_and_si512(v0, exp_mask), exp_mask)
                | _mm512_cmpeq_epi64_mask(_mm512_and_si512(v1, exp_mask), exp_mask)
                | _mm512_cmpeq_epi64_mask(_mm512_and_si512(v2, exp_mask), exp_mask)
                | _mm512_cmpeq_epi64_mask(_mm512_and_si512(v3, exp_mask), exp_mask)
        };
        if m != 0 {
            return false;
        }
        i += 32;
    }

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 `f64` elements are readable.
        let v = unsafe { _mm512_castpd_si512(_mm512_loadu_pd(ptr.add(i))) };
        if _mm512_cmpeq_epi64_mask(_mm512_and_si512(v, exp_mask), exp_mask) != 0 {
            return false;
        }
        i += 8;
    }

    let rem = n - i;
    if rem > 0 {
        let k = ((1u16 << rem) - 1) as __mmask8;
        // SAFETY: zero-masked load reads only `i..n`; inactive lanes are `0.0` (exponent 0 != exp_mask).
        let v = unsafe { _mm512_castpd_si512(_mm512_maskz_loadu_pd(k, ptr.add(i))) };
        if _mm512_cmpeq_epi64_mask(_mm512_and_si512(v, exp_mask), exp_mask) != 0 {
            return false;
        }
    }

    true
}

#[target_feature(enable = "avx512f")]
pub(super) unsafe fn all_finite_f32_avx512f(values: &[f32]) -> bool {
    let n = values.len();
    let ptr = values.as_ptr();
    let exp_mask = _mm512_set1_epi32(0x7F80_0000_u32 as i32);
    let mut i = 0usize;

    while i + 64 <= n {
        // SAFETY: `i + 64 <= n` guarantees 64 `f32` elements are readable.
        let m = unsafe {
            let v0 = _mm512_castps_si512(_mm512_loadu_ps(ptr.add(i)));
            let v1 = _mm512_castps_si512(_mm512_loadu_ps(ptr.add(i + 16)));
            let v2 = _mm512_castps_si512(_mm512_loadu_ps(ptr.add(i + 32)));
            let v3 = _mm512_castps_si512(_mm512_loadu_ps(ptr.add(i + 48)));
            _mm512_cmpeq_epi32_mask(_mm512_and_si512(v0, exp_mask), exp_mask)
                | _mm512_cmpeq_epi32_mask(_mm512_and_si512(v1, exp_mask), exp_mask)
                | _mm512_cmpeq_epi32_mask(_mm512_and_si512(v2, exp_mask), exp_mask)
                | _mm512_cmpeq_epi32_mask(_mm512_and_si512(v3, exp_mask), exp_mask)
        };
        if m != 0 {
            return false;
        }
        i += 64;
    }

    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` guarantees 16 `f32` elements are readable.
        let v = unsafe { _mm512_castps_si512(_mm512_loadu_ps(ptr.add(i))) };
        if _mm512_cmpeq_epi32_mask(_mm512_and_si512(v, exp_mask), exp_mask) != 0 {
            return false;
        }
        i += 16;
    }

    let rem = n - i;
    if rem > 0 {
        let k = ((1u32 << rem) - 1) as __mmask16;
        // SAFETY: zero-masked load reads only `i..n`; inactive lanes are `0.0` (exponent 0 != exp_mask).
        let v = unsafe { _mm512_castps_si512(_mm512_maskz_loadu_ps(k, ptr.add(i))) };
        if _mm512_cmpeq_epi32_mask(_mm512_and_si512(v, exp_mask), exp_mask) != 0 {
            return false;
        }
    }

    true
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn all_finite_f64_avx2(values: &[f64]) -> bool {
    let n = values.len();
    let ptr = values.as_ptr();
    let exp_mask = _mm256_set1_epi64x(0x7FF0_0000_0000_0000_u64 as i64);
    let mut i = 0usize;

    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` guarantees 16 `f64` elements are readable.
        let hit = unsafe {
            let c0 = _mm256_cmpeq_epi64(
                _mm256_and_si256(_mm256_castpd_si256(_mm256_loadu_pd(ptr.add(i))), exp_mask),
                exp_mask,
            );
            let c1 = _mm256_cmpeq_epi64(
                _mm256_and_si256(
                    _mm256_castpd_si256(_mm256_loadu_pd(ptr.add(i + 4))),
                    exp_mask,
                ),
                exp_mask,
            );
            let c2 = _mm256_cmpeq_epi64(
                _mm256_and_si256(
                    _mm256_castpd_si256(_mm256_loadu_pd(ptr.add(i + 8))),
                    exp_mask,
                ),
                exp_mask,
            );
            let c3 = _mm256_cmpeq_epi64(
                _mm256_and_si256(
                    _mm256_castpd_si256(_mm256_loadu_pd(ptr.add(i + 12))),
                    exp_mask,
                ),
                exp_mask,
            );
            _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_or_si256(
                _mm256_or_si256(c0, c1),
                _mm256_or_si256(c2, c3),
            )))
        };
        if hit != 0 {
            return false;
        }
        i += 16;
    }

    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` guarantees 4 `f64` elements are readable.
        let c = unsafe {
            _mm256_cmpeq_epi64(
                _mm256_and_si256(_mm256_castpd_si256(_mm256_loadu_pd(ptr.add(i))), exp_mask),
                exp_mask,
            )
        };
        if _mm256_movemask_pd(_mm256_castsi256_pd(c)) != 0 {
            return false;
        }
        i += 4;
    }

    while i < n {
        if !values[i].is_finite() {
            return false;
        }
        i += 1;
    }

    true
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn all_finite_f32_avx2(values: &[f32]) -> bool {
    let n = values.len();
    let ptr = values.as_ptr();
    let exp_mask = _mm256_set1_epi32(0x7F80_0000_u32 as i32);
    let mut i = 0usize;

    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` guarantees 32 `f32` elements are readable.
        let hit = unsafe {
            let c0 = _mm256_cmpeq_epi32(
                _mm256_and_si256(_mm256_castps_si256(_mm256_loadu_ps(ptr.add(i))), exp_mask),
                exp_mask,
            );
            let c1 = _mm256_cmpeq_epi32(
                _mm256_and_si256(
                    _mm256_castps_si256(_mm256_loadu_ps(ptr.add(i + 8))),
                    exp_mask,
                ),
                exp_mask,
            );
            let c2 = _mm256_cmpeq_epi32(
                _mm256_and_si256(
                    _mm256_castps_si256(_mm256_loadu_ps(ptr.add(i + 16))),
                    exp_mask,
                ),
                exp_mask,
            );
            let c3 = _mm256_cmpeq_epi32(
                _mm256_and_si256(
                    _mm256_castps_si256(_mm256_loadu_ps(ptr.add(i + 24))),
                    exp_mask,
                ),
                exp_mask,
            );
            _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_or_si256(
                _mm256_or_si256(c0, c1),
                _mm256_or_si256(c2, c3),
            )))
        };
        if hit != 0 {
            return false;
        }
        i += 32;
    }

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 `f32` elements are readable.
        let c = unsafe {
            _mm256_cmpeq_epi32(
                _mm256_and_si256(_mm256_castps_si256(_mm256_loadu_ps(ptr.add(i))), exp_mask),
                exp_mask,
            )
        };
        if _mm256_movemask_ps(_mm256_castsi256_ps(c)) != 0 {
            return false;
        }
        i += 8;
    }

    while i < n {
        if !values[i].is_finite() {
            return false;
        }
        i += 1;
    }

    true
}

/// SIMD strictly-increasing + finite-span axis validation for `WaveformPyramid` (`f64`).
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
    if has_avx512_dq_vl() || has_avx512f() {
        // SAFETY: AVX-512F verified; `n >= 2` and finite endpoints checked above.
        unsafe { is_strictly_increasing_f64_avx512(axis) }
    } else if has_avx2() {
        // SAFETY: AVX2 verified; `n >= 2`.
        unsafe { is_strictly_increasing_f64_avx2(axis) }
    } else {
        axis.windows(2).all(|w| w[0] < w[1])
    }
}

/// SIMD strictly-increasing + finite-span axis validation for `WaveformPyramid` (`f32`).
pub(crate) fn is_strictly_increasing_finite_f32(axis: &[f32]) -> bool {
    let n = axis.len();
    if n < 2 {
        return false;
    }
    let first = f64::from(axis[0]);
    let last = f64::from(axis[n - 1]);
    if !first.is_finite() || !last.is_finite() || !(last - first).is_finite() {
        return false;
    }
    if has_avx512_dq_vl() || has_avx512f() {
        // SAFETY: AVX-512F verified; `n >= 2`.
        unsafe { is_strictly_increasing_f32_avx512(axis) }
    } else if has_avx2() {
        // SAFETY: AVX2 verified; `n >= 2`.
        unsafe { is_strictly_increasing_f32_avx2(axis) }
    } else {
        axis.windows(2).all(|w| w[0] < w[1])
    }
}

#[target_feature(enable = "avx512f")]
pub(super) unsafe fn is_strictly_increasing_f64_avx512(axis: &[f64]) -> bool {
    let pairs = axis.len() - 1;
    let ptr = axis.as_ptr();
    let mut i = 0usize;

    while i + 32 <= pairs {
        // SAFETY: `i + 32 <= axis.len() - 1` guarantees `ptr[i..i+33]` is readable.
        let ok = unsafe {
            let m0 = _mm512_cmp_pd_mask(
                _mm512_loadu_pd(ptr.add(i)),
                _mm512_loadu_pd(ptr.add(i + 1)),
                _CMP_LT_OQ,
            );
            let m1 = _mm512_cmp_pd_mask(
                _mm512_loadu_pd(ptr.add(i + 8)),
                _mm512_loadu_pd(ptr.add(i + 9)),
                _CMP_LT_OQ,
            );
            let m2 = _mm512_cmp_pd_mask(
                _mm512_loadu_pd(ptr.add(i + 16)),
                _mm512_loadu_pd(ptr.add(i + 17)),
                _CMP_LT_OQ,
            );
            let m3 = _mm512_cmp_pd_mask(
                _mm512_loadu_pd(ptr.add(i + 24)),
                _mm512_loadu_pd(ptr.add(i + 25)),
                _CMP_LT_OQ,
            );
            m0 & m1 & m2 & m3
        };
        if ok != 0xFF {
            return false;
        }
        i += 32;
    }

    while i + 8 <= pairs {
        // SAFETY: `i + 8 <= axis.len() - 1` guarantees `ptr[i..i+9]` is readable.
        let m = unsafe {
            _mm512_cmp_pd_mask(
                _mm512_loadu_pd(ptr.add(i)),
                _mm512_loadu_pd(ptr.add(i + 1)),
                _CMP_LT_OQ,
            )
        };
        if m != 0xFF {
            return false;
        }
        i += 8;
    }

    let rem = pairs - i;
    if rem > 0 {
        let k = ((1u16 << rem) - 1) as __mmask8;
        // SAFETY: masked loads read only `i..pairs` and `i+1..=pairs` (both in-bounds).
        let (v0, v1) = unsafe {
            (
                _mm512_maskz_loadu_pd(k, ptr.add(i)),
                _mm512_maskz_loadu_pd(k, ptr.add(i + 1)),
            )
        };
        if _mm512_mask_cmp_pd_mask(k, v0, v1, _CMP_LT_OQ) != k {
            return false;
        }
    }

    true
}

#[target_feature(enable = "avx512f")]
pub(super) unsafe fn is_strictly_increasing_f32_avx512(axis: &[f32]) -> bool {
    let pairs = axis.len() - 1;
    let ptr = axis.as_ptr();
    let mut i = 0usize;

    while i + 64 <= pairs {
        // SAFETY: `i + 64 <= axis.len() - 1` guarantees `ptr[i..i+65]` is readable.
        let ok = unsafe {
            let m0 = _mm512_cmp_ps_mask(
                _mm512_loadu_ps(ptr.add(i)),
                _mm512_loadu_ps(ptr.add(i + 1)),
                _CMP_LT_OQ,
            );
            let m1 = _mm512_cmp_ps_mask(
                _mm512_loadu_ps(ptr.add(i + 16)),
                _mm512_loadu_ps(ptr.add(i + 17)),
                _CMP_LT_OQ,
            );
            let m2 = _mm512_cmp_ps_mask(
                _mm512_loadu_ps(ptr.add(i + 32)),
                _mm512_loadu_ps(ptr.add(i + 33)),
                _CMP_LT_OQ,
            );
            let m3 = _mm512_cmp_ps_mask(
                _mm512_loadu_ps(ptr.add(i + 48)),
                _mm512_loadu_ps(ptr.add(i + 49)),
                _CMP_LT_OQ,
            );
            m0 & m1 & m2 & m3
        };
        if ok != 0xFFFF {
            return false;
        }
        i += 64;
    }

    while i + 16 <= pairs {
        // SAFETY: `i + 16 <= axis.len() - 1` guarantees `ptr[i..i+17]` is readable.
        let m = unsafe {
            _mm512_cmp_ps_mask(
                _mm512_loadu_ps(ptr.add(i)),
                _mm512_loadu_ps(ptr.add(i + 1)),
                _CMP_LT_OQ,
            )
        };
        if m != 0xFFFF {
            return false;
        }
        i += 16;
    }

    let rem = pairs - i;
    if rem > 0 {
        let k = ((1u32 << rem) - 1) as __mmask16;
        // SAFETY: masked loads read only `i..pairs` and `i+1..=pairs` (both in-bounds).
        let (v0, v1) = unsafe {
            (
                _mm512_maskz_loadu_ps(k, ptr.add(i)),
                _mm512_maskz_loadu_ps(k, ptr.add(i + 1)),
            )
        };
        if _mm512_mask_cmp_ps_mask(k, v0, v1, _CMP_LT_OQ) != k {
            return false;
        }
    }

    true
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn is_strictly_increasing_f64_avx2(axis: &[f64]) -> bool {
    let pairs = axis.len() - 1;
    let ptr = axis.as_ptr();
    let mut i = 0usize;
    while i + 4 <= pairs {
        // SAFETY: `i + 4 <= axis.len() - 1` guarantees `ptr[i..i+5]` is readable.
        let m = unsafe {
            _mm256_movemask_pd(_mm256_cmp_pd(
                _mm256_loadu_pd(ptr.add(i)),
                _mm256_loadu_pd(ptr.add(i + 1)),
                _CMP_LT_OQ,
            ))
        };
        if m != 0xF {
            return false;
        }
        i += 4;
    }
    while i < pairs {
        if axis[i].partial_cmp(&axis[i + 1]) != Some(core::cmp::Ordering::Less) {
            return false;
        }
        i += 1;
    }
    true
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn is_strictly_increasing_f32_avx2(axis: &[f32]) -> bool {
    let pairs = axis.len() - 1;
    let ptr = axis.as_ptr();
    let mut i = 0usize;
    while i + 8 <= pairs {
        // SAFETY: `i + 8 <= axis.len() - 1` guarantees `ptr[i..i+9]` is readable.
        let m = unsafe {
            _mm256_movemask_ps(_mm256_cmp_ps(
                _mm256_loadu_ps(ptr.add(i)),
                _mm256_loadu_ps(ptr.add(i + 1)),
                _CMP_LT_OQ,
            ))
        };
        if m != 0xFF {
            return false;
        }
        i += 8;
    }
    while i < pairs {
        if axis[i].partial_cmp(&axis[i + 1]) != Some(core::cmp::Ordering::Less) {
            return false;
        }
        i += 1;
    }
    true
}
