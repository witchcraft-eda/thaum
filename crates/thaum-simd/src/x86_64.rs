//! Runtime-dispatched `x86_64` AVX-512 (F / DQ / VL / BW + non-temporal streaming stores)
//! and AVX2 SIMD kernels for `thaum-simd` and `thaum-series` waveform decimation.
//!
//! All `unsafe` intrinsics in `thaum-simd` are strictly quarantined inside this module
//! with `#![deny(unsafe_op_in_unsafe_fn)]`, runtime feature gating (`avx512f`/`avx512dq`/
//! `avx512vl`, `avx512bw`/`avx512vl`, pure `avx512f`, `avx2`, and portable fallback),
//! zero heap allocations, and exact IEEE-754 bit / `NaN` / signed-zero parity with scalar
//! reference implementations.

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

// Imm8 class masks for AVX-512DQ `vfpclasspd` / `vfpclassps`:
// bit 0: QNaN, bit 1: +0.0, bit 2: -0.0, bit 3: +Inf, bit 4: -Inf, bit 7: SNaN.
const FPCLASS_POS_ZERO: i32 = 0x02;
const FPCLASS_NEG_ZERO: i32 = 0x04;
const FPCLASS_NON_FINITE: i32 = 0x99;

// Non-temporal streaming store threshold (`48 MiB`, half of Zen 5 9800X3D's 96 MiB 3D V-Cache).
// Above this output slice size, `vmovntpd` / `vmovntps` + `sfence` bypasses cache write-allocate
// (RFO) traffic and avoids evicting L3 cache lines.
const NT_STORE_THRESHOLD_BYTES: usize = 48 * 1024 * 1024;
const NT_F64_MIN_LEN: usize = NT_STORE_THRESHOLD_BYTES / core::mem::size_of::<f64>();
const NT_F32_MIN_LEN: usize = NT_STORE_THRESHOLD_BYTES / core::mem::size_of::<f32>();

#[inline(always)]
fn has_avx512_dq_vl() -> bool {
    #[cfg(all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512vl"
    ))]
    {
        true
    }
    #[cfg(all(
        not(all(
            target_feature = "avx512f",
            target_feature = "avx512dq",
            target_feature = "avx512vl"
        )),
        feature = "std"
    ))]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512dq")
            && std::arch::is_x86_feature_detected!("avx512vl")
    }
    #[cfg(all(
        not(all(
            target_feature = "avx512f",
            target_feature = "avx512dq",
            target_feature = "avx512vl"
        )),
        not(feature = "std")
    ))]
    {
        false
    }
}

#[inline(always)]
fn has_avx512_bw_vl() -> bool {
    #[cfg(all(target_feature = "avx512bw", target_feature = "avx512vl"))]
    {
        true
    }
    #[cfg(all(
        not(all(target_feature = "avx512bw", target_feature = "avx512vl")),
        feature = "std"
    ))]
    {
        std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
    }
    #[cfg(all(
        not(all(target_feature = "avx512bw", target_feature = "avx512vl")),
        not(feature = "std")
    ))]
    {
        false
    }
}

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
unsafe fn has_fpclass_f64_avx512dq<const CLASS: i32>(values: &[f64]) -> bool {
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
unsafe fn has_fpclass_f32_avx512dq<const CLASS: i32>(values: &[f32]) -> bool {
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
unsafe fn all_finite_f64_avx512f(values: &[f64]) -> bool {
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
unsafe fn all_finite_f32_avx512f(values: &[f32]) -> bool {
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
unsafe fn all_finite_f64_avx2(values: &[f64]) -> bool {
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
unsafe fn all_finite_f32_avx2(values: &[f32]) -> bool {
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
unsafe fn is_strictly_increasing_f64_avx512(axis: &[f64]) -> bool {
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
unsafe fn is_strictly_increasing_f32_avx512(axis: &[f32]) -> bool {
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
unsafe fn is_strictly_increasing_f64_avx2(axis: &[f64]) -> bool {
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
unsafe fn is_strictly_increasing_f32_avx2(axis: &[f32]) -> bool {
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

// --- AVX-512F elementwise implementations ---

#[target_feature(enable = "avx512f")]
unsafe fn add_f64_avx512(a: &[f64], b: &[f64], out: &mut [f64]) {
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let po = out.as_mut_ptr();
    let mut i = 0usize;

    if n > NT_F64_MIN_LEN {
        let misalign = (po as usize) & 63;
        if misalign != 0 {
            let head = (64 - misalign) >> 3;
            let k = ((1u16 << head) - 1) as __mmask8;
            // SAFETY: `head < 8 < n`; masked ops touch only `0..head`.
            unsafe {
                let va = _mm512_maskz_loadu_pd(k, pa);
                let vb = _mm512_maskz_loadu_pd(k, pb);
                _mm512_mask_storeu_pd(po, k, _mm512_add_pd(va, vb));
            }
            i = head;
        }
        debug_assert_eq!((po.wrapping_add(i) as usize) & 63, 0);

        while i + 32 <= n {
            // SAFETY: `po.add(i)` is 64-byte aligned and `i + 32 <= n`.
            unsafe {
                let a0 = _mm512_loadu_pd(pa.add(i));
                let b0 = _mm512_loadu_pd(pb.add(i));
                let a1 = _mm512_loadu_pd(pa.add(i + 8));
                let b1 = _mm512_loadu_pd(pb.add(i + 8));
                let a2 = _mm512_loadu_pd(pa.add(i + 16));
                let b2 = _mm512_loadu_pd(pb.add(i + 16));
                let a3 = _mm512_loadu_pd(pa.add(i + 24));
                let b3 = _mm512_loadu_pd(pb.add(i + 24));
                _mm512_stream_pd(po.add(i), _mm512_add_pd(a0, b0));
                _mm512_stream_pd(po.add(i + 8), _mm512_add_pd(a1, b1));
                _mm512_stream_pd(po.add(i + 16), _mm512_add_pd(a2, b2));
                _mm512_stream_pd(po.add(i + 24), _mm512_add_pd(a3, b3));
            }
            i += 32;
        }

        while i + 8 <= n {
            // SAFETY: `po.add(i)` is 64-byte aligned and `i + 8 <= n`.
            unsafe {
                let va = _mm512_loadu_pd(pa.add(i));
                let vb = _mm512_loadu_pd(pb.add(i));
                _mm512_stream_pd(po.add(i), _mm512_add_pd(va, vb));
            }
            i += 8;
        }

        _mm_sfence();
    } else {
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
    }

    let rem = n - i;
    if rem > 0 {
        let k = ((1u16 << rem) - 1) as __mmask8;
        // SAFETY: `rem in 1..=7`; masked loads and store touch only `i..n`.
        unsafe {
            let va = _mm512_maskz_loadu_pd(k, pa.add(i));
            let vb = _mm512_maskz_loadu_pd(k, pb.add(i));
            _mm512_mask_storeu_pd(po.add(i), k, _mm512_add_pd(va, vb));
        }
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn add_f32_avx512(a: &[f32], b: &[f32], out: &mut [f32]) {
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let po = out.as_mut_ptr();
    let mut i = 0usize;

    if n > NT_F32_MIN_LEN {
        let misalign = (po as usize) & 63;
        if misalign != 0 {
            let head = (64 - misalign) >> 2;
            let k = ((1u32 << head) - 1) as __mmask16;
            // SAFETY: `head < 16 < n`; masked ops touch only `0..head`.
            unsafe {
                let va = _mm512_maskz_loadu_ps(k, pa);
                let vb = _mm512_maskz_loadu_ps(k, pb);
                _mm512_mask_storeu_ps(po, k, _mm512_add_ps(va, vb));
            }
            i = head;
        }
        debug_assert_eq!((po.wrapping_add(i) as usize) & 63, 0);

        while i + 64 <= n {
            // SAFETY: `po.add(i)` is 64-byte aligned and `i + 64 <= n`.
            unsafe {
                let a0 = _mm512_loadu_ps(pa.add(i));
                let b0 = _mm512_loadu_ps(pb.add(i));
                let a1 = _mm512_loadu_ps(pa.add(i + 16));
                let b1 = _mm512_loadu_ps(pb.add(i + 16));
                let a2 = _mm512_loadu_ps(pa.add(i + 32));
                let b2 = _mm512_loadu_ps(pb.add(i + 32));
                let a3 = _mm512_loadu_ps(pa.add(i + 48));
                let b3 = _mm512_loadu_ps(pb.add(i + 48));
                _mm512_stream_ps(po.add(i), _mm512_add_ps(a0, b0));
                _mm512_stream_ps(po.add(i + 16), _mm512_add_ps(a1, b1));
                _mm512_stream_ps(po.add(i + 32), _mm512_add_ps(a2, b2));
                _mm512_stream_ps(po.add(i + 48), _mm512_add_ps(a3, b3));
            }
            i += 64;
        }

        while i + 16 <= n {
            // SAFETY: `po.add(i)` is 64-byte aligned and `i + 16 <= n`.
            unsafe {
                let va = _mm512_loadu_ps(pa.add(i));
                let vb = _mm512_loadu_ps(pb.add(i));
                _mm512_stream_ps(po.add(i), _mm512_add_ps(va, vb));
            }
            i += 16;
        }

        _mm_sfence();
    } else {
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
    }

    let rem = n - i;
    if rem > 0 {
        let k = ((1u32 << rem) - 1) as __mmask16;
        // SAFETY: `rem in 1..=15`; masked loads and store touch only `i..n`.
        unsafe {
            let va = _mm512_maskz_loadu_ps(k, pa.add(i));
            let vb = _mm512_maskz_loadu_ps(k, pb.add(i));
            _mm512_mask_storeu_ps(po.add(i), k, _mm512_add_ps(va, vb));
        }
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn sub_f64_avx512(a: &[f64], b: &[f64], out: &mut [f64]) {
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let po = out.as_mut_ptr();
    let mut i = 0usize;

    if n > NT_F64_MIN_LEN {
        let misalign = (po as usize) & 63;
        if misalign != 0 {
            let head = (64 - misalign) >> 3;
            let k = ((1u16 << head) - 1) as __mmask8;
            // SAFETY: `head < 8 < n`; masked ops touch only `0..head`.
            unsafe {
                let va = _mm512_maskz_loadu_pd(k, pa);
                let vb = _mm512_maskz_loadu_pd(k, pb);
                _mm512_mask_storeu_pd(po, k, _mm512_sub_pd(va, vb));
            }
            i = head;
        }
        debug_assert_eq!((po.wrapping_add(i) as usize) & 63, 0);

        while i + 32 <= n {
            // SAFETY: `po.add(i)` is 64-byte aligned and `i + 32 <= n`.
            unsafe {
                let a0 = _mm512_loadu_pd(pa.add(i));
                let b0 = _mm512_loadu_pd(pb.add(i));
                let a1 = _mm512_loadu_pd(pa.add(i + 8));
                let b1 = _mm512_loadu_pd(pb.add(i + 8));
                let a2 = _mm512_loadu_pd(pa.add(i + 16));
                let b2 = _mm512_loadu_pd(pb.add(i + 16));
                let a3 = _mm512_loadu_pd(pa.add(i + 24));
                let b3 = _mm512_loadu_pd(pb.add(i + 24));
                _mm512_stream_pd(po.add(i), _mm512_sub_pd(a0, b0));
                _mm512_stream_pd(po.add(i + 8), _mm512_sub_pd(a1, b1));
                _mm512_stream_pd(po.add(i + 16), _mm512_sub_pd(a2, b2));
                _mm512_stream_pd(po.add(i + 24), _mm512_sub_pd(a3, b3));
            }
            i += 32;
        }

        while i + 8 <= n {
            // SAFETY: `po.add(i)` is 64-byte aligned and `i + 8 <= n`.
            unsafe {
                let va = _mm512_loadu_pd(pa.add(i));
                let vb = _mm512_loadu_pd(pb.add(i));
                _mm512_stream_pd(po.add(i), _mm512_sub_pd(va, vb));
            }
            i += 8;
        }

        _mm_sfence();
    } else {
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
    }

    let rem = n - i;
    if rem > 0 {
        let k = ((1u16 << rem) - 1) as __mmask8;
        // SAFETY: `rem in 1..=7`; masked loads and store touch only `i..n`.
        unsafe {
            let va = _mm512_maskz_loadu_pd(k, pa.add(i));
            let vb = _mm512_maskz_loadu_pd(k, pb.add(i));
            _mm512_mask_storeu_pd(po.add(i), k, _mm512_sub_pd(va, vb));
        }
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn sub_f32_avx512(a: &[f32], b: &[f32], out: &mut [f32]) {
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let po = out.as_mut_ptr();
    let mut i = 0usize;

    if n > NT_F32_MIN_LEN {
        let misalign = (po as usize) & 63;
        if misalign != 0 {
            let head = (64 - misalign) >> 2;
            let k = ((1u32 << head) - 1) as __mmask16;
            // SAFETY: `head < 16 < n`; masked ops touch only `0..head`.
            unsafe {
                let va = _mm512_maskz_loadu_ps(k, pa);
                let vb = _mm512_maskz_loadu_ps(k, pb);
                _mm512_mask_storeu_ps(po, k, _mm512_sub_ps(va, vb));
            }
            i = head;
        }
        debug_assert_eq!((po.wrapping_add(i) as usize) & 63, 0);

        while i + 64 <= n {
            // SAFETY: `po.add(i)` is 64-byte aligned and `i + 64 <= n`.
            unsafe {
                let a0 = _mm512_loadu_ps(pa.add(i));
                let b0 = _mm512_loadu_ps(pb.add(i));
                let a1 = _mm512_loadu_ps(pa.add(i + 16));
                let b1 = _mm512_loadu_ps(pb.add(i + 16));
                let a2 = _mm512_loadu_ps(pa.add(i + 32));
                let b2 = _mm512_loadu_ps(pb.add(i + 32));
                let a3 = _mm512_loadu_ps(pa.add(i + 48));
                let b3 = _mm512_loadu_ps(pb.add(i + 48));
                _mm512_stream_ps(po.add(i), _mm512_sub_ps(a0, b0));
                _mm512_stream_ps(po.add(i + 16), _mm512_sub_ps(a1, b1));
                _mm512_stream_ps(po.add(i + 32), _mm512_sub_ps(a2, b2));
                _mm512_stream_ps(po.add(i + 48), _mm512_sub_ps(a3, b3));
            }
            i += 64;
        }

        while i + 16 <= n {
            // SAFETY: `po.add(i)` is 64-byte aligned and `i + 16 <= n`.
            unsafe {
                let va = _mm512_loadu_ps(pa.add(i));
                let vb = _mm512_loadu_ps(pb.add(i));
                _mm512_stream_ps(po.add(i), _mm512_sub_ps(va, vb));
            }
            i += 16;
        }

        _mm_sfence();
    } else {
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
    }

    let rem = n - i;
    if rem > 0 {
        let k = ((1u32 << rem) - 1) as __mmask16;
        // SAFETY: `rem in 1..=15`; masked loads and store touch only `i..n`.
        unsafe {
            let va = _mm512_maskz_loadu_ps(k, pa.add(i));
            let vb = _mm512_maskz_loadu_ps(k, pb.add(i));
            _mm512_mask_storeu_ps(po.add(i), k, _mm512_sub_ps(va, vb));
        }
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

    let rem = n - i;
    if rem > 0 {
        let k = ((1u16 << rem) - 1) as __mmask8;
        // SAFETY: `rem in 1..=7`; masked loads and store touch only `i..n`.
        unsafe {
            let vx = _mm512_maskz_loadu_pd(k, px.add(i));
            let vy = _mm512_maskz_loadu_pd(k, py.add(i));
            _mm512_mask_storeu_pd(py.add(i), k, _mm512_add_pd(_mm512_mul_pd(va, vx), vy));
        }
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

    let rem = n - i;
    if rem > 0 {
        let k = ((1u32 << rem) - 1) as __mmask16;
        // SAFETY: `rem in 1..=15`; masked loads and store touch only `i..n`.
        unsafe {
            let vx = _mm512_maskz_loadu_ps(k, px.add(i));
            let vy = _mm512_maskz_loadu_ps(k, py.add(i));
            _mm512_mask_storeu_ps(py.add(i), k, _mm512_add_ps(_mm512_mul_ps(va, vx), vy));
        }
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

    if n > NT_F64_MIN_LEN {
        let misalign = (po as usize) & 63;
        if misalign != 0 {
            let head = (64 - misalign) >> 3;
            let k = ((1u16 << head) - 1) as __mmask8;
            // SAFETY: `head < 8 < n`; masked ops touch only `0..head`.
            unsafe {
                let vx = _mm512_maskz_loadu_pd(k, px);
                let vy = _mm512_maskz_loadu_pd(k, py);
                _mm512_mask_storeu_pd(po, k, _mm512_add_pd(_mm512_mul_pd(va, vx), vy));
            }
            i = head;
        }
        debug_assert_eq!((po.wrapping_add(i) as usize) & 63, 0);

        while i + 32 <= n {
            // SAFETY: `po.add(i)` is 64-byte aligned and `i + 32 <= n`.
            unsafe {
                let x0 = _mm512_loadu_pd(px.add(i));
                let y0 = _mm512_loadu_pd(py.add(i));
                let x1 = _mm512_loadu_pd(px.add(i + 8));
                let y1 = _mm512_loadu_pd(py.add(i + 8));
                let x2 = _mm512_loadu_pd(px.add(i + 16));
                let y2 = _mm512_loadu_pd(py.add(i + 16));
                let x3 = _mm512_loadu_pd(px.add(i + 24));
                let y3 = _mm512_loadu_pd(py.add(i + 24));
                _mm512_stream_pd(po.add(i), _mm512_add_pd(_mm512_mul_pd(va, x0), y0));
                _mm512_stream_pd(po.add(i + 8), _mm512_add_pd(_mm512_mul_pd(va, x1), y1));
                _mm512_stream_pd(po.add(i + 16), _mm512_add_pd(_mm512_mul_pd(va, x2), y2));
                _mm512_stream_pd(po.add(i + 24), _mm512_add_pd(_mm512_mul_pd(va, x3), y3));
            }
            i += 32;
        }

        while i + 8 <= n {
            // SAFETY: `po.add(i)` is 64-byte aligned and `i + 8 <= n`.
            unsafe {
                let vx = _mm512_loadu_pd(px.add(i));
                let vy = _mm512_loadu_pd(py.add(i));
                _mm512_stream_pd(po.add(i), _mm512_add_pd(_mm512_mul_pd(va, vx), vy));
            }
            i += 8;
        }

        _mm_sfence();
    } else {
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
    }

    let rem = n - i;
    if rem > 0 {
        let k = ((1u16 << rem) - 1) as __mmask8;
        // SAFETY: `rem in 1..=7`; masked loads and store touch only `i..n`.
        unsafe {
            let vx = _mm512_maskz_loadu_pd(k, px.add(i));
            let vy = _mm512_maskz_loadu_pd(k, py.add(i));
            _mm512_mask_storeu_pd(po.add(i), k, _mm512_add_pd(_mm512_mul_pd(va, vx), vy));
        }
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

    if n > NT_F32_MIN_LEN {
        let misalign = (po as usize) & 63;
        if misalign != 0 {
            let head = (64 - misalign) >> 2;
            let k = ((1u32 << head) - 1) as __mmask16;
            // SAFETY: `head < 16 < n`; masked ops touch only `0..head`.
            unsafe {
                let vx = _mm512_maskz_loadu_ps(k, px);
                let vy = _mm512_maskz_loadu_ps(k, py);
                _mm512_mask_storeu_ps(po, k, _mm512_add_ps(_mm512_mul_ps(va, vx), vy));
            }
            i = head;
        }
        debug_assert_eq!((po.wrapping_add(i) as usize) & 63, 0);

        while i + 64 <= n {
            // SAFETY: `po.add(i)` is 64-byte aligned and `i + 64 <= n`.
            unsafe {
                let x0 = _mm512_loadu_ps(px.add(i));
                let y0 = _mm512_loadu_ps(py.add(i));
                let x1 = _mm512_loadu_ps(px.add(i + 16));
                let y1 = _mm512_loadu_ps(py.add(i + 16));
                let x2 = _mm512_loadu_ps(px.add(i + 32));
                let y2 = _mm512_loadu_ps(py.add(i + 32));
                let x3 = _mm512_loadu_ps(px.add(i + 48));
                let y3 = _mm512_loadu_ps(py.add(i + 48));
                _mm512_stream_ps(po.add(i), _mm512_add_ps(_mm512_mul_ps(va, x0), y0));
                _mm512_stream_ps(po.add(i + 16), _mm512_add_ps(_mm512_mul_ps(va, x1), y1));
                _mm512_stream_ps(po.add(i + 32), _mm512_add_ps(_mm512_mul_ps(va, x2), y2));
                _mm512_stream_ps(po.add(i + 48), _mm512_add_ps(_mm512_mul_ps(va, x3), y3));
            }
            i += 64;
        }

        while i + 16 <= n {
            // SAFETY: `po.add(i)` is 64-byte aligned and `i + 16 <= n`.
            unsafe {
                let vx = _mm512_loadu_ps(px.add(i));
                let vy = _mm512_loadu_ps(py.add(i));
                _mm512_stream_ps(po.add(i), _mm512_add_ps(_mm512_mul_ps(va, vx), vy));
            }
            i += 16;
        }

        _mm_sfence();
    } else {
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
    }

    let rem = n - i;
    if rem > 0 {
        let k = ((1u32 << rem) - 1) as __mmask16;
        // SAFETY: `rem in 1..=15`; masked loads and store touch only `i..n`.
        unsafe {
            let vx = _mm512_maskz_loadu_ps(k, px.add(i));
            let vy = _mm512_maskz_loadu_ps(k, py.add(i));
            _mm512_mask_storeu_ps(po.add(i), k, _mm512_add_ps(_mm512_mul_ps(va, vx), vy));
        }
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn abs_f64_avx512(src: &[f64], dst: &mut [f64]) {
    let n = src.len();
    let ps = src.as_ptr();
    let pd = dst.as_mut_ptr();
    let mask = _mm512_set1_epi64(F64_ABS_MASK);
    let mut i = 0usize;

    if n > NT_F64_MIN_LEN {
        let misalign = (pd as usize) & 63;
        if misalign != 0 {
            let head = (64 - misalign) >> 3;
            let k = ((1u16 << head) - 1) as __mmask8;
            // SAFETY: `head < 8 < n`; masked ops touch only `0..head`.
            unsafe {
                let v = _mm512_castsi512_pd(_mm512_and_si512(
                    _mm512_castpd_si512(_mm512_maskz_loadu_pd(k, ps)),
                    mask,
                ));
                _mm512_mask_storeu_pd(pd, k, v);
            }
            i = head;
        }
        debug_assert_eq!((pd.wrapping_add(i) as usize) & 63, 0);

        while i + 32 <= n {
            // SAFETY: `pd.add(i)` is 64-byte aligned and `i + 32 <= n`.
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
                _mm512_stream_pd(pd.add(i), v0);
                _mm512_stream_pd(pd.add(i + 8), v1);
                _mm512_stream_pd(pd.add(i + 16), v2);
                _mm512_stream_pd(pd.add(i + 24), v3);
            }
            i += 32;
        }

        while i + 8 <= n {
            // SAFETY: `pd.add(i)` is 64-byte aligned and `i + 8 <= n`.
            unsafe {
                let v = _mm512_castsi512_pd(_mm512_and_si512(
                    _mm512_castpd_si512(_mm512_loadu_pd(ps.add(i))),
                    mask,
                ));
                _mm512_stream_pd(pd.add(i), v);
            }
            i += 8;
        }

        _mm_sfence();
    } else {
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
    }

    let rem = n - i;
    if rem > 0 {
        let k = ((1u16 << rem) - 1) as __mmask8;
        // SAFETY: `rem in 1..=7`; masked load and store touch only `i..n`.
        unsafe {
            let v = _mm512_castsi512_pd(_mm512_and_si512(
                _mm512_castpd_si512(_mm512_maskz_loadu_pd(k, ps.add(i))),
                mask,
            ));
            _mm512_mask_storeu_pd(pd.add(i), k, v);
        }
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn abs_f32_avx512(src: &[f32], dst: &mut [f32]) {
    let n = src.len();
    let ps = src.as_ptr();
    let pd = dst.as_mut_ptr();
    let mask = _mm512_set1_epi32(F32_ABS_MASK);
    let mut i = 0usize;

    if n > NT_F32_MIN_LEN {
        let misalign = (pd as usize) & 63;
        if misalign != 0 {
            let head = (64 - misalign) >> 2;
            let k = ((1u32 << head) - 1) as __mmask16;
            // SAFETY: `head < 16 < n`; masked ops touch only `0..head`.
            unsafe {
                let v = _mm512_castsi512_ps(_mm512_and_si512(
                    _mm512_castps_si512(_mm512_maskz_loadu_ps(k, ps)),
                    mask,
                ));
                _mm512_mask_storeu_ps(pd, k, v);
            }
            i = head;
        }
        debug_assert_eq!((pd.wrapping_add(i) as usize) & 63, 0);

        while i + 64 <= n {
            // SAFETY: `pd.add(i)` is 64-byte aligned and `i + 64 <= n`.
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
                _mm512_stream_ps(pd.add(i), v0);
                _mm512_stream_ps(pd.add(i + 16), v1);
                _mm512_stream_ps(pd.add(i + 32), v2);
                _mm512_stream_ps(pd.add(i + 48), v3);
            }
            i += 64;
        }

        while i + 16 <= n {
            // SAFETY: `pd.add(i)` is 64-byte aligned and `i + 16 <= n`.
            unsafe {
                let v = _mm512_castsi512_ps(_mm512_and_si512(
                    _mm512_castps_si512(_mm512_loadu_ps(ps.add(i))),
                    mask,
                ));
                _mm512_stream_ps(pd.add(i), v);
            }
            i += 16;
        }

        _mm_sfence();
    } else {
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
    }

    let rem = n - i;
    if rem > 0 {
        let k = ((1u32 << rem) - 1) as __mmask16;
        // SAFETY: `rem in 1..=15`; masked load and store touch only `i..n`.
        unsafe {
            let v = _mm512_castsi512_ps(_mm512_and_si512(
                _mm512_castps_si512(_mm512_maskz_loadu_ps(k, ps.add(i))),
                mask,
            ));
            _mm512_mask_storeu_ps(pd.add(i), k, v);
        }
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
    if n > NT_F64_MIN_LEN {
        let misalign = (pd as usize) & 63;
        if misalign != 0 {
            let head = (64 - misalign) >> 3;
            let k = ((1u16 << head) - 1) as __mmask8;
            // SAFETY: `head < 8 < n`; masked ops touch only `0..head`.
            unsafe {
                let v = _mm512_maskz_loadu_pd(k, ps);
                _mm512_mask_storeu_pd(pd, k, _mm512_min_pd(vmax, _mm512_max_pd(vmin, v)));
            }
            i = head;
        }
        debug_assert_eq!((pd.wrapping_add(i) as usize) & 63, 0);

        while i + 32 <= n {
            // SAFETY: `pd.add(i)` is 64-byte aligned and `i + 32 <= n`.
            unsafe {
                let v0 = _mm512_loadu_pd(ps.add(i));
                let v1 = _mm512_loadu_pd(ps.add(i + 8));
                let v2 = _mm512_loadu_pd(ps.add(i + 16));
                let v3 = _mm512_loadu_pd(ps.add(i + 24));
                _mm512_stream_pd(pd.add(i), _mm512_min_pd(vmax, _mm512_max_pd(vmin, v0)));
                _mm512_stream_pd(pd.add(i + 8), _mm512_min_pd(vmax, _mm512_max_pd(vmin, v1)));
                _mm512_stream_pd(pd.add(i + 16), _mm512_min_pd(vmax, _mm512_max_pd(vmin, v2)));
                _mm512_stream_pd(pd.add(i + 24), _mm512_min_pd(vmax, _mm512_max_pd(vmin, v3)));
            }
            i += 32;
        }

        while i + 8 <= n {
            // SAFETY: `pd.add(i)` is 64-byte aligned and `i + 8 <= n`.
            unsafe {
                let v = _mm512_loadu_pd(ps.add(i));
                _mm512_stream_pd(pd.add(i), _mm512_min_pd(vmax, _mm512_max_pd(vmin, v)));
            }
            i += 8;
        }

        _mm_sfence();
    } else {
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
    }

    let rem = n - i;
    if rem > 0 {
        let k = ((1u16 << rem) - 1) as __mmask8;
        // SAFETY: `rem in 1..=7`; masked load and store touch only `i..n`.
        unsafe {
            let v = _mm512_maskz_loadu_pd(k, ps.add(i));
            _mm512_mask_storeu_pd(pd.add(i), k, _mm512_min_pd(vmax, _mm512_max_pd(vmin, v)));
        }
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

    if n > NT_F32_MIN_LEN {
        let misalign = (pd as usize) & 63;
        if misalign != 0 {
            let head = (64 - misalign) >> 2;
            let k = ((1u32 << head) - 1) as __mmask16;
            // SAFETY: `head < 16 < n`; masked ops touch only `0..head`.
            unsafe {
                let v = _mm512_maskz_loadu_ps(k, ps);
                _mm512_mask_storeu_ps(pd, k, _mm512_min_ps(vmax, _mm512_max_ps(vmin, v)));
            }
            i = head;
        }
        debug_assert_eq!((pd.wrapping_add(i) as usize) & 63, 0);

        while i + 64 <= n {
            // SAFETY: `pd.add(i)` is 64-byte aligned and `i + 64 <= n`.
            unsafe {
                let v0 = _mm512_loadu_ps(ps.add(i));
                let v1 = _mm512_loadu_ps(ps.add(i + 16));
                let v2 = _mm512_loadu_ps(ps.add(i + 32));
                let v3 = _mm512_loadu_ps(ps.add(i + 48));
                _mm512_stream_ps(pd.add(i), _mm512_min_ps(vmax, _mm512_max_ps(vmin, v0)));
                _mm512_stream_ps(pd.add(i + 16), _mm512_min_ps(vmax, _mm512_max_ps(vmin, v1)));
                _mm512_stream_ps(pd.add(i + 32), _mm512_min_ps(vmax, _mm512_max_ps(vmin, v2)));
                _mm512_stream_ps(pd.add(i + 48), _mm512_min_ps(vmax, _mm512_max_ps(vmin, v3)));
            }
            i += 64;
        }

        while i + 16 <= n {
            // SAFETY: `pd.add(i)` is 64-byte aligned and `i + 16 <= n`.
            unsafe {
                let v = _mm512_loadu_ps(ps.add(i));
                _mm512_stream_ps(pd.add(i), _mm512_min_ps(vmax, _mm512_max_ps(vmin, v)));
            }
            i += 16;
        }

        _mm_sfence();
    } else {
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
    }

    let rem = n - i;
    if rem > 0 {
        let k = ((1u32 << rem) - 1) as __mmask16;
        // SAFETY: `rem in 1..=15`; masked load and store touch only `i..n`.
        unsafe {
            let v = _mm512_maskz_loadu_ps(k, ps.add(i));
            _mm512_mask_storeu_ps(pd.add(i), k, _mm512_min_ps(vmax, _mm512_max_ps(vmin, v)));
        }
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

#[target_feature(enable = "avx512f")]
#[inline(always)]
unsafe fn hmax_8_f64_avx512(v: __m512d) -> f64 {
    let m4 = _mm256_max_pd(_mm512_castpd512_pd256(v), _mm512_extractf64x4_pd(v, 1));
    let m2 = _mm_max_pd(_mm256_castpd256_pd128(m4), _mm256_extractf128_pd(m4, 1));
    _mm_cvtsd_f64(_mm_max_sd(m2, _mm_unpackhi_pd(m2, m2)))
}

#[target_feature(enable = "avx512f")]
#[inline(always)]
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

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline(always)]
unsafe fn neumaier_step_512_pd(sum: &mut __m512d, comp: &mut __m512d, x: __m512d) {
    let t = _mm512_add_pd(*sum, x);
    let m = _mm512_cmp_pd_mask(*sum, x, _CMP_GE_OQ);
    let hi = _mm512_mask_blend_pd(m, x, *sum);
    let lo = _mm512_mask_blend_pd(m, *sum, x);
    *comp = _mm512_add_pd(*comp, _mm512_add_pd(_mm512_sub_pd(hi, t), lo));
    *sum = t;
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline(always)]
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
#[inline(always)]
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
#[inline(always)]
unsafe fn neumaier_step_512_ps(sum: &mut __m512, comp: &mut __m512, x: __m512) {
    let t = _mm512_add_ps(*sum, x);
    let m = _mm512_cmp_ps_mask(*sum, x, _CMP_GE_OQ);
    let hi = _mm512_mask_blend_ps(m, x, *sum);
    let lo = _mm512_mask_blend_ps(m, *sum, x);
    *comp = _mm512_add_ps(*comp, _mm512_add_ps(_mm512_sub_ps(hi, t), lo));
    *sum = t;
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline(always)]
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
#[inline(always)]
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

    // Stage 2: 4x-unrolled search for earliest index matching `min_s` and `max_s` with early exit.
    let vmin_b = _mm512_set1_pd(min_s);
    let vmax_b = _mm512_set1_pd(max_s);
    let mut min_idx = usize::MAX;
    let mut max_idx = usize::MAX;
    let mut j = 0usize;

    while j + 32 <= n {
        // SAFETY: `j + 32 <= n` guarantees 32 elements are readable.
        let (km0, kx0, km1, kx1, km2, kx2, km3, kx3) = unsafe {
            let x0 = _mm512_loadu_pd(ptr.add(j));
            let x1 = _mm512_loadu_pd(ptr.add(j + 8));
            let x2 = _mm512_loadu_pd(ptr.add(j + 16));
            let x3 = _mm512_loadu_pd(ptr.add(j + 24));
            (
                _mm512_cmp_pd_mask(x0, vmin_b, _CMP_EQ_OQ),
                _mm512_cmp_pd_mask(x0, vmax_b, _CMP_EQ_OQ),
                _mm512_cmp_pd_mask(x1, vmin_b, _CMP_EQ_OQ),
                _mm512_cmp_pd_mask(x1, vmax_b, _CMP_EQ_OQ),
                _mm512_cmp_pd_mask(x2, vmin_b, _CMP_EQ_OQ),
                _mm512_cmp_pd_mask(x2, vmax_b, _CMP_EQ_OQ),
                _mm512_cmp_pd_mask(x3, vmin_b, _CMP_EQ_OQ),
                _mm512_cmp_pd_mask(x3, vmax_b, _CMP_EQ_OQ),
            )
        };
        let km_all = u32::from(km0)
            | (u32::from(km1) << 8)
            | (u32::from(km2) << 16)
            | (u32::from(km3) << 24);
        let kx_all = u32::from(kx0)
            | (u32::from(kx1) << 8)
            | (u32::from(kx2) << 16)
            | (u32::from(kx3) << 24);
        if (km_all | kx_all) != 0 {
            if min_idx == usize::MAX && km_all != 0 {
                min_idx = j + km_all.trailing_zeros() as usize;
            }
            if max_idx == usize::MAX && kx_all != 0 {
                max_idx = j + kx_all.trailing_zeros() as usize;
            }
            if min_idx != usize::MAX && max_idx != usize::MAX {
                return (min_idx, max_idx);
            }
        }
        j += 32;
    }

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

    let rem = n - j;
    if rem > 0 {
        let k = ((1u16 << rem) - 1) as __mmask8;
        // SAFETY: zero-masked load reads only `j..n`; masked compares ignore inactive lanes.
        let x = unsafe { _mm512_maskz_loadu_pd(k, ptr.add(j)) };
        let km = _mm512_mask_cmp_pd_mask(k, x, vmin_b, _CMP_EQ_OQ);
        let kx = _mm512_mask_cmp_pd_mask(k, x, vmax_b, _CMP_EQ_OQ);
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

    while j + 64 <= n {
        // SAFETY: `j + 64 <= n` guarantees 64 elements are readable.
        let (km0, kx0, km1, kx1, km2, kx2, km3, kx3) = unsafe {
            let x0 = _mm512_loadu_ps(ptr.add(j));
            let x1 = _mm512_loadu_ps(ptr.add(j + 16));
            let x2 = _mm512_loadu_ps(ptr.add(j + 32));
            let x3 = _mm512_loadu_ps(ptr.add(j + 48));
            (
                _mm512_cmp_ps_mask(x0, vmin_b, _CMP_EQ_OQ),
                _mm512_cmp_ps_mask(x0, vmax_b, _CMP_EQ_OQ),
                _mm512_cmp_ps_mask(x1, vmin_b, _CMP_EQ_OQ),
                _mm512_cmp_ps_mask(x1, vmax_b, _CMP_EQ_OQ),
                _mm512_cmp_ps_mask(x2, vmin_b, _CMP_EQ_OQ),
                _mm512_cmp_ps_mask(x2, vmax_b, _CMP_EQ_OQ),
                _mm512_cmp_ps_mask(x3, vmin_b, _CMP_EQ_OQ),
                _mm512_cmp_ps_mask(x3, vmax_b, _CMP_EQ_OQ),
            )
        };
        let km_all = u64::from(km0)
            | (u64::from(km1) << 16)
            | (u64::from(km2) << 32)
            | (u64::from(km3) << 48);
        let kx_all = u64::from(kx0)
            | (u64::from(kx1) << 16)
            | (u64::from(kx2) << 32)
            | (u64::from(kx3) << 48);
        if (km_all | kx_all) != 0 {
            if min_idx == usize::MAX && km_all != 0 {
                min_idx = j + km_all.trailing_zeros() as usize;
            }
            if max_idx == usize::MAX && kx_all != 0 {
                max_idx = j + kx_all.trailing_zeros() as usize;
            }
            if min_idx != usize::MAX && max_idx != usize::MAX {
                return (min_idx, max_idx);
            }
        }
        j += 64;
    }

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

    let rem = n - j;
    if rem > 0 {
        let k = ((1u32 << rem) - 1) as __mmask16;
        // SAFETY: zero-masked load reads only `j..n`; masked compares ignore inactive lanes.
        let x = unsafe { _mm512_maskz_loadu_ps(k, ptr.add(j)) };
        let km = _mm512_mask_cmp_ps_mask(k, x, vmin_b, _CMP_EQ_OQ);
        let kx = _mm512_mask_cmp_ps_mask(k, x, vmax_b, _CMP_EQ_OQ);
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
        let mut c = 0usize;
        let num_chunks = out.len();
        while c + 4 <= num_chunks && (c + 4) * 8 <= n {
            let s0 = c * 8;
            // SAFETY: `(c + 4) * 8 <= n` guarantees 32 readable `f64` elements.
            unsafe {
                let v0 = _mm512_loadu_pd(ptr.add(s0));
                let v1 = _mm512_loadu_pd(ptr.add(s0 + 8));
                let v2 = _mm512_loadu_pd(ptr.add(s0 + 16));
                let v3 = _mm512_loadu_pd(ptr.add(s0 + 24));
                let (lo0, hi0) = hminmax_8_f64_avx512(v0, v0);
                let (lo1, hi1) = hminmax_8_f64_avx512(v1, v1);
                let (lo2, hi2) = hminmax_8_f64_avx512(v2, v2);
                let (lo3, hi3) = hminmax_8_f64_avx512(v3, v3);
                let km0 = _mm512_cmp_pd_mask(v0, _mm512_set1_pd(lo0), _CMP_EQ_OQ);
                let kx0 = _mm512_cmp_pd_mask(v0, _mm512_set1_pd(hi0), _CMP_EQ_OQ);
                let km1 = _mm512_cmp_pd_mask(v1, _mm512_set1_pd(lo1), _CMP_EQ_OQ);
                let kx1 = _mm512_cmp_pd_mask(v1, _mm512_set1_pd(hi1), _CMP_EQ_OQ);
                let km2 = _mm512_cmp_pd_mask(v2, _mm512_set1_pd(lo2), _CMP_EQ_OQ);
                let kx2 = _mm512_cmp_pd_mask(v2, _mm512_set1_pd(hi2), _CMP_EQ_OQ);
                let km3 = _mm512_cmp_pd_mask(v3, _mm512_set1_pd(lo3), _CMP_EQ_OQ);
                let kx3 = _mm512_cmp_pd_mask(v3, _mm512_set1_pd(hi3), _CMP_EQ_OQ);
                if (km0 != 0 && kx0 != 0)
                    && (km1 != 0 && kx1 != 0)
                    && (km2 != 0 && kx2 != 0)
                    && (km3 != 0 && kx3 != 0)
                {
                    out[c] = (
                        base_offset + s0 + km0.trailing_zeros() as usize,
                        base_offset + s0 + kx0.trailing_zeros() as usize,
                    );
                    out[c + 1] = (
                        base_offset + s0 + 8 + km1.trailing_zeros() as usize,
                        base_offset + s0 + 8 + kx1.trailing_zeros() as usize,
                    );
                    out[c + 2] = (
                        base_offset + s0 + 16 + km2.trailing_zeros() as usize,
                        base_offset + s0 + 16 + kx2.trailing_zeros() as usize,
                    );
                    out[c + 3] = (
                        base_offset + s0 + 24 + km3.trailing_zeros() as usize,
                        base_offset + s0 + 24 + kx3.trailing_zeros() as usize,
                    );
                } else {
                    for k in 0..4 {
                        let st = s0 + k * 8;
                        let (mi, ma) = argmin_argmax_f64_scalar(&values[st..st + 8]);
                        out[c + k] = (base_offset + st + mi, base_offset + st + ma);
                    }
                }
            }
            c += 4;
        }
        while c < num_chunks {
            let start = c * 8;
            if start + 8 <= n {
                // SAFETY: `start + 8 <= n` guarantees 8 readable elements.
                let (mi, ma) = unsafe { argmin_argmax_8_f64_avx512(ptr.add(start)) };
                out[c] = (base_offset + start + mi, base_offset + start + ma);
            } else {
                let (mi, ma) = argmin_argmax_f64_scalar(&values[start..n]);
                out[c] = (base_offset + start + mi, base_offset + start + ma);
            }
            c += 1;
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

/// Fused single-pass `all_finite` + chunked `(argmin, argmax)` for `WaveformPyramid` (`f64`).
/// Returns `false` if any element in `values` is non-finite (`NaN` or `±Inf`).
pub(crate) fn argmin_argmax_chunks_f64_checked(
    values: &[f64],
    chunk_size: usize,
    base_offset: usize,
    out: &mut [(usize, usize)],
) -> bool {
    debug_assert!(chunk_size > 0);
    debug_assert_eq!(out.len(), values.len().div_ceil(chunk_size));
    if has_avx512_dq_vl() {
        // SAFETY: AVX-512F + DQ + VL verified.
        unsafe { argmin_argmax_chunks_f64_checked_avx512dq(values, chunk_size, base_offset, out) }
    } else {
        if !all_finite_f64(values) {
            return false;
        }
        argmin_argmax_chunks_f64(values, chunk_size, base_offset, out);
        true
    }
}

/// Fused single-pass `all_finite` + chunked `(argmin, argmax)` for `WaveformPyramid` (`f32`).
pub(crate) fn argmin_argmax_chunks_f32_checked(
    values: &[f32],
    chunk_size: usize,
    base_offset: usize,
    out: &mut [(usize, usize)],
) -> bool {
    debug_assert!(chunk_size > 0);
    debug_assert_eq!(out.len(), values.len().div_ceil(chunk_size));
    if has_avx512_dq_vl() {
        // SAFETY: AVX-512F + DQ + VL verified.
        unsafe { argmin_argmax_chunks_f32_checked_avx512dq(values, chunk_size, base_offset, out) }
    } else {
        if !all_finite_f32(values) {
            return false;
        }
        argmin_argmax_chunks_f32(values, chunk_size, base_offset, out);
        true
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn argmin_argmax_chunks_f64_checked_avx512dq(
    values: &[f64],
    chunk_size: usize,
    base_offset: usize,
    out: &mut [(usize, usize)],
) -> bool {
    debug_assert!(chunk_size > 0);
    debug_assert_eq!(out.len(), values.len().div_ceil(chunk_size));
    let n = values.len();
    let ptr = values.as_ptr();
    if chunk_size == 8 {
        let mut c = 0usize;
        let num_chunks = out.len();
        while c + 4 <= num_chunks && (c + 4) * 8 <= n {
            let s0 = c * 8;
            // SAFETY: `(c + 4) * 8 <= n` guarantees 32 readable `f64` elements.
            unsafe {
                let v0 = _mm512_loadu_pd(ptr.add(s0));
                let v1 = _mm512_loadu_pd(ptr.add(s0 + 8));
                let v2 = _mm512_loadu_pd(ptr.add(s0 + 16));
                let v3 = _mm512_loadu_pd(ptr.add(s0 + 24));
                let nf = _mm512_fpclass_pd_mask(v0, FPCLASS_NON_FINITE)
                    | _mm512_fpclass_pd_mask(v1, FPCLASS_NON_FINITE)
                    | _mm512_fpclass_pd_mask(v2, FPCLASS_NON_FINITE)
                    | _mm512_fpclass_pd_mask(v3, FPCLASS_NON_FINITE);
                if nf != 0 {
                    return false;
                }
                let (lo0, hi0) = hminmax_8_f64_avx512(v0, v0);
                let (lo1, hi1) = hminmax_8_f64_avx512(v1, v1);
                let (lo2, hi2) = hminmax_8_f64_avx512(v2, v2);
                let (lo3, hi3) = hminmax_8_f64_avx512(v3, v3);
                let mi0 = _mm512_cmp_pd_mask(v0, _mm512_set1_pd(lo0), _CMP_EQ_OQ).trailing_zeros()
                    as usize;
                let ma0 = _mm512_cmp_pd_mask(v0, _mm512_set1_pd(hi0), _CMP_EQ_OQ).trailing_zeros()
                    as usize;
                let mi1 = _mm512_cmp_pd_mask(v1, _mm512_set1_pd(lo1), _CMP_EQ_OQ).trailing_zeros()
                    as usize;
                let ma1 = _mm512_cmp_pd_mask(v1, _mm512_set1_pd(hi1), _CMP_EQ_OQ).trailing_zeros()
                    as usize;
                let mi2 = _mm512_cmp_pd_mask(v2, _mm512_set1_pd(lo2), _CMP_EQ_OQ).trailing_zeros()
                    as usize;
                let ma2 = _mm512_cmp_pd_mask(v2, _mm512_set1_pd(hi2), _CMP_EQ_OQ).trailing_zeros()
                    as usize;
                let mi3 = _mm512_cmp_pd_mask(v3, _mm512_set1_pd(lo3), _CMP_EQ_OQ).trailing_zeros()
                    as usize;
                let ma3 = _mm512_cmp_pd_mask(v3, _mm512_set1_pd(hi3), _CMP_EQ_OQ).trailing_zeros()
                    as usize;
                out[c] = (base_offset + s0 + mi0, base_offset + s0 + ma0);
                out[c + 1] = (base_offset + s0 + 8 + mi1, base_offset + s0 + 8 + ma1);
                out[c + 2] = (base_offset + s0 + 16 + mi2, base_offset + s0 + 16 + ma2);
                out[c + 3] = (base_offset + s0 + 24 + mi3, base_offset + s0 + 24 + ma3);
            }
            c += 4;
        }
        while c < num_chunks {
            let start = c * 8;
            if start + 8 <= n {
                // SAFETY: `start + 8 <= n` guarantees 8 readable `f64` elements.
                unsafe {
                    let v = _mm512_loadu_pd(ptr.add(start));
                    if _mm512_fpclass_pd_mask(v, FPCLASS_NON_FINITE) != 0 {
                        return false;
                    }
                    let (lo, hi) = hminmax_8_f64_avx512(v, v);
                    let mi = _mm512_cmp_pd_mask(v, _mm512_set1_pd(lo), _CMP_EQ_OQ).trailing_zeros()
                        as usize;
                    let ma = _mm512_cmp_pd_mask(v, _mm512_set1_pd(hi), _CMP_EQ_OQ).trailing_zeros()
                        as usize;
                    out[c] = (base_offset + start + mi, base_offset + start + ma);
                }
            } else {
                let tail = &values[start..n];
                if !tail.iter().all(|v| v.is_finite()) {
                    return false;
                }
                let (mi, ma) = argmin_argmax_f64_scalar(tail);
                out[c] = (base_offset + start + mi, base_offset + start + ma);
            }
            c += 1;
        }
        return true;
    }

    // General chunk sizes: validate chunk batch with `vfpclasspd` (hot in L1) then scan.
    // SAFETY: AVX-512F + DQ + VL enabled in this function.
    if unsafe { has_fpclass_f64_avx512dq::<FPCLASS_NON_FINITE>(values) } {
        return false;
    }
    // SAFETY: AVX-512F enabled in this function.
    unsafe { argmin_argmax_chunks_f64_avx512(values, chunk_size, base_offset, out) };
    true
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn argmin_argmax_chunks_f32_checked_avx512dq(
    values: &[f32],
    chunk_size: usize,
    base_offset: usize,
    out: &mut [(usize, usize)],
) -> bool {
    // SAFETY: AVX-512F + DQ + VL enabled in this function.
    if unsafe { has_fpclass_f32_avx512dq::<FPCLASS_NON_FINITE>(values) } {
        return false;
    }
    // SAFETY: AVX-512F enabled in this function.
    unsafe { argmin_argmax_chunks_f32_avx512(values, chunk_size, base_offset, out) };
    true
}

// ---------------------------------------------------------------------------
// Streaming copy for >48 MiB unit/temperature identity transfers
// ---------------------------------------------------------------------------

pub(crate) fn copy_f64(src: &[f64], dst: &mut [f64]) {
    debug_assert_eq!(src.len(), dst.len());
    if src.len() > NT_F64_MIN_LEN && has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F support and slices have equal length.
        unsafe { copy_f64_nt_avx512(src, dst) };
    } else {
        dst.copy_from_slice(src);
    }
}

pub(crate) fn copy_f32(src: &[f32], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    if src.len() > NT_F32_MIN_LEN && has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F support and slices have equal length.
        unsafe { copy_f32_nt_avx512(src, dst) };
    } else {
        dst.copy_from_slice(src);
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn copy_f64_nt_avx512(src: &[f64], dst: &mut [f64]) {
    let n = src.len();
    let ps = src.as_ptr();
    let pd = dst.as_mut_ptr();
    let mut i = 0usize;

    let misalign = (pd as usize) & 63;
    if misalign != 0 {
        let head = (64 - misalign) >> 3;
        let k = ((1u16 << head) - 1) as __mmask8;
        // SAFETY: `head < 8 < n`; masked ops touch only `0..head`.
        unsafe {
            _mm512_mask_storeu_pd(pd, k, _mm512_maskz_loadu_pd(k, ps));
        }
        i = head;
    }
    debug_assert_eq!((pd.wrapping_add(i) as usize) & 63, 0);

    while i + 32 <= n {
        // SAFETY: `pd.add(i)` is 64-byte aligned and `i + 32 <= n`.
        unsafe {
            let v0 = _mm512_loadu_pd(ps.add(i));
            let v1 = _mm512_loadu_pd(ps.add(i + 8));
            let v2 = _mm512_loadu_pd(ps.add(i + 16));
            let v3 = _mm512_loadu_pd(ps.add(i + 24));
            _mm512_stream_pd(pd.add(i), v0);
            _mm512_stream_pd(pd.add(i + 8), v1);
            _mm512_stream_pd(pd.add(i + 16), v2);
            _mm512_stream_pd(pd.add(i + 24), v3);
        }
        i += 32;
    }

    while i + 8 <= n {
        // SAFETY: `pd.add(i)` is 64-byte aligned and `i + 8 <= n`.
        unsafe {
            _mm512_stream_pd(pd.add(i), _mm512_loadu_pd(ps.add(i)));
        }
        i += 8;
    }

    _mm_sfence();

    let rem = n - i;
    if rem > 0 {
        let k = ((1u16 << rem) - 1) as __mmask8;
        // SAFETY: `rem in 1..=7`; masked ops touch only `i..n`.
        unsafe {
            _mm512_mask_storeu_pd(pd.add(i), k, _mm512_maskz_loadu_pd(k, ps.add(i)));
        }
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn copy_f32_nt_avx512(src: &[f32], dst: &mut [f32]) {
    let n = src.len();
    let ps = src.as_ptr();
    let pd = dst.as_mut_ptr();
    let mut i = 0usize;

    let misalign = (pd as usize) & 63;
    if misalign != 0 {
        let head = (64 - misalign) >> 2;
        let k = ((1u32 << head) - 1) as __mmask16;
        // SAFETY: `head < 16 < n`; masked ops touch only `0..head`.
        unsafe {
            _mm512_mask_storeu_ps(pd, k, _mm512_maskz_loadu_ps(k, ps));
        }
        i = head;
    }
    debug_assert_eq!((pd.wrapping_add(i) as usize) & 63, 0);

    while i + 64 <= n {
        // SAFETY: `pd.add(i)` is 64-byte aligned and `i + 64 <= n`.
        unsafe {
            let v0 = _mm512_loadu_ps(ps.add(i));
            let v1 = _mm512_loadu_ps(ps.add(i + 16));
            let v2 = _mm512_loadu_ps(ps.add(i + 32));
            let v3 = _mm512_loadu_ps(ps.add(i + 48));
            _mm512_stream_ps(pd.add(i), v0);
            _mm512_stream_ps(pd.add(i + 16), v1);
            _mm512_stream_ps(pd.add(i + 32), v2);
            _mm512_stream_ps(pd.add(i + 48), v3);
        }
        i += 64;
    }

    while i + 16 <= n {
        // SAFETY: `pd.add(i)` is 64-byte aligned and `i + 16 <= n`.
        unsafe {
            _mm512_stream_ps(pd.add(i), _mm512_loadu_ps(ps.add(i)));
        }
        i += 16;
    }

    _mm_sfence();

    let rem = n - i;
    if rem > 0 {
        let k = ((1u32 << rem) - 1) as __mmask16;
        // SAFETY: `rem in 1..=15`; masked ops touch only `i..n`.
        unsafe {
            _mm512_mask_storeu_ps(pd.add(i), k, _mm512_maskz_loadu_ps(k, ps.add(i)));
        }
    }
}

// ---------------------------------------------------------------------------
// AVX-512BW 64-byte/cycle ASCII lexer / delimiter / whitespace scanner
// ---------------------------------------------------------------------------

pub(crate) fn lex_is_ascii(bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return true;
    }
    if has_avx512_bw_vl() {
        // SAFETY: `has_avx512_bw_vl()` verified AVX-512BW + VL support.
        unsafe { lex_is_ascii_avx512bw(bytes) }
    } else if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support.
        unsafe { lex_is_ascii_avx2(bytes) }
    } else {
        bytes.is_ascii()
    }
}

#[target_feature(enable = "avx512bw,avx512vl")]
unsafe fn lex_is_ascii_avx512bw(bytes: &[u8]) -> bool {
    let n = bytes.len();
    let ptr = bytes.as_ptr();
    let mut i = 0usize;

    while i + 256 <= n {
        // SAFETY: `i + 256 <= n` guarantees 256 bytes are readable.
        let any_hi = unsafe {
            let v0 = _mm512_loadu_si512(ptr.add(i).cast());
            let v1 = _mm512_loadu_si512(ptr.add(i + 64).cast());
            let v2 = _mm512_loadu_si512(ptr.add(i + 128).cast());
            let v3 = _mm512_loadu_si512(ptr.add(i + 192).cast());
            let acc = _mm512_or_si512(_mm512_or_si512(v0, v1), _mm512_or_si512(v2, v3));
            _mm512_movepi8_mask(acc)
        };
        if any_hi != 0 {
            return false;
        }
        i += 256;
    }

    while i + 64 <= n {
        // SAFETY: `i + 64 <= n` guarantees 64 bytes are readable.
        let v = unsafe { _mm512_loadu_si512(ptr.add(i).cast()) };
        if _mm512_movepi8_mask(v) != 0 {
            return false;
        }
        i += 64;
    }

    let rem = n - i;
    if rem > 0 {
        let k = (1u64 << rem) - 1;
        // SAFETY: zero-masked load reads only `i..n`; inactive lanes are `0` (ASCII).
        let v = unsafe { _mm512_maskz_loadu_epi8(k, ptr.add(i).cast()) };
        if _mm512_movepi8_mask(v) != 0 {
            return false;
        }
    }

    true
}

#[target_feature(enable = "avx2")]
unsafe fn lex_is_ascii_avx2(bytes: &[u8]) -> bool {
    let n = bytes.len();
    let ptr = bytes.as_ptr();
    let mut i = 0usize;
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` guarantees 32 bytes are readable.
        let v = unsafe { _mm256_loadu_si256(ptr.add(i).cast()) };
        if _mm256_movemask_epi8(v) != 0 {
            return false;
        }
        i += 32;
    }
    bytes[i..].is_ascii()
}

pub(crate) fn lex_skip_ascii_whitespace(bytes: &[u8]) -> usize {
    if bytes.is_empty() {
        return 0;
    }
    if has_avx512_bw_vl() {
        // SAFETY: `has_avx512_bw_vl()` verified AVX-512BW + VL support.
        unsafe { lex_skip_ascii_whitespace_avx512bw(bytes) }
    } else if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support.
        unsafe { lex_skip_ascii_whitespace_avx2(bytes) }
    } else {
        let mut i = 0usize;
        while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\r' | b'\n') {
            i += 1;
        }
        i
    }
}

#[target_feature(enable = "avx512bw,avx512vl")]
#[inline]
unsafe fn avx512bw_ws_lut() -> __m512i {
    // 2-instruction ASCII whitespace classifier (`vpshufb` + `vpcmpeqb`):
    // Low-nibble table mapping: 0x0 -> 0x20 (' '), 0x9 -> 0x09 ('\t'),
    // 0xA -> 0x0A ('\n'), 0xD -> 0x0D ('\r'), all other nibbles -> 0x00.
    // Any byte with low nibble != 0 cannot equal 0x00, any byte >= 0x80 yields
    // 0x00 from `vpshufb` (and cannot equal 0x00), and among low-nibble-0 bytes
    // only 0x20 equals 0x20. Exact across all 256 byte values!
    let lane = _mm_setr_epi8(
        0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x09, 0x0A, 0x00, 0x00, 0x0D, 0x00,
        0x00,
    );
    _mm512_broadcast_i32x4(lane)
}

#[target_feature(enable = "avx512bw,avx512vl")]
unsafe fn lex_skip_ascii_whitespace_avx512bw(bytes: &[u8]) -> usize {
    let n = bytes.len();
    let ptr = bytes.as_ptr();
    // SAFETY: AVX-512BW + VL enabled in this function.
    let ws_lut = unsafe { avx512bw_ws_lut() };
    let mut i = 0usize;

    while i + 256 <= n {
        // SAFETY: `i + 256 <= n` guarantees 256 bytes are readable.
        let (v0, v1, v2, v3) = unsafe {
            (
                _mm512_loadu_si512(ptr.add(i).cast()),
                _mm512_loadu_si512(ptr.add(i + 64).cast()),
                _mm512_loadu_si512(ptr.add(i + 128).cast()),
                _mm512_loadu_si512(ptr.add(i + 192).cast()),
            )
        };
        let m0 = _mm512_cmpeq_epi8_mask(v0, _mm512_shuffle_epi8(ws_lut, v0));
        let m1 = _mm512_cmpeq_epi8_mask(v1, _mm512_shuffle_epi8(ws_lut, v1));
        let m2 = _mm512_cmpeq_epi8_mask(v2, _mm512_shuffle_epi8(ws_lut, v2));
        let m3 = _mm512_cmpeq_epi8_mask(v3, _mm512_shuffle_epi8(ws_lut, v3));
        if (m0 & m1 & m2 & m3) != u64::MAX {
            if m0 != u64::MAX {
                return i + (!m0).trailing_zeros() as usize;
            }
            if m1 != u64::MAX {
                return i + 64 + (!m1).trailing_zeros() as usize;
            }
            if m2 != u64::MAX {
                return i + 128 + (!m2).trailing_zeros() as usize;
            }
            return i + 192 + (!m3).trailing_zeros() as usize;
        }
        i += 256;
    }

    while i + 64 <= n {
        // SAFETY: `i + 64 <= n` guarantees 64 bytes are readable.
        let v = unsafe { _mm512_loadu_si512(ptr.add(i).cast()) };
        let ws = _mm512_cmpeq_epi8_mask(v, _mm512_shuffle_epi8(ws_lut, v));
        if ws != u64::MAX {
            return i + (!ws).trailing_zeros() as usize;
        }
        i += 64;
    }

    let rem = n - i;
    if rem > 0 {
        let k = (1u64 << rem) - 1;
        // SAFETY: zero-masked load reads only `i..n`; inactive lanes are `0` (non-ws), masked by `k`.
        let v = unsafe { _mm512_maskz_loadu_epi8(k, ptr.add(i).cast()) };
        let ws = _mm512_mask_cmpeq_epi8_mask(k, v, _mm512_shuffle_epi8(ws_lut, v));
        let non_ws = (!ws) & k;
        if non_ws != 0 {
            return i + non_ws.trailing_zeros() as usize;
        }
    }

    n
}

#[target_feature(enable = "avx2")]
unsafe fn lex_skip_ascii_whitespace_avx2(bytes: &[u8]) -> usize {
    let n = bytes.len();
    let ptr = bytes.as_ptr();
    let v_sp = _mm256_set1_epi8(b' ' as i8);
    let v_tab = _mm256_set1_epi8(b'\t' as i8);
    let v_cr = _mm256_set1_epi8(b'\r' as i8);
    let v_nl = _mm256_set1_epi8(b'\n' as i8);
    let mut i = 0usize;

    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` guarantees 32 bytes are readable.
        let v = unsafe { _mm256_loadu_si256(ptr.add(i).cast()) };
        let eq = _mm256_or_si256(
            _mm256_or_si256(_mm256_cmpeq_epi8(v, v_sp), _mm256_cmpeq_epi8(v, v_tab)),
            _mm256_or_si256(_mm256_cmpeq_epi8(v, v_cr), _mm256_cmpeq_epi8(v, v_nl)),
        );
        let ws = _mm256_movemask_epi8(eq) as u32;
        if ws != u32::MAX {
            return i + (!ws).trailing_zeros() as usize;
        }
        i += 32;
    }

    while i < n && matches!(bytes[i], b' ' | b'\t' | b'\r' | b'\n') {
        i += 1;
    }
    i
}

pub(crate) fn lex_find_byte(bytes: &[u8], needle: u8) -> Option<usize> {
    if bytes.is_empty() {
        return None;
    }
    if has_avx512_bw_vl() {
        // SAFETY: `has_avx512_bw_vl()` verified AVX-512BW + VL support.
        unsafe { lex_find_byte_avx512bw(bytes, needle) }
    } else if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support.
        unsafe { lex_find_byte_avx2(bytes, needle) }
    } else {
        bytes.iter().position(|&b| b == needle)
    }
}

#[target_feature(enable = "avx512bw,avx512vl")]
unsafe fn lex_find_byte_avx512bw(bytes: &[u8], needle: u8) -> Option<usize> {
    let n = bytes.len();
    let ptr = bytes.as_ptr();
    let vn = _mm512_set1_epi8(needle as i8);
    let mut i = 0usize;

    while i + 256 <= n {
        // SAFETY: `i + 256 <= n` guarantees 256 bytes are readable.
        let (m0, m1, m2, m3) = unsafe {
            (
                _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(ptr.add(i).cast()), vn),
                _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(ptr.add(i + 64).cast()), vn),
                _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(ptr.add(i + 128).cast()), vn),
                _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(ptr.add(i + 192).cast()), vn),
            )
        };
        if (m0 | m1 | m2 | m3) != 0 {
            if m0 != 0 {
                return Some(i + m0.trailing_zeros() as usize);
            }
            if m1 != 0 {
                return Some(i + 64 + m1.trailing_zeros() as usize);
            }
            if m2 != 0 {
                return Some(i + 128 + m2.trailing_zeros() as usize);
            }
            return Some(i + 192 + m3.trailing_zeros() as usize);
        }
        i += 256;
    }

    while i + 64 <= n {
        // SAFETY: `i + 64 <= n` guarantees 64 bytes are readable.
        let m = unsafe { _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(ptr.add(i).cast()), vn) };
        if m != 0 {
            return Some(i + m.trailing_zeros() as usize);
        }
        i += 64;
    }

    let rem = n - i;
    if rem > 0 {
        let k = (1u64 << rem) - 1;
        // SAFETY: masked load + masked compare touches only `i..n`.
        let v = unsafe { _mm512_maskz_loadu_epi8(k, ptr.add(i).cast()) };
        let m = _mm512_mask_cmpeq_epi8_mask(k, v, vn);
        if m != 0 {
            return Some(i + m.trailing_zeros() as usize);
        }
    }

    None
}

#[target_feature(enable = "avx2")]
unsafe fn lex_find_byte_avx2(bytes: &[u8], needle: u8) -> Option<usize> {
    let n = bytes.len();
    let ptr = bytes.as_ptr();
    let vn = _mm256_set1_epi8(needle as i8);
    let mut i = 0usize;
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` guarantees 32 bytes are readable.
        let m = unsafe {
            _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256(ptr.add(i).cast()), vn))
        } as u32;
        if m != 0 {
            return Some(i + m.trailing_zeros() as usize);
        }
        i += 32;
    }
    bytes[i..].iter().position(|&b| b == needle).map(|o| i + o)
}

pub(crate) fn lex_find_any_byte4(bytes: &[u8], needles: [u8; 4]) -> Option<usize> {
    if bytes.is_empty() {
        return None;
    }
    if has_avx512_bw_vl() {
        // SAFETY: `has_avx512_bw_vl()` verified AVX-512BW + VL support.
        unsafe { lex_find_any_byte4_avx512bw(bytes, needles) }
    } else if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support.
        unsafe { lex_find_any_byte4_avx2(bytes, needles) }
    } else {
        let [n0, n1, n2, n3] = needles;
        bytes
            .iter()
            .position(|&b| b == n0 || b == n1 || b == n2 || b == n3)
    }
}

#[target_feature(enable = "avx512bw,avx512vl")]
unsafe fn lex_find_any_byte4_avx512bw(bytes: &[u8], needles: [u8; 4]) -> Option<usize> {
    let n = bytes.len();
    let ptr = bytes.as_ptr();
    let v0 = _mm512_set1_epi8(needles[0] as i8);
    let v1 = _mm512_set1_epi8(needles[1] as i8);
    let v2 = _mm512_set1_epi8(needles[2] as i8);
    let v3 = _mm512_set1_epi8(needles[3] as i8);
    let mut i = 0usize;

    while i + 128 <= n {
        // SAFETY: `i + 128 <= n` guarantees 128 bytes are readable.
        let (a, b) = unsafe {
            (
                _mm512_loadu_si512(ptr.add(i).cast()),
                _mm512_loadu_si512(ptr.add(i + 64).cast()),
            )
        };
        let ma = (_mm512_cmpeq_epi8_mask(a, v0) | _mm512_cmpeq_epi8_mask(a, v1))
            | (_mm512_cmpeq_epi8_mask(a, v2) | _mm512_cmpeq_epi8_mask(a, v3));
        let mb = (_mm512_cmpeq_epi8_mask(b, v0) | _mm512_cmpeq_epi8_mask(b, v1))
            | (_mm512_cmpeq_epi8_mask(b, v2) | _mm512_cmpeq_epi8_mask(b, v3));
        if (ma | mb) != 0 {
            if ma != 0 {
                return Some(i + ma.trailing_zeros() as usize);
            }
            return Some(i + 64 + mb.trailing_zeros() as usize);
        }
        i += 128;
    }

    while i + 64 <= n {
        // SAFETY: `i + 64 <= n` guarantees 64 bytes are readable.
        let v = unsafe { _mm512_loadu_si512(ptr.add(i).cast()) };
        let m = (_mm512_cmpeq_epi8_mask(v, v0) | _mm512_cmpeq_epi8_mask(v, v1))
            | (_mm512_cmpeq_epi8_mask(v, v2) | _mm512_cmpeq_epi8_mask(v, v3));
        if m != 0 {
            return Some(i + m.trailing_zeros() as usize);
        }
        i += 64;
    }

    let rem = n - i;
    if rem > 0 {
        let k = (1u64 << rem) - 1;
        // SAFETY: masked load + masked compares touch only `i..n`.
        let v = unsafe { _mm512_maskz_loadu_epi8(k, ptr.add(i).cast()) };
        let m = _mm512_mask_cmpeq_epi8_mask(k, v, v0)
            | _mm512_mask_cmpeq_epi8_mask(k, v, v1)
            | _mm512_mask_cmpeq_epi8_mask(k, v, v2)
            | _mm512_mask_cmpeq_epi8_mask(k, v, v3);
        if m != 0 {
            return Some(i + m.trailing_zeros() as usize);
        }
    }

    None
}

#[target_feature(enable = "avx2")]
unsafe fn lex_find_any_byte4_avx2(bytes: &[u8], needles: [u8; 4]) -> Option<usize> {
    let n = bytes.len();
    let ptr = bytes.as_ptr();
    let v0 = _mm256_set1_epi8(needles[0] as i8);
    let v1 = _mm256_set1_epi8(needles[1] as i8);
    let v2 = _mm256_set1_epi8(needles[2] as i8);
    let v3 = _mm256_set1_epi8(needles[3] as i8);
    let mut i = 0usize;

    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` guarantees 32 bytes are readable.
        let v = unsafe { _mm256_loadu_si256(ptr.add(i).cast()) };
        let eq = _mm256_or_si256(
            _mm256_or_si256(_mm256_cmpeq_epi8(v, v0), _mm256_cmpeq_epi8(v, v1)),
            _mm256_or_si256(_mm256_cmpeq_epi8(v, v2), _mm256_cmpeq_epi8(v, v3)),
        );
        let m = _mm256_movemask_epi8(eq) as u32;
        if m != 0 {
            return Some(i + m.trailing_zeros() as usize);
        }
        i += 32;
    }

    let [n0, n1, n2, n3] = needles;
    bytes[i..]
        .iter()
        .position(|&b| b == n0 || b == n1 || b == n2 || b == n3)
        .map(|o| i + o)
}

pub(crate) fn lex_scan_ascii_digits(bytes: &[u8]) -> usize {
    if bytes.is_empty() {
        return 0;
    }
    if has_avx512_bw_vl() {
        // SAFETY: `has_avx512_bw_vl()` verified AVX-512BW + VL support.
        unsafe { lex_scan_ascii_digits_avx512bw(bytes) }
    } else if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support.
        unsafe { lex_scan_ascii_digits_avx2(bytes) }
    } else {
        let mut i = 0usize;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        i
    }
}

#[target_feature(enable = "avx512bw,avx512vl")]
unsafe fn lex_scan_ascii_digits_avx512bw(bytes: &[u8]) -> usize {
    let n = bytes.len();
    let ptr = bytes.as_ptr();
    let v_zero = _mm512_set1_epi8(b'0' as i8);
    let v_nine = _mm512_set1_epi8(9);
    let mut i = 0usize;

    while i + 64 <= n {
        // SAFETY: `i + 64 <= n` guarantees 64 bytes are readable.
        let v = unsafe { _mm512_loadu_si512(ptr.add(i).cast()) };
        let non_digit = _mm512_cmpgt_epu8_mask(_mm512_sub_epi8(v, v_zero), v_nine);
        if non_digit != 0 {
            return i + non_digit.trailing_zeros() as usize;
        }
        i += 64;
    }

    let rem = n - i;
    if rem > 0 {
        let k = (1u64 << rem) - 1;
        // SAFETY: masked load + masked unsigned compare touches only `i..n`.
        let v = unsafe { _mm512_maskz_loadu_epi8(k, ptr.add(i).cast()) };
        let non_digit = _mm512_mask_cmpgt_epu8_mask(k, _mm512_sub_epi8(v, v_zero), v_nine);
        if non_digit != 0 {
            return i + non_digit.trailing_zeros() as usize;
        }
    }

    n
}

#[target_feature(enable = "avx2")]
unsafe fn lex_scan_ascii_digits_avx2(bytes: &[u8]) -> usize {
    let n = bytes.len();
    let ptr = bytes.as_ptr();
    // Map [b'0'..=b'9'] to [-128..=-119] so signed `cmpgt(v_lo, -119)` flags non-digits.
    let v_bias = _mm256_set1_epi8((b'0'.wrapping_add(128)) as i8);
    let v_lim = _mm256_set1_epi8((-128_i8) + 9);
    let mut i = 0usize;

    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` guarantees 32 bytes are readable.
        let v = unsafe { _mm256_loadu_si256(ptr.add(i).cast()) };
        let shifted = _mm256_sub_epi8(v, v_bias);
        let non_digit = _mm256_movemask_epi8(_mm256_cmpgt_epi8(shifted, v_lim)) as u32;
        if non_digit != 0 {
            return i + non_digit.trailing_zeros() as usize;
        }
        i += 32;
    }

    while i < n && bytes[i].is_ascii_digit() {
        i += 1;
    }
    i
}

pub(crate) fn lex_split_whitespace_ranges(bytes: &[u8], out: &mut [(usize, usize)]) -> usize {
    if bytes.is_empty() || out.is_empty() {
        return 0;
    }
    if has_avx512_bw_vl() {
        // SAFETY: `has_avx512_bw_vl()` verified AVX-512BW + VL support.
        unsafe { lex_split_whitespace_ranges_avx512bw(bytes, out) }
    } else if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support.
        unsafe { lex_split_whitespace_ranges_avx2(bytes, out) }
    } else {
        lex_split_whitespace_ranges_scalar(bytes, out)
    }
}

fn lex_split_whitespace_ranges_scalar(bytes: &[u8], out: &mut [(usize, usize)]) -> usize {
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

#[target_feature(enable = "avx512bw,avx512vl")]
unsafe fn lex_split_whitespace_ranges_avx512bw(bytes: &[u8], out: &mut [(usize, usize)]) -> usize {
    let n = bytes.len();
    let ptr = bytes.as_ptr();
    let cap = out.len();
    // SAFETY: AVX-512BW + VL enabled in this function.
    let ws_lut = unsafe { avx512bw_ws_lut() };

    let mut count = 0usize;
    let mut in_token = false;
    let mut tok_start = 0usize;
    let mut i = 0usize;

    while i + 64 <= n {
        // SAFETY: `i + 64 <= n` guarantees 64 bytes are readable.
        let v = unsafe { _mm512_loadu_si512(ptr.add(i).cast()) };
        let ws = _mm512_cmpeq_epi8_mask(v, _mm512_shuffle_epi8(ws_lut, v));
        let non_ws = !ws;
        let prev = (non_ws << 1) | u64::from(in_token);
        let mut starts = non_ws & !prev;
        let mut ends = (!non_ws) & prev;

        if in_token {
            if ends == 0 {
                i += 64;
                continue;
            }
            let e = ends.trailing_zeros() as usize;
            ends &= ends - 1;
            out[count] = (tok_start, i + e);
            count += 1;
            in_token = false;
            if count == cap {
                return count;
            }
        }

        while starts != 0 {
            let s = starts.trailing_zeros() as usize;
            starts &= starts - 1;
            if ends != 0 {
                let e = ends.trailing_zeros() as usize;
                ends &= ends - 1;
                out[count] = (i + s, i + e);
                count += 1;
                if count == cap {
                    return count;
                }
            } else {
                tok_start = i + s;
                in_token = true;
                break;
            }
        }

        i += 64;
    }

    let rem = n - i;
    if rem > 0 {
        let k = (1u64 << rem) - 1;
        // SAFETY: zero-masked load reads only `i..n`.
        let v = unsafe { _mm512_maskz_loadu_epi8(k, ptr.add(i).cast()) };
        let ws = _mm512_mask_cmpeq_epi8_mask(k, v, _mm512_shuffle_epi8(ws_lut, v));
        let non_ws = (!ws) & k;
        let prev = (non_ws << 1) | u64::from(in_token);
        let mut starts = non_ws & !prev;
        let mut ends = (!non_ws) & prev;

        if in_token {
            let e = ends.trailing_zeros() as usize;
            ends &= ends - 1;
            out[count] = (tok_start, i + e);
            count += 1;
            if count == cap {
                return count;
            }
        }

        while starts != 0 {
            let s = starts.trailing_zeros() as usize;
            starts &= starts - 1;
            let e = ends.trailing_zeros() as usize;
            ends &= ends - 1;
            out[count] = (i + s, i + e);
            count += 1;
            if count == cap {
                return count;
            }
        }
    } else if in_token && count < cap {
        out[count] = (tok_start, n);
        count += 1;
    }

    count
}

#[target_feature(enable = "avx2")]
unsafe fn lex_split_whitespace_ranges_avx2(bytes: &[u8], out: &mut [(usize, usize)]) -> usize {
    let n = bytes.len();
    let ptr = bytes.as_ptr();
    let cap = out.len();
    let v_sp = _mm256_set1_epi8(b' ' as i8);
    let v_tab = _mm256_set1_epi8(b'\t' as i8);
    let v_cr = _mm256_set1_epi8(b'\r' as i8);
    let v_nl = _mm256_set1_epi8(b'\n' as i8);

    let mut count = 0usize;
    let mut in_token = false;
    let mut tok_start = 0usize;
    let mut i = 0usize;

    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` guarantees 32 bytes are readable.
        let v = unsafe { _mm256_loadu_si256(ptr.add(i).cast()) };
        let eq = _mm256_or_si256(
            _mm256_or_si256(_mm256_cmpeq_epi8(v, v_sp), _mm256_cmpeq_epi8(v, v_tab)),
            _mm256_or_si256(_mm256_cmpeq_epi8(v, v_cr), _mm256_cmpeq_epi8(v, v_nl)),
        );
        let non_ws = !(_mm256_movemask_epi8(eq) as u32);
        let prev = (non_ws << 1) | u32::from(in_token);
        let mut starts = non_ws & !prev;
        let mut ends = (!non_ws) & prev;

        if in_token {
            if ends == 0 {
                i += 32;
                continue;
            }
            let e = ends.trailing_zeros() as usize;
            ends &= ends - 1;
            out[count] = (tok_start, i + e);
            count += 1;
            in_token = false;
            if count == cap {
                return count;
            }
        }

        while starts != 0 {
            let s = starts.trailing_zeros() as usize;
            starts &= starts - 1;
            if ends != 0 {
                let e = ends.trailing_zeros() as usize;
                ends &= ends - 1;
                out[count] = (i + s, i + e);
                count += 1;
                if count == cap {
                    return count;
                }
            } else {
                tok_start = i + s;
                in_token = true;
                break;
            }
        }

        i += 32;
    }

    while i < n && count < cap {
        let is_ws = matches!(bytes[i], b' ' | b'\t' | b'\r' | b'\n');
        if in_token {
            if is_ws {
                out[count] = (tok_start, i);
                count += 1;
                in_token = false;
            }
        } else if !is_ws {
            tok_start = i;
            in_token = true;
        }
        i += 1;
    }
    if in_token && count < cap {
        out[count] = (tok_start, n);
        count += 1;
    }

    count
}

#[cfg(all(test, feature = "std"))]
mod fallback_tests {
    use super::*;

    #[test]
    fn all_finite_avx512f_and_avx2_fallbacks_match_scalar() {
        for &len in &[
            0usize, 1, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 97,
        ] {
            let base64: Vec<f64> = (0..len)
                .map(|i| {
                    if i % 5 == 0 {
                        -0.0
                    } else if i % 7 == 0 {
                        f64::MIN_POSITIVE * 0.5
                    } else {
                        (i as f64) * 1.25 - 17.5
                    }
                })
                .collect();
            let base32: Vec<f32> = base64.iter().map(|&v| v as f32).collect();

            if has_avx512f() {
                // SAFETY: `has_avx512f()` verified AVX-512F support.
                unsafe {
                    assert!(all_finite_f64_avx512f(&base64));
                    assert!(all_finite_f32_avx512f(&base32));
                }
            }
            if has_avx2() {
                // SAFETY: `has_avx2()` verified AVX2 support.
                unsafe {
                    assert!(all_finite_f64_avx2(&base64));
                    assert!(all_finite_f32_avx2(&base32));
                }
            }

            if len > 0 {
                for &pos in &[0, len / 2, len - 1] {
                    for &bad64 in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                        let mut v64 = base64.clone();
                        v64[pos] = bad64;
                        if has_avx512f() {
                            // SAFETY: `has_avx512f()` verified AVX-512F support.
                            assert!(!unsafe { all_finite_f64_avx512f(&v64) });
                        }
                        if has_avx2() {
                            // SAFETY: `has_avx2()` verified AVX2 support.
                            assert!(!unsafe { all_finite_f64_avx2(&v64) });
                        }
                    }
                    for &bad32 in &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                        let mut v32 = base32.clone();
                        v32[pos] = bad32;
                        if has_avx512f() {
                            // SAFETY: `has_avx512f()` verified AVX-512F support.
                            assert!(!unsafe { all_finite_f32_avx512f(&v32) });
                        }
                        if has_avx2() {
                            // SAFETY: `has_avx2()` verified AVX2 support.
                            assert!(!unsafe { all_finite_f32_avx2(&v32) });
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn strictly_increasing_avx512_and_avx2_fallbacks_match_scalar() {
        for &len in &[2usize, 3, 4, 5, 8, 9, 15, 16, 17, 32, 33, 64, 65, 71] {
            let mono64: Vec<f64> = (0..len).map(|i| (i as f64) * 0.5 - 10.0).collect();
            let mono32: Vec<f32> = mono64.iter().map(|&v| v as f32).collect();

            if has_avx512f() {
                // SAFETY: `has_avx512f()` verified AVX-512F support and `len >= 2`.
                unsafe {
                    assert!(is_strictly_increasing_f64_avx512(&mono64));
                    assert!(is_strictly_increasing_f32_avx512(&mono32));
                }
            }
            if has_avx2() {
                // SAFETY: `has_avx2()` verified AVX2 support and `len >= 2`.
                unsafe {
                    assert!(is_strictly_increasing_f64_avx2(&mono64));
                    assert!(is_strictly_increasing_f32_avx2(&mono32));
                }
            }

            // Equal adjacent, decreasing, and NaN violations at start, middle, end.
            for &pos in &[0, (len - 2) / 2, len - 2] {
                let mut eq64 = mono64.clone();
                eq64[pos + 1] = eq64[pos];
                let mut nan64 = mono64.clone();
                nan64[pos + 1] = f64::NAN;

                let mut eq32 = mono32.clone();
                eq32[pos + 1] = eq32[pos];
                let mut nan32 = mono32.clone();
                nan32[pos + 1] = f32::NAN;

                if has_avx512f() {
                    // SAFETY: `has_avx512f()` verified AVX-512F support.
                    unsafe {
                        assert!(!is_strictly_increasing_f64_avx512(&eq64));
                        assert!(!is_strictly_increasing_f64_avx512(&nan64));
                        assert!(!is_strictly_increasing_f32_avx512(&eq32));
                        assert!(!is_strictly_increasing_f32_avx512(&nan32));
                    }
                }
                if has_avx2() {
                    // SAFETY: `has_avx2()` verified AVX2 support.
                    unsafe {
                        assert!(!is_strictly_increasing_f64_avx2(&eq64));
                        assert!(!is_strictly_increasing_f64_avx2(&nan64));
                        assert!(!is_strictly_increasing_f32_avx2(&eq32));
                        assert!(!is_strictly_increasing_f32_avx2(&nan32));
                    }
                }
            }
        }
    }

    #[test]
    fn elementwise_avx2_and_nt_copy_fallbacks_match_scalar() {
        for &len in &[0usize, 1, 3, 4, 7, 8, 15, 16, 33, 67] {
            let a64: Vec<f64> = (0..len)
                .map(|i| if i % 9 == 0 { -0.0 } else { (i as f64) - 12.5 })
                .collect();
            let b64: Vec<f64> = (0..len).map(|i| (i as f64) * 0.25 + 1.5).collect();
            let a32: Vec<f32> = a64.iter().map(|&v| v as f32).collect();
            let b32: Vec<f32> = b64.iter().map(|&v| v as f32).collect();

            if has_avx2() {
                let mut out64 = vec![0.0f64; len];
                let mut out32 = vec![0.0f32; len];
                // SAFETY: `has_avx2()` verified AVX2 support and slices have equal length.
                unsafe {
                    add_f64_avx2(&a64, &b64, &mut out64);
                    add_f32_avx2(&a32, &b32, &mut out32);
                }
                for i in 0..len {
                    assert_eq!(out64[i].to_bits(), (a64[i] + b64[i]).to_bits());
                    assert_eq!(out32[i].to_bits(), (a32[i] + b32[i]).to_bits());
                }

                // SAFETY: `has_avx2()` verified AVX2 support.
                unsafe {
                    sub_f64_avx2(&a64, &b64, &mut out64);
                    sub_f32_avx2(&a32, &b32, &mut out32);
                }
                for i in 0..len {
                    assert_eq!(out64[i].to_bits(), (a64[i] - b64[i]).to_bits());
                    assert_eq!(out32[i].to_bits(), (a32[i] - b32[i]).to_bits());
                }

                let mut y64 = b64.clone();
                let mut y32 = b32.clone();
                // SAFETY: `has_avx2()` verified AVX2 support.
                unsafe {
                    axpy_inplace_f64_avx2(2.5, &a64, &mut y64);
                    axpy_inplace_f32_avx2(2.5, &a32, &mut y32);
                    axpy_out_f64_avx2(2.5, &a64, &b64, &mut out64);
                    axpy_out_f32_avx2(2.5, &a32, &b32, &mut out32);
                }
                for i in 0..len {
                    assert_eq!(y64[i].to_bits(), out64[i].to_bits());
                    assert_eq!(y32[i].to_bits(), out32[i].to_bits());
                    assert!((out64[i] - (2.5 * a64[i] + b64[i])).abs() <= 1e-12);
                    assert!((out32[i] - (2.5 * a32[i] + b32[i])).abs() <= 1e-5);
                }

                // SAFETY: `has_avx2()` verified AVX2 support.
                unsafe {
                    abs_f64_avx2(&a64, &mut out64);
                    abs_f32_avx2(&a32, &mut out32);
                }
                for i in 0..len {
                    assert_eq!(out64[i].to_bits(), Magnitude::abs(a64[i]).to_bits());
                    assert_eq!(out32[i].to_bits(), Magnitude::abs(a32[i]).to_bits());
                }

                // SAFETY: `has_avx2()` verified AVX2 support.
                unsafe {
                    clamp_f64_avx2(&a64, -3.0, 5.0, &mut out64);
                    clamp_f32_avx2(&a32, -3.0, 5.0, &mut out32);
                }
                for i in 0..len {
                    assert_eq!(out64[i].to_bits(), a64[i].clamp(-3.0, 5.0).to_bits());
                    assert_eq!(out32[i].to_bits(), a32[i].clamp(-3.0, 5.0).to_bits());
                }
            }
        }

        // Direct NT streaming copy tests across every 64-byte misalignment offset.
        if has_avx512f() {
            for &len in &[8usize, 13, 39, 71] {
                let src64: Vec<f64> = (0..len).map(|i| (i as f64) * 1.5 - 4.0).collect();
                for off in 0..8 {
                    let mut buf64 = vec![f64::NAN; len + 16];
                    // SAFETY: `has_avx512f()` verified AVX-512F support and `len >= 8`.
                    unsafe { copy_f64_nt_avx512(&src64, &mut buf64[off..off + len]) };
                    for i in 0..len {
                        assert_eq!(buf64[off + i].to_bits(), src64[i].to_bits());
                    }
                    assert!(buf64[off + len].is_nan());
                }
            }
            for &len in &[16usize, 29, 79, 143] {
                let src32: Vec<f32> = (0..len).map(|i| (i as f32) * 1.5 - 4.0).collect();
                for off in 0..16 {
                    let mut buf32 = vec![f32::NAN; len + 32];
                    // SAFETY: `has_avx512f()` verified AVX-512F support and `len >= 16`.
                    unsafe { copy_f32_nt_avx512(&src32, &mut buf32[off..off + len]) };
                    for i in 0..len {
                        assert_eq!(buf32[off + i].to_bits(), src32[i].to_bits());
                    }
                    assert!(buf32[off + len].is_nan());
                }
            }
        }
    }

    #[test]
    fn reduction_avx512f_avx2_and_scalar_fallbacks_match_reference() {
        let cases64: Vec<Vec<f64>> = vec![
            vec![-0.0, 0.0],
            vec![0.0, -0.0],
            vec![f64::NAN, -0.0, 0.0, f64::NAN],
            vec![f64::NAN; 19],
            (0..69)
                .map(|i| {
                    if i == 3 {
                        f64::NAN
                    } else if i == 17 {
                        -0.0
                    } else {
                        ((i as f64) - 34.0) * 1.375
                    }
                })
                .collect(),
            vec![
                1e250, -2e250, 3e250, 4e250, -5e250, 6e250, 7e250, 8e250, 9e250,
            ],
            vec![
                1e-250, -2e-250, 3e-250, 4e-250, -5e-250, 6e-250, 7e-250, 8e-250, 9e-250,
            ],
        ];

        for v64 in &cases64 {
            let v32: Vec<f32> = v64.iter().map(|&x| x as f32).collect();

            let ref_mm64 = v64
                .iter()
                .copied()
                .fold((f64::NAN, f64::NAN), |(lo, hi), x| {
                    (scalar_min_f64(lo, x), scalar_max_f64(hi, x))
                });
            let ref_mm32 = v32
                .iter()
                .copied()
                .fold((f32::NAN, f32::NAN), |(lo, hi), x| {
                    (scalar_min_f32(lo, x), scalar_max_f32(hi, x))
                });
            let ref_ma64 = v64
                .iter()
                .copied()
                .fold(f64::NAN, |acc, x| scalar_max_f64(acc, Magnitude::abs(x)));
            let ref_ma32 = v32
                .iter()
                .copied()
                .fold(f32::NAN, |acc, x| scalar_max_f32(acc, Magnitude::abs(x)));

            let check_f64 = |got: f64, exp: f64| {
                if exp.is_nan() {
                    assert!(got.is_nan());
                } else {
                    assert_eq!(got.to_bits(), exp.to_bits());
                }
            };
            let check_f32 = |got: f32, exp: f32| {
                if exp.is_nan() {
                    assert!(got.is_nan());
                } else {
                    assert_eq!(got.to_bits(), exp.to_bits());
                }
            };

            if has_avx512f() {
                // SAFETY: `has_avx512f()` verified AVX-512F support and slices are non-empty.
                unsafe {
                    let (lo, hi) = min_max_f64_avx512(v64);
                    check_f64(lo, ref_mm64.0);
                    check_f64(hi, ref_mm64.1);
                    let (lo32, hi32) = min_max_f32_avx512(&v32);
                    check_f32(lo32, ref_mm32.0);
                    check_f32(hi32, ref_mm32.1);

                    check_f64(max_abs_f64_avx512(v64), ref_ma64);
                    check_f32(max_abs_f32_avx512(&v32), ref_ma32);

                    let sa64 = sum_abs_f64_avx512(v64);
                    let sa64_ref = sum_abs_f64_scalar(v64);
                    if sa64_ref.is_nan() {
                        assert!(sa64.is_nan());
                    } else {
                        assert!((sa64 - sa64_ref).abs() <= sa64_ref.abs() * 1e-14 + 1e-300);
                    }

                    let sa32 = sum_abs_f32_avx512(&v32);
                    let sa32_ref = sum_abs_f32_scalar(&v32);
                    if sa32_ref.is_nan() {
                        assert!(sa32.is_nan());
                    } else if sa32_ref.is_infinite() {
                        assert!(sa32.is_infinite());
                    } else {
                        assert!((sa32 - sa32_ref).abs() <= sa32_ref.abs() * 1e-5 + 1e-30);
                    }

                    let nl64 = norm_l2_f64_avx512(v64);
                    let nl64_ref = norm_l2_f64_scaled_fallback(v64);
                    if nl64_ref.is_nan() {
                        assert!(nl64.is_nan());
                    } else if nl64_ref.is_infinite() {
                        assert!(nl64.is_infinite());
                    } else {
                        assert!((nl64 - nl64_ref).abs() <= nl64_ref.abs() * 1e-13 + 1e-300);
                    }

                    let nl32 = norm_l2_f32_avx512(&v32);
                    let nl32_dq = norm_l2_f32(v32.as_slice());
                    if nl32_dq.is_nan() {
                        assert!(nl32.is_nan());
                    } else if nl32_dq.is_infinite() {
                        assert!(nl32.is_infinite());
                    } else {
                        assert!((nl32 - nl32_dq).abs() <= nl32_dq.abs() * 1e-5 + 1e-30);
                    }
                }
            }

            if has_avx2() {
                // SAFETY: `has_avx2()` verified AVX2 support and slices are non-empty.
                unsafe {
                    let (lo, hi) = min_max_f64_avx2(v64);
                    check_f64(lo, ref_mm64.0);
                    check_f64(hi, ref_mm64.1);
                    let (lo32, hi32) = min_max_f32_avx2(&v32);
                    check_f32(lo32, ref_mm32.0);
                    check_f32(hi32, ref_mm32.1);

                    check_f64(max_abs_f64_avx2(v64), ref_ma64);
                    check_f32(max_abs_f32_avx2(&v32), ref_ma32);
                }
            }
        }
    }

    #[test]
    fn argmin_argmax_avx2_and_checked_fallbacks_match_scalar() {
        let data64: Vec<f64> = (0..131)
            .map(|i| ((i * 37 % 101) as f64) - 50.0 + if i == 42 { -100.0 } else { 0.0 })
            .collect();
        let data32: Vec<f32> = data64.iter().map(|&v| v as f32).collect();

        if has_avx2() {
            for &len in &[1usize, 3, 4, 7, 8, 15, 16, 33, 131] {
                let s64 = &data64[..len];
                let s32 = &data32[..len];
                // SAFETY: `has_avx2()` verified AVX2 support and slices are non-empty.
                unsafe {
                    assert_eq!(argmin_argmax_f64_avx2(s64), argmin_argmax_f64_scalar(s64));
                    assert_eq!(argmin_argmax_f32_avx2(s32), argmin_argmax_f32_scalar(s32));
                }
            }

            let ranges = [(0, 1), (1, 5), (5, 29), (29, 97), (97, 131)];
            let mut r64 = [(0usize, 0usize); 5];
            let mut r32 = [(0usize, 0usize); 5];
            // SAFETY: `has_avx2()` verified AVX2 support.
            unsafe {
                argmin_argmax_ranges_f64_avx2(&data64, &ranges, &mut r64);
                argmin_argmax_ranges_f32_avx2(&data32, &ranges, &mut r32);
            }
            for (i, &(s, e)) in ranges.iter().enumerate() {
                let (mi64, ma64) = argmin_argmax_f64_scalar(&data64[s..e]);
                let (mi32, ma32) = argmin_argmax_f32_scalar(&data32[s..e]);
                assert_eq!(r64[i], (s + mi64, s + ma64));
                assert_eq!(r32[i], (s + mi32, s + ma32));
            }

            for &chunk_size in &[4usize, 7, 8, 16, 17] {
                let count = data64.len().div_ceil(chunk_size);
                let mut c64 = vec![(0usize, 0usize); count];
                let mut c32 = vec![(0usize, 0usize); count];
                // SAFETY: `has_avx2()` verified AVX2 support.
                unsafe {
                    argmin_argmax_chunks_f64_avx2(&data64, chunk_size, 10, &mut c64);
                    argmin_argmax_chunks_f32_avx2(&data32, chunk_size, 10, &mut c32);
                }
                for c in 0..count {
                    let s = c * chunk_size;
                    let e = (s + chunk_size).min(data64.len());
                    let (mi64, ma64) = argmin_argmax_f64_scalar(&data64[s..e]);
                    let (mi32, ma32) = argmin_argmax_f32_scalar(&data32[s..e]);
                    assert_eq!(c64[c], (10 + s + mi64, 10 + s + ma64));
                    assert_eq!(c32[c], (10 + s + mi32, 10 + s + ma32));
                }
            }
        }

        // Checked fused chunk path across valid and non-finite inputs (including tail chunks).
        for &chunk_size in &[4usize, 8, 16] {
            let count = data64.len().div_ceil(chunk_size);
            let mut out64 = vec![(0usize, 0usize); count];
            let mut out32 = vec![(0usize, 0usize); count];
            assert!(argmin_argmax_chunks_f64_checked(
                &data64, chunk_size, 0, &mut out64
            ));
            assert!(argmin_argmax_chunks_f32_checked(
                &data32, chunk_size, 0, &mut out32
            ));

            for &bad_pos in &[0, 7, 31, 64, 130] {
                let mut bad64 = data64.clone();
                bad64[bad_pos] = f64::NAN;
                assert!(!argmin_argmax_chunks_f64_checked(
                    &bad64, chunk_size, 0, &mut out64
                ));
                bad64[bad_pos] = f64::INFINITY;
                assert!(!argmin_argmax_chunks_f64_checked(
                    &bad64, chunk_size, 0, &mut out64
                ));

                let mut bad32 = data32.clone();
                bad32[bad_pos] = f32::NEG_INFINITY;
                assert!(!argmin_argmax_chunks_f32_checked(
                    &bad32, chunk_size, 0, &mut out32
                ));
            }
        }
    }

    #[test]
    fn lex_avx2_and_scalar_fallbacks_match_reference() {
        // Verify all 256 byte values individually and across AVX2 32-byte boundaries.
        for b in 0u8..=255 {
            let single = [b];
            let padded = {
                let mut v = vec![b'a'; 37];
                v[33] = b;
                v
            };
            let ws_padded = {
                let mut v = vec![b' '; 37];
                v[33] = b;
                v
            };
            let dig_padded = {
                let mut v = vec![b'5'; 37];
                v[33] = b;
                v
            };

            let exp_ws = matches!(b, b' ' | b'\t' | b'\r' | b'\n');
            if has_avx2() {
                // SAFETY: `has_avx2()` verified AVX2 support.
                unsafe {
                    assert_eq!(lex_is_ascii_avx2(&single), b < 0x80);
                    assert_eq!(lex_is_ascii_avx2(&padded), b < 0x80);
                    assert_eq!(
                        lex_skip_ascii_whitespace_avx2(&ws_padded),
                        if exp_ws { 37 } else { 33 }
                    );
                    assert_eq!(
                        lex_scan_ascii_digits_avx2(&dig_padded),
                        if b.is_ascii_digit() { 37 } else { 33 }
                    );
                }
            }
        }

        let corpus = b"   \t\r\n 10k  4.7pF\t15.5MHz\n  24Mohm   0.001uH  \r\n  3300mV   ac 1  extra_token_crossing_32_and_64_byte_boundaries_here  end";
        let mut ref_ranges = [(0usize, 0usize); 32];
        let ref_count = lex_split_whitespace_ranges_scalar(corpus, &mut ref_ranges);
        assert!(ref_count > 8);

        if has_avx2() {
            // SAFETY: `has_avx2()` verified AVX2 support.
            unsafe {
                assert!(lex_is_ascii_avx2(corpus));
                assert_eq!(lex_skip_ascii_whitespace_avx2(corpus), 7);
                assert_eq!(
                    lex_find_byte_avx2(corpus, b'M'),
                    corpus.iter().position(|&c| c == b'M')
                );
                assert_eq!(lex_find_byte_avx2(corpus, b'@'), None);
                assert_eq!(
                    lex_find_any_byte4_avx2(corpus, *b"ZMQW"),
                    corpus
                        .iter()
                        .position(|&c| matches!(c, b'Z' | b'M' | b'Q' | b'W'))
                );
                assert_eq!(lex_find_any_byte4_avx2(corpus, *b"@#$%"), None);
                assert_eq!(
                    lex_scan_ascii_digits_avx2(b"01234567890123456789012345678901234x"),
                    35
                );

                let mut avx2_ranges = [(0usize, 0usize); 32];
                let avx2_count = lex_split_whitespace_ranges_avx2(corpus, &mut avx2_ranges);
                assert_eq!(avx2_count, ref_count);
                assert_eq!(&avx2_ranges[..avx2_count], &ref_ranges[..ref_count]);

                // Verify truncated output capacity stops cleanly without OOB writes.
                let mut small_ref = [(0usize, 0usize); 3];
                let mut small_avx2 = [(0usize, 0usize); 3];
                assert_eq!(
                    lex_split_whitespace_ranges_scalar(corpus, &mut small_ref),
                    3
                );
                assert_eq!(lex_split_whitespace_ranges_avx2(corpus, &mut small_avx2), 3);
                assert_eq!(small_avx2, small_ref);
            }
        }
    }
}
