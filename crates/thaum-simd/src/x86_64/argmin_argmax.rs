//! Single-pass and batched `argmin`/`argmax` LOD and pyramid decimation kernels.

use core::arch::x86_64::*;

use super::classify::{
    all_finite_f32, all_finite_f64, has_fpclass_f32_avx512dq, has_fpclass_f64_avx512dq,
};
use super::extrema::{hminmax_8_f64_avx512, hminmax_16_f32_avx512};
use super::{FPCLASS_NON_FINITE, has_avx2, has_avx512_dq_vl, has_avx512f};

// ---------------------------------------------------------------------------
// argmin_argmax & batched LOD / Pyramid bucket decimation
// ---------------------------------------------------------------------------

#[inline]
pub(super) fn argmin_argmax_f64_scalar(values: &[f64]) -> (usize, usize) {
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
pub(super) fn argmin_argmax_f32_scalar(values: &[f32]) -> (usize, usize) {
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
pub(super) unsafe fn argmin_argmax_f64_avx2(values: &[f64]) -> (usize, usize) {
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
pub(super) unsafe fn argmin_argmax_f32_avx2(values: &[f32]) -> (usize, usize) {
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
pub(super) unsafe fn argmin_argmax_ranges_f64_avx2(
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
pub(super) unsafe fn argmin_argmax_ranges_f32_avx2(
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
pub(super) unsafe fn argmin_argmax_chunks_f64_avx2(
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
pub(super) unsafe fn argmin_argmax_chunks_f32_avx2(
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
