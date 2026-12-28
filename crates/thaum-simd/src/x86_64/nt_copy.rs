//! Non-temporal streaming copy kernels for large (>48 MiB) unit/temperature transfers.

use core::arch::x86_64::*;

use super::{NT_F32_MIN_LEN, NT_F64_MIN_LEN, has_avx512f};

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
pub(super) unsafe fn copy_f64_nt_avx512(src: &[f64], dst: &mut [f64]) {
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
pub(super) unsafe fn copy_f32_nt_avx512(src: &[f32], dst: &mut [f32]) {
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
