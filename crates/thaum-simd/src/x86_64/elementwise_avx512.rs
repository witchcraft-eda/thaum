//! AVX-512F elementwise slice kernels with k-masked tails and non-temporal streaming stores.

use core::arch::x86_64::*;

use super::{F32_ABS_MASK, F64_ABS_MASK, NT_F32_MIN_LEN, NT_F64_MIN_LEN};

// --- AVX-512F elementwise implementations ---

#[target_feature(enable = "avx512f")]
pub(super) unsafe fn add_f64_avx512(a: &[f64], b: &[f64], out: &mut [f64]) {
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
pub(super) unsafe fn add_f32_avx512(a: &[f32], b: &[f32], out: &mut [f32]) {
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
pub(super) unsafe fn sub_f64_avx512(a: &[f64], b: &[f64], out: &mut [f64]) {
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
pub(super) unsafe fn sub_f32_avx512(a: &[f32], b: &[f32], out: &mut [f32]) {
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
pub(super) unsafe fn axpy_inplace_f64_avx512(alpha: f64, x: &[f64], y: &mut [f64]) {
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
pub(super) unsafe fn axpy_inplace_f32_avx512(alpha: f32, x: &[f32], y: &mut [f32]) {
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
pub(super) unsafe fn axpy_out_f64_avx512(alpha: f64, x: &[f64], y: &[f64], out: &mut [f64]) {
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
pub(super) unsafe fn axpy_out_f32_avx512(alpha: f32, x: &[f32], y: &[f32], out: &mut [f32]) {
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
pub(super) unsafe fn abs_f64_avx512(src: &[f64], dst: &mut [f64]) {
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
pub(super) unsafe fn abs_f32_avx512(src: &[f32], dst: &mut [f32]) {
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
pub(super) unsafe fn clamp_f64_avx512(src: &[f64], min: f64, max: f64, dst: &mut [f64]) {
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
pub(super) unsafe fn clamp_f32_avx512(src: &[f32], min: f32, max: f32, dst: &mut [f32]) {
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
