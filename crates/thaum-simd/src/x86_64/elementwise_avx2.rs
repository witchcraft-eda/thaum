//! AVX2 elementwise slice fallback kernels.

use core::arch::x86_64::*;

use thaum::Magnitude;

use super::{F32_ABS_MASK, F64_ABS_MASK};

// --- AVX2 elementwise fallbacks ---

#[target_feature(enable = "avx2")]
pub(super) unsafe fn add_f64_avx2(a: &[f64], b: &[f64], out: &mut [f64]) {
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
pub(super) unsafe fn add_f32_avx2(a: &[f32], b: &[f32], out: &mut [f32]) {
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
pub(super) unsafe fn sub_f64_avx2(a: &[f64], b: &[f64], out: &mut [f64]) {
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
pub(super) unsafe fn sub_f32_avx2(a: &[f32], b: &[f32], out: &mut [f32]) {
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
pub(super) unsafe fn axpy_inplace_f64_avx2(alpha: f64, x: &[f64], y: &mut [f64]) {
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
pub(super) unsafe fn axpy_inplace_f32_avx2(alpha: f32, x: &[f32], y: &mut [f32]) {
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
pub(super) unsafe fn axpy_out_f64_avx2(alpha: f64, x: &[f64], y: &[f64], out: &mut [f64]) {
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
pub(super) unsafe fn axpy_out_f32_avx2(alpha: f32, x: &[f32], y: &[f32], out: &mut [f32]) {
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
pub(super) unsafe fn abs_f64_avx2(src: &[f64], dst: &mut [f64]) {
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
pub(super) unsafe fn abs_f32_avx2(src: &[f32], dst: &mut [f32]) {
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
pub(super) unsafe fn clamp_f64_avx2(src: &[f64], min: f64, max: f64, dst: &mut [f64]) {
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
pub(super) unsafe fn clamp_f32_avx2(src: &[f32], min: f32, max: f32, dst: &mut [f32]) {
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
