//! Internal dense/sparse vector linear algebra kernels shared across solvers.

use thaum::{Elementary, Float, Magnitude};

use super::csr::SparseCsrMatrix;

/// Relative Cholesky diagonal pivot tolerance catching rank-deficient matrices up to floating-point
/// rounding noise while remaining scale-invariant across physical SI magnitudes.
pub(super) const CHOLESKY_PIVOT_REL_TOL: f64 = 8.0 * f64::EPSILON;

/// Threshold below which squared norms fall back to scaled [`vec_norm2`] to avoid underflow.
const NORM_SQ_SAFE_MIN: f64 = 1e-280;

/// Threshold above which squared norms fall back to scaled [`vec_norm2`] to avoid overflow.
const NORM_SQ_SAFE_MAX: f64 = 1e280;

#[inline]
pub(super) fn matvec_into(a: &SparseCsrMatrix, x: &[f64], out: &mut [f64]) {
    let row_ptr = a.row_ptr();
    let col_idx = a.col_idx();
    let values = a.values();

    for (row, out_val) in out.iter_mut().enumerate() {
        let start = row_ptr[row];
        let end = row_ptr[row + 1];
        let mut sum = 0.0_f64;

        for p in start..end {
            sum += values[p] * x[col_idx[p]];
        }

        *out_val = sum;
    }
}

/// Fused sparse matrix-vector product `out = A x` and inner product `xᵀ (A x)`.
#[inline]
pub(super) fn matvec_and_dot(a: &SparseCsrMatrix, x: &[f64], out: &mut [f64]) -> f64 {
    let row_ptr = a.row_ptr();
    let col_idx = a.col_idx();
    let values = a.values();
    let mut xax = 0.0_f64;

    for (row, out_val) in out.iter_mut().enumerate() {
        let start = row_ptr[row];
        let end = row_ptr[row + 1];
        let mut sum = 0.0_f64;

        for p in start..end {
            sum += values[p] * x[col_idx[p]];
        }

        *out_val = sum;
        xax += x[row] * sum;
    }

    xax
}

#[inline]
pub(super) fn axpy(alpha: f64, x: &[f64], y: &mut [f64]) {
    for (yi, &xi) in y.iter_mut().zip(x.iter()) {
        *yi += alpha * xi;
    }
}

#[inline]
pub(super) fn norm_from_sq_or_scaled(norm_sq: f64, v: &[f64]) -> f64 {
    if norm_sq == 0.0 {
        return 0.0;
    }

    if norm_sq.is_finite() && norm_sq > NORM_SQ_SAFE_MIN && norm_sq < NORM_SQ_SAFE_MAX {
        Elementary::sqrt(norm_sq)
    } else {
        vec_norm2(v)
    }
}

#[inline]
pub(super) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .fold(0.0_f64, |acc, (&x, &y)| acc + x * y)
}

pub(super) fn vec_norm2(v: &[f64]) -> f64 {
    let scale = v
        .iter()
        .fold(0.0_f64, |acc, &x| Float::max(acc, Magnitude::abs(x)));

    if scale == 0.0 {
        return 0.0;
    }

    let mut sum_sq = 0.0_f64;

    for &x in v {
        let scaled = x / scale;
        sum_sq += scaled * scaled;
    }

    scale * Elementary::sqrt(sum_sq)
}

pub(super) fn recompute_residual(
    a: &SparseCsrMatrix,
    x: &[f64],
    b: &[f64],
    ax_buf: &mut [f64],
    r_out: &mut [f64],
) -> f64 {
    matvec_into(a, x, ax_buf);

    for ((ri, &bi), &axi) in r_out.iter_mut().zip(b.iter()).zip(ax_buf.iter()) {
        *ri = bi - axi;
    }

    vec_norm2(r_out)
}
