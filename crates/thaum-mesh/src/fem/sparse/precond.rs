//! Symmetric positive-definite preconditioners (Jacobi, SSOR, and shifted IC(0)) for PCG and
//! LOBPCG sparse solvers.

use alloc::vec;
use alloc::vec::Vec;

use thaum::Elementary;

use crate::mesh::MeshError;

use super::csr::SparseCsrMatrix;

/// Maximum number of geometric diagonal-shift attempts in [`SpdPreconditioner::Ic0`].
const MAX_IC0_SHIFT_ATTEMPTS: usize = 20;

/// Symmetric positive-definite preconditioner for [`solve_spd_pcg`](super::solve_spd_pcg) and
/// [`solve_generalized_spd_lobpcg`](super::solve_generalized_spd_lobpcg).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SpdPreconditioner {
    /// Diagonal (Jacobi) scaling `M = diag(A)`.
    Jacobi,
    /// Symmetric Successive Over-Relaxation (`SSOR`) operating directly on the CSR matrix with
    /// relaxation parameter `0 < omega < 2`:
    /// `M⁻¹ = (D + ω Lᵀ)⁻¹ D (D + ω L)⁻¹`.
    Ssor {
        /// Relaxation factor in the open interval `(0.0, 2.0)` (typically `1.0`–`1.5`).
        omega: f64,
    },
    /// Zero-fill Incomplete Cholesky `IC(0)` factorization `A ≈ L Lᵀ` preserving the lower
    /// sparsity pattern of `A`, with automatic diagonal-shift stabilization for non-M-matrices.
    Ic0,
}

/// Pre-factored SPD preconditioner ready for fast `O(nnz)` application inside PCG and LOBPCG.
pub(super) enum PreparedPreconditioner<'a> {
    Jacobi {
        inv_diag: Vec<f64>,
    },
    Ssor {
        a: &'a SparseCsrMatrix,
        diag_pos: Vec<usize>,
        inv_diag: Vec<f64>,
        omega: f64,
    },
    Ic0 {
        l_row_ptr: Vec<usize>,
        l_col_idx: Vec<usize>,
        l_values: Vec<f64>,
        inv_l_diag: Vec<f64>,
    },
}

impl<'a> PreparedPreconditioner<'a> {
    pub(super) fn build(
        a: &'a SparseCsrMatrix,
        kind: SpdPreconditioner,
    ) -> Result<Self, MeshError> {
        if let SpdPreconditioner::Ssor { omega } = kind {
            if !omega.is_finite() {
                return Err(MeshError::NonFiniteCoordinate);
            }

            if omega <= 0.0 || omega >= 2.0 {
                return Err(MeshError::NonPositiveSpacing);
            }
        }

        let (diag_pos, diag) = extract_positive_diagonal_positions(a)?;
        let inv_diag: Vec<f64> = diag.iter().map(|&d| 1.0 / d).collect();

        match kind {
            SpdPreconditioner::Jacobi => Ok(Self::Jacobi { inv_diag }),
            SpdPreconditioner::Ssor { omega } => Ok(Self::Ssor {
                a,
                diag_pos,
                inv_diag,
                omega,
            }),
            SpdPreconditioner::Ic0 => Ok(build_ic0_factor(a, &diag_pos, &diag, inv_diag)),
        }
    }

    /// Compute `z = M⁻¹ r` and return the fused inner product `rᵀ z`.
    pub(super) fn apply_and_dot(&self, r: &[f64], z: &mut [f64]) -> f64 {
        match self {
            Self::Jacobi { inv_diag } => {
                let mut rz = 0.0_f64;

                for ((zi, &inv_d), &ri) in z.iter_mut().zip(inv_diag.iter()).zip(r.iter()) {
                    let val = inv_d * ri;
                    *zi = val;
                    rz += ri * val;
                }

                rz
            }
            Self::Ssor {
                a,
                diag_pos,
                inv_diag,
                omega,
            } => {
                let n = a.nrows();
                let row_ptr = a.row_ptr();
                let col_idx = a.col_idx();
                let values = a.values();
                let w = *omega;

                // Forward solve: (D + omega * L) y = r.
                for i in 0..n {
                    let start = row_ptr[i];
                    let d_pos = diag_pos[i];
                    let mut sum = r[i];

                    for p in start..d_pos {
                        sum -= w * values[p] * z[col_idx[p]];
                    }

                    z[i] = sum * inv_diag[i];
                }

                // Backward solve: (I + omega * D⁻¹ U) z = y, fusing rᵀ z.
                let mut rz = 0.0_f64;

                for i in (0..n).rev() {
                    let d_pos = diag_pos[i];
                    let end = row_ptr[i + 1];
                    let mut sum = 0.0_f64;

                    for p in (d_pos + 1)..end {
                        sum += values[p] * z[col_idx[p]];
                    }

                    let zi = z[i] - w * sum * inv_diag[i];
                    z[i] = zi;
                    rz += r[i] * zi;
                }

                rz
            }
            Self::Ic0 {
                l_row_ptr,
                l_col_idx,
                l_values,
                inv_l_diag,
            } => {
                let n = inv_l_diag.len();

                // Forward solve: L y = r.
                for i in 0..n {
                    let start = l_row_ptr[i];
                    let diag_idx = l_row_ptr[i + 1] - 1;
                    let mut sum = r[i];

                    for p in start..diag_idx {
                        sum -= l_values[p] * z[l_col_idx[p]];
                    }

                    z[i] = sum * inv_l_diag[i];
                }

                // Column-oriented SAXPY backward solve: Lᵀ z = y, fusing rᵀ z.
                let mut rz = 0.0_f64;

                for i in (0..n).rev() {
                    let start = l_row_ptr[i];
                    let diag_idx = l_row_ptr[i + 1] - 1;
                    let zi = z[i] * inv_l_diag[i];
                    z[i] = zi;
                    rz += r[i] * zi;

                    for p in start..diag_idx {
                        z[l_col_idx[p]] -= l_values[p] * zi;
                    }
                }

                rz
            }
        }
    }
}

/// Extract the CSR index and positive value of every main-diagonal entry in a single `O(nnz)` scan.
pub(super) fn extract_positive_diagonal_positions(
    a: &SparseCsrMatrix,
) -> Result<(Vec<usize>, Vec<f64>), MeshError> {
    let n = a.nrows();
    let row_ptr = a.row_ptr();
    let col_idx = a.col_idx();
    let values = a.values();

    let mut diag_pos = Vec::with_capacity(n);
    let mut diag = Vec::with_capacity(n);

    for r in 0..n {
        let start = row_ptr[r];
        let end = row_ptr[r + 1];
        let mut found = None;

        for (offset, &col) in col_idx[start..end].iter().enumerate() {
            if col == r {
                found = Some(start + offset);
                break;
            }

            if col > r {
                break;
            }
        }

        let Some(p) = found else {
            return Err(MeshError::DegenerateCell { cell_index: r });
        };

        let d = values[p];

        if !d.is_finite() || d <= 0.0 {
            return Err(MeshError::DegenerateCell { cell_index: r });
        }

        diag_pos.push(p);
        diag.push(d);
    }

    Ok((diag_pos, diag))
}

/// Factor the lower triangle of `a` with zero-fill Incomplete Cholesky `IC(0)`, retrying with
/// geometric diagonal shifts if a non-M-matrix pivot becomes non-positive and falling back to
/// Jacobi scaling if no shifted factorization succeeds.
fn build_ic0_factor<'a>(
    a: &'a SparseCsrMatrix,
    diag_pos: &[usize],
    diag: &[f64],
    inv_diag_fallback: Vec<f64>,
) -> PreparedPreconditioner<'a> {
    let n = a.nrows();
    let row_ptr = a.row_ptr();
    let col_idx = a.col_idx();
    let values = a.values();

    let mut l_row_ptr = Vec::with_capacity(n + 1);
    l_row_ptr.push(0);

    let mut nnz_lower = 0_usize;

    for r in 0..n {
        nnz_lower += diag_pos[r] - row_ptr[r] + 1;
        l_row_ptr.push(nnz_lower);
    }

    let mut l_col_idx = Vec::with_capacity(nnz_lower);
    let mut a_lower_vals = Vec::with_capacity(nnz_lower);

    for r in 0..n {
        let start = row_ptr[r];
        let d_pos = diag_pos[r];

        l_col_idx.extend_from_slice(&col_idx[start..=d_pos]);
        a_lower_vals.extend_from_slice(&values[start..=d_pos]);
    }

    let mut l_values = vec![0.0_f64; nnz_lower];
    let mut inv_l_diag = vec![0.0_f64; n];
    let mut col_in_row = vec![usize::MAX; n];
    let mut shift = 0.0_f64;

    for _attempt in 0..MAX_IC0_SHIFT_ATTEMPTS {
        l_values.copy_from_slice(&a_lower_vals);

        if shift > 0.0 {
            for i in 0..n {
                let diag_idx = l_row_ptr[i + 1] - 1;
                l_values[diag_idx] += shift * diag[i];
            }
        }

        let mut ok = true;

        for i in 0..n {
            let start = l_row_ptr[i];
            let diag_idx = l_row_ptr[i + 1] - 1;

            for q in start..diag_idx {
                col_in_row[l_col_idx[q]] = q;
            }

            let mut diag_acc = l_values[diag_idx];

            for p in start..diag_idx {
                let j = l_col_idx[p];
                let mut sum = l_values[p];
                let j_start = l_row_ptr[j];
                let j_diag = l_row_ptr[j + 1] - 1;

                for q in j_start..j_diag {
                    let k = l_col_idx[q];
                    let ik_pos = col_in_row[k];

                    if ik_pos != usize::MAX {
                        sum -= l_values[ik_pos] * l_values[q];
                    }
                }

                let l_ij = sum * inv_l_diag[j];
                l_values[p] = l_ij;
                diag_acc -= l_ij * l_ij;
            }

            for q in start..diag_idx {
                col_in_row[l_col_idx[q]] = usize::MAX;
            }

            let pivot_tol = 1e-14 * diag[i] * (1.0 + shift);

            if !diag_acc.is_finite() || diag_acc <= pivot_tol {
                ok = false;
                break;
            }

            let l_ii = Elementary::sqrt(diag_acc);

            if !l_ii.is_finite() || l_ii <= 0.0 {
                ok = false;
                break;
            }

            l_values[diag_idx] = l_ii;
            inv_l_diag[i] = 1.0 / l_ii;
        }

        if ok {
            return PreparedPreconditioner::Ic0 {
                l_row_ptr,
                l_col_idx,
                l_values,
                inv_l_diag,
            };
        }

        shift = if shift == 0.0 { 1e-4 } else { shift * 2.0 };
    }

    PreparedPreconditioner::Jacobi {
        inv_diag: inv_diag_fallback,
    }
}
