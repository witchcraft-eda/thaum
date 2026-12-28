//! Preconditioned Conjugate Gradient (`PCG`) sparse SPD linear solvers.

use alloc::vec;
use alloc::vec::Vec;

use crate::mesh::MeshError;

use super::csr::SparseCsrMatrix;
use super::linalg::{matvec_and_dot, norm_from_sq_or_scaled, recompute_residual, vec_norm2};
use super::precond::{PreparedPreconditioner, SpdPreconditioner};

/// Convergence report returned by [`solve_spd_cg`] and [`solve_spd_pcg`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CgReport {
    /// Number of Conjugate Gradient iterations executed.
    pub iterations: usize,
    /// Final Euclidean residual norm `‖b - A x‖₂`.
    pub residual_norm: f64,
    /// Whether the true residual met the requested relative tolerance.
    pub converged: bool,
}

/// Solve a symmetric positive-definite sparse linear system `A x = b` using Preconditioned
/// Conjugate Gradient (`PCG`) with the selected [`SpdPreconditioner`] (`Jacobi`, `Ssor`, or
/// `Ic0`).
///
/// Convergence is checked against the scale-invariant relative residual threshold
/// `‖b - A x‖₂ <= tol * ‖b‖₂` and verified against the recomputed true residual to guard against
/// recursive rounding drift. A zero right-hand side returns the zero vector in `0` iterations.
///
/// # Errors
///
/// Returns:
/// - [`MeshError::FieldLengthMismatch`] if `a` is not square or `b.len() != a.nrows()`,
/// - [`MeshError::NonFiniteCoordinate`] if `tol`, `omega` (for `Ssor`), any entry of `b`, or any
///   iterate becomes non-finite,
/// - [`MeshError::NonPositiveSpacing`] if `tol <= 0.0` or `omega` is outside `(0.0, 2.0)`,
/// - [`MeshError::DegenerateCell`] if `a` has a non-positive diagonal entry or encounters a
///   non-positive curvature `pᵀ A p <= 0`, indicating `a` is not symmetric positive definite.
pub fn solve_spd_pcg(
    a: &SparseCsrMatrix,
    b: &[f64],
    preconditioner: SpdPreconditioner,
    tol: f64,
    max_iters: usize,
) -> Result<(Vec<f64>, CgReport), MeshError> {
    if a.nrows() != a.ncols() {
        return Err(MeshError::FieldLengthMismatch {
            expected: a.nrows(),
            actual: a.ncols(),
        });
    }

    let n = a.nrows();

    if b.len() != n {
        return Err(MeshError::FieldLengthMismatch {
            expected: n,
            actual: b.len(),
        });
    }

    if !tol.is_finite() {
        return Err(MeshError::NonFiniteCoordinate);
    }

    if tol <= 0.0 {
        return Err(MeshError::NonPositiveSpacing);
    }

    if let SpdPreconditioner::Ssor { omega } = preconditioner {
        if !omega.is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        if omega <= 0.0 || omega >= 2.0 {
            return Err(MeshError::NonPositiveSpacing);
        }
    }

    if b.iter().any(|v| !v.is_finite()) {
        return Err(MeshError::NonFiniteCoordinate);
    }

    if n == 0 {
        return Ok((
            Vec::new(),
            CgReport {
                iterations: 0,
                residual_norm: 0.0,
                converged: true,
            },
        ));
    }

    let b_norm = vec_norm2(b);

    if b_norm == 0.0 {
        return Ok((
            vec![0.0; n],
            CgReport {
                iterations: 0,
                residual_norm: 0.0,
                converged: true,
            },
        ));
    }

    let prep = PreparedPreconditioner::build(a, preconditioner)?;

    let mut b_scaled = Vec::with_capacity(n);

    for &bi in b {
        b_scaled.push(bi / b_norm);
    }

    let mut x = vec![0.0_f64; n];
    let mut r = b_scaled.clone();
    let mut z = vec![0.0_f64; n];
    let mut ap = vec![0.0_f64; n];

    let mut rz_old = prep.apply_and_dot(&r, &mut z);

    if !rz_old.is_finite() || rz_old < 0.0 {
        return Err(MeshError::DegenerateCell { cell_index: 0 });
    }

    let mut p = z.clone();

    for iter in 1..=max_iters {
        let pap = matvec_and_dot(a, &p, &mut ap);

        if !pap.is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        if pap <= 0.0 {
            let true_norm_scaled = recompute_residual(a, &x, &b_scaled, &mut ap, &mut r);

            if true_norm_scaled <= tol {
                for xi in &mut x {
                    *xi *= b_norm;
                }

                let true_norm = recompute_residual(a, &x, b, &mut ap, &mut r);

                return Ok((
                    x,
                    CgReport {
                        iterations: iter - 1,
                        residual_norm: true_norm,
                        converged: true,
                    },
                ));
            }

            return Err(MeshError::DegenerateCell { cell_index: 0 });
        }

        let alpha = rz_old / pap;

        if !alpha.is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        // Fuse x/r update, residual norm-squared, and (for Jacobi) preconditioning + rᵀ z.
        let (r_norm, rz_new_opt) = match &prep {
            PreparedPreconditioner::Jacobi { inv_diag } => {
                let mut r_sq = 0.0_f64;
                let mut rz_acc = 0.0_f64;

                for i in 0..n {
                    x[i] += alpha * p[i];
                    let ri = r[i] - alpha * ap[i];
                    r[i] = ri;
                    r_sq += ri * ri;

                    let zi = inv_diag[i] * ri;
                    z[i] = zi;
                    rz_acc += ri * zi;
                }

                let r_norm = norm_from_sq_or_scaled(r_sq, &r);
                (r_norm, Some(rz_acc))
            }
            _ => {
                let mut r_sq = 0.0_f64;

                for i in 0..n {
                    x[i] += alpha * p[i];
                    let ri = r[i] - alpha * ap[i];
                    r[i] = ri;
                    r_sq += ri * ri;
                }

                let r_norm = norm_from_sq_or_scaled(r_sq, &r);
                (r_norm, None)
            }
        };

        if !r_norm.is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        if r_norm <= tol {
            let true_norm_scaled = recompute_residual(a, &x, &b_scaled, &mut ap, &mut r);

            if !true_norm_scaled.is_finite() {
                return Err(MeshError::NonFiniteCoordinate);
            }

            if true_norm_scaled <= tol {
                for xi in &mut x {
                    *xi *= b_norm;
                }

                if x.iter().any(|v| !v.is_finite()) {
                    return Err(MeshError::NonFiniteCoordinate);
                }

                let true_norm = recompute_residual(a, &x, b, &mut ap, &mut r);

                if !true_norm.is_finite() {
                    return Err(MeshError::NonFiniteCoordinate);
                }

                return Ok((
                    x,
                    CgReport {
                        iterations: iter,
                        residual_norm: true_norm,
                        converged: true,
                    },
                ));
            }

            rz_old = prep.apply_and_dot(&r, &mut z);

            if !rz_old.is_finite() || rz_old < 0.0 {
                return Err(MeshError::DegenerateCell { cell_index: 0 });
            }

            p.copy_from_slice(&z);
            continue;
        }

        let rz_new = match rz_new_opt {
            Some(val) => val,
            None => prep.apply_and_dot(&r, &mut z),
        };

        if !rz_new.is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        if rz_new <= 0.0 {
            for xi in &mut x {
                *xi *= b_norm;
            }

            let true_norm = recompute_residual(a, &x, b, &mut ap, &mut r);

            return Ok((
                x,
                CgReport {
                    iterations: iter,
                    residual_norm: true_norm,
                    converged: true_norm <= tol * b_norm,
                },
            ));
        }

        let beta = rz_new / rz_old;

        for (pi, &zi) in p.iter_mut().zip(z.iter()) {
            *pi = zi + beta * *pi;
        }

        rz_old = rz_new;
    }

    for xi in &mut x {
        *xi *= b_norm;
    }

    if x.iter().any(|v| !v.is_finite()) {
        return Err(MeshError::NonFiniteCoordinate);
    }

    let final_norm = recompute_residual(a, &x, b, &mut ap, &mut r);

    if !final_norm.is_finite() {
        return Err(MeshError::NonFiniteCoordinate);
    }

    Ok((
        x,
        CgReport {
            iterations: max_iters,
            residual_norm: final_norm,
            converged: final_norm <= tol * b_norm,
        },
    ))
}

/// Solve a symmetric positive-definite sparse linear system `A x = b` using Jacobi-preconditioned
/// Conjugate Gradient.
///
/// Equivalent to [`solve_spd_pcg`] with [`SpdPreconditioner::Jacobi`].
///
/// # Errors
///
/// Returns the same errors as [`solve_spd_pcg`]:
/// - [`MeshError::FieldLengthMismatch`] if `a` is not square or `b.len() != a.nrows()`,
/// - [`MeshError::NonFiniteCoordinate`] if `tol`, any entry of `b`, or any iterate becomes
///   non-finite,
/// - [`MeshError::NonPositiveSpacing`] if `tol <= 0.0`,
/// - [`MeshError::DegenerateCell`] if `a` has a non-positive diagonal entry or encounters a
///   non-positive curvature `pᵀ A p <= 0`.
pub fn solve_spd_cg(
    a: &SparseCsrMatrix,
    b: &[f64],
    tol: f64,
    max_iters: usize,
) -> Result<(Vec<f64>, CgReport), MeshError> {
    solve_spd_pcg(a, b, SpdPreconditioner::Jacobi, tol, max_iters)
}
