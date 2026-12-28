//! Sparse preconditioned LOBPCG generalized SPD eigensolver with SVQB `B`-orthonormalization.

use alloc::vec;
use alloc::vec::Vec;

use thaum::{Elementary, Float, Magnitude};

use crate::mesh::MeshError;

use super::csr::SparseCsrMatrix;
use super::dense_eigen::symmetric_tridiag_eigen_flat;
use super::linalg::{
    CHOLESKY_PIVOT_REL_TOL, axpy, dot, matvec_into, norm_from_sq_or_scaled, vec_norm2,
};
use super::precond::{
    PreparedPreconditioner, SpdPreconditioner, extract_positive_diagonal_positions,
};

/// Configuration options for the sparse preconditioned LOBPCG generalized eigensolver
/// ([`solve_generalized_spd_lobpcg`]).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LobpcgOptions {
    /// Number of lowest generalized eigenpairs `(λ, x)` to extract (`0 <= num_eigenpairs <= n`).
    pub num_eigenpairs: usize,
    /// Scale-invariant relative residual tolerance enforced on the requested `num_eigenpairs`.
    pub tol: f64,
    /// Maximum number of LOBPCG block iterations.
    pub max_iters: usize,
    /// Optional symmetric positive-definite preconditioner applied to block residuals `W = M⁻¹ R`.
    pub preconditioner: Option<SpdPreconditioner>,
    /// Extra guard vectors appended to the working block size (`m = min(n, num_eigenpairs +
    /// extra_block_size)`) to accelerate convergence across clustered or degenerate eigenvalues.
    pub extra_block_size: usize,
}

impl LobpcgOptions {
    /// Create sensible default LOBPCG options requesting the lowest `num_eigenpairs` modes.
    pub const fn new(num_eigenpairs: usize) -> Self {
        Self {
            num_eigenpairs,
            tol: 1e-11,
            max_iters: 500,
            preconditioner: None,
            extra_block_size: 2,
        }
    }
}

/// Convergence diagnostics returned by [`solve_generalized_spd_lobpcg`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LobpcgReport {
    /// Number of LOBPCG block iterations executed.
    pub iterations: usize,
    /// Final true Euclidean residual norms `‖A xᵢ - λᵢ B xᵢ‖₂` for each returned eigenpair.
    pub residual_norms: Vec<f64>,
    /// Maximum relative residual across all returned eigenpairs.
    pub max_relative_residual: f64,
    /// Whether every requested eigenpair satisfied `relative_residual <= options.tol`.
    pub converged: bool,
}

/// Compute the lowest `options.num_eigenpairs` generalized eigenpairs `(λ, x)` of `A x = λ B x`
/// directly on sparse matrices using preconditioned LOBPCG (Locally Optimal Block Preconditioned
/// Conjugate Gradient) with `B`-orthonormal SVQB stabilization.
///
/// Never forms dense `n × n` matrices: all large operations are sparse matrix-vector products and
/// `O(n)` vector updates, while dense Rayleigh–Ritz projections operate only on tiny `q × q`
/// subspaces (`q <= 3 * (num_eigenpairs + extra_block_size)`).
///
/// Returns `(eigenvalues, eigenvectors, report)` sorted in ascending eigenvalue order, with
/// `B`-orthonormal columns `eigenvectors[row][mode]` (`0 <= row < n`, `0 <= mode < k`) satisfying
/// `xᵢᵀ B xⱼ = δᵢⱼ`.
///
/// # Errors
///
/// Returns:
/// - [`MeshError::FieldLengthMismatch`] if `a` or `b` is not square, their dimensions differ, or
///   `options.num_eigenpairs > a.nrows()`,
/// - [`MeshError::NonFiniteCoordinate`] if `options.tol`, SSOR `omega`, or any intermediate value
///   is non-finite,
/// - [`MeshError::NonPositiveSpacing`] if `options.tol <= 0.0` or SSOR `omega` is outside
///   `(0.0, 2.0)`,
/// - [`MeshError::DegenerateCell`] if `b` is not symmetric positive definite.
#[allow(clippy::type_complexity)]
pub fn solve_generalized_spd_lobpcg(
    a: &SparseCsrMatrix,
    b: &SparseCsrMatrix,
    options: &LobpcgOptions,
) -> Result<(Vec<f64>, Vec<Vec<f64>>, LobpcgReport), MeshError> {
    if a.nrows() != a.ncols() {
        return Err(MeshError::FieldLengthMismatch {
            expected: a.nrows(),
            actual: a.ncols(),
        });
    }

    if b.nrows() != b.ncols() {
        return Err(MeshError::FieldLengthMismatch {
            expected: b.nrows(),
            actual: b.ncols(),
        });
    }

    let n = a.nrows();

    if b.nrows() != n {
        return Err(MeshError::FieldLengthMismatch {
            expected: n,
            actual: b.nrows(),
        });
    }

    if !options.tol.is_finite() {
        return Err(MeshError::NonFiniteCoordinate);
    }

    if options.tol <= 0.0 {
        return Err(MeshError::NonPositiveSpacing);
    }

    if let Some(SpdPreconditioner::Ssor { omega }) = options.preconditioner {
        if !omega.is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        if omega <= 0.0 || omega >= 2.0 {
            return Err(MeshError::NonPositiveSpacing);
        }
    }

    let k = options.num_eigenpairs;

    if k > n {
        return Err(MeshError::FieldLengthMismatch {
            expected: n,
            actual: k,
        });
    }

    if n == 0 || k == 0 {
        return Ok((
            Vec::new(),
            Vec::new(),
            LobpcgReport {
                iterations: 0,
                residual_norms: Vec::new(),
                max_relative_residual: 0.0,
                converged: true,
            },
        ));
    }

    // Validate positive B diagonal upfront.
    let (_, diag_b) = extract_positive_diagonal_positions(b)?;

    // Build optional preconditioner on A, shifting to A + sigma * B if A has non-positive diagonals.
    let mut shifted_a: Option<SparseCsrMatrix> = None;

    if options.preconditioner.is_some() {
        let diag_a = a.diagonal();
        let needs_shift = diag_a.iter().any(|&d| !d.is_finite() || d <= 0.0);

        if needs_shift {
            let mut min_shift = 0.0_f64;

            for (&da, &db) in diag_a.iter().zip(diag_b.iter()) {
                if da <= 0.0 {
                    min_shift = Float::max(min_shift, (-da) / db);
                }
            }

            let a_max = a.max_abs_entry();
            let b_max = b.max_abs_entry();
            let margin = if a_max > 0.0 && b_max > 0.0 {
                Float::max(1e-2 * (a_max / b_max), 1e-6)
            } else {
                1.0
            };
            let sigma = min_shift + margin;
            shifted_a = Some(a.add_scaled(1.0, b, sigma)?);
        }
    }

    let prec: Option<PreparedPreconditioner<'_>> = match options.preconditioner {
        Some(kind) => {
            let target = shifted_a.as_ref().unwrap_or(a);
            Some(PreparedPreconditioner::build(target, kind)?)
        }
        None => None,
    };

    let m = k.saturating_add(options.extra_block_size).min(n);
    let a_scale = a.max_abs_entry();

    // Deterministic reproducible initial block X (n x m) via SplitMix64.
    let mut state = 0x9e37_79b9_7f4a_7c15_u64
        ^ ((n as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9))
        ^ ((m as u64).wrapping_mul(0x94d0_49bb_1331_11eb));
    let mut x = Vec::with_capacity(m);

    for _ in 0..m {
        let mut col = Vec::with_capacity(n);

        for _ in 0..n {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;

            // Map upper 53 bits uniformly into [-1.0, 1.0].
            let unit = ((z >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64));
            col.push(2.0 * unit - 1.0);
        }

        x.push(col);
    }

    let mut bx = block_matvec(b, &x);
    let kept_x = svqb_b_orthonormalize(&mut x, &mut bx, None, 1e-12, true)?;

    if kept_x < m {
        return Err(MeshError::DegenerateCell { cell_index: 0 });
    }

    let mut ax = block_matvec(a, &x);
    let mut evals = rayleigh_ritz_rotate(&mut x, &mut ax, &mut bx)?;

    let mut p: Vec<Vec<f64>> = Vec::new();

    let mut residuals: Vec<Vec<f64>> = vec![vec![0.0_f64; n]; m];
    let mut rel_res = vec![0.0_f64; m];
    let mut prec_tmp = vec![0.0_f64; n];

    for iter in 0..=options.max_iters {
        let mut max_rel_k = 0.0_f64;

        for j in 0..m {
            let lam = evals[j];
            let r_j = &mut residuals[j];
            let ax_j = &ax[j];
            let bx_j = &bx[j];
            let mut r_sq = 0.0_f64;

            for i in 0..n {
                let ri = ax_j[i] - lam * bx_j[i];
                r_j[i] = ri;
                r_sq += ri * ri;
            }

            let r_norm = norm_from_sq_or_scaled(r_sq, r_j);
            let rel = lobpcg_relative_residual(r_norm, lam, &x[j], ax_j, bx_j, a_scale);
            rel_res[j] = rel;

            if j < k {
                max_rel_k = Float::max(max_rel_k, rel);
            }
        }

        if max_rel_k <= options.tol || iter == options.max_iters {
            // Recompute exact A*X and B*X, re-orthonormalize, and verify true residuals.
            bx = block_matvec(b, &x);
            let kept = svqb_b_orthonormalize(&mut x, &mut bx, None, 1e-12, true)?;

            if kept < k {
                return Err(MeshError::DegenerateCell { cell_index: 0 });
            }

            ax = block_matvec(a, &x);
            evals = rayleigh_ritz_rotate(&mut x, &mut ax, &mut bx)?;

            let mut true_res_norms = Vec::with_capacity(k);
            let mut true_max_rel = 0.0_f64;

            for j in 0..k {
                let lam = evals[j];
                let r_j = &mut residuals[j];
                let mut r_sq = 0.0_f64;

                for i in 0..n {
                    let ri = ax[j][i] - lam * bx[j][i];
                    r_j[i] = ri;
                    r_sq += ri * ri;
                }

                let r_norm = norm_from_sq_or_scaled(r_sq, r_j);
                let rel = lobpcg_relative_residual(r_norm, lam, &x[j], &ax[j], &bx[j], a_scale);

                true_res_norms.push(r_norm);
                true_max_rel = Float::max(true_max_rel, rel);
            }

            if true_max_rel <= options.tol || iter == options.max_iters {
                let evecs = pack_column_vectors(n, &x[..k]);

                return Ok((
                    evals[..k].to_vec(),
                    evecs,
                    LobpcgReport {
                        iterations: iter,
                        residual_norms: true_res_norms,
                        max_relative_residual: true_max_rel,
                        converged: true_max_rel <= options.tol,
                    },
                ));
            }

            // Drift detected: drop P and continue from refreshed X, AX, BX.
            p.clear();
            continue;
        }

        // Collect active (unconverged) preconditioned residuals W.
        let mut w: Vec<Vec<f64>> = Vec::with_capacity(m);
        let mut active_indices: Vec<usize> = Vec::with_capacity(m);

        for j in 0..m {
            let lock_thresh = if j < k {
                0.25 * options.tol
            } else {
                options.tol
            };

            if rel_res[j] <= lock_thresh {
                continue;
            }

            active_indices.push(j);

            if let Some(ref precond) = prec {
                let _ = precond.apply_and_dot(&residuals[j], &mut prec_tmp);
                w.push(prec_tmp.clone());
            } else {
                w.push(residuals[j].clone());
            }
        }

        // Project W B-orthogonal to X once before B*W, then refine once after B*W.
        project_b_orthogonal_values_only(&mut w, &x, &bx);
        let mut bw = block_matvec(b, &w);
        project_b_orthogonal_once(&mut w, &mut bw, None, &x, &bx, None);

        let _w_kept = svqb_b_orthonormalize(&mut w, &mut bw, None, 1e-10, false)?;

        // If preconditioning mapped every active residual into span(X), fall back to
        // unpreconditioned residuals for this step so search progress never stalls.
        if w.is_empty() && prec.is_some() && !active_indices.is_empty() {
            for &j in &active_indices {
                w.push(residuals[j].clone());
            }

            project_b_orthogonal_values_only(&mut w, &x, &bx);
            bw = block_matvec(b, &w);
            project_b_orthogonal_once(&mut w, &mut bw, None, &x, &bx, None);
            let _ = svqb_b_orthonormalize(&mut w, &mut bw, None, 1e-10, false)?;
        }

        let aw = block_matvec(a, &w);

        // Project previous search directions P B-orthogonal to [X, W], then compute exact B*P
        // and A*P after SVQB orthonormalization so H = Sᵀ A S never suffers AP cancellation drift.
        let mut bp: Vec<Vec<f64>> = Vec::new();
        let mut ap: Vec<Vec<f64>> = Vec::new();

        if !p.is_empty() {
            let p_orig_norms: Vec<f64> = p.iter().map(|v| vec_norm2(v)).collect();

            project_b_orthogonal_values_only(&mut p, &x, &bx);
            project_b_orthogonal_values_only(&mut p, &w, &bw);

            let mut keep_idx = 0_usize;

            for i in 0..p.len() {
                let new_norm = vec_norm2(&p[i]);

                if p_orig_norms[i] > 0.0 && new_norm > 1e-6 * p_orig_norms[i] {
                    if keep_idx != i {
                        p.swap(keep_idx, i);
                    }

                    keep_idx += 1;
                }
            }

            p.truncate(keep_idx);

            if !p.is_empty() {
                bp = block_matvec(b, &p);
                project_b_orthogonal_once(&mut p, &mut bp, None, &x, &bx, None);
                project_b_orthogonal_once(&mut p, &mut bp, None, &w, &bw, None);

                let _p_kept = svqb_b_orthonormalize(&mut p, &mut bp, None, 1e-8, false)?;
                ap = block_matvec(a, &p);
            }
        }

        let w_len = w.len();
        let p_len = p.len();

        if w_len == 0 && p_len == 0 {
            bx = block_matvec(b, &x);
            ax = block_matvec(a, &x);
            evals = rayleigh_ritz_rotate(&mut x, &mut ax, &mut bx)?;

            let mut true_res_norms = Vec::with_capacity(k);
            let mut true_max_rel = 0.0_f64;

            for j in 0..k {
                let lam = evals[j];
                let mut r_sq = 0.0_f64;

                for i in 0..n {
                    let ri = ax[j][i] - lam * bx[j][i];
                    residuals[j][i] = ri;
                    r_sq += ri * ri;
                }

                let r_norm = norm_from_sq_or_scaled(r_sq, &residuals[j]);
                let rel = lobpcg_relative_residual(r_norm, lam, &x[j], &ax[j], &bx[j], a_scale);
                true_res_norms.push(r_norm);
                true_max_rel = Float::max(true_max_rel, rel);
            }

            let evecs = pack_column_vectors(n, &x[..k]);

            return Ok((
                evals[..k].to_vec(),
                evecs,
                LobpcgReport {
                    iterations: iter,
                    residual_norms: true_res_norms,
                    max_relative_residual: true_max_rel,
                    converged: true_max_rel <= options.tol,
                },
            ));
        }

        // Form symmetric projected stiffness H = Sᵀ (A S) on the B-orthonormal basis S = [X, W, P].
        let q = m + w_len + p_len;
        let mut h = vec![0.0_f64; q * q];

        for row_idx in 0..q {
            let s_row: &[f64] = if row_idx < m {
                &x[row_idx]
            } else if row_idx < m + w_len {
                &w[row_idx - m]
            } else {
                &p[row_idx - m - w_len]
            };

            for col_idx in row_idx..q {
                let as_col: &[f64] = if col_idx < m {
                    &ax[col_idx]
                } else if col_idx < m + w_len {
                    &aw[col_idx - m]
                } else {
                    &ap[col_idx - m - w_len]
                };

                let val = dot(s_row, as_col);
                h[row_idx * q + col_idx] = val;
                h[col_idx * q + row_idx] = val;
            }
        }

        let (theta, modes) = symmetric_tridiag_eigen_flat(q, h)?;
        evals.clear();
        evals.extend_from_slice(&theta[..m]);

        // Update search directions P_new = W C_W + P C_P and iterates X_new = X C_X + P_new.
        let mut p_new: Vec<Vec<f64>> = Vec::with_capacity(m);

        let mut x_new: Vec<Vec<f64>> = Vec::with_capacity(m);
        let mut ax_new: Vec<Vec<f64>> = Vec::with_capacity(m);
        let mut bx_new: Vec<Vec<f64>> = Vec::with_capacity(m);

        for mode in 0..m {
            let c_mode = &modes[mode * q..(mode + 1) * q];

            let mut p_col = vec![0.0_f64; n];
            let mut ap_col = vec![0.0_f64; n];
            let mut bp_col = vec![0.0_f64; n];
            let mut p_coeff_sq = 0.0_f64;

            for wi in 0..w_len {
                let coeff = c_mode[m + wi];

                if coeff != 0.0 {
                    p_coeff_sq += coeff * coeff;
                    axpy(coeff, &w[wi], &mut p_col);
                    axpy(coeff, &aw[wi], &mut ap_col);
                    axpy(coeff, &bw[wi], &mut bp_col);
                }
            }

            for pi in 0..p_len {
                let coeff = c_mode[m + w_len + pi];

                if coeff != 0.0 {
                    p_coeff_sq += coeff * coeff;
                    axpy(coeff, &p[pi], &mut p_col);
                    axpy(coeff, &ap[pi], &mut ap_col);
                    axpy(coeff, &bp[pi], &mut bp_col);
                }
            }

            let mut x_col = p_col.clone();
            let mut ax_col = ap_col;
            let mut bx_col = bp_col;

            for xi in 0..m {
                let coeff = c_mode[xi];

                if coeff != 0.0 {
                    axpy(coeff, &x[xi], &mut x_col);
                    axpy(coeff, &ax[xi], &mut ax_col);
                    axpy(coeff, &bx[xi], &mut bx_col);
                }
            }

            x_new.push(x_col);
            ax_new.push(ax_col);
            bx_new.push(bx_col);

            if p_coeff_sq > 1e-24 {
                p_new.push(p_col);
            }
        }

        x = x_new;
        ax = ax_new;
        bx = bx_new;
        p = p_new;

        // Periodic refresh of recurred A*X, B*X and B-orthogonality to prevent drift.
        if (iter + 1) % 25 == 0 {
            bx = block_matvec(b, &x);
            let _ = svqb_b_orthonormalize(&mut x, &mut bx, None, 1e-12, true)?;
            ax = block_matvec(a, &x);
            evals = rayleigh_ritz_rotate(&mut x, &mut ax, &mut bx)?;
        }
    }

    unreachable!("LOBPCG loop always exits at iter == options.max_iters")
}

fn block_matvec(a: &SparseCsrMatrix, vecs: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = a.nrows();
    let mut out = Vec::with_capacity(vecs.len());

    for v in vecs {
        let mut y = vec![0.0_f64; n];
        matvec_into(a, v, &mut y);
        out.push(y);
    }

    out
}

#[inline]
fn lobpcg_relative_residual(
    res_norm: f64,
    lambda: f64,
    x: &[f64],
    ax: &[f64],
    bx: &[f64],
    a_scale: f64,
) -> f64 {
    let ax_norm = vec_norm2(ax);
    let bx_norm = vec_norm2(bx);
    let x_norm = vec_norm2(x);
    let denom = Float::max(
        Float::max(ax_norm, Magnitude::abs(lambda) * bx_norm),
        Float::max(a_scale * x_norm * 1e-2, 1e-30),
    );

    res_norm / denom
}

fn project_b_orthogonal_values_only(
    target: &mut [Vec<f64>],
    basis: &[Vec<f64>],
    basis_b: &[Vec<f64>],
) {
    for t in target.iter_mut() {
        for (bj, bbj) in basis.iter().zip(basis_b.iter()) {
            let c = dot(bbj, t);

            if c != 0.0 {
                axpy(-c, bj, t);
            }
        }
    }
}

fn project_b_orthogonal_once(
    target: &mut [Vec<f64>],
    target_b: &mut [Vec<f64>],
    mut target_a: Option<&mut [Vec<f64>]>,
    basis: &[Vec<f64>],
    basis_b: &[Vec<f64>],
    basis_a: Option<&[Vec<f64>]>,
) {
    for idx in 0..target.len() {
        for j in 0..basis.len() {
            let c = dot(&basis_b[j], &target[idx]);

            if c != 0.0 {
                axpy(-c, &basis[j], &mut target[idx]);
                axpy(-c, &basis_b[j], &mut target_b[idx]);

                if let (Some(ta), Some(ba)) = (target_a.as_deref_mut(), basis_a) {
                    axpy(-c, &ba[j], &mut ta[idx]);
                }
            }
        }
    }
}

/// Rank-revealing SVQB `B`-orthonormalization of a block of column vectors `vecs` (with matching
/// `b_vecs = B * vecs` and optional `a_vecs = A * vecs`), dropping numerically dependent columns.
fn svqb_b_orthonormalize(
    vecs: &mut Vec<Vec<f64>>,
    b_vecs: &mut Vec<Vec<f64>>,
    mut a_vecs: Option<&mut Vec<Vec<f64>>>,
    drop_tol: f64,
    strict_spd_check: bool,
) -> Result<usize, MeshError> {
    for pass in 0..2 {
        let count = vecs.len();

        if count == 0 {
            return Ok(0);
        }

        let n = vecs[0].len();
        let mut kept_v = Vec::with_capacity(count);
        let mut kept_bv = Vec::with_capacity(count);
        let mut kept_av = a_vecs.as_ref().map(|_| Vec::with_capacity(count));

        for idx in 0..count {
            let ip = dot(&vecs[idx], &b_vecs[idx]);
            let vn = vec_norm2(&vecs[idx]);
            let bvn = vec_norm2(&b_vecs[idx]);

            if !ip.is_finite() {
                return Err(MeshError::NonFiniteCoordinate);
            }

            if vn == 0.0 {
                continue;
            }

            if strict_spd_check && ip < -1e-10 * vn * bvn {
                return Err(MeshError::DegenerateCell { cell_index: 0 });
            }

            if ip <= 1e-28 * vn * bvn || ip <= 0.0 {
                if strict_spd_check {
                    return Err(MeshError::DegenerateCell { cell_index: 0 });
                }

                continue;
            }

            let inv_s = 1.0 / Elementary::sqrt(ip);
            let mut v_scaled = vecs[idx].clone();
            let mut bv_scaled = b_vecs[idx].clone();

            for x in &mut v_scaled {
                *x *= inv_s;
            }

            for x in &mut bv_scaled {
                *x *= inv_s;
            }

            kept_v.push(v_scaled);
            kept_bv.push(bv_scaled);

            if let (Some(av_src), Some(av_dst)) = (a_vecs.as_deref(), kept_av.as_mut()) {
                let mut av_scaled = av_src[idx].clone();

                for x in &mut av_scaled {
                    *x *= inv_s;
                }

                av_dst.push(av_scaled);
            }
        }

        let s = kept_v.len();

        if s == 0 {
            vecs.clear();
            b_vecs.clear();

            if let Some(av) = a_vecs.as_deref_mut() {
                av.clear();
            }

            return Ok(0);
        }

        if s == 1 {
            *vecs = kept_v;
            *b_vecs = kept_bv;

            if let (Some(av_dst), Some(av_src)) = (a_vecs.as_deref_mut(), kept_av) {
                *av_dst = av_src;
            }

            return Ok(1);
        }

        // Form symmetric Gram matrix G = Vᵀ B V (unit diagonal).
        let mut gram = vec![0.0_f64; s * s];

        for i in 0..s {
            gram[i * s + i] = 1.0;

            for j in (i + 1)..s {
                let val = f64::midpoint(dot(&kept_v[i], &kept_bv[j]), dot(&kept_v[j], &kept_bv[i]));
                gram[i * s + j] = val;
                gram[j * s + i] = val;
            }
        }

        let (g_evals, g_modes) = symmetric_tridiag_eigen_flat(s, gram)?;
        let g_max = g_evals[s - 1];

        if !g_max.is_finite() || g_max <= 0.0 {
            return Err(MeshError::DegenerateCell { cell_index: 0 });
        }

        if strict_spd_check && g_evals[0] <= CHOLESKY_PIVOT_REL_TOL * g_max {
            return Err(MeshError::DegenerateCell { cell_index: 0 });
        }

        let thresh = drop_tol * g_max;
        let mut first_kept = s;

        for (r, &ev) in g_evals.iter().enumerate() {
            if ev > thresh {
                first_kept = r;
                break;
            }
        }

        let out_count = s - first_kept;
        let mut new_v = Vec::with_capacity(out_count);
        let mut new_bv = Vec::with_capacity(out_count);
        let mut new_av = a_vecs.as_ref().map(|_| Vec::with_capacity(out_count));

        for r in first_kept..s {
            let inv_sqrt = 1.0 / Elementary::sqrt(g_evals[r]);
            let u = &g_modes[r * s..(r + 1) * s];

            let mut v_col = vec![0.0_f64; n];
            let mut bv_col = vec![0.0_f64; n];
            let mut av_col = a_vecs.as_ref().map(|_| vec![0.0_f64; n]);

            for i in 0..s {
                let coeff = u[i] * inv_sqrt;

                if coeff != 0.0 {
                    axpy(coeff, &kept_v[i], &mut v_col);
                    axpy(coeff, &kept_bv[i], &mut bv_col);

                    if let (Some(av_src), Some(av_dst)) = (kept_av.as_deref(), av_col.as_mut()) {
                        axpy(coeff, &av_src[i], av_dst);
                    }
                }
            }

            new_v.push(v_col);
            new_bv.push(bv_col);

            if let (Some(av_vec), Some(col)) = (new_av.as_mut(), av_col) {
                av_vec.push(col);
            }
        }

        *vecs = new_v;
        *b_vecs = new_bv;

        if let (Some(av_dst), Some(av_src)) = (a_vecs.as_deref_mut(), new_av) {
            *av_dst = av_src;
        }

        // One pass suffices when well-conditioned; run a second pass only if near-collinear.
        if pass == 1 || first_kept == s || g_evals[first_kept] >= 1e-4 * g_max {
            return Ok(vecs.len());
        }
    }

    Ok(vecs.len())
}

/// Perform exact Rayleigh–Ritz diagonalization on a `B`-orthonormal block `(x, ax, bx)` and
/// rotate all three blocks in-place into ascending Ritz order.
fn rayleigh_ritz_rotate(
    x: &mut Vec<Vec<f64>>,
    ax: &mut Vec<Vec<f64>>,
    bx: &mut Vec<Vec<f64>>,
) -> Result<Vec<f64>, MeshError> {
    let m = x.len();

    if m == 0 {
        return Ok(Vec::new());
    }

    let n = x[0].len();
    let mut h = vec![0.0_f64; m * m];

    for i in 0..m {
        h[i * m + i] = dot(&x[i], &ax[i]);

        for j in (i + 1)..m {
            let val = f64::midpoint(dot(&x[i], &ax[j]), dot(&x[j], &ax[i]));
            h[i * m + j] = val;
            h[j * m + i] = val;
        }
    }

    let (evals, modes) = symmetric_tridiag_eigen_flat(m, h)?;

    let mut x_new = Vec::with_capacity(m);
    let mut ax_new = Vec::with_capacity(m);
    let mut bx_new = Vec::with_capacity(m);

    for mode in 0..m {
        let u = &modes[mode * m..(mode + 1) * m];
        let mut x_col = vec![0.0_f64; n];
        let mut ax_col = vec![0.0_f64; n];
        let mut bx_col = vec![0.0_f64; n];

        for i in 0..m {
            let coeff = u[i];

            if coeff != 0.0 {
                axpy(coeff, &x[i], &mut x_col);
                axpy(coeff, &ax[i], &mut ax_col);
                axpy(coeff, &bx[i], &mut bx_col);
            }
        }

        x_new.push(x_col);
        ax_new.push(ax_col);
        bx_new.push(bx_col);
    }

    *x = x_new;
    *ax = ax_new;
    *bx = bx_new;

    Ok(evals)
}

fn pack_column_vectors(n: usize, cols: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let k = cols.len();
    let mut out = vec![vec![0.0_f64; k]; n];

    for (mode, col) in cols.iter().enumerate() {
        for (row, &val) in col.iter().enumerate() {
            out[row][mode] = val;
        }
    }

    out
}
