//! Dense symmetric (Householder–QL and cyclic Jacobi) and generalized SPD eigensolvers.

use alloc::vec;
use alloc::vec::Vec;

use thaum::{Elementary, Float, Magnitude};

use crate::mesh::MeshError;

use super::csr::SparseCsrMatrix;
use super::linalg::{CHOLESKY_PIVOT_REL_TOL, axpy};

/// Fallback cyclic Jacobi sweep cap if implicit tridiagonal QL ever stalls on a pathological
/// block.
const DEFAULT_JACOBI_SWEEPS: usize = 128;

/// Maximum implicit QL iterations permitted per eigenvalue before falling back to Jacobi.
const MAX_TQL2_ITERS_PER_EVAL: usize = 64;

/// Threshold above which `diff / (2 * a_pq)` switches to its asymptotic expansion `a_pq / diff`
/// to prevent intermediate overflow in Jacobi Givens rotations.
const JACOBI_ASYMPTOTIC_RATIO: f64 = 1e150;

/// Compute all eigenvalues and orthonormal eigenvectors of a dense real symmetric matrix using
/// Householder tridiagonalization (`tred2`) followed by implicit QL with Wilkinson shifts (`tql2`).
///
/// Returns `(eigenvalues, eigenvectors)` sorted in ascending eigenvalue order, where
/// `eigenvectors[row][mode]` holds entry `row` of the unit eigenvector for `eigenvalues[mode]`.
///
/// # Errors
///
/// Returns:
/// - [`MeshError::FieldLengthMismatch`] if any row of `a` does not have length `a.len()`,
/// - [`MeshError::NonFiniteCoordinate`] if any entry of `a` or any intermediate factor is
///   non-finite.
pub fn symmetric_tridiag_eigen(a: &[Vec<f64>]) -> Result<(Vec<f64>, Vec<Vec<f64>>), MeshError> {
    let n = a.len();

    for row in a {
        if row.len() != n {
            return Err(MeshError::FieldLengthMismatch {
                expected: n,
                actual: row.len(),
            });
        }

        if row.iter().any(|v| !v.is_finite()) {
            return Err(MeshError::NonFiniteCoordinate);
        }
    }

    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    if n == 1 {
        return Ok((vec![a[0][0]], vec![vec![1.0]]));
    }

    let mut d = vec![0.0_f64; n * n];

    for i in 0..n {
        d[i * n + i] = a[i][i];

        for j in (i + 1)..n {
            let sym = f64::midpoint(a[i][j], a[j][i]);
            d[i * n + j] = sym;
            d[j * n + i] = sym;
        }
    }

    let (evals, vt_sorted) = symmetric_tridiag_eigen_flat(n, d)?;
    let vecs = unpack_mode_columns(n, &vt_sorted);

    Ok((evals, vecs))
}

/// Compute all eigenvalues and orthonormal eigenvectors of a small-to-medium dense real symmetric
/// matrix using threshold cyclic Jacobi rotations.
///
/// Returns `(eigenvalues, eigenvectors)` where `eigenvalues` are sorted in ascending order and
/// `eigenvectors[row][mode]` holds entry `row` of the unit eigenvector corresponding to
/// `eigenvalues[mode]`.
///
/// # Errors
///
/// Returns:
/// - [`MeshError::FieldLengthMismatch`] if any row of `a` does not have length `a.len()`,
/// - [`MeshError::NonFiniteCoordinate`] if `tol`, any entry of `a`, or any rotated entry is
///   non-finite,
/// - [`MeshError::NonPositiveSpacing`] if `tol <= 0.0`.
pub fn jacobi_symmetric_eigen(
    a: &[Vec<f64>],
    max_sweeps: usize,
    tol: f64,
) -> Result<(Vec<f64>, Vec<Vec<f64>>), MeshError> {
    if !tol.is_finite() {
        return Err(MeshError::NonFiniteCoordinate);
    }

    if tol <= 0.0 {
        return Err(MeshError::NonPositiveSpacing);
    }

    let n = a.len();

    for row in a {
        if row.len() != n {
            return Err(MeshError::FieldLengthMismatch {
                expected: n,
                actual: row.len(),
            });
        }

        if row.iter().any(|v| !v.is_finite()) {
            return Err(MeshError::NonFiniteCoordinate);
        }
    }

    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    if n == 1 {
        return Ok((vec![a[0][0]], vec![vec![1.0]]));
    }

    let mut d = vec![0.0_f64; n * n];

    for i in 0..n {
        d[i * n + i] = a[i][i];

        for j in (i + 1)..n {
            let sym = f64::midpoint(a[i][j], a[j][i]);
            d[i * n + j] = sym;
            d[j * n + i] = sym;
        }
    }

    let (evals, vt_sorted) = jacobi_symmetric_eigen_flat(n, d, max_sweeps, tol)?;
    let vecs = unpack_mode_columns(n, &vt_sorted);

    Ok((evals, vecs))
}

/// Solve the symmetric-definite generalized eigenvalue problem `A x = λ B x` for small-to-medium
/// sparse matrices where `A` is symmetric (possibly positive semi-definite or indefinite) and `B`
/// is symmetric positive definite.
///
/// Factors `B = L Lᵀ` via dense Cholesky decomposition, reduces the problem symmetrically to the
/// standard eigenproblem `(L⁻¹ A L⁻ᵀ) y = λ y` using contiguous row-major triangular solves,
/// computes the full spectrum via Householder tridiagonalization and implicit QL with Wilkinson
/// shifts, and back-transforms `x = L⁻ᵀ y`. Returns `(eigenvalues, eigenvectors)` sorted in
/// ascending eigenvalue order, with `B`-orthonormal generalized eigenvector columns
/// `eigenvectors[row][mode]` satisfying `xᵢᵀ B xⱼ = δᵢⱼ`.
///
/// # Errors
///
/// Returns:
/// - [`MeshError::FieldLengthMismatch`] if `a` or `b` is not square or their dimensions differ,
/// - [`MeshError::NonFiniteCoordinate`] if `tol` or any intermediate factor or eigenvector becomes
///   non-finite,
/// - [`MeshError::NonPositiveSpacing`] if `tol <= 0.0`,
/// - [`MeshError::DegenerateCell`] if `b` is not symmetric positive definite (non-positive
///   Cholesky pivot at the reported row index).
pub fn solve_generalized_spd_eigen(
    a: &SparseCsrMatrix,
    b: &SparseCsrMatrix,
    tol: f64,
) -> Result<(Vec<f64>, Vec<Vec<f64>>), MeshError> {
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

    if !tol.is_finite() {
        return Err(MeshError::NonFiniteCoordinate);
    }

    if tol <= 0.0 {
        return Err(MeshError::NonPositiveSpacing);
    }

    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    let a_sym = to_symmetrized_flat(a);
    let b_sym = to_symmetrized_flat(b);

    let l = cholesky_lower_flat(n, &b_sym)?;

    // Step 1: Solve L W = A in-place in row-major order (i -> k -> j) so every inner loop streams
    // contiguous rows of W.
    let mut w = a_sym;

    for i in 0..n {
        let l_row = i * n;
        let (w_prev, w_rest) = w.split_at_mut(l_row);
        let w_i = &mut w_rest[..n];

        for k in 0..i {
            let lik = l[l_row + k];

            if lik != 0.0 {
                let w_k = &w_prev[k * n..(k + 1) * n];

                for (wij, &wkj) in w_i.iter_mut().zip(w_k.iter()) {
                    *wij -= lik * wkj;
                }
            }
        }

        let inv_lii = 1.0 / l[l_row + i];

        if !inv_lii.is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        for wij in w_i.iter_mut() {
            *wij *= inv_lii;

            if !wij.is_finite() {
                return Err(MeshError::NonFiniteCoordinate);
            }
        }
    }

    // Step 2: Solve C Lᵀ = W on the lower triangle (j <= i) and mirror to form symmetric
    // C = L⁻¹ A L⁻ᵀ.
    let mut c = vec![0.0_f64; n * n];

    for i in 0..n {
        let c_row = i * n;
        let w_row = i * n;

        for j in 0..=i {
            let l_row = j * n;
            let mut sum = w[w_row + j];

            for k in 0..j {
                sum -= l[l_row + k] * c[c_row + k];
            }

            let val = sum / l[l_row + j];

            if !val.is_finite() {
                return Err(MeshError::NonFiniteCoordinate);
            }

            c[c_row + j] = val;
            c[j * n + i] = val;
        }
    }

    let (evals, y_modes) = symmetric_tridiag_eigen_flat(n, c)?;

    // Step 3: Back-transform generalized eigenvectors x_m = L⁻ᵀ y_m via contiguous row-major SAXPY.
    let mut x_vecs = vec![vec![0.0_f64; n]; n];
    let mut x_col = vec![0.0_f64; n];

    for mode in 0..n {
        let y_col = &y_modes[mode * n..(mode + 1) * n];
        x_col.copy_from_slice(y_col);

        for i in (0..n).rev() {
            let l_row = i * n;
            let xi = x_col[i] / l[l_row + i];

            if !xi.is_finite() {
                return Err(MeshError::NonFiniteCoordinate);
            }

            x_col[i] = xi;

            for (xk, &lik) in x_col[..i].iter_mut().zip(l[l_row..l_row + i].iter()) {
                *xk -= lik * xi;
            }
        }

        for (row, &val) in x_col.iter().enumerate() {
            x_vecs[row][mode] = val;
        }
    }

    Ok((evals, x_vecs))
}

/// Householder tridiagonalization (`tred2`) followed by implicit QL with Wilkinson shifts (`tql2`)
/// operating on a flat row-major symmetric `n × n` matrix.
///
/// Returns `(sorted_eigenvalues, sorted_mode_major_eigenvectors)` where mode `m` occupies
/// `sorted_mode_major_eigenvectors[m * n .. (m + 1) * n]`.
pub(super) fn symmetric_tridiag_eigen_flat(
    n: usize,
    mut z: Vec<f64>,
) -> Result<(Vec<f64>, Vec<f64>), MeshError> {
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    if n == 1 {
        if !z[0].is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        return Ok((vec![z[0]], vec![1.0]));
    }

    let max_abs = z
        .iter()
        .fold(0.0_f64, |acc, &v| Float::max(acc, Magnitude::abs(v)));

    if !max_abs.is_finite() {
        return Err(MeshError::NonFiniteCoordinate);
    }

    if max_abs == 0.0 {
        let mut eye = vec![0.0_f64; n * n];

        for i in 0..n {
            eye[i * n + i] = 1.0;
        }

        return Ok((vec![0.0; n], eye));
    }

    // Scale extreme matrices into unit range to eliminate intermediate underflow/overflow.
    let rescale = if max_abs > 1e100 || max_abs < 1e-100 {
        let inv = 1.0 / max_abs;

        for v in &mut z {
            *v *= inv;
        }

        max_abs
    } else {
        1.0
    };

    let mut d = vec![0.0_f64; n];
    let mut e = vec![0.0_f64; n];

    // Phase 1: Contiguous row-major Householder tridiagonalization (EISPACK tred2).
    for i in (1..n).rev() {
        let l = i - 1;
        let i_row = i * n;
        let mut h = 0.0_f64;
        let mut scale = 0.0_f64;

        if l > 0 {
            for k in 0..=l {
                scale += Magnitude::abs(z[i_row + k]);
            }

            if scale == 0.0 {
                e[i] = z[i_row + l];
            } else {
                for k in 0..=l {
                    let v = z[i_row + k] / scale;
                    z[i_row + k] = v;
                    h += v * v;
                }

                let f0 = z[i_row + l];
                let g = if f0 >= 0.0 {
                    -Elementary::sqrt(h)
                } else {
                    Elementary::sqrt(h)
                };

                e[i] = scale * g;
                h -= f0 * g;
                z[i_row + l] = f0 - g;

                // Form e[0..=l] = A_sub * u using only contiguous lower-triangle row reads.
                for slot in &mut e[..=l] {
                    *slot = 0.0;
                }

                for j in 0..=l {
                    let uj = z[i_row + j];
                    let j_row = j * n;
                    let mut g_acc = z[j_row + j] * uj;

                    for k in 0..j {
                        let zjk = z[j_row + k];
                        g_acc += zjk * z[i_row + k];
                        e[k] += zjk * uj;
                    }

                    e[j] += g_acc;
                }

                let mut f = 0.0_f64;

                for j in 0..=l {
                    let uj = z[i_row + j];
                    let pj = e[j] / h;
                    e[j] = pj;
                    f += pj * uj;
                    z[j * n + i] = uj / h;
                }

                let hh = f / (h + h);

                for j in 0..=l {
                    e[j] -= hh * z[i_row + j];
                }

                // Rank-2 symmetric update of the lower triangle: A_sub -= u qᵀ + q uᵀ.
                for j in 0..=l {
                    let uj = z[i_row + j];
                    let qj = e[j];
                    let j_row = j * n;

                    for k in 0..=j {
                        z[j_row + k] -= uj * e[k] + qj * z[i_row + k];
                    }
                }
            }
        } else {
            e[i] = z[i_row + l];
        }

        d[i] = h;
    }

    // Phase 2: Accumulate orthogonal transformation Q in contiguous row-major order.
    d[0] = 0.0;
    e[0] = 0.0;
    let mut work = vec![0.0_f64; n];

    for i in 0..n {
        let i_row = i * n;

        if d[i] != 0.0 {
            for slot in &mut work[..i] {
                *slot = 0.0;
            }

            for m in 0..i {
                let um = z[i_row + m];
                let q_row = &z[m * n..m * n + i];

                for (wj, &qmj) in work[..i].iter_mut().zip(q_row.iter()) {
                    *wj += um * qmj;
                }
            }

            for k in 0..i {
                let uk_div_h = z[k * n + i];
                let q_row = &mut z[k * n..k * n + i];

                for (qkj, &wj) in q_row.iter_mut().zip(work[..i].iter()) {
                    *qkj -= uk_div_h * wj;
                }
            }
        }

        d[i] = z[i_row + i];
        z[i_row + i] = 1.0;

        for j in 0..i {
            z[i_row + j] = 0.0;
            z[j * n + i] = 0.0;
        }
    }

    // Transpose Q into mode-major Qᵀ so every Givens rotation in tql2 streams two contiguous rows.
    let mut qt = vec![0.0_f64; n * n];

    for row in 0..n {
        let r_off = row * n;

        for col in 0..n {
            qt[col * n + row] = z[r_off + col];
        }
    }

    drop(z);

    // Phase 3: Implicit QL with Wilkinson shifts (EISPACK tql2) on tridiagonal (d, e).
    for i in 1..n {
        e[i - 1] = e[i];
    }

    e[n - 1] = 0.0;

    let mut f = 0.0_f64;
    let mut tst1 = 0.0_f64;
    let mut stalled_at: Option<usize> = None;

    for l in 0..n {
        tst1 = Float::max(tst1, Magnitude::abs(d[l]) + Magnitude::abs(e[l]));

        let mut m = l;

        while m < n - 1 {
            if Magnitude::abs(e[m]) <= f64::EPSILON * tst1 {
                break;
            }

            m += 1;
        }

        if m == l {
            d[l] += f;
            continue;
        }

        let mut iter = 0_usize;

        loop {
            iter += 1;

            if iter > MAX_TQL2_ITERS_PER_EVAL {
                stalled_at = Some(l);
                break;
            }

            let g = d[l];
            let mut p = (d[l + 1] - g) / (2.0 * e[l]);
            let r = Float::hypot(p, 1.0);
            let shift_denom = if p >= 0.0 { p + r } else { p - r };

            d[l] = e[l] / shift_denom;
            d[l + 1] = e[l] * shift_denom;
            let dl1 = d[l + 1];
            let h_shift = g - d[l];

            for dk in &mut d[(l + 2)..n] {
                *dk -= h_shift;
            }

            f += h_shift;

            p = d[m];
            let mut c = 1.0_f64;
            let mut c2 = 1.0_f64;
            let mut c3 = 1.0_f64;
            let el1 = e[l + 1];
            let mut s = 0.0_f64;
            let mut s2 = 0.0_f64;

            for i in (l..m).rev() {
                c3 = c2;
                c2 = c;
                s2 = s;
                let g_rot = c * e[i];
                let h_rot = c * p;
                let r_rot = Float::hypot(p, e[i]);

                e[i + 1] = s * r_rot;
                s = e[i] / r_rot;
                c = p / r_rot;
                p = c * d[i] - s * g_rot;
                d[i + 1] = h_rot + s * (c * g_rot + s * d[i]);

                let (left, right) = qt.split_at_mut((i + 1) * n);
                let row_i = &mut left[i * n..(i + 1) * n];
                let row_ip1 = &mut right[..n];

                for (xi, xip1) in row_i.iter_mut().zip(row_ip1.iter_mut()) {
                    let h_val = *xip1;
                    *xip1 = s * *xi + c * h_val;
                    *xi = c * *xi - s * h_val;
                }
            }

            p = -s * s2 * c3 * el1 * e[l] / dl1;
            e[l] = s * p;
            d[l] = c * p;

            if Magnitude::abs(e[l]) <= f64::EPSILON * tst1 {
                break;
            }
        }

        if stalled_at.is_some() {
            break;
        }

        d[l] += f;
    }

    if let Some(start_l) = stalled_at {
        // Reconstruct remaining tridiagonal matrix and finish cleanly with cyclic Jacobi.
        for dk in &mut d[start_l..n] {
            *dk += f;
        }

        let mut tridiag = vec![0.0_f64; n * n];

        for i in 0..n {
            tridiag[i * n + i] = d[i];

            if i >= start_l && i + 1 < n {
                tridiag[i * n + (i + 1)] = e[i];
                tridiag[(i + 1) * n + i] = e[i];
            }
        }

        let (mut evals, v_sub) =
            jacobi_symmetric_eigen_flat(n, tridiag, DEFAULT_JACOBI_SWEEPS, 1e-14)?;
        let mut combined = vec![0.0_f64; n * n];

        for mode in 0..n {
            let v_mode = &v_sub[mode * n..(mode + 1) * n];
            let out_row = &mut combined[mode * n..(mode + 1) * n];

            for k in 0..n {
                let coeff = v_mode[k];

                if coeff != 0.0 {
                    axpy(coeff, &qt[k * n..(k + 1) * n], out_row);
                }
            }
        }

        if rescale != 1.0 {
            for ev in &mut evals {
                *ev *= rescale;
            }
        }

        return Ok((evals, combined));
    }

    if d.iter().any(|v| !v.is_finite()) || qt.iter().any(|v| !v.is_finite()) {
        return Err(MeshError::NonFiniteCoordinate);
    }

    if rescale != 1.0 {
        for ev in &mut d {
            *ev *= rescale;
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| d[i].total_cmp(&d[j]));

    let evals: Vec<f64> = order.iter().map(|&i| d[i]).collect();
    let mut qt_sorted = Vec::with_capacity(n * n);

    for &orig_mode in &order {
        qt_sorted.extend_from_slice(&qt[orig_mode * n..(orig_mode + 1) * n]);
    }

    Ok((evals, qt_sorted))
}

fn to_symmetrized_flat(m: &SparseCsrMatrix) -> Vec<f64> {
    let n = m.nrows();
    let mut flat = vec![0.0_f64; n * n];

    for r in 0..n {
        let row_offset = r * n;

        for (c, val) in m.row_entries(r) {
            flat[row_offset + c] = val;
        }
    }

    for i in 0..n {
        for j in (i + 1)..n {
            let avg = f64::midpoint(flat[i * n + j], flat[j * n + i]);
            flat[i * n + j] = avg;
            flat[j * n + i] = avg;
        }
    }

    flat
}

fn cholesky_lower_flat(n: usize, b_sym: &[f64]) -> Result<Vec<f64>, MeshError> {
    let mut l = vec![0.0_f64; n * n];

    for i in 0..n {
        let i_row = i * n;

        for j in 0..=i {
            let j_row = j * n;
            let mut sum = b_sym[i_row + j];

            for k in 0..j {
                sum -= l[i_row + k] * l[j_row + k];
            }

            if i == j {
                let pivot_tol = CHOLESKY_PIVOT_REL_TOL * Float::max(b_sym[i_row + i], 0.0);

                if !sum.is_finite() || sum <= pivot_tol {
                    return Err(MeshError::DegenerateCell { cell_index: i });
                }

                l[i_row + i] = Elementary::sqrt(sum);
            } else {
                let val = sum / l[j_row + j];

                if !val.is_finite() {
                    return Err(MeshError::NonFiniteCoordinate);
                }

                l[i_row + j] = val;
            }
        }
    }

    Ok(l)
}

/// Core cyclic Jacobi eigensolver operating on a flat row-major symmetric matrix `d` (`n × n`).
///
/// Returns `(sorted_eigenvalues, sorted_mode_major_eigenvectors)` where mode `m` occupies
/// `sorted_mode_major_eigenvectors[m * n .. (m + 1) * n]`.
fn jacobi_symmetric_eigen_flat(
    n: usize,
    mut d: Vec<f64>,
    max_sweeps: usize,
    tol: f64,
) -> Result<(Vec<f64>, Vec<f64>), MeshError> {
    let mut vt = vec![0.0_f64; n * n];

    for i in 0..n {
        vt[i * n + i] = 1.0;
    }

    let scale = d
        .iter()
        .fold(0.0_f64, |acc, &x| Float::max(acc, Magnitude::abs(x)));

    if scale == 0.0 {
        return Ok((vec![0.0; n], vt));
    }

    let threshold = tol * scale;
    let n_sq_f64 = (n * n) as f64;

    for sweep in 0..max_sweeps {
        let mut max_off = 0.0_f64;
        let mut sum_off = 0.0_f64;

        for p in 0..n {
            let p_row = p * n;

            for q in (p + 1)..n {
                let mag = Magnitude::abs(d[p_row + q]);
                max_off = Float::max(max_off, mag);
                sum_off += mag;
            }
        }

        if !max_off.is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        if max_off <= threshold {
            break;
        }

        let sweep_skip = if sweep < 3 {
            0.2 * sum_off / n_sq_f64
        } else {
            0.0
        };

        for p in 0..n {
            let p_row = p * n;

            for q in (p + 1)..n {
                let q_row = q * n;
                let apq = d[p_row + q];
                let abs_apq = Magnitude::abs(apq);

                if abs_apq == 0.0 {
                    continue;
                }

                if sweep < 3 && abs_apq < sweep_skip {
                    continue;
                }

                let app = d[p_row + p];
                let aqq = d[q_row + q];
                let diag_scale = Float::max(Magnitude::abs(app), Magnitude::abs(aqq));

                if sweep >= 3 && abs_apq <= 1e-3 * threshold && abs_apq <= 1e-15 * diag_scale {
                    continue;
                }

                let diff = aqq - app;
                let t = if Magnitude::abs(diff) > JACOBI_ASYMPTOTIC_RATIO * abs_apq {
                    apq / diff
                } else {
                    let tau = diff / (2.0 * apq);
                    let denom = Magnitude::abs(tau) + Float::hypot(1.0, tau);

                    if tau >= 0.0 {
                        1.0 / denom
                    } else {
                        -1.0 / denom
                    }
                };

                let c = 1.0 / Float::hypot(1.0, t);
                let s = t * c;
                let rho = s / (1.0 + c);

                d[p_row + p] = app - t * apq;
                d[q_row + q] = aqq + t * apq;
                d[p_row + q] = 0.0;
                d[q_row + p] = 0.0;

                if s == 0.0 {
                    continue;
                }

                for k in 0..p {
                    let dkp = d[p_row + k];
                    let dkq = d[q_row + k];
                    let new_kp = dkp - s * (dkq + rho * dkp);
                    let new_kq = dkq + s * (dkp - rho * dkq);

                    d[p_row + k] = new_kp;
                    d[k * n + p] = new_kp;
                    d[q_row + k] = new_kq;
                    d[k * n + q] = new_kq;
                }

                for k in (p + 1)..q {
                    let dkp = d[p_row + k];
                    let dkq = d[q_row + k];
                    let new_kp = dkp - s * (dkq + rho * dkp);
                    let new_kq = dkq + s * (dkp - rho * dkq);

                    d[p_row + k] = new_kp;
                    d[k * n + p] = new_kp;
                    d[q_row + k] = new_kq;
                    d[k * n + q] = new_kq;
                }

                for k in (q + 1)..n {
                    let dkp = d[p_row + k];
                    let dkq = d[q_row + k];
                    let new_kp = dkp - s * (dkq + rho * dkp);
                    let new_kq = dkq + s * (dkp - rho * dkq);

                    d[p_row + k] = new_kp;
                    d[k * n + p] = new_kp;
                    d[q_row + k] = new_kq;
                    d[k * n + q] = new_kq;
                }

                let (left, right) = vt.split_at_mut(q_row);
                let vp = &mut left[p_row..p_row + n];
                let vq = &mut right[..n];

                for (xp, xq) in vp.iter_mut().zip(vq.iter_mut()) {
                    let old_p = *xp;
                    let old_q = *xq;
                    *xp = old_p - s * (old_q + rho * old_p);
                    *xq = old_q + s * (old_p - rho * old_q);
                }
            }
        }
    }

    let diag_vals: Vec<f64> = (0..n).map(|i| d[i * n + i]).collect();

    if diag_vals.iter().any(|v| !v.is_finite()) || vt.iter().any(|v| !v.is_finite()) {
        return Err(MeshError::NonFiniteCoordinate);
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| diag_vals[i].total_cmp(&diag_vals[j]));

    let evals: Vec<f64> = order.iter().map(|&i| diag_vals[i]).collect();
    let mut vt_sorted = Vec::with_capacity(n * n);

    for &orig_mode in &order {
        vt_sorted.extend_from_slice(&vt[orig_mode * n..(orig_mode + 1) * n]);
    }

    Ok((evals, vt_sorted))
}

fn unpack_mode_columns(n: usize, mode_major: &[f64]) -> Vec<Vec<f64>> {
    let mut vecs = vec![vec![0.0_f64; n]; n];

    for mode in 0..n {
        let mode_slice = &mode_major[mode * n..(mode + 1) * n];

        for (row, &val) in mode_slice.iter().enumerate() {
            vecs[row][mode] = val;
        }
    }

    vecs
}
