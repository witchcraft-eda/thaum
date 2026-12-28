//! Unit tests for CSR sparse matrices, COO assembly, PCG preconditioners, dense eigensolvers,
//! and sparse preconditioned LOBPCG.

use alloc::vec;
use alloc::vec::Vec;

use thaum::{Elementary, Magnitude};

use crate::mesh::MeshError;

use super::{
    CooBuilder, LobpcgOptions, SparseCsrMatrix, SpdPreconditioner, jacobi_symmetric_eigen,
    solve_generalized_spd_eigen, solve_generalized_spd_lobpcg, solve_spd_cg, solve_spd_pcg,
    symmetric_tridiag_eigen,
};

#[test]
fn from_triplets_merges_duplicates_and_sorts_columns() {
    let triplets = [
        (0, 2, 1.5),
        (0, 0, 2.0),
        (0, 2, 0.5),
        (1, 1, -3.0),
        (0, 0, 1.0),
        (2, 1, 0.0),
    ];

    let m = SparseCsrMatrix::from_triplets(3, 3, triplets).unwrap();

    assert_eq!(m.nrows(), 3);
    assert_eq!(m.ncols(), 3);
    assert_eq!(m.nnz(), 4);
    assert_eq!(m.row_ptr(), &[0, 2, 3, 4]);
    assert_eq!(m.col_idx(), &[0, 2, 1, 1]);
    assert_eq!(m.values(), &[3.0, 2.0, -3.0, 0.0]);
    assert_eq!(m.get(0, 0), 3.0);
    assert_eq!(m.get(0, 1), 0.0);
    assert_eq!(m.get(0, 2), 2.0);
    assert_eq!(m.get(9, 9), 0.0);
    assert_eq!(m.diagonal(), vec![3.0, -3.0, 0.0]);
    assert_eq!(m.row_entries(99).count(), 0);
    assert_eq!(m.max_abs_entry(), 3.0);

    let pruned = m.prune_zeros(0.0);
    assert_eq!(pruned.nnz(), 3);
    assert_eq!(pruned.get(2, 1), 0.0);

    let frob = m.frobenius_norm();
    assert!(Magnitude::abs(frob - Elementary::sqrt(9.0 + 4.0 + 9.0)) < 1e-14);
}

#[test]
fn from_triplets_validates_bounds_and_finiteness() {
    assert_eq!(
        SparseCsrMatrix::from_triplets(2, 2, [(0, 0, f64::NAN)]),
        Err(MeshError::NonFiniteCoordinate)
    );
    assert_eq!(
        SparseCsrMatrix::from_triplets(2, 2, [(0, 0, f64::INFINITY)]),
        Err(MeshError::NonFiniteCoordinate)
    );
    assert_eq!(
        SparseCsrMatrix::from_triplets(2, 3, [(2, 0, 1.0)]),
        Err(MeshError::InvalidVertexIndex {
            index: 2,
            vertex_count: 2,
        })
    );
    assert_eq!(
        SparseCsrMatrix::from_triplets(2, 3, [(0, 3, 1.0)]),
        Err(MeshError::InvalidVertexIndex {
            index: 3,
            vertex_count: 3,
        })
    );
}

#[test]
fn coo_builder_local_matrix_and_matvec_transpose_roundtrip() {
    let mut builder = CooBuilder::with_capacity(4, 4, 16);
    let local = [2.0, -1.0, -1.0, 2.0];

    builder.add_local_matrix(&[0, 1], &local);
    builder.add_local_matrix(&[1, 2], &local);
    builder.add_local_matrix(&[2, 3], &local);
    builder.add(0, 3, 0.25);

    let a = builder.build().unwrap();
    let x = [1.0, 2.0, 3.0, 4.0];

    let ax = a.matvec(&x).unwrap();
    let at = a.transpose();
    let at_y = a.matvec_transpose(&ax).unwrap();
    let at_explicit_y = at.matvec(&ax).unwrap();

    assert_eq!(at.transpose(), a);

    for (lhs, rhs) in at_y.iter().zip(at_explicit_y.iter()) {
        assert!(Magnitude::abs(lhs - rhs) < 1e-14);
    }
}

#[test]
fn matmat_add_scaled_and_submatrix_match_dense() {
    let a =
        SparseCsrMatrix::from_triplets(2, 3, [(0, 0, 1.0), (0, 2, -2.0), (1, 1, 3.0), (1, 2, 4.0)])
            .unwrap();
    let b = SparseCsrMatrix::from_triplets(
        3,
        2,
        [
            (0, 0, 2.0),
            (0, 1, 1.0),
            (1, 1, -1.0),
            (2, 0, 1.0),
            (2, 1, 0.5),
        ],
    )
    .unwrap();

    let prod = a.matmat(&b).unwrap();

    assert_eq!(prod.to_dense(), vec![vec![0.0, 0.0], vec![4.0, -1.0]]);
    assert_eq!(prod.nnz(), 2);

    let id = SparseCsrMatrix::identity(2);
    let comb = prod.add_scaled(2.0, &id, -1.0).unwrap();

    assert_eq!(comb.to_dense(), vec![vec![-1.0, 0.0], vec![8.0, -3.0]]);

    let sub = a.extract_submatrix(&[1, 0], &[2, 0, 2]).unwrap();

    assert_eq!(
        sub.to_dense(),
        vec![vec![4.0, 0.0, 4.0], vec![-2.0, 1.0, -2.0]]
    );
}

#[test]
fn dirichlet_elimination_and_spd_cg_solve_1d_poisson() {
    let n = 12;
    let mut builder = CooBuilder::new(n, n);

    for e in 0..(n - 1) {
        builder.add_local_matrix(&[e, e + 1], &[1.0, -1.0, -1.0, 1.0]);
    }

    let k = builder.build().unwrap();
    let mut rhs = vec![1.0; n];
    let k_bc = k
        .apply_homogeneous_dirichlet(&mut rhs, &[0, n - 1])
        .unwrap();

    assert_eq!(k_bc, k_bc.transpose());
    assert_eq!(rhs[0], 0.0);
    assert_eq!(rhs[n - 1], 0.0);
    assert_eq!(k_bc.get(0, 0), 1.0);
    assert_eq!(k_bc.get(0, 1), 0.0);
    assert_eq!(k_bc.get(1, 0), 0.0);

    let (u, report) = solve_spd_cg(&k_bc, &rhs, 1e-13, 200).unwrap();

    assert!(report.converged);
    assert!(report.residual_norm < 1e-12);
    assert!(Magnitude::abs(u[0]) < 1e-15);
    assert!(Magnitude::abs(u[n - 1]) < 1e-15);

    let check_rhs = k_bc.matvec(&u).unwrap();

    for (lhs, rhs_val) in check_rhs.iter().zip(rhs.iter()) {
        assert!(Magnitude::abs(lhs - rhs_val) < 1e-12);
    }

    let (u_zero, zero_report) = solve_spd_cg(&k_bc, &vec![0.0; n], 1e-12, 10).unwrap();

    assert_eq!(zero_report.iterations, 0);
    assert_eq!(zero_report.residual_norm, 0.0);
    assert!(zero_report.converged);
    assert!(u_zero.iter().all(|&v| v == 0.0));
}

#[test]
fn jacobi_and_generalized_eigen_recover_exact_modes() {
    let sym = vec![
        vec![4.0, 1.0, -2.0, 2.0],
        vec![1.0, 2.0, 0.0, 1.0],
        vec![-2.0, 0.0, 3.0, -2.0],
        vec![2.0, 1.0, -2.0, -1.0],
    ];

    let (evals, vecs) = jacobi_symmetric_eigen(&sym, 100, 1e-13).unwrap();

    for m in 0..4 {
        if m > 0 {
            assert!(evals[m] >= evals[m - 1]);
        }

        for i in 0..4 {
            let mut av_i = 0.0;

            for j in 0..4 {
                av_i += sym[i][j] * vecs[j][m];
            }

            assert!(Magnitude::abs(av_i - evals[m] * vecs[i][m]) < 1e-12);
        }

        for k in 0..4 {
            let dot_mk: f64 = (0..4).map(|i| vecs[i][m] * vecs[i][k]).sum();
            let expected = if m == k { 1.0 } else { 0.0 };

            assert!(Magnitude::abs(dot_mk - expected) < 1e-12);
        }
    }

    // Generalized SPD problem A x = lambda B x with singular semi-definite A (zero mode)
    // and dense SPD mass matrix B (mimicking Nedelec curl-curl Maxwell eigenmodes).
    let a = SparseCsrMatrix::from_triplets(
        3,
        3,
        [
            (0, 0, 2.0),
            (0, 1, -2.0),
            (1, 0, -2.0),
            (1, 1, 5.0),
            (1, 2, -3.0),
            (2, 1, -3.0),
            (2, 2, 3.0),
        ],
    )
    .unwrap();
    let b = SparseCsrMatrix::from_triplets(
        3,
        3,
        [
            (0, 0, 4.0),
            (0, 1, 1.0),
            (1, 0, 1.0),
            (1, 1, 3.0),
            (1, 2, 0.5),
            (2, 1, 0.5),
            (2, 2, 2.0),
        ],
    )
    .unwrap();

    let (gen_evals, gen_vecs) = solve_generalized_spd_eigen(&a, &b, 1e-13).unwrap();

    assert!(Magnitude::abs(gen_evals[0]) < 1e-12);
    assert!(gen_evals[1] > 0.0);
    assert!(gen_evals[2] >= gen_evals[1]);

    let mode_vecs: Vec<Vec<f64>> = (0..3)
        .map(|m| gen_vecs.iter().map(|row| row[m]).collect())
        .collect();

    for (m, x_m) in mode_vecs.iter().enumerate() {
        let ax = a.matvec(x_m).unwrap();
        let bx = b.matvec(x_m).unwrap();

        for i in 0..3 {
            assert!(Magnitude::abs(ax[i] - gen_evals[m] * bx[i]) < 1e-11);
        }

        for (k, x_k) in mode_vecs.iter().enumerate() {
            let b_inner: f64 = x_k.iter().zip(bx.iter()).map(|(&u, &v)| u * v).sum();
            let expected = if m == k { 1.0 } else { 0.0 };

            assert!(Magnitude::abs(b_inner - expected) < 1e-11);
        }
    }
}

#[test]
fn edge_cases_empty_extreme_scales_and_errors() {
    let empty = SparseCsrMatrix::zeros(0, 0);

    assert_eq!(empty.nrows(), 0);
    assert_eq!(empty.ncols(), 0);
    assert_eq!(empty.nnz(), 0);
    assert_eq!(empty.row_ptr(), &[0]);
    assert_eq!(empty.max_abs_entry(), 0.0);
    assert_eq!(empty.frobenius_norm(), 0.0);
    assert_eq!(empty.diagonal(), Vec::<f64>::new());
    assert_eq!(empty.transpose(), empty);
    assert_eq!(empty.to_dense(), Vec::<Vec<f64>>::new());

    let (x_empty, rep_empty) = solve_spd_cg(&empty, &[], 1e-12, 10).unwrap();

    assert!(x_empty.is_empty());
    assert!(rep_empty.converged);
    assert_eq!(rep_empty.iterations, 0);

    let (ev_empty, vec_empty) = jacobi_symmetric_eigen(&[], 10, 1e-12).unwrap();

    assert!(ev_empty.is_empty());
    assert!(vec_empty.is_empty());

    let (gev_empty, gvec_empty) = solve_generalized_spd_eigen(&empty, &empty, 1e-12).unwrap();

    assert!(gev_empty.is_empty());
    assert!(gvec_empty.is_empty());

    // Overflow/underflow-safe Frobenius norm.
    let huge = SparseCsrMatrix::from_triplets(2, 2, [(0, 0, 3e200), (1, 1, 4e200)]).unwrap();
    let tiny = SparseCsrMatrix::from_triplets(2, 2, [(0, 0, 3e-200), (1, 1, 4e-200)]).unwrap();

    assert!(Magnitude::abs(huge.frobenius_norm() - 5e200) < 1e186);
    assert!(Magnitude::abs(tiny.frobenius_norm() - 5e-200) < 1e-214);

    // Overflow on duplicate sum in from_triplets.
    assert_eq!(
        SparseCsrMatrix::from_triplets(1, 1, [(0, 0, f64::MAX), (0, 0, f64::MAX)]),
        Err(MeshError::NonFiniteCoordinate)
    );

    // NaN tolerance in prune_zeros preserves matrix unchanged.
    let id = SparseCsrMatrix::identity(3);
    assert_eq!(id.prune_zeros(f64::NAN), id);

    // Exact zero cancellation in add_scaled.
    let diff = id.add_scaled(1.0, &id, -1.0).unwrap();
    assert_eq!(diff, SparseCsrMatrix::zeros(3, 3));

    // Atomic Dirichlet error: rhs untouched when a DOF is out of bounds.
    let mut rhs = vec![1.0, 2.0, 3.0];
    let err = id.apply_homogeneous_dirichlet(&mut rhs, &[0, 99]);

    assert_eq!(
        err,
        Err(MeshError::InvalidVertexIndex {
            index: 99,
            vertex_count: 3,
        })
    );
    assert_eq!(rhs, vec![1.0, 2.0, 3.0]);

    // Duplicate Dirichlet DOFs still set diagonal to 1.0 once.
    let bc = id.apply_homogeneous_dirichlet(&mut rhs, &[1, 1]).unwrap();
    assert_eq!(bc.get(1, 1), 1.0);
    assert_eq!(rhs, vec![1.0, 0.0, 3.0]);
}

#[test]
fn cg_si_scaling_and_non_spd_rejection() {
    let eps0 = 8.854_187_812_8e-12;
    let k = SparseCsrMatrix::from_triplets(
        3,
        3,
        [
            (0, 0, 2.0 * eps0),
            (0, 1, -eps0),
            (1, 0, -eps0),
            (1, 1, 2.0 * eps0),
            (1, 2, -eps0),
            (2, 1, -eps0),
            (2, 2, 2.0 * eps0),
        ],
    )
    .unwrap();
    let x_true = [1.0, 2.5, -0.75];
    let b = k.matvec(&x_true).unwrap();

    let (x, report) = solve_spd_cg(&k, &b, 1e-13, 50).unwrap();

    assert!(report.converged);

    for (got, expected) in x.iter().zip(x_true.iter()) {
        assert!(Magnitude::abs(got - expected) < 1e-11);
    }

    // Non-SPD matrix with positive diagonal but negative eigenvalue (indefinite).
    let indef =
        SparseCsrMatrix::from_triplets(2, 2, [(0, 0, 1.0), (0, 1, 3.0), (1, 0, 3.0), (1, 1, 1.0)])
            .unwrap();

    assert!(matches!(
        solve_spd_cg(&indef, &[1.0, -1.0], 1e-12, 20),
        Err(MeshError::DegenerateCell { .. })
    ));

    // Rank-deficient B rejected by generalized SPD eigensolver (even with sqrt(7)^2 rounding).
    let singular_b =
        SparseCsrMatrix::from_triplets(2, 2, [(0, 0, 7.0), (0, 1, 7.0), (1, 0, 7.0), (1, 1, 7.0)])
            .unwrap();

    assert!(matches!(
        solve_generalized_spd_eigen(&SparseCsrMatrix::identity(2), &singular_b, 1e-12),
        Err(MeshError::DegenerateCell { cell_index: 1 })
    ));
}

#[test]
fn jacobi_degenerate_eigenvalues_and_sturm_liouville_generalized_modes() {
    // Repeated eigenvalue 5.0 (multiplicity 3) and -2.0 (multiplicity 1) rotated by Householder.
    let n = 4;
    let v = [0.5, -0.5, 0.5, 0.5];
    let d_true = [-2.0, 5.0, 5.0, 5.0];
    let mut q = vec![vec![0.0; n]; n];

    for i in 0..n {
        for j in 0..n {
            let delta = if i == j { 1.0 } else { 0.0 };
            q[i][j] = delta - 2.0 * v[i] * v[j];
        }
    }

    let mut mat = vec![vec![0.0; n]; n];

    for i in 0..n {
        for j in 0..n {
            mat[i][j] = (0..n).map(|k| q[i][k] * d_true[k] * q[j][k]).sum();
        }
    }

    let (evals, vecs) = jacobi_symmetric_eigen(&mat, 100, 1e-14).unwrap();

    for (got, expected) in evals.iter().zip(d_true.iter()) {
        assert!(Magnitude::abs(got - expected) < 1e-12);
    }

    for m in 0..n {
        for k in 0..n {
            let ip: f64 = vecs.iter().map(|row| row[m] * row[k]).sum();
            let expected = if m == k { 1.0 } else { 0.0 };
            assert!(Magnitude::abs(ip - expected) < 1e-12);
        }
    }

    // 1D P1 FEM Sturm-Liouville -u'' = lambda u on [0, 1] with homogeneous Dirichlet BCs:
    // K_e = (1/h) [[1, -1], [-1, 1]], M_e = (h/6) [[2, 1], [1, 2]].
    let elems = 20;
    let nodes = elems + 1;
    let h = 1.0 / (elems as f64);

    let mut kb = CooBuilder::new(nodes, nodes);
    let mut mb = CooBuilder::new(nodes, nodes);
    let k_loc = [1.0 / h, -1.0 / h, -1.0 / h, 1.0 / h];
    let m_loc = [h / 3.0, h / 6.0, h / 6.0, h / 3.0];

    for e in 0..elems {
        kb.add_local_matrix(&[e, e + 1], &k_loc);
        mb.add_local_matrix(&[e, e + 1], &m_loc);
    }

    let k_full = kb.build().unwrap();
    let m_full = mb.build().unwrap();
    let free: Vec<usize> = (1..(nodes - 1)).collect();

    let k_ff = k_full.extract_submatrix(&free, &free).unwrap();
    let m_ff = m_full.extract_submatrix(&free, &free).unwrap();

    let (sl_evals, sl_vecs) = solve_generalized_spd_eigen(&k_ff, &m_ff, 1e-12).unwrap();

    // Fundamental mode lambda_1 -> pi^2 ≈ 9.8696044 (O(h^2) FEM accuracy ~ 0.02%).
    let pi_sq = core::f64::consts::PI * core::f64::consts::PI;

    assert!(Magnitude::abs(sl_evals[0] - pi_sq) / pi_sq < 3e-3);
    assert!(Magnitude::abs(sl_evals[1] - 4.0 * pi_sq) / (4.0 * pi_sq) < 1e-2);

    // Exact residual check A x_m = lambda_m B x_m for all 19 interior modes.
    let nf = free.len();

    for mode in 0..nf {
        let x_m: Vec<f64> = sl_vecs.iter().map(|row| row[mode]).collect();
        let ax = k_ff.matvec(&x_m).unwrap();
        let bx = m_ff.matvec(&x_m).unwrap();

        for i in 0..nf {
            assert!(Magnitude::abs(ax[i] - sl_evals[mode] * bx[i]) < 1e-9);
        }
    }
}

#[test]
fn pcg_ssor_and_ic0_converge_and_stabilize_non_m_matrices() {
    // 1. 1D Poisson n = 40: IC(0) on a tridiagonal matrix is exact Cholesky (1 iteration!).
    let n = 40;
    let mut builder = CooBuilder::new(n, n);

    for e in 0..(n - 1) {
        builder.add_local_matrix(&[e, e + 1], &[1.0, -1.0, -1.0, 1.0]);
    }

    let k = builder.build().unwrap();
    let mut rhs = vec![1.0; n];
    let k_bc = k
        .apply_homogeneous_dirichlet(&mut rhs, &[0, n - 1])
        .unwrap();

    let (u_jac, rep_jac) = solve_spd_cg(&k_bc, &rhs, 1e-13, 500).unwrap();
    let (u_ssor, rep_ssor) = solve_spd_pcg(
        &k_bc,
        &rhs,
        SpdPreconditioner::Ssor { omega: 1.5 },
        1e-13,
        500,
    )
    .unwrap();
    let (u_ic0, rep_ic0) = solve_spd_pcg(&k_bc, &rhs, SpdPreconditioner::Ic0, 1e-13, 500).unwrap();

    assert!(rep_jac.converged);
    assert!(rep_ssor.converged);
    assert!(rep_ic0.converged);
    assert!(rep_ssor.iterations < rep_jac.iterations);
    assert!(
        rep_ic0.iterations <= 2,
        "IC(0) on tridiagonal 1D Poisson should be exact in <= 2 iters, got {}",
        rep_ic0.iterations
    );

    for i in 0..n {
        assert!(Magnitude::abs(u_ssor[i] - u_jac[i]) < 1e-10);
        assert!(Magnitude::abs(u_ic0[i] - u_jac[i]) < 1e-10);
    }

    // 2. Strictly SPD non-M-matrix 4-cycle where unshifted IC(0) hits negative pivot at row 3
    //    (eigenvalues 1 +/- sqrt(2)*0.68 > 0.038, unshifted L_33^2 = -2.768 < 0).
    let a_val = 0.68;
    let non_m = SparseCsrMatrix::from_triplets(
        4,
        4,
        [
            (0, 0, 1.0),
            (0, 1, a_val),
            (0, 3, -a_val),
            (1, 0, a_val),
            (1, 1, 1.0),
            (1, 2, a_val),
            (2, 1, a_val),
            (2, 2, 1.0),
            (2, 3, a_val),
            (3, 0, -a_val),
            (3, 2, a_val),
            (3, 3, 1.0),
        ],
    )
    .unwrap();
    let x_true = [1.0, -2.0, 0.5, 1.25];
    let b = non_m.matvec(&x_true).unwrap();

    let (x_ic0, rep) = solve_spd_pcg(&non_m, &b, SpdPreconditioner::Ic0, 1e-13, 100).unwrap();

    assert!(rep.converged);

    for (got, expected) in x_ic0.iter().zip(x_true.iter()) {
        assert!(Magnitude::abs(got - expected) < 1e-11);
    }

    // 3. Invalid SSOR omega parameters rejected cleanly.
    assert_eq!(
        solve_spd_pcg(
            &non_m,
            &b,
            SpdPreconditioner::Ssor { omega: 0.0 },
            1e-12,
            10
        ),
        Err(MeshError::NonPositiveSpacing)
    );
    assert_eq!(
        solve_spd_pcg(
            &non_m,
            &b,
            SpdPreconditioner::Ssor { omega: 2.0 },
            1e-12,
            10
        ),
        Err(MeshError::NonPositiveSpacing)
    );
    assert_eq!(
        solve_spd_pcg(
            &non_m,
            &b,
            SpdPreconditioner::Ssor { omega: f64::NAN },
            1e-12,
            10
        ),
        Err(MeshError::NonFiniteCoordinate)
    );
}

#[test]
fn symmetric_tridiag_eigen_matches_jacobi_and_handles_extreme_scales() {
    let sym = vec![
        vec![4.0, 1.0, -2.0, 2.0],
        vec![1.0, 2.0, 0.0, 1.0],
        vec![-2.0, 0.0, 3.0, -2.0],
        vec![2.0, 1.0, -2.0, -1.0],
    ];

    let (ev_j, _) = jacobi_symmetric_eigen(&sym, 100, 1e-14).unwrap();
    let (ev_h, vecs_h) = symmetric_tridiag_eigen(&sym).unwrap();

    for (got, expected) in ev_h.iter().zip(ev_j.iter()) {
        assert!(Magnitude::abs(got - expected) < 1e-12);
    }

    for m in 0..4 {
        for i in 0..4 {
            let av: f64 = (0..4).map(|j| sym[i][j] * vecs_h[j][m]).sum();
            assert!(Magnitude::abs(av - ev_h[m] * vecs_h[i][m]) < 1e-12);
        }

        for k in 0..4 {
            let ip: f64 = (0..4).map(|i| vecs_h[i][m] * vecs_h[i][k]).sum();
            let expected = if m == k { 1.0 } else { 0.0 };
            assert!(Magnitude::abs(ip - expected) < 1e-12);
        }
    }

    // Extreme scaling (1e200 and 1e-200) must not overflow or underflow.
    for scale in [1e200_f64, 1e-200_f64] {
        let mat = vec![vec![3.0 * scale, scale], vec![scale, 3.0 * scale]];
        let (ev, _) = symmetric_tridiag_eigen(&mat).unwrap();

        assert!(Magnitude::abs(ev[0] - 2.0 * scale) <= 1e-13 * scale);
        assert!(Magnitude::abs(ev[1] - 4.0 * scale) <= 1e-13 * scale);
    }
}

#[test]
fn lobpcg_recovers_generalized_eigenmodes_across_preconditioners_and_scales() {
    // 1D P1 Sturm-Liouville generalized eigenproblem (39 interior DOFs).
    let elems = 40;
    let nodes = elems + 1;
    let h = 1.0 / (elems as f64);

    let mut kb = CooBuilder::new(nodes, nodes);
    let mut mb = CooBuilder::new(nodes, nodes);
    let k_loc = [1.0 / h, -1.0 / h, -1.0 / h, 1.0 / h];
    let m_loc = [h / 3.0, h / 6.0, h / 6.0, h / 3.0];

    for e in 0..elems {
        kb.add_local_matrix(&[e, e + 1], &k_loc);
        mb.add_local_matrix(&[e, e + 1], &m_loc);
    }

    let k_full = kb.build().unwrap();
    let m_full = mb.build().unwrap();
    let free: Vec<usize> = (1..(nodes - 1)).collect();

    let k_ff = k_full.extract_submatrix(&free, &free).unwrap();
    let m_ff = m_full.extract_submatrix(&free, &free).unwrap();
    let (dense_evals, _) = solve_generalized_spd_eigen(&k_ff, &m_ff, 1e-13).unwrap();

    let num_modes = 5;

    for prec in [
        Some(SpdPreconditioner::Ic0),
        Some(SpdPreconditioner::Ssor { omega: 1.3 }),
        Some(SpdPreconditioner::Jacobi),
        None,
    ] {
        let mut opts = LobpcgOptions::new(num_modes);
        opts.tol = 1e-13;
        opts.max_iters = 500;
        opts.preconditioner = prec;

        let (evals, evecs, report) = solve_generalized_spd_lobpcg(&k_ff, &m_ff, &opts).unwrap();

        assert!(
            report.converged,
            "LOBPCG failed to converge with prec={prec:?}: max_rel={}",
            report.max_relative_residual
        );
        assert_eq!(evals.len(), num_modes);
        assert_eq!(evecs.len(), free.len());

        for m in 0..num_modes {
            let rel_ev = Magnitude::abs(evals[m] - dense_evals[m]) / dense_evals[m];
            assert!(
                rel_ev < 1e-11,
                "mode {m} eigenvalue mismatch with prec={prec:?}: got {}, expected {}",
                evals[m],
                dense_evals[m]
            );
            assert!(
                report.residual_norms[m] < 1e-11,
                "mode {m} residual {} >= 1e-11 (prec={prec:?})",
                report.residual_norms[m]
            );
        }

        // Check B-orthonormality X^T M X = I.
        let cols: Vec<Vec<f64>> = (0..num_modes)
            .map(|m| evecs.iter().map(|row| row[m]).collect())
            .collect();

        for (i, col_i) in cols.iter().enumerate() {
            let bxi = m_ff.matvec(col_i).unwrap();

            for (j, col_j) in cols.iter().enumerate() {
                let ip: f64 = col_j.iter().zip(bxi.iter()).map(|(&u, &v)| u * v).sum();
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(Magnitude::abs(ip - expected) < 1e-11);
            }
        }
    }

    // Singular A with zero mode and k == n (full subspace in 1 shot).
    let a_sing = SparseCsrMatrix::from_triplets(
        3,
        3,
        [
            (0, 0, 2.0),
            (0, 1, -2.0),
            (1, 0, -2.0),
            (1, 1, 5.0),
            (1, 2, -3.0),
            (2, 1, -3.0),
            (2, 2, 3.0),
        ],
    )
    .unwrap();
    let b_spd = SparseCsrMatrix::from_triplets(
        3,
        3,
        [
            (0, 0, 4.0),
            (0, 1, 1.0),
            (1, 0, 1.0),
            (1, 1, 3.0),
            (1, 2, 0.5),
            (2, 1, 0.5),
            (2, 2, 2.0),
        ],
    )
    .unwrap();

    let (dense_ev, _) = solve_generalized_spd_eigen(&a_sing, &b_spd, 1e-13).unwrap();
    let (lob_ev, _, lob_rep) =
        solve_generalized_spd_lobpcg(&a_sing, &b_spd, &LobpcgOptions::new(3)).unwrap();

    assert!(lob_rep.converged);

    for (got, expected) in lob_ev.iter().zip(dense_ev.iter()) {
        assert!(Magnitude::abs(got - expected) < 1e-12);
    }

    // Error checks: k > n and singular B.
    assert_eq!(
        solve_generalized_spd_lobpcg(&a_sing, &b_spd, &LobpcgOptions::new(4)),
        Err(MeshError::FieldLengthMismatch {
            expected: 3,
            actual: 4,
        })
    );

    let singular_b =
        SparseCsrMatrix::from_triplets(2, 2, [(0, 0, 7.0), (0, 1, 7.0), (1, 0, 7.0), (1, 1, 7.0)])
            .unwrap();
    assert!(matches!(
        solve_generalized_spd_lobpcg(
            &SparseCsrMatrix::identity(2),
            &singular_b,
            &LobpcgOptions::new(1)
        ),
        Err(MeshError::DegenerateCell { .. })
    ));
}
