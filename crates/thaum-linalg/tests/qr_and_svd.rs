//! Integration tests for qr and svd.

#![cfg(feature = "dense")]

use thaum_linalg::{DynamicLeastSquares, DynamicQr, DynamicSvd, SolveError};

#[test]
fn overdetermined_resistance_fit_qr_and_svd_agree_and_satisfy_normal_equations() {
    use thaum_linalg::f64::*;

    let currents = DynamicMatrix::from_rows(vec![
        vec![1.0 * ampere, 0.0 * ampere],
        vec![1.0 * ampere, 1.0 * ampere],
        vec![1.0 * ampere, 2.0 * ampere],
        vec![1.0 * ampere, 3.0 * ampere],
    ])
    .unwrap();
    let true_resistances = DynamicVector::from_vec(vec![12.5 * ohm, 4.25 * ohm]);
    let orthogonal_noise =
        DynamicVector::from_vec(vec![1.0 * volt, -1.0 * volt, -1.0 * volt, 1.0 * volt]);
    let voltages = currents
        .view()
        .apply(true_resistances.view())
        .unwrap()
        .try_add(&orthogonal_noise)
        .unwrap();

    let qr = DynamicQr::factor(&currents).unwrap();
    let svd = DynamicSvd::compute(&currents).unwrap();

    let (r_qr, report_qr) = qr.solve_least_squares(&voltages).unwrap();
    let (r_svd, report_svd) = svd.solve_min_norm(&voltages).unwrap();
    let (r_ext_qr, report_ext_qr) = currents.solve_least_squares(&voltages).unwrap();
    let (r_ext_svd, report_ext_svd) = currents.solve_min_norm(&voltages).unwrap();

    assert_eq!(qr.nrows(), 4);
    assert_eq!(qr.ncols(), 2);
    assert_eq!(svd.nrows(), 4);
    assert_eq!(svd.ncols(), 2);

    let mut perm = qr.column_permutation().to_vec();
    perm.sort_unstable();
    assert_eq!(perm, vec![0, 1]);

    assert_eq!(report_qr.rank, 2);
    assert_eq!(report_svd.rank, 2);
    assert_eq!(qr.rank(qr.default_rcond()), 2);
    assert_eq!(svd.rank(svd.default_rcond()), 2);

    for j in 0..2 {
        assert!((r_qr[j] - true_resistances[j]).abs() < 1e-12 * ohm);
        assert!((r_svd[j] - true_resistances[j]).abs() < 1e-12 * ohm);
        assert!((r_qr[j] - r_svd[j]).abs() < 1e-12 * ohm);
        assert!((r_ext_qr[j] - r_qr[j]).abs() < 1e-12 * ohm);
        assert!((r_ext_svd[j] - r_svd[j]).abs() < 1e-12 * ohm);
    }

    let fitted = currents.view().apply(r_qr.view()).unwrap();
    let residual = fitted.try_sub(&voltages).unwrap();
    let direct_residual_norm = residual.view().norm();
    let expected_relative =
        direct_residual_norm.in_unit(volt) / voltages.view().norm().in_unit(volt);

    for j in 0..2 {
        let mut normal_eq = 0.0 * watt;

        for i in 0..4 {
            normal_eq += currents[(i, j)] * residual[i];
        }

        assert!(normal_eq.abs() < 1e-12 * watt);
    }

    assert!((direct_residual_norm - 2.0 * volt).abs() < 1e-12 * volt);
    assert!((report_qr.residual_norm::<Voltage>() - direct_residual_norm).abs() < 1e-12 * volt);
    assert!((report_svd.residual_norm::<Voltage>() - direct_residual_norm).abs() < 1e-12 * volt);
    assert!((report_ext_qr.residual_norm::<Voltage>() - direct_residual_norm).abs() < 1e-12 * volt);
    assert!(
        (report_ext_svd.residual_norm::<Voltage>() - direct_residual_norm).abs() < 1e-12 * volt
    );
    assert!((report_qr.relative_residual - expected_relative).abs() < 1e-12);
    assert!((report_svd.relative_residual - expected_relative).abs() < 1e-12);

    let svs = svd.singular_values();
    assert_eq!(svs.len(), 2);
    assert!(svs[0] > svs[1]);
    assert!(svs[1] > 0.0 * ampere);
    assert!((svs[0].in_unit(ampere) - svd.singular_values_si()[0]).abs() < 1e-15);
    assert!((svs[1].in_unit(ampere) - svd.singular_values_si()[1]).abs() < 1e-15);

    let expected_cond = svd.singular_values_si()[0] / svd.singular_values_si()[1];
    assert!((svd.condition_number() - expected_cond).abs() < 1e-12);
    assert!((report_svd.condition_number - expected_cond).abs() < 1e-12);
    assert!(report_qr.condition_number.is_finite() && report_qr.condition_number >= 1.0);
}

#[test]
fn underdetermined_minimum_norm_achieves_strictly_minimal_solution_norm() {
    use thaum_linalg::f64::*;

    // Orthogonal rows: r0 = [1, 1, 1] (norm^2 = 3), r1 = [1, -1, 0] (norm^2 = 2).
    // Nullspace is spanned by z = [1, 1, -2]^T.
    let currents = DynamicMatrix::from_rows(vec![
        vec![1.0 * ampere, 1.0 * ampere, 1.0 * ampere],
        vec![1.0 * ampere, -1.0 * ampere, 0.0 * ampere],
    ])
    .unwrap();
    let voltages = DynamicVector::from_vec(vec![6.0 * volt, 0.0 * volt]);
    let nullspace_vec = DynamicVector::from_vec(vec![1.0 * ohm, 1.0 * ohm, -2.0 * ohm]);
    let expected_min_norm = DynamicVector::from_vec(vec![2.0 * ohm, 2.0 * ohm, 2.0 * ohm]);

    let svd = DynamicSvd::compute(&currents).unwrap();
    let qr = DynamicQr::factor(&currents).unwrap();

    let (x_svd, report_svd) = svd.solve_min_norm(&voltages).unwrap();
    let (x_qr, report_qr) = qr.solve_least_squares(&voltages).unwrap();

    assert_eq!(report_svd.rank, 2);
    assert_eq!(report_qr.rank, 2);
    assert!(report_svd.residual_norm::<Voltage>() < 1e-12 * volt);
    assert!(report_qr.residual_norm::<Voltage>() < 1e-12 * volt);

    let ax_svd = currents.view().apply(x_svd.view()).unwrap();
    let ax_qr = currents.view().apply(x_qr.view()).unwrap();

    for i in 0..2 {
        assert!((ax_svd[i] - voltages[i]).abs() < 1e-12 * volt);
        assert!((ax_qr[i] - voltages[i]).abs() < 1e-12 * volt);
    }

    for j in 0..3 {
        assert!((x_svd[j] - expected_min_norm[j]).abs() < 1e-12 * ohm);
    }

    let svd_norm = x_svd.view().norm();
    let qr_norm = x_qr.view().norm();

    // Basic QR solution zeroes one free column, yielding a strictly larger norm than A^+ b.
    assert!(svd_norm < qr_norm);

    for alpha in [-2.0_f64, -0.5, 0.5, 3.0] {
        let mut feasible = x_svd.clone();
        feasible.axpy(alpha, &nullspace_vec).unwrap();

        let ax_feasible = currents.view().apply(feasible.view()).unwrap();

        for i in 0..2 {
            assert!((ax_feasible[i] - voltages[i]).abs() < 1e-12 * volt);
        }

        assert!(svd_norm < feasible.view().norm());
    }

    let svs = svd.singular_values();
    assert!((svs[0] - 3.0_f64.sqrt() * ampere).abs() < 1e-12 * ampere);
    assert!((svs[1] - 2.0_f64.sqrt() * ampere).abs() < 1e-12 * ampere);
    assert!((svd.condition_number() - (1.5_f64).sqrt()).abs() < 1e-12);
}

#[test]
fn rank_deficient_matrix_rank_condition_and_pseudoinverse() {
    use thaum_linalg::f64::*;

    // Rank-1 matrix A = [1, 2, 3]^T * [1, 2] with b = [10, 30, 0]^T.
    // Exact A^+ b = [1, 2]^T ohm, projection A x = [5, 10, 15]^T V, ||r||_2 = sqrt(650) V.
    let currents = DynamicMatrix::from_rows(vec![
        vec![1.0 * ampere, 2.0 * ampere],
        vec![2.0 * ampere, 4.0 * ampere],
        vec![3.0 * ampere, 6.0 * ampere],
    ])
    .unwrap();
    let voltages = DynamicVector::from_vec(vec![10.0 * volt, 30.0 * volt, 0.0 * volt]);

    let qr = DynamicQr::factor(&currents).unwrap();
    let svd = DynamicSvd::compute(&currents).unwrap();

    let (x_qr, report_qr) = qr.solve_least_squares(&voltages).unwrap();
    let (x_svd, report_svd) = svd.solve_min_norm(&voltages).unwrap();

    assert_eq!(qr.rank(qr.default_rcond()), 1);
    assert_eq!(svd.rank(svd.default_rcond()), 1);
    assert_eq!(report_qr.rank, 1);
    assert_eq!(report_svd.rank, 1);
    assert!(svd.condition_number().is_infinite());
    assert!(report_qr.condition_number.is_infinite());
    assert!(report_svd.condition_number.is_infinite());

    assert!((x_svd[0] - 1.0 * ohm).abs() < 1e-12 * ohm);
    assert!((x_svd[1] - 2.0 * ohm).abs() < 1e-12 * ohm);

    let expected_res = 650.0_f64.sqrt() * volt;
    assert!((report_qr.residual_norm::<Voltage>() - expected_res).abs() < 1e-12 * volt);
    assert!((report_svd.residual_norm::<Voltage>() - expected_res).abs() < 1e-12 * volt);
    assert!(x_svd.view().norm() < x_qr.view().norm());

    let res_qr = currents
        .view()
        .apply(x_qr.view())
        .unwrap()
        .try_sub(&voltages)
        .unwrap();
    let res_svd = currents
        .view()
        .apply(x_svd.view())
        .unwrap()
        .try_sub(&voltages)
        .unwrap();

    for j in 0..2 {
        let mut ne_qr = 0.0 * watt;
        let mut ne_svd = 0.0 * watt;

        for i in 0..3 {
            ne_qr += currents[(i, j)] * res_qr[i];
            ne_svd += currents[(i, j)] * res_svd[i];
        }

        assert!(ne_qr.abs() < 1e-12 * watt);
        assert!(ne_svd.abs() < 1e-12 * watt);
    }

    // Rank-deficient matrix with an explicit zero column: both QR and SVD match A^+ b.
    let zero_col = DynamicMatrix::from_rows(vec![
        vec![3.0 * ampere, 0.0 * ampere],
        vec![4.0 * ampere, 0.0 * ampere],
        vec![0.0 * ampere, 0.0 * ampere],
    ])
    .unwrap();
    let rhs_zero_col = DynamicVector::from_vec(vec![30.0 * volt, 40.0 * volt, 5.0 * volt]);

    let (x_zc_qr, rep_zc_qr) = zero_col.solve_least_squares(&rhs_zero_col).unwrap();
    let (x_zc_svd, rep_zc_svd) = zero_col.solve_min_norm(&rhs_zero_col).unwrap();

    assert_eq!(rep_zc_qr.rank, 1);
    assert_eq!(rep_zc_svd.rank, 1);
    assert!(rep_zc_qr.condition_number.is_infinite());
    assert!(rep_zc_svd.condition_number.is_infinite());
    assert!((x_zc_qr[0] - 10.0 * ohm).abs() < 1e-12 * ohm);
    assert!(x_zc_qr[1].abs() < 1e-12 * ohm);
    assert!((x_zc_svd[0] - 10.0 * ohm).abs() < 1e-12 * ohm);
    assert!(x_zc_svd[1].abs() < 1e-12 * ohm);
    assert!((rep_zc_qr.residual_norm::<Voltage>() - 5.0 * volt).abs() < 1e-12 * volt);
    assert!((rep_zc_svd.residual_norm::<Voltage>() - 5.0 * volt).abs() < 1e-12 * volt);

    // Explicit rcond cutoff truncates weak modes and preserves exact residual norms.
    let graded = DynamicMatrix::from_rows(vec![
        vec![10.0 * ampere, 0.0 * ampere],
        vec![0.0 * ampere, 1e-4 * ampere],
    ])
    .unwrap();
    let graded_rhs = DynamicVector::from_vec(vec![20.0 * volt, 3e-4 * volt]);

    let graded_qr = DynamicQr::factor(&graded).unwrap();
    let graded_svd = DynamicSvd::compute(&graded).unwrap();

    let (x_trunc_qr, rep_trunc_qr) = graded_qr
        .solve_least_squares_with_rcond(&graded_rhs, 1e-3)
        .unwrap();
    let (x_trunc_svd, rep_trunc_svd) = graded_svd
        .solve_min_norm_with_rcond(&graded_rhs, 1e-3)
        .unwrap();

    assert_eq!(rep_trunc_qr.rank, 1);
    assert_eq!(rep_trunc_svd.rank, 1);
    assert!(rep_trunc_qr.condition_number.is_infinite());
    assert!(rep_trunc_svd.condition_number.is_infinite());
    assert!((x_trunc_qr[0] - 2.0 * ohm).abs() < 1e-12 * ohm);
    assert!(x_trunc_qr[1].abs() < 1e-12 * ohm);
    assert!((x_trunc_svd[0] - 2.0 * ohm).abs() < 1e-12 * ohm);
    assert!(x_trunc_svd[1].abs() < 1e-12 * ohm);
    assert!((rep_trunc_qr.residual_norm::<Voltage>() - 3e-4 * volt).abs() < 1e-15 * volt);
    assert!((rep_trunc_svd.residual_norm::<Voltage>() - 3e-4 * volt).abs() < 1e-15 * volt);
}

#[test]
fn multi_rhs_solves_match_single_rhs_for_qr_and_svd() {
    use thaum_linalg::f64::*;

    let currents = DynamicMatrix::from_rows(vec![
        vec![1.0 * ampere, 0.0 * ampere],
        vec![1.0 * ampere, 1.0 * ampere],
        vec![1.0 * ampere, 2.0 * ampere],
        vec![1.0 * ampere, 3.0 * ampere],
    ])
    .unwrap();
    let rhs_matrix = DynamicMatrix::from_rows(vec![
        vec![13.5 * volt, 4.0 * volt, 0.0 * volt],
        vec![15.75 * volt, 7.0 * volt, 0.0 * volt],
        vec![20.0 * volt, 10.0 * volt, 0.0 * volt],
        vec![26.25 * volt, 13.0 * volt, 0.0 * volt],
    ])
    .unwrap();

    let qr = DynamicQr::factor(&currents).unwrap();
    let svd = DynamicSvd::compute(&currents).unwrap();

    let (x_qr_multi, rank_qr) = qr
        .solve_least_squares_multi(&rhs_matrix, qr.default_rcond())
        .unwrap();
    let (x_svd_multi, rank_svd) = svd
        .solve_min_norm_multi(&rhs_matrix, svd.default_rcond())
        .unwrap();

    assert_eq!(rank_qr, 2);
    assert_eq!(rank_svd, 2);
    assert_eq!(x_qr_multi.shape(), (2, 3));
    assert_eq!(x_svd_multi.shape(), (2, 3));

    for col in 0..3 {
        let rhs_col = rhs_matrix.view().column(col).unwrap().to_owned();
        let (x_qr_single, _) = qr.solve_least_squares(&rhs_col).unwrap();
        let (x_svd_single, _) = svd.solve_min_norm(&rhs_col).unwrap();

        for row in 0..2 {
            assert!((x_qr_multi[(row, col)] - x_qr_single[row]).abs() < 1e-12 * ohm);
            assert!((x_svd_multi[(row, col)] - x_svd_single[row]).abs() < 1e-12 * ohm);
            assert!((x_qr_multi[(row, col)] - x_svd_multi[(row, col)]).abs() < 1e-12 * ohm);
        }
    }

    // Underdetermined multi-RHS via SVD satisfies A * X == B.
    let wide = DynamicMatrix::from_rows(vec![
        vec![1.0 * ampere, 1.0 * ampere, 1.0 * ampere],
        vec![1.0 * ampere, -1.0 * ampere, 0.0 * ampere],
    ])
    .unwrap();
    let wide_rhs = DynamicMatrix::from_rows(vec![
        vec![6.0 * volt, 9.0 * volt],
        vec![0.0 * volt, 4.0 * volt],
    ])
    .unwrap();

    let wide_svd = DynamicSvd::compute(&wide).unwrap();
    let (wide_sol, wide_rank) = wide_svd
        .solve_min_norm_multi(&wide_rhs, wide_svd.default_rcond())
        .unwrap();
    let reconstructed = wide.view().matmul(wide_sol.view()).unwrap();

    assert_eq!(wide_rank, 2);
    assert_eq!(wide_sol.shape(), (3, 2));

    for col in 0..2 {
        for row in 0..2 {
            assert!((reconstructed[(row, col)] - wide_rhs[(row, col)]).abs() < 1e-12 * volt);
        }
    }
}

#[test]
fn f32_precision_least_squares_and_min_norm() {
    use thaum_linalg::f32::*;

    let currents = DynamicMatrix::from_rows(vec![
        vec![1.0 * ampere, 0.0 * ampere],
        vec![1.0 * ampere, 1.0 * ampere],
        vec![1.0 * ampere, 2.0 * ampere],
        vec![1.0 * ampere, 3.0 * ampere],
    ])
    .unwrap();
    let voltages =
        DynamicVector::from_vec(vec![13.5 * volt, 15.75 * volt, 20.0 * volt, 26.25 * volt]);

    let qr = DynamicQr::factor(&currents).unwrap();
    let svd = DynamicSvd::compute(&currents).unwrap();

    let (r_qr, rep_qr) = qr.solve_least_squares(&voltages).unwrap();
    let (r_svd, rep_svd) = svd.solve_min_norm(&voltages).unwrap();

    assert_eq!(rep_qr.rank, 2);
    assert_eq!(rep_svd.rank, 2);
    assert!((r_qr[0] - 12.5 * ohm).abs() < 1e-5 * ohm);
    assert!((r_qr[1] - 4.25 * ohm).abs() < 1e-5 * ohm);
    assert!((r_svd[0] - 12.5 * ohm).abs() < 1e-5 * ohm);
    assert!((r_svd[1] - 4.25 * ohm).abs() < 1e-5 * ohm);
    assert!((rep_qr.residual_norm::<Voltage>() - 2.0 * volt).abs() < 1e-5 * volt);
    assert!((rep_svd.residual_norm::<Voltage>() - 2.0 * volt).abs() < 1e-5 * volt);

    let wide = DynamicMatrix::from_rows(vec![vec![3.0 * ampere, 4.0 * ampere]]).unwrap();
    let wide_v = DynamicVector::from_vec(vec![25.0 * volt]);

    let wide_svd = DynamicSvd::compute(&wide).unwrap();
    let (x_wide, rep_wide) = wide_svd.solve_min_norm(&wide_v).unwrap();

    assert_eq!(rep_wide.rank, 1);
    assert!((wide_svd.singular_values()[0] - 5.0 * ampere).abs() < 1e-5 * ampere);
    assert!((x_wide[0] - 3.0 * ohm).abs() < 1e-5 * ohm);
    assert!((x_wide[1] - 4.0 * ohm).abs() < 1e-5 * ohm);
}

#[test]
fn complex_f64_impedance_regression() {
    use thaum_linalg::f64::*;

    // Columns satisfy A^H A = 4 I, so singular values are [2, 2] A and condition_number == 1.
    let currents = DynamicMatrix::from_rows(vec![
        vec![
            Complex::new(1.0 * ampere, 0.0 * ampere),
            Complex::new(0.0 * ampere, 1.0 * ampere),
        ],
        vec![
            Complex::new(1.0 * ampere, 0.0 * ampere),
            Complex::new(1.0 * ampere, 0.0 * ampere),
        ],
        vec![
            Complex::new(1.0 * ampere, 0.0 * ampere),
            Complex::new(0.0 * ampere, -1.0 * ampere),
        ],
        vec![
            Complex::new(1.0 * ampere, 0.0 * ampere),
            Complex::new(-1.0 * ampere, 0.0 * ampere),
        ],
    ])
    .unwrap();
    let true_impedances = DynamicVector::from_vec(vec![
        Complex::new(50.0 * ohm, 25.0 * ohm),
        Complex::new(10.0 * ohm, -15.0 * ohm),
    ]);
    let orthogonal_noise = DynamicVector::from_vec(vec![
        Complex::new(1.0 * volt, 0.0 * volt),
        Complex::new(-1.0 * volt, 0.0 * volt),
        Complex::new(1.0 * volt, 0.0 * volt),
        Complex::new(-1.0 * volt, 0.0 * volt),
    ]);
    let voltages = currents
        .view()
        .apply(true_impedances.view())
        .unwrap()
        .try_add(&orthogonal_noise)
        .unwrap();

    let qr = currents.factor_qr().unwrap();
    let svd = currents.factor_svd().unwrap();

    let (z_qr, report_qr): (DynamicVector<Impedance>, _) =
        qr.solve_least_squares(&voltages).unwrap();
    let (z_svd, report_svd): (DynamicVector<Impedance>, _) = svd.solve_min_norm(&voltages).unwrap();

    assert_eq!(report_qr.rank, 2);
    assert_eq!(report_svd.rank, 2);
    assert!((svd.singular_values_si()[0] - 2.0).abs() < 1e-12);
    assert!((svd.singular_values_si()[1] - 2.0).abs() < 1e-12);
    assert!((svd.condition_number() - 1.0).abs() < 1e-12);
    assert!((report_svd.condition_number - 1.0).abs() < 1e-12);
    assert!((report_qr.condition_number - 1.0).abs() < 1e-12);

    for j in 0..2 {
        assert!((z_qr[j] - true_impedances[j]).magnitude() < 1e-12 * ohm);
        assert!((z_svd[j] - true_impedances[j]).magnitude() < 1e-12 * ohm);
        assert!((z_qr[j] - z_svd[j]).magnitude() < 1e-12 * ohm);
    }

    assert!((report_qr.residual_norm::<Voltage>() - 2.0 * volt).abs() < 1e-12 * volt);
    assert!((report_svd.residual_norm::<Voltage>() - 2.0 * volt).abs() < 1e-12 * volt);

    let fitted = currents.view().apply(z_svd.view()).unwrap();
    let residual = fitted.try_sub(&voltages).unwrap();

    assert!((residual.view().complex_norm() - 2.0 * volt).abs() < 1e-12 * volt);

    // Verify Hermitian normal equations A^H (A z - v) = 0.
    for j in 0..2 {
        let mut normal_eq = Complex::new(0.0 * watt, 0.0 * watt);

        for i in 0..4 {
            normal_eq += currents[(i, j)].conj() * residual[i];
        }

        assert!(normal_eq.magnitude() < 1e-12 * watt);
    }

    // Complex multi-RHS solve matches single-RHS.
    let rhs_multi = DynamicMatrix::from_rows(vec![
        vec![voltages[0], Complex::new(0.0 * volt, 0.0 * volt)],
        vec![voltages[1], Complex::new(0.0 * volt, 0.0 * volt)],
        vec![voltages[2], Complex::new(0.0 * volt, 0.0 * volt)],
        vec![voltages[3], Complex::new(0.0 * volt, 0.0 * volt)],
    ])
    .unwrap();

    let (z_multi_qr, rank_qr) = qr
        .solve_least_squares_multi(&rhs_multi, qr.default_rcond())
        .unwrap();
    let (z_multi_svd, rank_svd) = svd
        .solve_min_norm_multi(&rhs_multi, svd.default_rcond())
        .unwrap();

    assert_eq!(rank_qr, 2);
    assert_eq!(rank_svd, 2);

    for row in 0..2 {
        assert!((z_multi_qr[(row, 0)] - z_qr[row]).magnitude() < 1e-12 * ohm);
        assert!((z_multi_svd[(row, 0)] - z_svd[row]).magnitude() < 1e-12 * ohm);
        assert!(z_multi_qr[(row, 1)].magnitude() < 1e-12 * ohm);
        assert!(z_multi_svd[(row, 1)].magnitude() < 1e-12 * ohm);
    }
}

#[test]
fn dimension_mismatch_non_finite_and_empty_zero_matrix_handling() {
    use thaum_linalg::f64::*;

    // Dimension mismatches on single-RHS and multi-RHS solves.
    let currents = DynamicMatrix::from_rows(vec![
        vec![1.0 * ampere, 0.0 * ampere],
        vec![0.0 * ampere, 2.0 * ampere],
        vec![1.0 * ampere, 1.0 * ampere],
    ])
    .unwrap();
    let qr = DynamicQr::factor(&currents).unwrap();
    let svd = DynamicSvd::compute(&currents).unwrap();

    let bad_vec = DynamicVector::from_vec(vec![1.0 * volt, 2.0 * volt]);
    assert!(matches!(
        qr.solve_least_squares(&bad_vec),
        Err(SolveError::DimensionMismatch {
            operand: "rhs",
            expected: (3, 1),
            actual: (2, 1),
        })
    ));
    assert!(matches!(
        svd.solve_min_norm(&bad_vec),
        Err(SolveError::DimensionMismatch {
            operand: "rhs",
            expected: (3, 1),
            actual: (2, 1),
        })
    ));

    let bad_mat = DynamicMatrix::from_rows(vec![
        vec![1.0 * volt, 2.0 * volt],
        vec![3.0 * volt, 4.0 * volt],
    ])
    .unwrap();
    assert!(matches!(
        qr.solve_least_squares_multi(&bad_mat, qr.default_rcond()),
        Err(SolveError::DimensionMismatch {
            operand: "rhs",
            expected: (3, 2),
            actual: (2, 2),
        })
    ));
    assert!(matches!(
        svd.solve_min_norm_multi(&bad_mat, svd.default_rcond()),
        Err(SolveError::DimensionMismatch {
            operand: "rhs",
            expected: (3, 2),
            actual: (2, 2),
        })
    ));

    // Invalid rcond and non-finite inputs return backend errors.
    let good_vec = DynamicVector::from_vec(vec![1.0 * volt, 2.0 * volt, 3.0 * volt]);
    for bad_rcond in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            qr.solve_least_squares_with_rcond(&good_vec, bad_rcond),
            Err(SolveError::Backend(_))
        ));
        assert!(matches!(
            svd.solve_min_norm_with_rcond(&good_vec, bad_rcond),
            Err(SolveError::Backend(_))
        ));
    }

    let nan_mat = DynamicMatrix::from_rows(vec![vec![f64::NAN * ampere]]).unwrap();
    assert!(matches!(
        DynamicQr::factor(&nan_mat),
        Err(SolveError::Backend(_))
    ));
    assert!(matches!(
        DynamicSvd::compute(&nan_mat),
        Err(SolveError::Backend(_))
    ));

    let nan_rhs = DynamicVector::from_vec(vec![f64::NAN * volt, 1.0 * volt, 2.0 * volt]);
    assert!(matches!(
        qr.solve_least_squares(&nan_rhs),
        Err(SolveError::Backend(_))
    ));
    assert!(matches!(
        svd.solve_min_norm(&nan_rhs),
        Err(SolveError::Backend(_))
    ));

    // Zero 3 × 2 matrix: rank == 0, condition_number == +inf, relative_residual == 0 for zero RHS.
    let zero_mat = DynamicMatrix::<Current>::try_zeros(3, 2).unwrap();
    let rhs_nonzero = DynamicVector::from_vec(vec![3.0 * volt, 4.0 * volt, 0.0 * volt]);
    let rhs_zero = DynamicVector::<Voltage>::try_zeros(3).unwrap();

    let zero_qr = DynamicQr::factor(&zero_mat).unwrap();
    let zero_svd = DynamicSvd::compute(&zero_mat).unwrap();

    assert_eq!(zero_qr.rank(zero_qr.default_rcond()), 0);
    assert_eq!(zero_svd.rank(zero_svd.default_rcond()), 0);
    assert!(zero_svd.condition_number().is_infinite());

    let (x_z_qr, rep_z_qr) = zero_qr.solve_least_squares(&rhs_nonzero).unwrap();
    let (x_z_svd, rep_z_svd) = zero_svd.solve_min_norm(&rhs_nonzero).unwrap();

    assert_eq!(x_z_qr.as_slice(), &[0.0 * ohm, 0.0 * ohm]);
    assert_eq!(x_z_svd.as_slice(), &[0.0 * ohm, 0.0 * ohm]);
    assert_eq!(rep_z_qr.rank, 0);
    assert_eq!(rep_z_svd.rank, 0);
    assert!(rep_z_qr.condition_number.is_infinite());
    assert!(rep_z_svd.condition_number.is_infinite());
    assert!((rep_z_qr.residual_norm::<Voltage>() - 5.0 * volt).abs() < 1e-12 * volt);
    assert!((rep_z_svd.residual_norm::<Voltage>() - 5.0 * volt).abs() < 1e-12 * volt);
    assert!((rep_z_qr.relative_residual - 1.0).abs() < 1e-12);
    assert!((rep_z_svd.relative_residual - 1.0).abs() < 1e-12);

    let (_, rep_zz_qr) = zero_qr.solve_least_squares(&rhs_zero).unwrap();
    let (_, rep_zz_svd) = zero_svd.solve_min_norm(&rhs_zero).unwrap();

    assert_eq!(rep_zz_qr.residual_norm_si, 0.0);
    assert_eq!(rep_zz_qr.relative_residual, 0.0);
    assert_eq!(rep_zz_svd.residual_norm_si, 0.0);
    assert_eq!(rep_zz_svd.relative_residual, 0.0);

    // Empty matrices: 0 × 0, 3 × 0, and 0 × 3 all report condition_number == 0.
    let empty_00 = DynamicMatrix::<Current>::try_zeros(0, 0).unwrap();
    let empty_rhs = DynamicVector::<Voltage>::try_zeros(0).unwrap();

    let (x_00_qr, rep_00_qr) = empty_00.solve_least_squares(&empty_rhs).unwrap();
    let (x_00_svd, rep_00_svd) = empty_00.solve_min_norm(&empty_rhs).unwrap();

    assert!(x_00_qr.is_empty());
    assert!(x_00_svd.is_empty());
    assert_eq!(rep_00_qr.rank, 0);
    assert_eq!(rep_00_svd.rank, 0);
    assert_eq!(rep_00_qr.condition_number, 0.0);
    assert_eq!(rep_00_svd.condition_number, 0.0);
    assert_eq!(rep_00_qr.residual_norm_si, 0.0);
    assert_eq!(rep_00_svd.residual_norm_si, 0.0);
    assert_eq!(rep_00_qr.relative_residual, 0.0);
    assert_eq!(rep_00_svd.relative_residual, 0.0);

    let empty_30 = DynamicMatrix::<Current>::try_zeros(3, 0).unwrap();
    let svd_30 = DynamicSvd::compute(&empty_30).unwrap();
    let (x_30_qr, rep_30_qr) = empty_30.solve_least_squares(&rhs_nonzero).unwrap();
    let (x_30_svd, rep_30_svd) = svd_30.solve_min_norm(&rhs_nonzero).unwrap();

    assert!(x_30_qr.is_empty());
    assert!(x_30_svd.is_empty());
    assert!(svd_30.singular_values().is_empty());
    assert_eq!(svd_30.condition_number(), 0.0);
    assert_eq!(rep_30_qr.condition_number, 0.0);
    assert_eq!(rep_30_svd.condition_number, 0.0);
    assert!((rep_30_qr.residual_norm::<Voltage>() - 5.0 * volt).abs() < 1e-12 * volt);
    assert!((rep_30_svd.residual_norm::<Voltage>() - 5.0 * volt).abs() < 1e-12 * volt);
    assert!((rep_30_qr.relative_residual - 1.0).abs() < 1e-12);
    assert!((rep_30_svd.relative_residual - 1.0).abs() < 1e-12);

    let empty_03 = DynamicMatrix::<Current>::try_zeros(0, 3).unwrap();
    let (x_03_qr, rep_03_qr) = empty_03.solve_least_squares(&empty_rhs).unwrap();
    let (x_03_svd, rep_03_svd) = empty_03.solve_min_norm(&empty_rhs).unwrap();

    assert_eq!(x_03_qr.as_slice(), &[0.0 * ohm, 0.0 * ohm, 0.0 * ohm]);
    assert_eq!(x_03_svd.as_slice(), &[0.0 * ohm, 0.0 * ohm, 0.0 * ohm]);
    assert_eq!(rep_03_qr.condition_number, 0.0);
    assert_eq!(rep_03_svd.condition_number, 0.0);

    // Strided MatrixView and SharedVector inputs work transparently.
    let shared_parent = DynamicMatrix::from_rows(vec![
        vec![99.0 * ampere, 1.0 * ampere, 0.0 * ampere],
        vec![99.0 * ampere, 1.0 * ampere, 1.0 * ampere],
        vec![99.0 * ampere, 1.0 * ampere, 2.0 * ampere],
    ])
    .unwrap()
    .into_shared();
    let sub = shared_parent.submatrix(0..3, 1..3).unwrap();
    let shared_rhs =
        DynamicVector::from_vec(vec![5.0 * volt, 8.0 * volt, 11.0 * volt]).into_shared();

    let (x_view_qr, _) = sub
        .view()
        .factor_qr()
        .unwrap()
        .solve_least_squares(&shared_rhs)
        .unwrap();
    let (x_view_svd, _) = sub
        .view()
        .factor_svd()
        .unwrap()
        .solve_min_norm(&shared_rhs)
        .unwrap();
    let (x_view_ext_qr, _) = sub.view().solve_least_squares(&shared_rhs).unwrap();
    let (x_view_ext_svd, _) = sub.view().solve_min_norm(&shared_rhs).unwrap();

    assert!((x_view_qr[0] - 5.0 * ohm).abs() < 1e-12 * ohm);
    assert!((x_view_qr[1] - 3.0 * ohm).abs() < 1e-12 * ohm);
    assert!((x_view_svd[0] - 5.0 * ohm).abs() < 1e-12 * ohm);
    assert!((x_view_svd[1] - 3.0 * ohm).abs() < 1e-12 * ohm);
    assert!((x_view_ext_qr[0] - 5.0 * ohm).abs() < 1e-12 * ohm);
    assert!((x_view_ext_svd[1] - 3.0 * ohm).abs() < 1e-12 * ohm);
}
