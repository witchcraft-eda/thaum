//! Integration tests for gum supplements.

use std::f64::consts::SQRT_2;

use thaum::f64::*;
use thaum_uncertainty::{
    AdaptiveConfig, AdaptiveMonteCarloReport, ExecutionMode, McDistribution, McInputSet,
    MonteCarloConfig, MonteCarloReport, MultivariateMcReport, SamplingStrategy, UncertaintyError,
    UncertaintyModel, adaptive_monte_carlo, monte_carlo, multivariate_monte_carlo,
};

fn assert_near(actual: f64, expected: f64, abs_tol: f64, label: &str) {
    let err = (actual - expected).abs();

    assert!(
        err <= abs_tol,
        "{label}: actual={actual:.8}, expected={expected:.8}, err={err:.3e}, tol={abs_tol:.3e}"
    );
}

// --- 1. JCGM 101 §9.2.2: Normal Additive Model ---

#[test]
fn jcgm_101_9_2_2_normal_additive_model() {
    let mut inputs = McInputSet::new();

    for i in 1..=4 {
        inputs
            .add_normal(format!("X{i}"), 0.0_f64, 1.0_f64)
            .unwrap();
    }

    assert_eq!(inputs.dim(), 4);
    assert!(!inputs.is_empty());
    assert_eq!(inputs.labels(), &["X1", "X2", "X3", "X4"]);

    let config = MonteCarloConfig::new(65_536).with_confidence(0.95);
    let report: MonteCarloReport<f64> =
        monte_carlo(&inputs, &config, |x| x[0] + x[1] + x[2] + x[3]).unwrap();

    // Exact: Y ~ N(0, 4) => mean = 0, u(y) = 2, 95% interval = [-3.9199, 3.9199].
    assert_eq!(report.trials, 65_536);
    assert_eq!(report.confidence, 0.95);
    assert_near(report.mean, 0.0, 0.015, "normal additive mean");
    assert_near(report.std_uncertainty, 2.0, 0.015, "normal additive u(y)");
    assert_near(report.median, 0.0, 0.02, "normal additive median");
    assert_near(
        report.symmetric_interval.0,
        -3.919_928,
        0.03,
        "normal additive sym low",
    );
    assert_near(
        report.symmetric_interval.1,
        3.919_928,
        0.03,
        "normal additive sym high",
    );
    assert_near(
        report.shortest_interval.0,
        -3.919_928,
        0.06,
        "normal additive short low",
    );
    assert_near(
        report.shortest_interval.1,
        3.919_928,
        0.06,
        "normal additive short high",
    );
    assert_near(
        report.shortest_width(),
        2.0 * 3.919_928,
        0.03,
        "normal additive short width",
    );
    assert!(report.shortest_width() <= report.symmetric_width() + 1.0e-12);
}

// --- 2. JCGM 101 §9.2.3: Rectangular Convolutions & Trapezoidal Distributions ---

#[test]
fn jcgm_101_9_2_3_rectangular_convolutions_and_trapezoidal() {
    let config = MonteCarloConfig::new(65_536).with_confidence(0.95);

    // Case A: Sum of two identical R(-1, 1) -> exact symmetric triangular on [-2, 2].
    // Exact: u = sqrt(2/3), 95% bounds = ±2 * (1 - sqrt(0.05)) ≈ ±1.5527864.
    let mut two_rect = McInputSet::new();
    two_rect
        .add_rectangular_bounds("X1", -1.0_f64, 1.0_f64)
        .unwrap();
    two_rect.add_rectangular("X2", 0.0_f64, 1.0_f64).unwrap();

    let tri_report: MonteCarloReport<f64> =
        monte_carlo(&two_rect, &config, |x| x[0] + x[1]).unwrap();
    let expected_tri_u = (2.0_f64 / 3.0).sqrt();
    let expected_tri_95 = 2.0 * (1.0 - 0.05_f64.sqrt());

    assert_near(tri_report.mean, 0.0, 0.005, "2x rect mean");
    assert_near(
        tri_report.std_uncertainty,
        expected_tri_u,
        0.005,
        "2x rect std",
    );
    assert_near(
        tri_report.symmetric_interval.0,
        -expected_tri_95,
        0.015,
        "2x rect sym low",
    );
    assert_near(
        tri_report.symmetric_interval.1,
        expected_tri_95,
        0.015,
        "2x rect sym high",
    );

    // Case B: JCGM 101 §9.2.3 trapezoidal convolution:
    // X1 ~ R(-1, 1) plus X2, X3, X4 ~ R(-0.1, 0.1).
    // Exact: u = sqrt(1.03 / 3) ≈ 0.5859465, 95% bounds = ±0.9824085.
    let mut trap_conv = McInputSet::new();
    trap_conv.add_rectangular("X1", 0.0_f64, 1.0_f64).unwrap();
    trap_conv.add_rectangular("X2", 0.0_f64, 0.1_f64).unwrap();
    trap_conv.add_rectangular("X3", 0.0_f64, 0.1_f64).unwrap();
    trap_conv.add_rectangular("X4", 0.0_f64, 0.1_f64).unwrap();

    let conv_report: MonteCarloReport<f64> =
        monte_carlo(&trap_conv, &config, |x| x[0] + x[1] + x[2] + x[3]).unwrap();
    let expected_conv_u = (1.03_f64 / 3.0).sqrt();
    let expected_conv_95 = 0.982_408_5;

    assert_near(conv_report.mean, 0.0, 0.005, "JCGM 9.2.3 mean");
    assert_near(
        conv_report.std_uncertainty,
        expected_conv_u,
        0.005,
        "JCGM 9.2.3 u(y)",
    );
    assert_near(
        conv_report.symmetric_interval.0,
        -expected_conv_95,
        0.01,
        "JCGM 9.2.3 sym low",
    );
    assert_near(
        conv_report.symmetric_interval.1,
        expected_conv_95,
        0.01,
        "JCGM 9.2.3 sym high",
    );

    // Case C: Direct JCGM 101 §6.4.3 trapezoidal distribution with beta = 0.5, half-width = 2.0.
    // Exact: u = h * sqrt((1 + beta^2) / 6) = sqrt(5/6), 95% bound = 2 - 4 * sqrt(0.5 * 0.025 * 0.75).
    let mut direct_trap = McInputSet::new();
    direct_trap
        .add_trapezoidal("T", 0.0_f64, 2.0_f64, 0.5)
        .unwrap();

    let trap_report: MonteCarloReport<f64> = monte_carlo(&direct_trap, &config, |x| x[0]).unwrap();
    let expected_trap_u = (5.0_f64 / 6.0).sqrt();
    let expected_trap_95 = 2.0 - 4.0 * (0.5 * 0.025 * 0.75_f64).sqrt();

    assert_near(trap_report.mean, 0.0, 0.005, "direct trap mean");
    assert_near(
        trap_report.std_uncertainty,
        expected_trap_u,
        0.005,
        "direct trap u(y)",
    );
    assert_near(
        trap_report.symmetric_interval.1,
        expected_trap_95,
        0.01,
        "direct trap 95% upper",
    );
}

// --- 3. JCGM 101 §9.3: Mass Calibration (Typed Mass & MassDensity Inputs) ---

#[test]
fn jcgm_101_9_3_mass_calibration_table_6_and_student_t() {
    let config = MonteCarloConfig::new(65_536).with_confidence(0.95);

    // Official JCGM 101:2008 §9.3 Table 5/6 100 g mass calibration with nonlinear buoyancy.
    // Model: dm = (m_R - m_nom) + dm_R + (m_R + dm_R) * (rho_a - rho_0) * (1/rho_W - 1/rho_R).
    let mut cal_inputs = McInputSet::new();
    cal_inputs
        .add_normal("m_R", 100.0 * gram, 0.050 * milligram)
        .unwrap();
    cal_inputs
        .add_normal("dm_R", 1.234 * milligram, 0.020 * milligram)
        .unwrap();
    cal_inputs
        .add_rectangular(
            "rho_a",
            1.20 * kilogram_per_cubic_meter,
            0.10 * kilogram_per_cubic_meter,
        )
        .unwrap();
    cal_inputs
        .add_rectangular(
            "rho_W",
            8000.0 * kilogram_per_cubic_meter,
            1000.0 * kilogram_per_cubic_meter,
        )
        .unwrap();
    cal_inputs
        .add_rectangular(
            "rho_R",
            8000.0 * kilogram_per_cubic_meter,
            50.0 * kilogram_per_cubic_meter,
        )
        .unwrap();

    let report: MonteCarloReport<Mass> = monte_carlo(&cal_inputs, &config, |x| {
        let m_r = x[0];
        let dm_r = x[1];
        let rho_a = x[2];
        let rho_w = x[3];
        let rho_r = x[4];
        let rho_0 = 1.2_f64;
        let m_nom = 0.1_f64;

        (m_r - m_nom) + dm_r + (m_r + dm_r) * (rho_a - rho_0) * (1.0 / rho_w - 1.0 / rho_r)
    })
    .unwrap();

    // JCGM 101 Table 6 MCM reference: mean = 1.234 mg, u(dm) = 0.0755 mg (~0.075 mg),
    // 95% interval ≈ [1.084, 1.384] mg (linearized GUM underestimates u as 0.054 mg).
    let mean_mg = report.mean.in_unit(milligram);
    let u_mg = report.std_uncertainty.in_unit(milligram);
    let low_mg = report.symmetric_interval.0.in_unit(milligram);
    let high_mg = report.symmetric_interval.1.in_unit(milligram);

    assert_near(mean_mg, 1.234, 0.005, "JCGM 9.3 mean [mg]");
    assert_near(u_mg, 0.0755, 0.002, "JCGM 9.3 u(dm) [mg]");
    assert!(
        u_mg > 0.070,
        "MCM must capture nonlinear buoyancy term missed by GUM"
    );
    assert_near(low_mg, 1.084, 0.012, "JCGM 9.3 95% low [mg]");
    assert_near(high_mg, 1.384, 0.012, "JCGM 9.3 95% high [mg]");

    // Typed Mass calibration combining normal reference mass, Student-t weighing difference
    // (dof = 5), and rectangular buoyancy/drift allowance.
    let mut mixed_mass = McInputSet::new();
    mixed_mass
        .add_normal("m_ref", 100.0 * gram, 0.050 * milligram)
        .unwrap();
    mixed_mass
        .add_student_t("dm_weigh", 1.200 * milligram, 0.030 * milligram, 5.0)
        .unwrap();
    mixed_mass
        .add_rectangular("dm_drift", 0.0 * milligram, 0.040 * milligram)
        .unwrap();

    let mixed_report: MonteCarloReport<Mass> =
        monte_carlo(&mixed_mass, &config, |x| (x[0] - 0.1) + x[1] + x[2]).unwrap();

    // Exact variance = 0.050^2 + 0.030^2 * (5 / 3) + 0.040^2 / 3 = 0.00453333 mg^2 => u = 0.06733 mg.
    let expected_mixed_u =
        (0.050_f64.powi(2) + 0.030_f64.powi(2) * (5.0 / 3.0) + 0.040_f64.powi(2) / 3.0).sqrt();

    assert_near(
        mixed_report.mean.in_unit(milligram),
        1.200,
        0.005,
        "mixed mass mean [mg]",
    );
    assert_near(
        mixed_report.std_uncertainty.in_unit(milligram),
        expected_mixed_u,
        0.003,
        "mixed mass u [mg]",
    );
    assert!(mixed_report.symmetric_width().in_unit(milligram) > 0.25);
}

// --- 4. Nonlinear Asymmetric Model (Chi-Squared_1) & Adaptive JCGM 101 §7.9 ---

#[test]
fn nonlinear_asymmetric_chi_squared_and_adaptive_convergence() {
    let mut inputs = McInputSet::new();
    inputs.add_normal("X", 0.0_f64, 1.0_f64).unwrap();

    // Y = X^2 ~ chi^2_1:
    // Exact mean = 1.0, std = sqrt(2), median = 0.45494,
    // 95% symmetric = [0.000982, 5.02389], 95% shortest = [0.0, 3.84146].
    let config = MonteCarloConfig::new(65_536).with_confidence(0.95);
    let report: MonteCarloReport<f64> = monte_carlo(&inputs, &config, |x| x[0] * x[0]).unwrap();

    assert_near(report.mean, 1.0, 0.015, "chi2_1 mean");
    assert_near(report.std_uncertainty, SQRT_2, 0.025, "chi2_1 std");
    assert_near(report.median, 0.454_936, 0.015, "chi2_1 median");
    assert_near(
        report.symmetric_interval.0,
        0.000_982,
        0.01,
        "chi2_1 sym low",
    );
    assert_near(
        report.symmetric_interval.1,
        5.023_886,
        0.08,
        "chi2_1 sym high",
    );
    assert_near(report.shortest_interval.0, 0.0, 0.01, "chi2_1 short low");
    assert_near(
        report.shortest_interval.1,
        3.841_459,
        0.06,
        "chi2_1 short high",
    );
    assert!(
        report.symmetric_width() - report.shortest_width() > 1.0,
        "shortest interval ({}) must be substantially narrower than symmetric ({})",
        report.shortest_width(),
        report.symmetric_width()
    );

    // Adaptive JCGM 101 §7.9 with 2 significant digits on the same nonlinear model.
    let adaptive_cfg = AdaptiveConfig::new(2)
        .with_batch_size(8_192)
        .with_max_batches(50)
        .with_confidence(0.95);
    let adaptive: AdaptiveMonteCarloReport<f64> =
        adaptive_monte_carlo(&inputs, &adaptive_cfg, |x| x[0] * x[0]).unwrap();

    assert!(adaptive.converged, "adaptive Monte Carlo should converge");
    assert!(adaptive.batches >= 2);
    assert_eq!(adaptive.report.trials, adaptive.batches * 8_192);
    assert_near(adaptive.numerical_tolerance_si, 0.05, 1.0e-12, "JCGM delta");
    assert!(adaptive.max_twice_std_err_si < adaptive.numerical_tolerance_si);
    assert_near(adaptive.report.mean, 1.0, 0.05, "adaptive chi2_1 mean");
    assert_near(
        adaptive.report.std_uncertainty,
        SQRT_2,
        0.05,
        "adaptive chi2_1 std",
    );
}

// --- 5. JCGM 102 §9.2: Multivariate Nonlinear Impedance with Correlated Inputs ---

#[test]
fn jcgm_102_9_2_multivariate_correlated_impedance_coverage_regions() {
    let mu_z = 250.0_f64;
    let sigma_z = 2.5_f64;
    let mu_phi = 1.0_f64;
    let sigma_phi = 0.02_f64;
    let rho = 0.6_f64;
    let cov_z_phi = rho * sigma_z * sigma_phi;
    let cov_in = [
        [sigma_z * sigma_z, cov_z_phi],
        [cov_z_phi, sigma_phi * sigma_phi],
    ];

    let mut inputs = McInputSet::new();
    let indices = inputs
        .add_correlated_normal(["Z", "phi"], &[mu_z, mu_phi], cov_in)
        .unwrap();
    assert_eq!(indices, vec![0, 1]);

    let config = MonteCarloConfig::new(65_536).with_confidence(0.95);
    let report: MultivariateMcReport = multivariate_monte_carlo(&inputs, 2, &config, |x, y| {
        let (s, c) = x[1].sin_cos();
        y[0] = x[0] * c; // R = Z cos(phi)
        y[1] = x[0] * s; // X = Z sin(phi)
    })
    .unwrap();

    // Cross-check against first-order GUM UncertaintyModel C_out = J C_in J^T.
    let mut gum = UncertaintyModel::new();
    let (z_u, phi_u) = gum
        .correlated_pair(
            "Z",
            mu_z * ohm,
            sigma_z * ohm,
            "phi",
            mu_phi * radian,
            sigma_phi * radian,
            rho,
        )
        .unwrap();
    let (sin_p, cos_p) = phi_u.sin_cos();
    let r_u = &z_u * &cos_p;
    let x_u = &z_u * &sin_p;

    let gum_u_r = r_u.standard_uncertainty(&gum).in_unit(ohm);
    let gum_u_x = x_u.standard_uncertainty(&gum).in_unit(ohm);
    let gum_corr_rx = r_u.correlation(&gum, &x_u).unwrap();

    assert_eq!(report.dim, 2);
    assert_eq!(report.trials, 65_536);
    assert_eq!(report.confidence, 0.95);
    assert_near(report.mean_si[0], mu_z * mu_phi.cos(), 0.15, "R mean");
    assert_near(report.mean_si[1], mu_z * mu_phi.sin(), 0.15, "X mean");
    assert_near(report.std_uncertainties_si[0], gum_u_r, 0.05, "u(R)");
    assert_near(report.std_uncertainties_si[1], gum_u_x, 0.05, "u(X)");
    assert_near(report.correlation[1], gum_corr_rx, 0.015, "r(R, X)");
    assert_near(
        report.correlation[2],
        report.correlation[1],
        1.0e-15,
        "corr symmetry",
    );

    // Verify C_y * C_y^{-1} == I_2 to machine precision.
    let c = &report.ellipsoidal.covariance_si;
    let c_inv = &report.ellipsoidal.inverse_covariance_si;

    for i in 0..2 {
        for j in 0..2 {
            let dot = c[i * 2] * c_inv[j] + c[i * 2 + 1] * c_inv[2 + j];
            let expected = if i == j { 1.0 } else { 0.0 };

            assert_near(dot, expected, 1.0e-12, "C_y * C_y^-1");
        }
    }

    // Ellipsoidal and hyper-rectangular coverage properties (JCGM 102 §7.7.2 & §7.7.3).
    // For 2D nearly-Gaussian outputs, k_p^2 ≈ chi^2_{2, 0.95} = -2 ln(0.05) ≈ 5.9915.
    assert_near(
        report.ellipsoidal.radius_squared,
        5.9915,
        0.15,
        "ellipsoid k_p^2",
    );
    assert!(
        report.hyper_rectangular.scale_factor > 2.05
            && report.hyper_rectangular.scale_factor < 2.30,
        "unexpected k_rect = {}",
        report.hyper_rectangular.scale_factor
    );
    assert_near(
        report.empirical_ellipsoidal_coverage,
        0.95,
        0.002,
        "empirical ellipsoidal coverage",
    );
    assert_near(
        report.empirical_rectangular_coverage,
        0.95,
        0.002,
        "empirical rectangular coverage",
    );

    // Containment and Mahalanobis checks.
    assert_eq!(
        report
            .ellipsoidal
            .mahalanobis_squared_si(&report.mean_si)
            .unwrap(),
        0.0
    );
    assert!(report.ellipsoidal.contains_si(&report.mean_si).unwrap());
    assert!(
        report
            .hyper_rectangular
            .contains_si(&report.mean_si)
            .unwrap()
    );
    assert!(!report.ellipsoidal.contains_si(&[0.0, 0.0]).unwrap());
    assert!(!report.hyper_rectangular.contains_si(&[0.0, 0.0]).unwrap());
}

// --- 6. Parallel vs Sequential Bit-Exact Determinism Across All Strategies ---

#[test]
fn parallel_and_sequential_are_bit_identical_across_all_strategies() {
    let mut inputs = McInputSet::new();
    inputs
        .add_correlated_normal(["a", "b"], &[2.0, -1.5], [[0.25, 0.10], [0.10, 0.16]])
        .unwrap();
    inputs.add_rectangular("c", 0.5_f64, 0.2_f64).unwrap();
    inputs.add_triangular("d", 1.0_f64, 0.3_f64).unwrap();
    inputs.add_student_t("e", 0.0_f64, 0.1_f64, 6.0).unwrap();

    let strategies = [
        SamplingStrategy::Sobol {
            scramble_seed: Some(0x1234_5678),
        },
        SamplingStrategy::Sobol {
            scramble_seed: None,
        },
        SamplingStrategy::Halton {
            shift_seed: Some(0xABCD_EF01),
        },
        SamplingStrategy::Halton { shift_seed: None },
        SamplingStrategy::LatinHypercube {
            seed: 42,
            centered: false,
        },
        SamplingStrategy::LatinHypercube {
            seed: 42,
            centered: true,
        },
        SamplingStrategy::PseudoRandom { seed: 999 },
    ];

    for strategy in strategies {
        // Univariate determinism.
        let cfg_par = MonteCarloConfig::new(2_048)
            .with_strategy(strategy)
            .with_execution(ExecutionMode::Parallel);
        let cfg_seq = cfg_par.with_execution(ExecutionMode::Sequential);

        let par: MonteCarloReport<f64> = monte_carlo(&inputs, &cfg_par, |x| {
            x[0] * x[1] + x[2].sin() + x[3] * x[3] + x[4]
        })
        .unwrap();
        let seq: MonteCarloReport<f64> = monte_carlo(&inputs, &cfg_seq, |x| {
            x[0] * x[1] + x[2].sin() + x[3] * x[3] + x[4]
        })
        .unwrap();

        assert_eq!(par.mean.to_bits(), seq.mean.to_bits(), "{strategy:?} mean");
        assert_eq!(
            par.std_uncertainty.to_bits(),
            seq.std_uncertainty.to_bits(),
            "{strategy:?} std"
        );
        assert_eq!(
            par.median.to_bits(),
            seq.median.to_bits(),
            "{strategy:?} median"
        );
        assert_eq!(
            par.symmetric_interval.0.to_bits(),
            seq.symmetric_interval.0.to_bits(),
            "{strategy:?} sym low"
        );
        assert_eq!(
            par.symmetric_interval.1.to_bits(),
            seq.symmetric_interval.1.to_bits(),
            "{strategy:?} sym high"
        );
        assert_eq!(
            par.shortest_interval.0.to_bits(),
            seq.shortest_interval.0.to_bits(),
            "{strategy:?} short low"
        );
        assert_eq!(
            par.shortest_interval.1.to_bits(),
            seq.shortest_interval.1.to_bits(),
            "{strategy:?} short high"
        );

        // Adaptive determinism.
        let adapt_par = AdaptiveConfig::new(1)
            .with_batch_size(512)
            .with_max_batches(4)
            .with_strategy(strategy)
            .with_execution(ExecutionMode::Parallel);
        let adapt_seq = adapt_par.with_execution(ExecutionMode::Sequential);

        let ap: AdaptiveMonteCarloReport<f64> =
            adaptive_monte_carlo(&inputs, &adapt_par, |x| x[0] + x[1] + x[2]).unwrap();
        let a_s: AdaptiveMonteCarloReport<f64> =
            adaptive_monte_carlo(&inputs, &adapt_seq, |x| x[0] + x[1] + x[2]).unwrap();

        assert_eq!(ap.batches, a_s.batches, "{strategy:?} adaptive batches");
        assert_eq!(
            ap.converged, a_s.converged,
            "{strategy:?} adaptive converged"
        );
        assert_eq!(
            ap.report.mean.to_bits(),
            a_s.report.mean.to_bits(),
            "{strategy:?} adaptive mean"
        );
        assert_eq!(
            ap.max_twice_std_err_si.to_bits(),
            a_s.max_twice_std_err_si.to_bits(),
            "{strategy:?} adaptive se"
        );

        // Multivariate determinism.
        let mv_par = multivariate_monte_carlo(&inputs, 2, &cfg_par, |x, y| {
            y[0] = x[0] + x[2] * x[3];
            y[1] = x[1] - x[4] + 0.5 * x[0];
        })
        .unwrap();
        let mv_seq = multivariate_monte_carlo(&inputs, 2, &cfg_seq, |x, y| {
            y[0] = x[0] + x[2] * x[3];
            y[1] = x[1] - x[4] + 0.5 * x[0];
        })
        .unwrap();

        for (a, b) in mv_par.mean_si.iter().zip(&mv_seq.mean_si) {
            assert_eq!(a.to_bits(), b.to_bits(), "{strategy:?} mv mean");
        }

        for (a, b) in mv_par.covariance_si.iter().zip(&mv_seq.covariance_si) {
            assert_eq!(a.to_bits(), b.to_bits(), "{strategy:?} mv cov");
        }

        assert_eq!(
            mv_par.ellipsoidal.radius_squared.to_bits(),
            mv_seq.ellipsoidal.radius_squared.to_bits(),
            "{strategy:?} mv radius_sq"
        );
        assert_eq!(
            mv_par.hyper_rectangular.scale_factor.to_bits(),
            mv_seq.hyper_rectangular.scale_factor.to_bits(),
            "{strategy:?} mv scale_factor"
        );
        assert_eq!(
            mv_par.empirical_ellipsoidal_coverage.to_bits(),
            mv_seq.empirical_ellipsoidal_coverage.to_bits(),
            "{strategy:?} mv ellip cov"
        );
        assert_eq!(
            mv_par.empirical_rectangular_coverage.to_bits(),
            mv_seq.empirical_rectangular_coverage.to_bits(),
            "{strategy:?} mv rect cov"
        );
    }
}

// --- 7. Additional Distributions, Affine Temperatures & Validation Errors ---

#[test]
fn log_normal_asymmetric_triangular_psd_affine_temperature_and_errors() {
    let config = MonteCarloConfig::new(32_768).with_confidence(0.95);

    // LogNormal(mu = 0.2, sigma = 0.3):
    // Exact mean = exp(mu + 0.5 * sigma^2), std = sqrt((exp(sigma^2) - 1) * exp(2*mu + sigma^2)).
    let mu = 0.2_f64;
    let sigma = 0.3_f64;
    let mut ln_inputs = McInputSet::new();
    ln_inputs.add_log_normal::<f64>("L", mu, sigma).unwrap();

    let ln_report: MonteCarloReport<f64> = monte_carlo(&ln_inputs, &config, |x| x[0]).unwrap();
    let expected_ln_mean = (mu + 0.5 * sigma * sigma).exp();
    let expected_ln_std = ((sigma * sigma).exp_m1() * (2.0 * mu + sigma * sigma).exp()).sqrt();

    assert_near(ln_report.mean, expected_ln_mean, 0.005, "log-normal mean");
    assert_near(
        ln_report.std_uncertainty,
        expected_ln_std,
        0.005,
        "log-normal std",
    );
    assert!(ln_report.shortest_width() < ln_report.symmetric_width());

    // Asymmetric triangular Tri(0, 1, 4): exact mean = 5/3, var = (0 + 1 + 16 - 0 - 0 - 4) / 18 = 13/18.
    let mut asym_tri = McInputSet::new();
    asym_tri
        .add_triangular_asymmetric("A", 0.0_f64, 1.0_f64, 4.0_f64)
        .unwrap();

    let asym_report: MonteCarloReport<f64> = monte_carlo(&asym_tri, &config, |x| x[0]).unwrap();

    assert_near(asym_report.mean, 5.0 / 3.0, 0.005, "asym tri mean");
    assert_near(
        asym_report.std_uncertainty,
        (13.0_f64 / 18.0).sqrt(),
        0.005,
        "asym tri std",
    );

    // Rank-1 singular PSD correlated normal (rho = +1): X2 - X1 == mean_diff identically.
    let mut psd_inputs = McInputSet::new();
    psd_inputs
        .add_correlated_normal(["u", "v"], &[10.0, 25.0], [[4.0, 6.0], [6.0, 9.0]])
        .unwrap();

    let psd_report: MonteCarloReport<f64> =
        monte_carlo(&psd_inputs, &config, |x| 3.0 * x[0] - 2.0 * x[1]).unwrap();

    assert_near(psd_report.mean, -20.0, 1.0e-12, "rank-1 cancellation mean");
    assert!(psd_report.std_uncertainty < 1.0e-12);

    // Affine Temperature output report uses TemperatureDifference for widths and std uncertainty.
    let mut temp_inputs = McInputSet::new();
    temp_inputs
        .add_normal("T_ambient", celsius.at(25.0), 0.5 * delta_kelvin)
        .unwrap();

    let temp_report: MonteCarloReport<Temperature> =
        monte_carlo(&temp_inputs, &config, |x| x[0]).unwrap();

    assert_near(temp_report.mean.in_unit(celsius), 25.0, 0.01, "T mean C");
    assert_near(
        temp_report.std_uncertainty.in_unit(delta_kelvin),
        0.5,
        0.005,
        "T std K",
    );
    assert_near(
        temp_report.symmetric_width().in_unit(delta_kelvin),
        2.0 * 1.96 * 0.5,
        0.03,
        "T width K",
    );

    // Validation error checks.
    let mut bad = McInputSet::new();

    assert_eq!(
        bad.add_normal("neg", 0.0_f64, -1.0_f64).unwrap_err(),
        UncertaintyError::NegativeUncertainty
    );
    assert_eq!(
        bad.add_rectangular_bounds("inv", 2.0_f64, 1.0_f64)
            .unwrap_err(),
        UncertaintyError::NegativeUncertainty
    );
    assert_eq!(
        bad.add_trapezoidal("bad_beta", 0.0_f64, 1.0_f64, 1.2)
            .unwrap_err(),
        UncertaintyError::NegativeUncertainty
    );
    assert_eq!(
        bad.add_student_t("bad_dof", 0.0_f64, 1.0_f64, 0.0)
            .unwrap_err(),
        UncertaintyError::InvalidDegreesOfFreedom
    );
    assert_eq!(
        bad.add_correlated_normal(["a", "b"], &[0.0, 0.0], [[1.0, 2.0], [2.0, 1.0]])
            .unwrap_err(),
        UncertaintyError::NotPositiveSemidefinite
    );
    assert_eq!(
        McDistribution::Normal {
            mean_si: 0.0,
            std_dev_si: 1.0,
        }
        .quantile_si(1.0)
        .unwrap_err(),
        UncertaintyError::InvalidConfidence
    );

    assert_eq!(
        monte_carlo::<f64>(&bad, &MonteCarloConfig::new(100), |x| x[0]).unwrap_err(),
        UncertaintyError::DimensionMismatch
    );
    assert_eq!(
        monte_carlo::<f64>(
            &ln_inputs,
            &MonteCarloConfig::new(100).with_confidence(1.0),
            |x| x[0]
        )
        .unwrap_err(),
        UncertaintyError::InvalidConfidence
    );
    assert_eq!(
        adaptive_monte_carlo::<f64>(&ln_inputs, &AdaptiveConfig::new(0), |x| x[0]).unwrap_err(),
        UncertaintyError::DimensionMismatch
    );
    assert_eq!(
        multivariate_monte_carlo(&ln_inputs, 2, &MonteCarloConfig::new(2), |x, y| {
            y[0] = x[0];
            y[1] = x[0];
        })
        .unwrap_err(),
        UncertaintyError::DimensionMismatch
    );
    // Collinear output (singular C_y) must be rejected with NotPositiveSemidefinite.
    assert_eq!(
        multivariate_monte_carlo(&ln_inputs, 2, &MonteCarloConfig::new(256), |x, y| {
            y[0] = x[0];
            y[1] = 2.0 * x[0];
        })
        .unwrap_err(),
        UncertaintyError::NotPositiveSemidefinite
    );
}
