//! Integration tests for gum extended.

use std::f64::consts::{FRAC_PI_2, LN_10, PI};

use thaum::f64::*;
use thaum::{Coordinate, Number, QuantitySpace};
use thaum_autodiff::HyperDual;
use thaum_signals::{Dbm, Dbv, Dbw, Decibel};
use thaum_uncertainty::{
    ConfidenceInterval, SecondOrderResult, Uncertain, UncertaintyError, UncertaintyModel,
    coverage_factor, normal_inv_cdf, student_t_inv_cdf,
};

#[derive(Clone, Copy, QuantitySpace)]
struct KineticState {
    mass: Mass,
    velocity: Velocity,
}

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let scale = expected.abs().max(1.0);
    let err = (actual - expected).abs();

    assert!(
        err <= tol * scale,
        "{label}: actual={actual:.17e}, expected={expected:.17e}, err={err:.3e}, limit={:.3e}",
        tol * scale
    );
}

/// Composite Simpson quadrature on `[a, b]` with `n` (even) subintervals.
fn simpson(a: f64, b: f64, n: usize, f: impl Fn(f64) -> f64) -> f64 {
    let h = (b - a) / (n as f64);
    let mut sum = f(a) + f(b);

    for i in 1..n {
        let x = a + (i as f64) * h;
        let weight = if i % 2 == 1 { 4.0 } else { 2.0 };
        sum += weight * f(x);
    }

    sum * h / 3.0
}

/// Independent normal two-sided coverage `P(|Z| <= z)` via direct quadrature.
fn oracle_normal_two_sided(z: f64) -> f64 {
    let scale = (2.0 / PI).sqrt();

    scale * simpson(0.0, z, 4000, |u| (-0.5 * u * u).exp())
}

/// Independent Student-*t* two-sided coverage `(P(|T| <= t), P(|T| >= t))` via
/// trigonometric substitution `u = sqrt(nu) * tan(theta)` — completely independent
/// of gamma/beta functions and continued fractions.
fn oracle_student_t_probs(t: f64, dof: f64) -> (f64, f64) {
    let theta0 = (t / dof.sqrt()).atan();
    let power = dof - 1.0;
    let integrand = |theta: f64| {
        if power == 0.0 {
            1.0
        } else {
            let c = theta.cos();
            if c <= 0.0 { 0.0 } else { c.powf(power) }
        }
    };

    let inside = simpson(0.0, theta0, 4000, integrand);
    let tail = simpson(theta0, FRAC_PI_2, 4000, |theta| {
        if theta >= FRAC_PI_2 && power > 0.0 {
            0.0
        } else {
            integrand(theta)
        }
    });
    let total = inside + tail;

    (inside / total, tail / total)
}

fn central_fd(f: impl Fn(f64) -> f64, x: f64) -> f64 {
    let h = 1.0e-6;

    (f(x + h) - f(x - h)) / (2.0 * h)
}

// --- 1. Normal & Student-t Quantiles + Coverage Factors ---

#[test]
fn normal_inv_cdf_matches_exact_nist_reference_and_symmetry() {
    // High-precision NIST / ISO reference values for Phi^{-1}(p).
    let cases = [
        (0.5, 0.0),
        (0.841_344_746_068_542_9, 1.0),
        (0.95, 1.644_853_626_951_472_2),
        (0.975, 1.959_963_984_540_054),
        (0.995, 2.575_829_303_548_900_4),
        (0.9995, 3.290_526_731_491_925_5),
    ];

    for (p, expected) in cases {
        let z = normal_inv_cdf(p).unwrap();

        assert_close(z, expected, 1.0e-13, &format!("normal_inv_cdf({p})"));

        if p > 0.5 {
            let z_neg = normal_inv_cdf(1.0 - p).unwrap();

            assert_close(z_neg, -expected, 1.0e-13, &format!("normal_inv_cdf(1-{p})"));
        }
    }

    // Two-sided confidence levels against exact quadrature oracle.
    let confidences = [0.682_689_492, 0.90, 0.95, 0.99, 0.999];

    for conf in confidences {
        let k = coverage_factor(conf, f64::INFINITY).unwrap();
        let recovered = oracle_normal_two_sided(k);

        assert_close(recovered, conf, 1.0e-11, &format!("normal oracle({conf})"));
    }

    // Extreme tails remain finite and strictly monotonic.
    let z_1e12 = normal_inv_cdf(1.0e-12).unwrap();
    let z_1e100 = normal_inv_cdf(1.0e-100).unwrap();
    let z_1e250 = normal_inv_cdf(1.0e-250).unwrap();

    assert!(z_1e250 < z_1e100 && z_1e100 < z_1e12 && z_1e12 < -6.9);
    assert!(z_1e250.is_finite());
}

#[test]
fn student_t_inv_cdf_and_coverage_factor_match_nist_tables_and_oracle() {
    let dofs = [
        1.0,
        2.0,
        3.0,
        5.0,
        10.0,
        16.0,
        16.7,
        30.0,
        100.0,
        f64::INFINITY,
    ];
    let confidences = [0.682_689_492, 0.90, 0.95, 0.99, 0.999];

    for dof in dofs {
        for conf in confidences {
            let k = coverage_factor(conf, dof).unwrap();
            let p_upper = 1.0_f64.midpoint(conf);
            let t_upper = student_t_inv_cdf(p_upper, dof).unwrap();
            let t_lower = student_t_inv_cdf(1.0 - p_upper, dof).unwrap();

            assert_close(
                t_upper,
                k,
                1.0e-12,
                &format!("student_t upper vs coverage_factor(dof={dof}, conf={conf})"),
            );
            assert_close(
                t_lower,
                -k,
                1.0e-12,
                &format!("student_t lower symmetry(dof={dof}, conf={conf})"),
            );

            if dof.is_infinite() {
                let recovered = oracle_normal_two_sided(k);

                assert_close(
                    recovered,
                    conf,
                    1.0e-11,
                    &format!("normal roundtrip(conf={conf})"),
                );
            } else {
                // Exact closed-form verification for dof = 1 (Cauchy) and dof = 2.
                if dof == 1.0 {
                    let exact = 1.0 / (0.5 * PI * (1.0 - conf)).tan();

                    assert_close(k, exact, 1.0e-13, &format!("cauchy exact(conf={conf})"));
                } else if dof == 2.0 {
                    let exact = (2.0_f64).sqrt() * conf / ((1.0 - conf) * (1.0 + conf)).sqrt();

                    assert_close(k, exact, 1.0e-13, &format!("t_2 exact(conf={conf})"));
                }

                // Independent trigonometric quadrature verification for all finite dof >= 1
                // including fractional dof = 16.7.
                let (p_in, p_tail) = oracle_student_t_probs(k, dof);

                assert_close(
                    p_in,
                    conf,
                    1.0e-10,
                    &format!("student_t oracle inside(dof={dof}, conf={conf})"),
                );
                assert_close(
                    p_tail,
                    1.0 - conf,
                    1.0e-10,
                    &format!("student_t oracle tail(dof={dof}, conf={conf})"),
                );
            }
        }
    }

    // Explicit NIST GUM Table G.2 reference values at 90%, 95%, and 99% coverage.
    let nist_table_g2 = [
        (1.0, 6.314, 12.706, 63.657),
        (2.0, 2.920, 4.303, 9.925),
        (3.0, 2.353, 3.182, 5.841),
        (5.0, 2.015, 2.571, 4.032),
        (10.0, 1.812, 2.228, 3.169),
        (16.0, 1.746, 2.120, 2.921),
        (30.0, 1.697, 2.042, 2.750),
        (100.0, 1.660, 1.984, 2.626),
        (f64::INFINITY, 1.645, 1.960, 2.576),
    ];

    for (dof, k90, k95, k99) in nist_table_g2 {
        assert!((coverage_factor(0.90, dof).unwrap() - k90).abs() < 1.0e-3);
        assert!((coverage_factor(0.95, dof).unwrap() - k95).abs() < 1.0e-3);
        assert!((coverage_factor(0.99, dof).unwrap() - k99).abs() < 1.0e-3);
    }

    // Verified 16-digit checks for small integer DOFs at 95% (p = 0.975).
    assert_close(
        coverage_factor(0.95, 1.0).unwrap(),
        12.706_204_736_174_696,
        1.0e-12,
        "t_{0.975, 1}",
    );
    assert_close(
        coverage_factor(0.95, 2.0).unwrap(),
        4.302_652_729_749_463,
        1.0e-12,
        "t_{0.975, 2}",
    );
    assert_close(
        coverage_factor(0.95, 3.0).unwrap(),
        3.182_446_305_283_706_4,
        1.0e-12,
        "t_{0.975, 3}",
    );
    assert_close(
        coverage_factor(0.95, 5.0).unwrap(),
        2.570_581_835_636_313,
        1.0e-12,
        "t_{0.975, 5}",
    );

    // Very large DOF smoothly converges to standard normal without cancellation.
    let k_huge_dof = coverage_factor(0.95, 1.0e9).unwrap();
    let k_inf = coverage_factor(0.95, f64::INFINITY).unwrap();

    assert!(k_huge_dof > k_inf);
    assert!((k_huge_dof - k_inf).abs() < 1.0e-8);

    // Sub-unit fractional DOF (dof = 0.5) and median p = 0.5 work cleanly.
    assert_eq!(student_t_inv_cdf(0.5, 5.0).unwrap(), 0.0);
    let t_half_dof = student_t_inv_cdf(0.95, 0.5).unwrap();
    assert!(t_half_dof > coverage_factor(0.90, 1.0).unwrap() && t_half_dof.is_finite());
}

#[test]
fn quantile_and_dof_validation_reject_invalid_inputs() {
    for bad_p in [
        0.0,
        1.0,
        -0.5,
        1.5,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        assert_eq!(
            normal_inv_cdf(bad_p).unwrap_err(),
            UncertaintyError::InvalidConfidence
        );
        assert_eq!(
            student_t_inv_cdf(bad_p, 10.0).unwrap_err(),
            UncertaintyError::InvalidConfidence
        );
        assert_eq!(
            coverage_factor(bad_p, 10.0).unwrap_err(),
            UncertaintyError::InvalidConfidence
        );
    }

    for bad_dof in [0.0, -0.0, -1.0, f64::NEG_INFINITY, f64::NAN] {
        assert_eq!(
            student_t_inv_cdf(0.95, bad_dof).unwrap_err(),
            UncertaintyError::InvalidDegreesOfFreedom
        );
        assert_eq!(
            coverage_factor(0.95, bad_dof).unwrap_err(),
            UncertaintyError::InvalidDegreesOfFreedom
        );
    }
}

// --- 2. Welch-Satterthwaite Effective DOF & Confidence Intervals ---

#[test]
fn welch_satterthwaite_effective_dof_and_confidence_intervals() {
    let mut model = UncertaintyModel::new();

    // Exact algebraic case: u1 = 3 (dof 9), u2 = 4 (dof 16) => u_c = 5,
    // nu_eff = 1 / ((0.6)^4 / 9 + (0.8)^4 / 16) = 1 / (0.0144 + 0.0256) = 25.0.
    let x1 = model
        .independent_with_dof("x1", 10.0 * meter, 3.0 * meter, Some(9.0))
        .unwrap();
    let x2 = model
        .independent_with_dof("x2", 20.0 * meter, 4.0 * meter, Some(16.0))
        .unwrap();
    let sum = &x1 + &x2;

    let id1 = x1.sensitivities_si()[0].0;
    let id2 = x2.sensitivities_si()[0].0;

    assert_eq!(model.source_dof(id1), Some(9.0));
    assert_eq!(model.source_dof(id2), Some(16.0));
    assert_close(
        sum.effective_dof(&model).unwrap(),
        25.0,
        1.0e-13,
        "exact nu_eff",
    );

    // Confidence interval at 95% agrees with expanded_uncertainty(k) and contains nominal.
    let ci: ConfidenceInterval<Length> = sum.confidence_interval(&model, 0.95).unwrap();
    let expected_k = coverage_factor(0.95, 25.0).unwrap();
    let expected_u = sum.expanded_uncertainty(&model, expected_k).unwrap();

    assert_close(ci.effective_dof, 25.0, 1.0e-13, "ci.effective_dof");
    assert_close(
        ci.coverage_factor,
        expected_k,
        1.0e-13,
        "ci.coverage_factor",
    );
    assert_eq!(ci.confidence, 0.95);
    assert_eq!(ci.nominal, 30.0 * meter);
    assert_close(
        ci.expanded_uncertainty.in_unit(meter),
        expected_u.in_unit(meter),
        1.0e-13,
        "ci.expanded_uncertainty",
    );
    assert_close(
        ci.lower.in_unit(meter),
        30.0 - expected_u.in_unit(meter),
        1.0e-13,
        "ci.lower",
    );
    assert_close(
        ci.upper.in_unit(meter),
        30.0 + expected_u.in_unit(meter),
        1.0e-13,
        "ci.upper",
    );
    assert!(ci.contains(30.0 * meter));
    assert!(ci.contains(ci.lower));
    assert!(ci.contains(ci.upper));
    assert!(!ci.contains(45.0 * meter));

    // Type-A mean automatically stores (n - 1) DOF, while Type-B rectangular stores +inf.
    let samples = [
        10.0 * volt,
        10.2 * volt,
        9.8 * volt,
        10.1 * volt,
        9.9 * volt,
    ];
    let (v_a, dof_a) = model.type_a_mean("V_typeA", &samples).unwrap();
    let v_b = model
        .type_b_rectangular("V_typeB", 0.0 * volt, 0.1 * volt)
        .unwrap();
    let id_a = v_a.sensitivities_si()[0].0;
    let id_b = v_b.sensitivities_si()[0].0;

    assert_eq!(dof_a, 4.0);
    assert_eq!(model.source_dof(id_a), Some(4.0));
    assert_eq!(model.source_dof(id_b), Some(f64::INFINITY));

    let v_tot = &v_a + &v_b;
    let u_a = v_a.standard_uncertainty_si(&model);
    let u_c = v_tot.standard_uncertainty_si(&model);
    let expected_nu_mixed = (u_c / u_a).powi(4) * 4.0;

    assert_close(
        v_tot.effective_dof(&model).unwrap(),
        expected_nu_mixed,
        1.0e-13,
        "mixed Type-A + Type-B nu_eff",
    );

    // Pure infinite-DOF and zero-uncertainty quantities yield +inf DOF.
    assert_eq!(v_b.effective_dof(&model).unwrap(), f64::INFINITY);
    assert_eq!(
        Uncertain::exact(5.0 * meter).effective_dof(&model).unwrap(),
        f64::INFINITY
    );
    assert_eq!((&x1 - &x1).effective_dof(&model).unwrap(), f64::INFINITY);

    // set_source_dof mutates stored DOF and validates inputs.
    model.set_source_dof(id_b, Some(12.0)).unwrap();
    assert_eq!(model.source_dof(id_b), Some(12.0));
    model.set_source_dof(id_b, None).unwrap();
    assert_eq!(model.source_dof(id_b), Some(f64::INFINITY));
    assert_eq!(
        model.set_source_dof(id_b, Some(0.0)).unwrap_err(),
        UncertaintyError::InvalidDegreesOfFreedom
    );

    let other_model = UncertaintyModel::new();
    assert_eq!(other_model.source_dof(id1), None);
    assert_eq!(
        x1.effective_dof(&other_model).unwrap_err(),
        UncertaintyError::UnknownSource
    );
}

#[test]
fn welch_satterthwaite_scales_without_overflow_or_underflow_and_supports_temperature() {
    let mut model = UncertaintyModel::new();

    // Extreme magnitudes: u_c^4 would overflow (1e150)^4 or underflow (1e-150)^4 if unscaled.
    let huge = model
        .independent_with_dof("huge", 1.0e150 * meter, 1.0e148 * meter, Some(7.0))
        .unwrap();
    let tiny = model
        .independent_with_dof("tiny", 1.0e-150 * meter, 1.0e-152 * meter, Some(11.0))
        .unwrap();

    assert_close(
        huge.effective_dof(&model).unwrap(),
        7.0,
        1.0e-13,
        "huge nu_eff",
    );
    assert_close(
        tiny.effective_dof(&model).unwrap(),
        11.0,
        1.0e-13,
        "tiny nu_eff",
    );

    // Affine Temperature confidence interval with mixed finite + infinite DOF.
    let t_samples = [
        celsius.at(24.9),
        celsius.at(25.1),
        celsius.at(25.0),
        celsius.at(25.2),
        celsius.at(24.8),
        celsius.at(25.0),
    ];
    let (t_meas, dof_t) = model.type_a_mean("T_probe", &t_samples).unwrap();
    let dt_cal = model
        .type_b_triangular("dT_cal", 0.0 * delta_celsius, 0.2 * delta_kelvin)
        .unwrap();
    let t_corrected: Uncertain<Temperature> = &t_meas + &dt_cal;

    assert_eq!(dof_t, 5.0);

    let ci: ConfidenceInterval<Temperature> =
        t_corrected.confidence_interval(&model, 0.95).unwrap();
    let u_c_k = t_corrected
        .standard_uncertainty(&model)
        .in_unit(delta_kelvin);
    let expected_half_k = ci.coverage_factor * u_c_k;

    assert!(ci.effective_dof > 5.0 && ci.effective_dof.is_finite());
    assert_close(ci.nominal.in_unit(celsius), 25.0, 1.0e-12, "T nominal C");
    assert_close(
        ci.expanded_uncertainty.in_unit(delta_kelvin),
        expected_half_k,
        1.0e-13,
        "T expanded K",
    );
    assert_close(
        ci.lower.in_unit(celsius),
        25.0 - expected_half_k,
        1.0e-12,
        "T lower C",
    );
    assert_close(
        ci.upper.in_unit(celsius),
        25.0 + expected_half_k,
        1.0e-12,
        "T upper C",
    );
    assert!(ci.contains(celsius.at(25.0)));
    assert!(!ci.contains(celsius.at(30.0)));
}

// --- 3. Second-Order GUM Nonlinear Curvature Correction ---

#[test]
fn second_order_gum_stationary_quadratic_and_correlated_product() {
    let mut model = UncertaintyModel::new();

    // Case 1: y = x^2 at stationary point x = 0 with sigma_x = 0.3.
    // First-order gives 0; exact second-order gives E[Y] = sigma^2, Var(Y) = 2 * sigma^4.
    let x = model.independent("x", 0.0_f64, 0.3_f64).unwrap();
    let x_id = x.sensitivities_si()[0].0;

    let quad: SecondOrderResult<f64> = model
        .propagate_second_order(&[(x_id, 0.0)], |p: &[HyperDual<f64>]| p[0].square())
        .unwrap();

    assert_close(quad.first_order_nominal(), 0.0, 1.0e-14, "x^2 nominal");
    assert_close(quad.mean_bias(), 0.09, 1.0e-14, "x^2 mean bias");
    assert_close(quad.corrected_mean(), 0.09, 1.0e-14, "x^2 corrected mean");
    assert_close(quad.first_order_std(), 0.0, 1.0e-14, "x^2 first-order std");
    assert_close(
        quad.curvature_variance_si(),
        2.0 * 0.3_f64.powi(4),
        1.0e-14,
        "x^2 curvature variance",
    );
    assert_close(
        quad.second_order_std(),
        2.0_f64.sqrt() * 0.09,
        1.0e-14,
        "x^2 second-order std",
    );

    // Case 2: y = x1 * x2 with correlated Gaussian inputs (x1, x2).
    // Exact: E[X1 X2] = mu1*mu2 + sigma12,
    // Var(X1 X2) = mu2^2*s1^2 + mu1^2*s2^2 + 2*mu1*mu2*s12 + s1^2*s2^2 + s12^2.
    let (mu1, mu2) = (3.0_f64, -2.0_f64);
    let (s1, s2, rho) = (0.4_f64, 0.5_f64, 0.7_f64);
    let s12 = rho * s1 * s2;
    let (u1, u2) = model
        .correlated_pair("x1", mu1, s1, "x2", mu2, s2, rho)
        .unwrap();
    let id1 = u1.sensitivities_si()[0].0;
    let id2 = u2.sensitivities_si()[0].0;

    let prod: SecondOrderResult<f64> = model
        .propagate_second_order(&[(id1, mu1), (id2, mu2)], |p| p[0] * p[1])
        .unwrap();

    let expected_v1 = mu2 * mu2 * s1 * s1 + mu1 * mu1 * s2 * s2 + 2.0 * mu1 * mu2 * s12;
    let expected_vcurv = s1 * s1 * s2 * s2 + s12 * s12;

    assert_close(
        prod.first_order_nominal,
        mu1 * mu2,
        1.0e-14,
        "x1*x2 nominal",
    );
    assert_close(prod.mean_bias, s12, 1.0e-14, "x1*x2 mean bias");
    assert_close(
        prod.corrected_mean,
        mu1 * mu2 + s12,
        1.0e-14,
        "x1*x2 corrected mean",
    );
    assert_close(
        prod.first_order_std,
        expected_v1.sqrt(),
        1.0e-14,
        "x1*x2 first-order std",
    );
    assert_close(
        prod.curvature_variance_si,
        expected_vcurv,
        1.0e-14,
        "x1*x2 curvature var",
    );
    assert_close(
        prod.second_order_std,
        (expected_v1 + expected_vcurv).sqrt(),
        1.0e-14,
        "x1*x2 second-order std",
    );

    // Validation errors.
    assert_eq!(
        model
            .propagate_second_order::<f64>(&[], |p| p[0])
            .unwrap_err(),
        UncertaintyError::DimensionMismatch
    );
    assert_eq!(
        model
            .propagate_second_order::<f64>(&[(x_id, f64::NAN)], |p| p[0])
            .unwrap_err(),
        UncertaintyError::NonFinite
    );
    assert_eq!(
        model
            .propagate_second_order::<f64>(&[(x_id, 0.0)], |p| p[0].recip())
            .unwrap_err(),
        UncertaintyError::NonFiniteCurvature
    );

    let other_model = UncertaintyModel::new();
    assert_eq!(
        other_model
            .propagate_second_order::<f64>(&[(x_id, 1.0)], |p| p[0])
            .unwrap_err(),
        UncertaintyError::UnknownSource
    );
}

#[test]
fn second_order_gum_typed_quantity_space_kinetic_energy() {
    let mut model = UncertaintyModel::new();

    let m = model
        .independent("mass", 2.0 * kilogram, 0.05 * kilogram)
        .unwrap();
    let v = model
        .independent("velocity", 0.0 * meter / second, 0.4 * meter / second)
        .unwrap();
    let m_id = m.sensitivities_si()[0].0;
    let v_id = v.sensitivities_si()[0].0;

    let state = KineticState {
        mass: m.nominal(),
        velocity: v.nominal(),
    };

    // E = 0.5 * m * v^2 at v = 0:
    // H = [[0, 0], [0, m]], C = diag(sm^2, sv^2) =>
    // mean bias = 0.5 * m * sv^2, v1 = 0, v_curv = 0.5 * m^2 * sv^4, sigma_2 = m * sv^2 / sqrt(2).
    let res: SecondOrderResult<Energy> = model
        .propagate_second_order_space([m_id, v_id], state, |[mass, vel]| 0.5 * mass * vel.square())
        .unwrap();

    let m0 = 2.0_f64;
    let sv = 0.4_f64;

    assert_close(
        res.first_order_nominal.in_unit(joule),
        0.0,
        1.0e-14,
        "KE nom",
    );
    assert_close(
        res.mean_bias.in_unit(joule),
        0.5 * m0 * sv * sv,
        1.0e-14,
        "KE mean bias",
    );
    assert_close(
        res.corrected_mean.in_unit(joule),
        0.5 * m0 * sv * sv,
        1.0e-14,
        "KE corrected mean",
    );
    assert_close(res.first_order_std.in_unit(joule), 0.0, 1.0e-14, "KE std1");
    assert_close(
        res.second_order_std.in_unit(joule),
        m0 * sv * sv / 2.0_f64.sqrt(),
        1.0e-14,
        "KE std2",
    );
    assert_close(
        res.curvature_variance_si,
        0.5 * m0 * m0 * sv.powi(4),
        1.0e-14,
        "KE curvature variance",
    );
}

// --- 4. Complete Elementary Function Sensitivity Coverage ---

#[test]
fn all_elementary_functions_match_central_finite_differences() {
    type UnaryCase = (&'static str, Uncertain<f64>, fn(f64) -> f64);

    let mut model = UncertaintyModel::new();
    let x0 = 0.65_f64;
    let sx = 0.02_f64;
    let x = model.independent("x", x0, sx).unwrap();
    let x_id = x.sensitivities_si()[0].0;

    let unary_cases: [UnaryCase; 15] = [
        ("sin", x.sin(), f64::sin),
        ("cos", x.cos(), f64::cos),
        ("tan", x.tan(), f64::tan),
        ("exp", x.exp(), f64::exp),
        ("exp2", x.exp2(), f64::exp2),
        ("ln", x.ln(), f64::ln),
        ("log10", x.log10(), f64::log10),
        ("log2", x.log2(), f64::log2),
        ("sqrt", x.sqrt(), f64::sqrt),
        ("asin", x.asin(), f64::asin),
        ("acos", x.acos(), f64::acos),
        ("atan", x.atan(), f64::atan),
        ("sinh", x.sinh(), f64::sinh),
        ("cosh", x.cosh(), f64::cosh),
        ("tanh", x.tanh(), f64::tanh),
    ];

    for (name, out, f_real) in unary_cases {
        let fd = central_fd(f_real, x0);

        assert_close(
            out.nominal(),
            f_real(x0),
            1.0e-14,
            &format!("{name} nominal"),
        );
        assert_close(
            out.sensitivity_si(x_id),
            fd,
            1.0e-8,
            &format!("{name} sensitivity vs FD"),
        );
        assert_close(
            out.standard_uncertainty_si(&model),
            fd.abs() * sx,
            1.0e-8,
            &format!("{name} std vs FD"),
        );
    }

    // Binary operations: powf, atan2, atan2_angle, hypot against central FD.
    let y0 = 1.35_f64;
    let sy = 0.03_f64;
    let y = model.independent("y", y0, sy).unwrap();
    let y_id = y.sensitivities_si()[0].0;

    let p = x.powf(&y);
    assert_close(p.nominal(), x0.powf(y0), 1.0e-14, "powf nominal");
    assert_close(
        p.sensitivity_si(x_id),
        central_fd(|t| t.powf(y0), x0),
        1.0e-8,
        "powf dx",
    );
    assert_close(
        p.sensitivity_si(y_id),
        central_fd(|t| x0.powf(t), y0),
        1.0e-8,
        "powf dy",
    );

    let a2 = y.atan2(&x);
    assert_close(a2.nominal(), y0.atan2(x0), 1.0e-14, "atan2 nominal");
    assert_close(
        a2.sensitivity_si(y_id),
        central_fd(|t| t.atan2(x0), y0),
        1.0e-8,
        "atan2 dy",
    );
    assert_close(
        a2.sensitivity_si(x_id),
        central_fd(|t| y0.atan2(t), x0),
        1.0e-8,
        "atan2 dx",
    );

    let h = x.hypot(&y);
    assert_close(h.nominal(), x0.hypot(y0), 1.0e-14, "hypot nominal");
    assert_close(
        h.sensitivity_si(x_id),
        central_fd(|t| t.hypot(y0), x0),
        1.0e-8,
        "hypot dx",
    );
    assert_close(
        h.sensitivity_si(y_id),
        central_fd(|t| x0.hypot(t), y0),
        1.0e-8,
        "hypot dy",
    );

    // Typed Angle tan and typed Length atan2_angle + hypot.
    let theta = model
        .independent("theta", 0.55 * radian, 0.01 * radian)
        .unwrap();
    let theta_id = theta.sensitivities_si()[0].0;
    let tan_theta = theta.tan();

    assert_close(
        tan_theta.sensitivity_si(theta_id),
        central_fd(f64::tan, 0.55),
        1.0e-8,
        "Angle::tan",
    );

    let lx = model.independent("lx", 3.0 * meter, 0.04 * meter).unwrap();
    let ly = model.independent("ly", 4.0 * meter, 0.05 * meter).unwrap();
    let lx_id = lx.sensitivities_si()[0].0;
    let ly_id = ly.sensitivities_si()[0].0;

    let ang = ly.atan2_angle(&lx);
    let dist = lx.hypot(&ly);

    assert_close(
        ang.nominal().in_unit(radian),
        4.0_f64.atan2(3.0),
        1.0e-14,
        "atan2_angle nom",
    );
    assert_close(
        ang.sensitivity_si(ly_id),
        central_fd(|t| t.atan2(3.0), 4.0),
        1.0e-8,
        "atan2_angle dy",
    );
    assert_close(
        ang.sensitivity_si(lx_id),
        central_fd(|t| 4.0_f64.atan2(t), 3.0),
        1.0e-8,
        "atan2_angle dx",
    );
    assert_close(
        dist.nominal().in_unit(meter),
        5.0,
        1.0e-14,
        "Length::hypot nom",
    );
    assert_close(dist.sensitivity_si(lx_id), 0.6, 1.0e-14, "Length::hypot dx");
    assert_close(dist.sensitivity_si(ly_id), 0.8, 1.0e-14, "Length::hypot dy");
}

// --- 5. thaum-signals (Decibel / Dbm / Dbw / Dbv) Propagation ---

#[test]
fn signals_dbm_decibel_chain_rules_and_correlation_roundtrip() {
    let mut model = UncertaintyModel::new();

    // Power <-> Dbm chain rules: d(dBm)/dP = 10 / (P ln 10), dP/d(dBm) = P ln(10) / 10.
    let p_nom = 25.0 * milliwatt;
    let p_std = 0.5 * milliwatt;
    let p_tx = model.independent("P_tx", p_nom, p_std).unwrap();
    let p_id = p_tx.sensitivities_si()[0].0;

    let p_dbm: Uncertain<Dbm> = p_tx.to_dbm();
    let expected_deriv = 10.0 / (p_nom.in_unit(watt) * LN_10);

    assert_close(
        p_dbm.nominal().value(),
        10.0 * 25.0_f64.log10(),
        1.0e-13,
        "P->dBm nominal",
    );
    assert_close(
        p_dbm.sensitivity_si(p_id),
        expected_deriv,
        1.0e-13,
        "d(dBm)/dP chain rule",
    );
    assert_close(
        p_dbm.standard_uncertainty(&model).value(),
        expected_deriv * p_std.in_unit(watt),
        1.0e-13,
        "P->dBm uncertainty",
    );

    // Round-trip Power -> Dbm -> Power preserves exact correlation (zero residual uncertainty).
    let p_back: Uncertain<Power> = p_dbm.to_power();
    let p_diff = &p_back - &p_tx;

    assert_close(
        p_back.nominal().in_unit(milliwatt),
        25.0,
        1.0e-13,
        "dBm->P nom",
    );
    assert_close(
        p_back.standard_uncertainty(&model).in_unit(milliwatt),
        0.5,
        1.0e-13,
        "dBm->P std",
    );
    assert!(p_diff.standard_uncertainty(&model).in_unit(watt) < 1.0e-16);

    // Dbw and Dbv round-trips.
    let p_dbw: Uncertain<Dbw> = p_tx.to_dbw();
    assert_close(
        p_dbw.nominal().value(),
        p_dbm.nominal().value() - 30.0,
        1.0e-13,
        "dBW nominal",
    );
    assert!(
        (p_dbw.to_power() - &p_tx)
            .standard_uncertainty(&model)
            .in_unit(watt)
            < 1.0e-16
    );

    let v_rms = model.independent("V_rms", 2.0 * volt, 0.02 * volt).unwrap();
    let v_dbv: Uncertain<Dbv> = v_rms.to_dbv();
    assert_close(
        v_dbv.standard_uncertainty(&model).value(),
        (20.0 / (2.0 * LN_10)) * 0.02,
        1.0e-13,
        "V->dBV std",
    );
    assert!(
        (v_dbv.to_voltage() - &v_rms)
            .standard_uncertainty(&model)
            .in_unit(volt)
            < 1.0e-15
    );

    // Ratio <-> Decibel (power & amplitude) + f64 / Number<f64>.
    let r_pow = model
        .independent("r_pow", Ratio::from_si(100.0), Ratio::from_si(2.0))
        .unwrap();
    let db_pow: Uncertain<Decibel> = r_pow.to_decibel_power();
    let r_pow_back: Uncertain<Ratio> = db_pow.to_power_ratio();

    assert_close(db_pow.nominal().value(), 20.0, 1.0e-13, "power ratio dB");
    assert_close(
        db_pow.standard_uncertainty(&model).value(),
        (10.0 / (100.0 * LN_10)) * 2.0,
        1.0e-13,
        "power ratio dB std",
    );
    assert!((r_pow_back - &r_pow).standard_uncertainty(&model).into_si() < 1.0e-13);

    let r_amp = model
        .independent("r_amp", Ratio::from_si(10.0), Ratio::from_si(0.1))
        .unwrap();
    let db_amp: Uncertain<Decibel> = r_amp.to_decibel_amplitude();
    let r_amp_back: Uncertain<Ratio> = db_amp.to_amplitude_ratio();

    assert_close(db_amp.nominal().value(), 20.0, 1.0e-13, "amp ratio dB");
    assert_close(
        db_amp.standard_uncertainty(&model).value(),
        (20.0 / (10.0 * LN_10)) * 0.1,
        1.0e-13,
        "amp ratio dB std",
    );
    assert!((r_amp_back - &r_amp).standard_uncertainty(&model).into_si() < 1.0e-13);

    let f_val = model.independent("f_val", 10.0_f64, 0.1_f64).unwrap();
    let n_val = model
        .independent("n_val", Number::from(10.0_f64), Number::from(0.1_f64))
        .unwrap();
    assert_close(
        f_val
            .to_decibel_power()
            .standard_uncertainty(&model)
            .value(),
        10.0 / (100.0 * LN_10),
        1.0e-13,
        "f64 to_decibel_power",
    );
    assert_close(
        n_val
            .to_decibel_amplitude()
            .standard_uncertainty(&model)
            .value(),
        20.0 / (100.0 * LN_10),
        1.0e-13,
        "Number to_decibel_amplitude",
    );

    // RF link budget: Dbm + Decibel - Decibel matches linear Power * Ratio / Ratio!
    let gain = model
        .independent_with_dof("G_amp", Decibel::new(20.0), Decibel::new(0.25), Some(15.0))
        .unwrap();
    let loss = model
        .independent("L_cable", Decibel::new(3.0), Decibel::new(0.1))
        .unwrap();

    let p_rx_dbm: Uncertain<Dbm> = &p_dbm + &gain - &loss;
    let p_rx_from_dbm: Uncertain<Power> = p_rx_dbm.to_power();
    let p_rx_linear: Uncertain<Power> = &p_tx * &gain.to_power_ratio() / &loss.to_power_ratio();

    assert_close(
        p_rx_from_dbm.nominal().in_unit(watt),
        p_rx_linear.nominal().in_unit(watt),
        1.0e-13,
        "RF link budget nominal",
    );
    assert_close(
        p_rx_from_dbm.standard_uncertainty(&model).in_unit(watt),
        p_rx_linear.standard_uncertainty(&model).in_unit(watt),
        1.0e-13,
        "RF link budget std",
    );
    assert!(
        (p_rx_from_dbm - p_rx_linear)
            .standard_uncertainty(&model)
            .in_unit(watt)
            < 1.0e-13
    );

    // Dbm - Dbm -> Decibel cancels shared transmitter uncertainty!
    let net_gain: Uncertain<Decibel> = &p_rx_dbm - &p_dbm;
    assert_close(net_gain.nominal().value(), 17.0, 1.0e-13, "net gain nom");
    assert_close(
        net_gain.standard_uncertainty(&model).value(),
        0.25_f64.hypot(0.1),
        1.0e-13,
        "net gain std",
    );

    // Left-hand deterministic Dbm + Uncertain<Decibel> and ConfidenceInterval<Dbm>.
    let shifted: Uncertain<Dbm> = Dbm::new(0.0) + &gain;
    let ci_dbm: ConfidenceInterval<Dbm> = shifted.confidence_interval(&model, 0.95).unwrap();
    let k15 = coverage_factor(0.95, 15.0).unwrap();

    assert_close(ci_dbm.effective_dof, 15.0, 1.0e-13, "Dbm CI dof");
    assert_close(
        ci_dbm.expanded_uncertainty.value(),
        k15 * 0.25,
        1.0e-13,
        "Dbm CI expanded",
    );
    assert!(ci_dbm.contains(Dbm::new(20.0)));
    assert!(!ci_dbm.contains(Dbm::new(22.0)));
}
