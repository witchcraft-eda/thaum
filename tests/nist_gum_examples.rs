//! Official NIST / JCGM 100:2008 (GUM) Annex H conformance suite.
//!
//! Reproduces all four canonical worked examples from JCGM 100:2008 Annex H using
//! `thaum`'s public typed physical quantity and uncertainty propagation APIs:
//!
//! 1. **Annex H.1** — End-gauge calibration (first-order linear budget, Welch–Satterthwaite
//!    effective degrees of freedom, 99% Student-*t* expanded uncertainty, and §H.1.7
//!    second-order nonlinear curvature propagation via `propagate_second_order`).
//! 2. **Annex H.2** — Simultaneous measurement of resistance, reactance, and impedance
//!    from correlated `(V, I, φ)` observations (both directly from the 5 observations of
//!    Table H.2 and from the §H.2.2 summary values, including full `3 × 3` output
//!    covariance and correlation checks against Table H.4).
//! 3. **Annex H.3** — Calibration of a thermometer via ordinary least-squares regression
//!    on the 11 data pairs of Table H.6, propagating negatively correlated `(y₁, y₂)`
//!    through affine `Temperature` and `TemperatureDifference` arithmetic.
//! 4. **Annex H.4** — Measurement of radioactivity (source + background counting with
//!    background subtraction, exponential decay correction `exp(λt)`, Type-A / Poisson
//!    variance propagation, Welch–Satterthwaite `ν_eff`, variance budget attribution,
//!    and nominal `Activity` vs. `Frequency` kind preservation).

#![cfg(feature = "uncertainty")]

use std::any::TypeId;
use std::f64::consts::{LN_2, SQRT_2};

use thaum::f64::*;
use thaum::uncertainty::{
    ConfidenceInterval, SecondOrderResult, SourceId, Uncertain, UncertaintyError, UncertaintyModel,
    coverage_factor,
};
use thaum::{LinearKind, kinds};

fn assert_rel_close(actual: f64, expected: f64, rel_tol: f64, label: &str) {
    let scale = expected.abs();
    let err = (actual - expected).abs();

    assert!(
        err <= rel_tol * scale,
        "{label}: actual={actual:.17e}, expected={expected:.17e}, err={err:.3e}, limit={:.3e}",
        rel_tol * scale
    );
}

fn assert_abs_close(actual: f64, expected: f64, abs_tol: f64, label: &str) {
    let err = (actual - expected).abs();

    assert!(
        err <= abs_tol,
        "{label}: actual={actual:.17e}, expected={expected:.17e}, err={err:.3e}, limit={abs_tol:.3e}"
    );
}

fn sample_mean(xs: &[f64]) -> f64 {
    xs.iter().sum::<f64>() / (xs.len() as f64)
}

/// Experimental means and `M × M` covariance matrix of the sample means
/// `s(x̄_p, x̄_q) = (1 / (n (n - 1))) Σ_k (x_{p,k} - x̄_p)(x_{q,k} - x̄_q)`.
fn sample_covariance_of_mean<const M: usize>(series: &[&[f64]; M]) -> ([f64; M], [[f64; M]; M]) {
    let n = series[0].len();
    assert!(n >= 2);

    let mut means = [0.0_f64; M];

    for (mean, xs) in means.iter_mut().zip(series.iter()) {
        assert_eq!(xs.len(), n);
        *mean = sample_mean(xs);
    }

    let denom = (n * (n - 1)) as f64;
    let mut cov = [[0.0_f64; M]; M];

    for p in 0..M {
        for q in p..M {
            let sum: f64 = series[p]
                .iter()
                .zip(series[q].iter())
                .map(|(&xp, &xq)| (xp - means[p]) * (xq - means[q]))
                .sum();

            let entry = sum / denom;
            cov[p][q] = entry;
            cov[q][p] = entry;
        }
    }

    (means, cov)
}

/// Registered JCGM 100:2008 Table H.1 inputs for the 50 mm end-gauge calibration.
struct AnnexH1Setup {
    model: UncertaintyModel,
    l_s: Uncertain<Length>,
    d_bar: Uncertain<Length>,
    d_1: Uncertain<Length>,
    d_2: Uncertain<Length>,
    alpha_s: Uncertain<ThermalExpansionCoefficient>,
    theta_bar: Uncertain<TemperatureDifference>,
    delta_cyclic: Uncertain<TemperatureDifference>,
    delta_alpha: Uncertain<ThermalExpansionCoefficient>,
    delta_theta: Uncertain<TemperatureDifference>,
}

fn build_annex_h1_model() -> AnnexH1Setup {
    let mut model = UncertaintyModel::new();

    // Standard gauge block: l_S = 50 mm + 200 nm, u(l_S) = 25 nm, nu = 18.
    let l_s = model
        .independent_with_dof(
            "l_S",
            50.0 * millimeter + 200.0 * nanometer,
            25.0 * nanometer,
            Some(18.0),
        )
        .unwrap();

    // Comparator difference d = d_bar + d_1 + d_2 (GUM §H.1.3.2).
    let d_bar = model
        .independent_with_dof("d_bar", 215.0 * nanometer, 5.8 * nanometer, Some(24.0))
        .unwrap();
    let d_1 = model
        .independent_with_dof("d_1", 0.0 * nanometer, 3.9 * nanometer, Some(5.0))
        .unwrap();
    let d_2 = model
        .independent_with_dof("d_2", 0.0 * nanometer, 6.7 * nanometer, Some(8.0))
        .unwrap();

    // Standard thermal expansion coefficient: alpha_S = 11.5e-6 K^-1,
    // rectangular half-width 2e-6 K^-1 => u = 2e-6 / sqrt(3) K^-1, nu = inf.
    let alpha_s: Uncertain<ThermalExpansionCoefficient> = model
        .type_b_rectangular(
            "alpha_S",
            11.5e-6 * reciprocal_kelvin,
            2.0e-6 * reciprocal_kelvin,
        )
        .unwrap();

    // Deviation of test gauge temperature from 20 °C: theta = theta_bar + Delta,
    // with theta_bar = -0.1 K (u = 0.2 K, nu = inf) and cyclic arcsine variation
    // Delta = 0 with half-width 0.5 K (u = 0.5 / sqrt(2) K, nu = inf).
    let theta_bar = model
        .independent("theta_bar", -0.1 * delta_kelvin, 0.2 * delta_kelvin)
        .unwrap();
    let delta_cyclic = model
        .independent("Delta", 0.0 * delta_kelvin, (0.5 / SQRT_2) * delta_kelvin)
        .unwrap();

    // Difference in thermal expansion coefficients: delta_alpha = 0,
    // rectangular half-width 1e-6 K^-1, nu = 50.
    let delta_alpha: Uncertain<ThermalExpansionCoefficient> = model
        .type_b_rectangular(
            "delta_alpha",
            0.0 * reciprocal_kelvin,
            1.0e-6 * reciprocal_kelvin,
        )
        .unwrap();
    let delta_alpha_id = delta_alpha.sensitivities_si()[0].0;
    model.set_source_dof(delta_alpha_id, Some(50.0)).unwrap();

    // Temperature difference between test and standard gauges: delta_theta = 0,
    // rectangular half-width 0.05 K, nu = 2.
    let delta_theta = model
        .type_b_rectangular("delta_theta", 0.0 * delta_kelvin, 0.05 * delta_kelvin)
        .unwrap();
    let delta_theta_id = delta_theta.sensitivities_si()[0].0;
    model.set_source_dof(delta_theta_id, Some(2.0)).unwrap();

    AnnexH1Setup {
        model,
        l_s,
        d_bar,
        d_1,
        d_2,
        alpha_s,
        theta_bar,
        delta_cyclic,
        delta_alpha,
        delta_theta,
    }
}

// ============================================================================
// JCGM 100:2008 Annex H.1 — End-gauge calibration
// ============================================================================

#[test]
fn gum_annex_h1_end_gauge_calibration() {
    let setup = build_annex_h1_model();
    let model = &setup.model;

    // GUM Eq. (H.4): l = l_S + d - l_S * (delta_alpha * theta + alpha_S * delta_theta).
    let d: Uncertain<Length> = &setup.d_bar + &setup.d_1 + &setup.d_2;
    let theta: Uncertain<TemperatureDifference> = &setup.theta_bar + &setup.delta_cyclic;
    let thermal_strain: Uncertain<Number> =
        &setup.delta_alpha * &theta + &setup.alpha_s * &setup.delta_theta;
    let l: Uncertain<Length> = &setup.l_s + &d - &setup.l_s * &thermal_strain;

    // Verify intermediate grouped uncertainties from GUM §H.1.3.2 and §H.1.3.4.
    let expected_u_d_nm = (5.8_f64.powi(2) + 3.9_f64.powi(2) + 6.7_f64.powi(2)).sqrt();
    let expected_u_theta_k = (0.2_f64.powi(2) + 0.5_f64.powi(2) / 2.0).sqrt();

    assert_rel_close(
        d.standard_uncertainty(model).in_unit(nanometer),
        expected_u_d_nm,
        1.0e-12,
        "H.1 u(d)",
    );
    assert_abs_close(
        d.standard_uncertainty(model).in_unit(nanometer),
        9.7,
        0.05,
        "H.1 u(d) vs GUM 9.7 nm",
    );
    assert_rel_close(
        theta.standard_uncertainty(model).in_unit(delta_kelvin),
        expected_u_theta_k,
        1.0e-12,
        "H.1 u(theta)",
    );
    assert_abs_close(
        theta.standard_uncertainty(model).in_unit(delta_kelvin),
        0.41,
        0.005,
        "H.1 u(theta) vs GUM 0.41 K",
    );

    // Nominal length: l = 50.000 415 mm (50 mm + 415 nm).
    assert_abs_close(
        l.nominal().in_unit(millimeter),
        50.000_415,
        1.0e-12,
        "H.1 nominal l [mm]",
    );
    assert_abs_close(
        (l.nominal() - 50.0 * millimeter).in_unit(nanometer),
        415.0,
        1.0e-6,
        "H.1 deviation from 50 mm [nm]",
    );

    // Verify Table H.1 first-order sensitivity coefficients.
    let l_s_m = 50.0e-3 + 200.0e-9;
    let alpha_s_si = 11.5e-6;
    let theta_nom_k = -0.1;

    let l_s_id = setup.l_s.sensitivities_si()[0].0;
    let alpha_s_id = setup.alpha_s.sensitivities_si()[0].0;
    let theta_bar_id = setup.theta_bar.sensitivities_si()[0].0;
    let delta_alpha_id = setup.delta_alpha.sensitivities_si()[0].0;
    let delta_theta_id = setup.delta_theta.sensitivities_si()[0].0;

    assert_rel_close(l.sensitivity_si(l_s_id), 1.0, 1.0e-13, "H.1 c(l_S)");
    assert_rel_close(
        l.sensitivity_si(delta_alpha_id),
        -l_s_m * theta_nom_k,
        1.0e-12,
        "H.1 c(delta_alpha)",
    );
    assert_rel_close(
        l.sensitivity_si(delta_theta_id),
        -l_s_m * alpha_s_si,
        1.0e-12,
        "H.1 c(delta_theta)",
    );
    assert_abs_close(
        l.sensitivity_si(alpha_s_id),
        0.0,
        1.0e-20,
        "H.1 first-order c(alpha_S) == 0",
    );
    assert_abs_close(
        l.sensitivity_si(theta_bar_id),
        0.0,
        1.0e-20,
        "H.1 first-order c(theta_bar) == 0",
    );

    // Exact analytical first-order combined standard uncertainty and Welch-Satterthwaite DOF.
    let u_dalpha_contrib = l_s_m * theta_nom_k.abs() * (1.0e-6 / 3.0_f64.sqrt());
    let u_dtheta_contrib = l_s_m * alpha_s_si * (0.05 / 3.0_f64.sqrt());
    let components = [
        (25.0e-9, 18.0_f64),
        (5.8e-9, 24.0),
        (3.9e-9, 5.0),
        (6.7e-9, 8.0),
        (u_dalpha_contrib, 50.0),
        (u_dtheta_contrib, 2.0),
    ];

    let expected_var_m2: f64 = components.iter().map(|&(u, _)| u * u).sum();
    let expected_uc_m = expected_var_m2.sqrt();
    let expected_nu_eff = (expected_var_m2 * expected_var_m2)
        / components
            .iter()
            .map(|&(u, nu)| u.powi(4) / nu)
            .sum::<f64>();

    let u_c = l.standard_uncertainty(model);
    let u_c_m = u_c.in_unit(meter);
    let u_c_nm = u_c.in_unit(nanometer);
    let nu_eff = l.effective_dof(model).unwrap();

    assert_abs_close(u_c_m, expected_uc_m, 1.0e-15, "H.1 exact u_c(l) [m]");
    assert_rel_close(u_c_m, expected_uc_m, 1.0e-12, "H.1 exact u_c(l) rel");
    assert_abs_close(u_c_nm, 31.664, 0.005, "H.1 u_c(l) ~ 31.7 nm");
    assert_abs_close(u_c_nm, 32.0, 0.5, "H.1 u_c(l) vs GUM H.1.6 32 nm");

    assert_rel_close(nu_eff, expected_nu_eff, 1.0e-12, "H.1 exact nu_eff");
    assert_abs_close(nu_eff, 16.75, 0.05, "H.1 nu_eff ~ 16.75");
    assert_eq!(
        nu_eff.floor() as u32,
        16,
        "H.1 GUM H.1.6 truncates nu_eff to 16"
    );

    // 99% confidence interval via Welch-Satterthwaite nu_eff.
    let ci99: ConfidenceInterval<Length> = l.confidence_interval(model, 0.99).unwrap();
    let expected_k99 = coverage_factor(0.99, expected_nu_eff).unwrap();
    let u99_nm = ci99.expanded_uncertainty.in_unit(nanometer);

    assert_eq!(ci99.confidence, 0.99);
    assert_rel_close(ci99.effective_dof, expected_nu_eff, 1.0e-12, "H.1 CI dof");
    assert_rel_close(ci99.coverage_factor, expected_k99, 1.0e-12, "H.1 CI k99");
    assert_abs_close(ci99.coverage_factor, 2.90, 0.02, "H.1 k99 ~ 2.90");
    assert_abs_close(u99_nm, 92.0, 0.5, "H.1 U99 ~ 92 nm");
    assert!(ci99.contains(l.nominal()));
    assert_abs_close(
        (ci99.upper - ci99.lower).in_unit(nanometer),
        2.0 * u99_nm,
        1.0e-6,
        "H.1 CI width",
    );

    // GUM H.1.6 truncated integer DOF (nu = 16): k_99 = 2.921, U_99 ~ 93 nm.
    let k99_trunc = coverage_factor(0.99, nu_eff.floor()).unwrap();
    let u99_trunc = l.expanded_uncertainty(model, k99_trunc).unwrap();

    assert_abs_close(k99_trunc, 2.921, 1.0e-3, "H.1 Table G.2 k99(16)");
    assert_abs_close(
        u99_trunc.in_unit(nanometer),
        92.48,
        0.05,
        "H.1 U99 with nu=16",
    );
    assert_abs_close(
        u99_trunc.in_unit(nanometer),
        93.0,
        0.6,
        "H.1 U99(16) vs GUM 93 nm",
    );

    // Variance budget accounts for all 6 active first-order sources and sums to 1.
    let budget = l.variance_budget(model);
    let frac_sum: f64 = budget.entries().iter().map(|e| e.fraction).sum();

    assert_eq!(budget.len(), 6);
    assert_abs_close(frac_sum, 1.0, 1.0e-12, "H.1 variance budget sum");
    assert_rel_close(
        budget.fraction_for(l_s_id),
        (25.0e-9_f64).powi(2) / expected_var_m2,
        1.0e-12,
        "H.1 l_S variance share",
    );
    assert_rel_close(
        budget.fraction_for(delta_theta_id),
        u_dtheta_contrib.powi(2) / expected_var_m2,
        1.0e-12,
        "H.1 delta_theta variance share",
    );
}

#[test]
fn gum_annex_h1_second_order_nonlinear_term() {
    let setup = build_annex_h1_model();
    let model = &setup.model;

    let d: Uncertain<Length> = &setup.d_bar + &setup.d_1 + &setup.d_2;
    let theta: Uncertain<TemperatureDifference> = &setup.theta_bar + &setup.delta_cyclic;
    let l_first_order: Uncertain<Length> = &setup.l_s + &d
        - &setup.l_s * (&setup.delta_alpha * &theta + &setup.alpha_s * &setup.delta_theta);

    let inputs: [(SourceId, f64); 9] = [
        (
            setup.l_s.sensitivities_si()[0].0,
            setup.l_s.nominal().in_unit(meter),
        ),
        (
            setup.d_bar.sensitivities_si()[0].0,
            setup.d_bar.nominal().in_unit(meter),
        ),
        (
            setup.d_1.sensitivities_si()[0].0,
            setup.d_1.nominal().in_unit(meter),
        ),
        (
            setup.d_2.sensitivities_si()[0].0,
            setup.d_2.nominal().in_unit(meter),
        ),
        (
            setup.alpha_s.sensitivities_si()[0].0,
            setup.alpha_s.nominal().in_unit(reciprocal_kelvin),
        ),
        (
            setup.theta_bar.sensitivities_si()[0].0,
            setup.theta_bar.nominal().in_unit(delta_kelvin),
        ),
        (
            setup.delta_cyclic.sensitivities_si()[0].0,
            setup.delta_cyclic.nominal().in_unit(delta_kelvin),
        ),
        (
            setup.delta_alpha.sensitivities_si()[0].0,
            setup.delta_alpha.nominal().in_unit(reciprocal_kelvin),
        ),
        (
            setup.delta_theta.sensitivities_si()[0].0,
            setup.delta_theta.nominal().in_unit(delta_kelvin),
        ),
    ];

    // Full nonlinear GUM §H.1.2 / §H.1.7 model:
    // l = l_S + (d_bar + d_1 + d_2) - l_S * (delta_alpha * (theta_bar + Delta) + alpha_S * delta_theta).
    let second_order: SecondOrderResult<Length> = model
        .propagate_second_order(&inputs, |p| {
            let ls = p[0];
            let d_sum = p[1] + p[2] + p[3];
            let a_s = p[4];
            let th = p[5] + p[6];
            let da = p[7];
            let dth = p[8];

            ls + d_sum - ls * (da * th + a_s * dth)
        })
        .unwrap();

    // Analytical second-order curvature variance 1/2 tr((H C)^2) = sum_{i < j} H_{ij}^2 u_i^2 u_j^2.
    let l_s_m = 50.0e-3 + 200.0e-9;
    let u_ls = 25.0e-9;
    let alpha_s_si = 11.5e-6;
    let u_alpha_s = 2.0e-6 / 3.0_f64.sqrt();
    let theta_nom = -0.1;
    let u_theta_sq = 0.2_f64.powi(2) + 0.5_f64.powi(2) / 2.0;
    let u_dalpha = 1.0e-6 / 3.0_f64.sqrt();
    let u_dtheta = 0.05 / 3.0_f64.sqrt();

    let gum_h17_main_curv_var = l_s_m
        * l_s_m
        * (u_dalpha * u_dalpha * u_theta_sq + u_alpha_s * u_alpha_s * u_dtheta * u_dtheta);
    let tiny_ls_cross_var = theta_nom * theta_nom * u_ls * u_ls * u_dalpha * u_dalpha
        + alpha_s_si * alpha_s_si * u_ls * u_ls * u_dtheta * u_dtheta;
    let expected_curv_var = gum_h17_main_curv_var + tiny_ls_cross_var;

    let first_std_si = l_first_order.standard_uncertainty_si(model);
    let expected_second_std_si = (first_std_si * first_std_si + expected_curv_var).sqrt();

    // Multilinear model with independent inputs has zero diagonal Hessian => zero mean bias.
    assert_abs_close(
        second_order.first_order_nominal().in_unit(millimeter),
        50.000_415,
        1.0e-12,
        "H.1.7 first-order nominal",
    );
    assert_abs_close(
        second_order.mean_bias().in_unit(nanometer),
        0.0,
        1.0e-15,
        "H.1.7 mean bias",
    );
    assert_abs_close(
        second_order.corrected_mean().in_unit(millimeter),
        50.000_415,
        1.0e-12,
        "H.1.7 corrected mean",
    );

    // First-order standard uncertainty from HyperDual matches typed Uncertain<Length> exactly.
    assert_rel_close(
        second_order.first_order_std().in_unit(meter),
        first_std_si,
        1.0e-12,
        "H.1.7 first-order std matches Uncertain<Length>",
    );

    // Second-order curvature variance matches exact analytical formula and GUM §H.1.7 (~12 nm).
    let curv_std_nm = second_order.curvature_variance_si().sqrt() * 1.0e9;
    let second_std_nm = second_order.second_order_std().in_unit(nanometer);

    assert_rel_close(
        second_order.curvature_variance_si(),
        expected_curv_var,
        1.0e-12,
        "H.1.7 exact curvature variance",
    );
    assert_rel_close(
        second_order.curvature_variance_si(),
        gum_h17_main_curv_var,
        1.0e-8,
        "H.1.7 curvature dominated by l_S^2[u^2(da)u^2(th) + u^2(a_S)u^2(dth)]",
    );
    assert_abs_close(curv_std_nm, 11.844, 0.01, "H.1.7 curvature std ~ 11.84 nm");
    assert_abs_close(curv_std_nm, 12.0, 0.25, "H.1.7 curvature std vs GUM 12 nm");

    assert_rel_close(
        second_order.second_order_std().in_unit(meter),
        expected_second_std_si,
        1.0e-12,
        "H.1.7 exact second-order std",
    );
    assert!(second_std_nm > second_order.first_order_std().in_unit(nanometer));
    assert_abs_close(second_std_nm, 33.806, 0.01, "H.1.7 total u_2 ~ 33.81 nm");
    assert_abs_close(second_std_nm, 34.0, 0.25, "H.1.7 total u_2 vs GUM 34 nm");
}

// ============================================================================
// JCGM 100:2008 Annex H.2 — Simultaneous measurement of resistance & reactance
// ============================================================================

#[test]
fn gum_annex_h2_impedance_correlated() {
    // Part A: Direct computation from the 5 simultaneous observations in GUM Table H.2.
    let v_obs = [5.007, 4.994, 5.005, 4.990, 4.999];
    let i_obs_ma = [19.663, 19.639, 19.640, 19.685, 19.678];
    let i_obs_a = i_obs_ma.map(|ma| ma * 1.0e-3);
    let phi_obs = [1.0456, 1.0438, 1.0468, 1.0428, 1.0433];

    let (means, cov_obs) = sample_covariance_of_mean(&[&v_obs, &i_obs_a, &phi_obs]);
    let s_v = cov_obs[0][0].sqrt();
    let s_i = cov_obs[1][1].sqrt();
    let s_phi = cov_obs[2][2].sqrt();
    let r_vi = cov_obs[0][1] / (s_v * s_i);
    let r_vphi = cov_obs[0][2] / (s_v * s_phi);
    let r_iphi = cov_obs[1][2] / (s_i * s_phi);

    // Verify sample means, standard uncertainties, and correlations against GUM Table H.2.
    assert_abs_close(means[0], 4.9990, 1.0e-12, "H.2 Table H.2 mean V");
    assert_abs_close(s_v, 0.0032, 1.0e-4, "H.2 Table H.2 u(V)");
    assert_abs_close(
        means[1] * 1.0e3,
        19.661,
        1.0e-12,
        "H.2 Table H.2 mean I [mA]",
    );
    assert_abs_close(s_i * 1.0e3, 0.0095, 1.0e-4, "H.2 Table H.2 u(I) [mA]");
    assert_abs_close(means[2], 1.04446, 1.0e-12, "H.2 Table H.2 mean phi");
    assert_abs_close(s_phi, 0.00075, 1.0e-5, "H.2 Table H.2 u(phi)");
    assert_abs_close(r_vi, -0.36, 0.01, "H.2 Table H.2 r(V, I)");
    assert_abs_close(r_vphi, 0.86, 0.01, "H.2 Table H.2 r(V, phi)");
    assert_abs_close(r_iphi, -0.65, 0.01, "H.2 Table H.2 r(I, phi)");

    let mut model_obs = UncertaintyModel::new();
    let ids = model_obs
        .correlated_sources(["V", "I", "phi"], cov_obs)
        .unwrap();

    let v: Uncertain<Voltage> = model_obs.bind_source_si(means[0] * volt, ids[0]).unwrap();
    let i: Uncertain<Current> = model_obs.bind_source_si(means[1] * ampere, ids[1]).unwrap();
    let phi: Uncertain<Angle> = model_obs.bind_source_si(means[2] * radian, ids[2]).unwrap();

    let (sin_phi, cos_phi) = phi.sin_cos();
    let z: Uncertain<Resistance> = &v / &i;
    let r: Uncertain<Resistance> = &z * &cos_phi;
    let x: Uncertain<Resistance> = &z * &sin_phi;

    // Verify nominal values, standard uncertainties, and output correlations against Table H.4.
    assert_abs_close(r.nominal().in_unit(ohm), 127.732, 0.001, "H.2 Table H.4 R");
    assert_abs_close(
        r.standard_uncertainty(&model_obs).in_unit(ohm),
        0.071,
        0.001,
        "H.2 Table H.4 u(R)",
    );
    assert_abs_close(x.nominal().in_unit(ohm), 219.847, 0.001, "H.2 Table H.4 X");
    assert_abs_close(
        x.standard_uncertainty(&model_obs).in_unit(ohm),
        0.295,
        0.001,
        "H.2 Table H.4 u(X)",
    );
    assert_abs_close(z.nominal().in_unit(ohm), 254.260, 0.001, "H.2 Table H.4 Z");
    assert_abs_close(
        z.standard_uncertainty(&model_obs).in_unit(ohm),
        0.236,
        0.001,
        "H.2 Table H.4 u(Z)",
    );

    let r_rx = r.correlation(&model_obs, &x).unwrap();
    let r_rz = r.correlation(&model_obs, &z).unwrap();
    let r_xz = x.correlation(&model_obs, &z).unwrap();

    assert_abs_close(r_rx, -0.588, 0.001, "H.2 Table H.4 r(R, X)");
    assert_abs_close(r_rz, -0.485, 0.001, "H.2 Table H.4 r(R, Z)");
    assert_abs_close(r_xz, 0.993, 0.001, "H.2 Table H.4 r(X, Z)");

    // Verify 3x3 joint output covariance matrix matches pairwise covariances, is symmetric,
    // and is symmetric positive semidefinite (rank 2 because Z = hypot(R, X)).
    let outputs = [r.clone(), x.clone(), z.clone()];
    let cov_out = model_obs.covariance_matrix_si(&outputs);

    assert_eq!(cov_out.shape(), (3, 3));

    for a in 0..3 {
        assert!(cov_out[(a, a)] > 0.0, "H.2 positive diagonal variance");

        for b in 0..3 {
            let pairwise = outputs[a].covariance_si(&model_obs, &outputs[b]);

            assert_abs_close(
                cov_out[(a, b)],
                pairwise,
                1.0e-14,
                "H.2 covariance_matrix_si matches covariance_si",
            );
            assert_abs_close(
                cov_out[(a, b)],
                cov_out[(b, a)],
                1.0e-15,
                "H.2 covariance_matrix_si symmetry",
            );
        }
    }

    // All 2x2 principal minors are strictly positive; 3x3 determinant vanishes (rank 2).
    let minor_01 = cov_out[(0, 0)] * cov_out[(1, 1)] - cov_out[(0, 1)].powi(2);
    let minor_02 = cov_out[(0, 0)] * cov_out[(2, 2)] - cov_out[(0, 2)].powi(2);
    let minor_12 = cov_out[(1, 1)] * cov_out[(2, 2)] - cov_out[(1, 2)].powi(2);
    let det_3x3 = cov_out[(0, 0)] * minor_12
        - cov_out[(0, 1)] * (cov_out[(0, 1)] * cov_out[(2, 2)] - cov_out[(1, 2)] * cov_out[(0, 2)])
        + cov_out[(0, 2)] * (cov_out[(0, 1)] * cov_out[(1, 2)] - cov_out[(1, 1)] * cov_out[(0, 2)]);

    assert!(minor_01 > 0.0 && minor_02 > 0.0 && minor_12 > 0.0);
    assert_abs_close(det_3x3, 0.0, 1.0e-12, "H.2 rank-2 singular 3x3 det");

    // Tangent null vector w = [cos(phi), sin(phi), -1] satisfies w^T C_out w = 0,
    // and C_out passes UncertaintyModel's pivoted-Cholesky PSD validation.
    let w = [means[2].cos(), means[2].sin(), -1.0];
    let mut quad_null = 0.0_f64;

    for a in 0..3 {
        for b in 0..3 {
            quad_null += w[a] * cov_out[(a, b)] * w[b];
        }
    }

    assert_abs_close(quad_null, 0.0, 1.0e-14, "H.2 nullspace quadratic form");
    assert!(
        UncertaintyModel::new()
            .correlated_sources(["R", "X", "Z"], &cov_out)
            .is_ok(),
        "H.2 output covariance must pass PSD validation"
    );

    // Exact shared-source cancellation identities: hypot(R, X) == Z and atan2(X, R) == phi.
    assert_abs_close(
        (&r.hypot(&x) - &z)
            .standard_uncertainty(&model_obs)
            .in_unit(ohm),
        0.0,
        1.0e-12,
        "H.2 hypot(R, X) - Z cancels correlation",
    );
    assert_abs_close(
        (x.atan2_angle(&r) - &phi)
            .standard_uncertainty(&model_obs)
            .in_unit(radian),
        0.0,
        1.0e-12,
        "H.2 atan2(X, R) - phi cancels correlation",
    );

    // Part B: Propagate from the rounded GUM §H.2.2 summary values and correlation coefficients.
    let v0 = 4.9990;
    let u_v0 = 0.0032;
    let i0 = 19.661e-3;
    let u_i0 = 0.0095e-3;
    let phi0 = 1.04446;
    let u_phi0 = 0.00075;
    let cov_summary = [
        [u_v0 * u_v0, -0.36 * u_v0 * u_i0, 0.86 * u_v0 * u_phi0],
        [-0.36 * u_v0 * u_i0, u_i0 * u_i0, -0.65 * u_i0 * u_phi0],
        [0.86 * u_v0 * u_phi0, -0.65 * u_i0 * u_phi0, u_phi0 * u_phi0],
    ];

    let mut model_sum = UncertaintyModel::new();
    let ids_sum = model_sum
        .correlated_sources(["V", "I", "phi"], cov_summary)
        .unwrap();

    let v_s: Uncertain<Voltage> = model_sum.bind_source_si(v0 * volt, ids_sum[0]).unwrap();
    let i_s: Uncertain<Current> = model_sum.bind_source_si(i0 * ampere, ids_sum[1]).unwrap();
    let phi_s: Uncertain<Angle> = model_sum.bind_source_si(phi0 * radian, ids_sum[2]).unwrap();

    let (sin_s, cos_s) = phi_s.sin_cos();
    let z_s: Uncertain<Resistance> = &v_s / &i_s;
    let r_s: Uncertain<Resistance> = &z_s * &cos_s;
    let x_s: Uncertain<Resistance> = &z_s * &sin_s;

    // Exact analytical J * C_summary * J^T cross-check.
    let j_exact = [
        [
            phi0.cos() / i0,
            -(v0 / (i0 * i0)) * phi0.cos(),
            -(v0 / i0) * phi0.sin(),
        ],
        [
            phi0.sin() / i0,
            -(v0 / (i0 * i0)) * phi0.sin(),
            (v0 / i0) * phi0.cos(),
        ],
        [1.0 / i0, -(v0 / (i0 * i0)), 0.0],
    ];
    let mut c_expected = [[0.0_f64; 3]; 3];

    for a in 0..3 {
        for b in 0..3 {
            let mut sum = 0.0_f64;

            for p in 0..3 {
                for q in 0..3 {
                    sum += j_exact[a][p] * cov_summary[p][q] * j_exact[b][q];
                }
            }

            c_expected[a][b] = sum;
        }
    }

    let cov_sum_out = model_sum.covariance_matrix_si(&[r_s.clone(), x_s.clone(), z_s.clone()]);

    for a in 0..3 {
        for b in 0..3 {
            assert_rel_close(
                cov_sum_out[(a, b)],
                c_expected[a][b],
                1.0e-12,
                "H.2 summary J C J^T",
            );
        }
    }

    // Rounded summary inputs agree with Table H.4 within input-rounding tolerance.
    assert_abs_close(
        r_s.standard_uncertainty(&model_sum).in_unit(ohm),
        0.071,
        0.0015,
        "H.2 summary u(R) vs Table H.4",
    );
    assert_abs_close(
        x_s.standard_uncertainty(&model_sum).in_unit(ohm),
        0.295,
        0.0015,
        "H.2 summary u(X) vs Table H.4",
    );
    assert_abs_close(
        z_s.standard_uncertainty(&model_sum).in_unit(ohm),
        0.236,
        0.0015,
        "H.2 summary u(Z) vs Table H.4",
    );
    assert_abs_close(
        r_s.correlation(&model_sum, &x_s).unwrap(),
        -0.588,
        0.005,
        "H.2 summary r(R, X) vs Table H.4",
    );
    assert_abs_close(
        r_s.correlation(&model_sum, &z_s).unwrap(),
        -0.485,
        0.007,
        "H.2 summary r(R, Z) vs Table H.4",
    );
    assert_abs_close(
        x_s.correlation(&model_sum, &z_s).unwrap(),
        0.993,
        0.001,
        "H.2 summary r(X, Z) vs Table H.4",
    );

    // Correlated variance budgets for all three impedance outputs sum to 1.
    for out in [&r_s, &x_s, &z_s] {
        let frac_sum: f64 = out
            .variance_budget(&model_sum)
            .entries()
            .iter()
            .map(|e| e.fraction)
            .sum();

        assert_abs_close(frac_sum, 1.0, 1.0e-12, "H.2 correlated budget sum");
    }
}

// ============================================================================
// JCGM 100:2008 Annex H.3 — Calibration of a thermometer
// ============================================================================

#[test]
fn gum_annex_h3_thermometer_calibration() {
    // Exact 11 calibration data pairs (t_k, b_k) from GUM Table H.6 with t_0 = 20 °C.
    let t_0 = celsius.at(20.0);
    let t_k = [
        21.521, 22.012, 22.512, 23.003, 23.507, 23.999, 24.513, 25.002, 25.503, 26.010, 26.511,
    ]
    .map(|c| celsius.at(c));
    let b_k = [
        -0.171, -0.169, -0.166, -0.159, -0.164, -0.165, -0.156, -0.157, -0.159, -0.161, -0.160,
    ]
    .map(|c| c * delta_celsius);

    // Ordinary least-squares fit of b(t) = y_1 + y_2 * (t - t_0).
    let x_k: Vec<f64> = t_k
        .iter()
        .map(|&t| (t - t_0).in_unit(delta_celsius))
        .collect();
    let y_k: Vec<f64> = b_k.iter().map(|&b| b.in_unit(delta_celsius)).collect();
    let n = x_k.len();
    let n_f = n as f64;
    let mean_x = sample_mean(&x_k);
    let mean_y = sample_mean(&y_k);

    let s_xx: f64 = x_k.iter().map(|&x| (x - mean_x).powi(2)).sum();
    let s_xy: f64 = x_k
        .iter()
        .zip(y_k.iter())
        .map(|(&x, &y)| (x - mean_x) * (y - mean_y))
        .sum();

    let y2_hat = s_xy / s_xx;
    let y1_hat = mean_y - y2_hat * mean_x;

    let rss: f64 = x_k
        .iter()
        .zip(y_k.iter())
        .map(|(&x, &y)| (y - (y1_hat + y2_hat * x)).powi(2))
        .sum();
    let s_sq = rss / ((n - 2) as f64);
    let s = s_sq.sqrt();

    let var_y2 = s_sq / s_xx;
    let var_y1 = s_sq * (1.0 / n_f + (mean_x * mean_x) / s_xx);
    let cov_y12 = -s_sq * mean_x / s_xx;
    let u_y1 = var_y1.sqrt();
    let u_y2 = var_y2.sqrt();
    let r_y12 = cov_y12 / (u_y1 * u_y2);

    // Verify OLS parameter estimates and uncertainties against GUM §H.3.3.
    assert_abs_close(y1_hat, -0.1712, 1.0e-4, "H.3 intercept y1");
    assert_abs_close(u_y1, 0.0029, 1.0e-4, "H.3 u(y1)");
    assert_abs_close(y2_hat, 0.00218, 1.0e-5, "H.3 slope y2");
    assert_abs_close(u_y2, 0.00067, 1.0e-5, "H.3 u(y2)");
    assert_abs_close(s, 0.0035, 1.0e-4, "H.3 residual std s");
    assert_abs_close(r_y12, -0.930, 1.0e-3, "H.3 r(y1, y2)");

    // Register correlated (y1, y2) with UncertaintyModel::correlated_pair.
    let mut model = UncertaintyModel::new();
    let (y1, y2): (Uncertain<TemperatureDifference>, Uncertain<Number>) = model
        .correlated_pair(
            "y1",
            y1_hat * delta_celsius,
            u_y1 * delta_celsius,
            "y2",
            Number::from(y2_hat),
            Number::from(u_y2),
            r_y12,
        )
        .unwrap();

    // Evaluate calibration correction b(t) = y1 + y2 * (t - t0) at t = 30 °C (GUM §H.3.6).
    let t_eval = celsius.at(30.0);
    let dt: TemperatureDifference = t_eval - t_0;
    let b_30: Uncertain<TemperatureDifference> = &y1 + &y2 * dt;

    let dt_k = dt.in_unit(delta_kelvin);
    let expected_b30 = y1_hat + y2_hat * dt_k;
    let expected_u_b30 = (var_y1 + dt_k * dt_k * var_y2 + 2.0 * dt_k * cov_y12).sqrt();

    assert_rel_close(
        b_30.nominal().in_unit(delta_celsius),
        expected_b30,
        1.0e-12,
        "H.3 exact b(30 °C)",
    );
    assert_abs_close(
        b_30.nominal().in_unit(delta_celsius),
        -0.1494,
        1.0e-4,
        "H.3 b(30 °C) vs GUM -0.1494 °C",
    );
    assert_rel_close(
        b_30.standard_uncertainty(&model).in_unit(delta_celsius),
        expected_u_b30,
        1.0e-12,
        "H.3 exact u(b(30 °C))",
    );
    assert_abs_close(
        b_30.standard_uncertainty(&model).in_unit(delta_celsius),
        0.0041,
        1.0e-4,
        "H.3 u(b(30 °C)) vs GUM 0.0041 °C",
    );

    // Affine temperature calibration: t_cal = t + b(t) yields Uncertain<Temperature>
    // with matching linear TemperatureDifference uncertainty in both operand orders.
    let t_cal_left: Uncertain<Temperature> = t_eval + &b_30;
    let t_cal_right: Uncertain<Temperature> = &b_30 + t_eval;

    assert_abs_close(
        t_cal_left.nominal().in_unit(celsius),
        30.0 + expected_b30,
        1.0e-12,
        "H.3 calibrated temperature nominal [°C]",
    );
    assert_rel_close(
        t_cal_left
            .standard_uncertainty(&model)
            .in_unit(delta_kelvin),
        expected_u_b30,
        1.0e-12,
        "H.3 calibrated temperature uncertainty [ΔK]",
    );
    assert_abs_close(
        (t_cal_left - t_cal_right)
            .standard_uncertainty(&model)
            .in_unit(delta_kelvin),
        0.0,
        1.0e-15,
        "H.3 affine addition commutativity cancels uncertainty",
    );

    // At the data centroid t_bar, negative correlation r(y1, y2) collapses uncertainty
    // to its minimum s / sqrt(n) (GUM §H.3.4).
    let t_bar = t_0 + mean_x * delta_celsius;
    let b_bar: Uncertain<TemperatureDifference> = &y1 + &y2 * (t_bar - t_0);

    assert_rel_close(
        b_bar.nominal().in_unit(delta_celsius),
        mean_y,
        1.0e-12,
        "H.3 b(t_bar) == mean(b_k)",
    );
    assert_rel_close(
        b_bar.standard_uncertainty(&model).in_unit(delta_celsius),
        s / n_f.sqrt(),
        1.0e-12,
        "H.3 u(b(t_bar)) == s / sqrt(n)",
    );

    // Ignoring r(y1, y2) = -0.930 severely overestimates u(b(30 °C)) (~0.0073 °C vs 0.0041 °C).
    let u_b30_uncorrelated = (var_y1 + dt_k * dt_k * var_y2).sqrt();
    assert!(b_30.standard_uncertainty(&model).in_unit(delta_celsius) < 0.6 * u_b30_uncorrelated);

    // Variance budget sums to 1.0 even with strong negative off-diagonal covariance.
    let budget = b_30.variance_budget(&model);
    let frac_sum: f64 = budget.entries().iter().map(|e| e.fraction).sum();

    assert_eq!(budget.len(), 2);
    assert_abs_close(frac_sum, 1.0, 1.0e-12, "H.3 correlated budget sum");
}

// ============================================================================
// JCGM 100:2008 Annex H.4 — Measurement of radioactivity
// ============================================================================

#[test]
fn gum_annex_h4_radioactivity_counting() {
    let mut model = UncertaintyModel::new();

    // Source + background gross counts over n_s = 10 counting intervals of t_s = 60 s,
    // and background counts over n_b = 6 intervals of t_b = 120 s.
    // Counts are Poisson-consistent (Fano dispersion index s^2 / mean ≈ 1.0).
    let t_s = 60.0 * second;
    let t_b = 120.0 * second;
    let gross_counts: [f64; 10] = [
        14_200.0, 14_264.0, 14_328.0, 14_371.0, 14_400.0, 14_429.0, 14_472.0, 14_536.0, 14_600.0,
        14_400.0,
    ];
    let bg_counts: [f64; 6] = [1_388.0, 1_412.0, 1_430.0, 1_450.0, 1_468.0, 1_492.0];

    let gross_rates: [Activity; 10] = gross_counts.map(|c| (c / t_s.in_unit(second)) * becquerel);
    let bg_rates: [Activity; 6] = bg_counts.map(|c| (c / t_b.in_unit(second)) * becquerel);

    let (r_gross, dof_gross): (Uncertain<Activity>, f64) =
        model.type_a_mean("R_gross", &gross_rates).unwrap();
    let (r_bg, dof_bg): (Uncertain<Activity>, f64) = model.type_a_mean("R_bg", &bg_rates).unwrap();

    assert_eq!(dof_gross, 9.0);
    assert_eq!(dof_bg, 5.0);

    // Background-subtracted net counting rate (typed Uncertain<Activity>).
    let r_net: Uncertain<Activity> = &r_gross - &r_bg;

    // Radioactive decay correction exp(lambda * t_d) with typed InverseTime and Time:
    // Tc-99m half-life T_{1/2} = 6.0067 h +/- 36 s (Type B, nu = inf),
    // elapsed time t_d = 3.0 h with rectangular half-width 5 s (Type B, nu = inf).
    let t_half = model
        .independent("T_half", 6.0067 * hour, 36.0 * second)
        .unwrap();
    let elapsed_time = model
        .type_b_rectangular("t_d", 3.0 * hour, 5.0 * second)
        .unwrap();
    let lambda: Uncertain<InverseTime> = Number::from(LN_2) / &t_half;
    let decay_factor: Uncertain<Number> = (&lambda * &elapsed_time).exp();

    // Detector calibration efficiency eps = 0.245 +/- 0.0008 (Type B, nu = 25).
    let efficiency = model
        .independent_with_dof(
            "efficiency",
            Number::from(0.245),
            Number::from(0.0008),
            Some(25.0),
        )
        .unwrap();

    // Reference-epoch radionuclide activity A_0 = ((R_gross - R_bg) / eps) * exp(lambda * t_d).
    let activity: Uncertain<Activity> = (&r_net / &efficiency) * &decay_factor;

    // Explicitly verify nominal kind preservation: Activity (Bq) != Frequency (Hz),
    // despite sharing identical SI dimension T^-1.
    assert_ne!(TypeId::of::<Activity>(), TypeId::of::<Frequency>());
    assert_ne!(
        TypeId::of::<Uncertain<Activity>>(),
        TypeId::of::<Uncertain<Frequency>>()
    );
    assert_eq!(<kinds::Activity as LinearKind>::SI_UNIT, "Bq");
    assert_eq!(<kinds::Frequency as LinearKind>::DISPLAY_SYMBOL, "Hz");

    let r_gross_id = r_gross.sensitivities_si()[0].0;
    let r_bg_id = r_bg.sensitivities_si()[0].0;
    let t_half_id = t_half.sensitivities_si()[0].0;
    let t_d_id = elapsed_time.sensitivities_si()[0].0;
    let eff_id = efficiency.sensitivities_si()[0].0;

    assert!(
        model
            .bind_source::<Activity>(240.0 * becquerel, r_gross_id)
            .is_ok()
    );
    assert_eq!(
        model
            .bind_source::<Frequency>(240.0 * hertz, r_gross_id)
            .unwrap_err(),
        UncertaintyError::KindMismatch
    );

    let formatted = format!("{:.1}", activity.nominal().display_in(becquerel));
    assert!(
        formatted.ends_with(" Bq"),
        "expected Activity formatted in Bq, got {formatted}"
    );

    // Independent analytical verification of nominal activity, combined uncertainty,
    // Welch-Satterthwaite effective DOF, confidence interval, and variance budget.
    let rg_nom = r_gross.nominal().in_unit(becquerel);
    let rb_nom = r_bg.nominal().in_unit(becquerel);
    let u_rg = r_gross.standard_uncertainty(&model).in_unit(becquerel);
    let u_rb = r_bg.standard_uncertainty(&model).in_unit(becquerel);

    let t_half_s = 6.0067 * 3600.0;
    let u_t_half_s = 36.0;
    let t_d_s = 3.0 * 3600.0;
    let u_t_d_s = 5.0 / 3.0_f64.sqrt();
    let lam_si = LN_2 / t_half_s;
    let decay_nom = (lam_si * t_d_s).exp();
    let eps_nom = 0.245;
    let u_eps = 0.0008;

    let expected_a0 = ((rg_nom - rb_nom) / eps_nom) * decay_nom;

    let contrib_rg = (decay_nom / eps_nom) * u_rg;
    let contrib_rb = (decay_nom / eps_nom) * u_rb;
    let contrib_eps = (expected_a0 / eps_nom) * u_eps;
    let contrib_thalf = (expected_a0 * lam_si * t_d_s / t_half_s) * u_t_half_s;
    let contrib_td = (expected_a0 * lam_si) * u_t_d_s;

    let expected_var = contrib_rg.powi(2)
        + contrib_rb.powi(2)
        + contrib_eps.powi(2)
        + contrib_thalf.powi(2)
        + contrib_td.powi(2);
    let expected_u_a0 = expected_var.sqrt();
    let expected_nu_eff = (expected_var * expected_var)
        / (contrib_rg.powi(4) / 9.0 + contrib_rb.powi(4) / 5.0 + contrib_eps.powi(4) / 25.0);

    assert_rel_close(
        activity.nominal().in_unit(becquerel),
        expected_a0,
        1.0e-12,
        "H.4 nominal activity [Bq]",
    );
    assert_rel_close(
        activity.standard_uncertainty(&model).in_unit(becquerel),
        expected_u_a0,
        1.0e-12,
        "H.4 combined standard uncertainty u_c(A_0) [Bq]",
    );

    let nu_eff = activity.effective_dof(&model).unwrap();
    let ci95: ConfidenceInterval<Activity> = activity.confidence_interval(&model, 0.95).unwrap();
    let expected_k95 = coverage_factor(0.95, expected_nu_eff).unwrap();

    assert_rel_close(nu_eff, expected_nu_eff, 1.0e-12, "H.4 nu_eff");
    assert!(nu_eff > 25.0 && nu_eff.is_finite());
    assert_rel_close(ci95.coverage_factor, expected_k95, 1.0e-12, "H.4 k95");
    assert_rel_close(
        ci95.expanded_uncertainty.in_unit(becquerel),
        expected_k95 * expected_u_a0,
        1.0e-12,
        "H.4 U95 [Bq]",
    );
    assert!(ci95.contains(activity.nominal()));

    // Variance budget across all 5 uncertainty sources sums to 1.0 and matches analytical shares.
    let budget = activity.variance_budget(&model);
    let frac_sum: f64 = budget.entries().iter().map(|e| e.fraction).sum();

    assert_eq!(budget.len(), 5);
    assert_abs_close(frac_sum, 1.0, 1.0e-12, "H.4 variance budget sum");
    assert_rel_close(
        budget.fraction_for(r_gross_id),
        contrib_rg.powi(2) / expected_var,
        1.0e-12,
        "H.4 R_gross budget fraction",
    );
    assert_rel_close(
        budget.fraction_for(r_bg_id),
        contrib_rb.powi(2) / expected_var,
        1.0e-12,
        "H.4 R_bg budget fraction",
    );
    assert_rel_close(
        budget.fraction_for(eff_id),
        contrib_eps.powi(2) / expected_var,
        1.0e-12,
        "H.4 efficiency budget fraction",
    );
    assert_rel_close(
        budget.fraction_for(t_half_id),
        contrib_thalf.powi(2) / expected_var,
        1.0e-12,
        "H.4 T_half budget fraction",
    );
    assert_rel_close(
        budget.fraction_for(t_d_id),
        contrib_td.powi(2) / expected_var,
        1.0e-12,
        "H.4 t_d budget fraction",
    );

    // Cross-check Type-A replicate variance against the Poisson counting variance
    // u_Poisson(R_net) = sqrt(N_s / T_s^2 + N_b / T_b^2) over total counting intervals.
    let n_s_tot: f64 = gross_counts.iter().sum();
    let n_b_tot: f64 = bg_counts.iter().sum();
    let t_s_tot = (gross_counts.len() as f64) * t_s.in_unit(second);
    let t_b_tot = (bg_counts.len() as f64) * t_b.in_unit(second);

    let mut poisson_model = UncertaintyModel::new();
    let r_gross_poisson = poisson_model
        .independent(
            "R_gross_poisson",
            (n_s_tot / t_s_tot) * becquerel,
            (n_s_tot.sqrt() / t_s_tot) * becquerel,
        )
        .unwrap();
    let r_bg_poisson = poisson_model
        .independent(
            "R_bg_poisson",
            (n_b_tot / t_b_tot) * becquerel,
            (n_b_tot.sqrt() / t_b_tot) * becquerel,
        )
        .unwrap();
    let r_net_poisson: Uncertain<Activity> = &r_gross_poisson - &r_bg_poisson;
    let expected_u_net_poisson =
        (n_s_tot / (t_s_tot * t_s_tot) + n_b_tot / (t_b_tot * t_b_tot)).sqrt();

    assert_rel_close(
        r_net_poisson
            .standard_uncertainty(&poisson_model)
            .in_unit(becquerel),
        expected_u_net_poisson,
        1.0e-12,
        "H.4 Poisson u(R_net)",
    );
    assert_rel_close(
        r_net.standard_uncertainty(&model).in_unit(becquerel),
        expected_u_net_poisson,
        5.0e-3,
        "H.4 Type-A u(R_net) consistent with Poisson statistics",
    );
}
