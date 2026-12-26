//! Integration tests for uncertainty propagation.

use thaum::f64::*;
use thaum_uncertainty::{Uncertain, UncertaintyError, UncertaintyModel};

#[test]
fn uncertain_size_is_compact() {
    assert!(
        std::mem::size_of::<Uncertain<f64>>() <= 48,
        "Uncertain<f64> size was {} bytes (expected <= 48)",
        std::mem::size_of::<Uncertain<f64>>()
    );
}

#[test]
fn rank_one_outer_product_covariances_are_accepted() {
    let mut model = UncertaintyModel::new();
    let scales = [
        0.1_f64, 0.2, 0.3, 0.7, 0.9, 1.1, 1.3, 1.7, 2.3, 3.1, 5.7, 7.3, 11.1, 13.7, 17.9, 23.3,
        31.7, 43.1, 71.9,
    ];
    for i in 0..scales.len() {
        for j in (i + 1)..scales.len() {
            let sa = scales[i];
            let sb = scales[j];
            let cov = [[sa * sa, sa * sb], [sa * sb, sb * sb]];
            let g = model
                .correlated_group(["a", "b"], [0.0_f64, 0.0], cov)
                .unwrap_or_else(|e| panic!("rank-1 ({sa}, {sb}) failed: {e:?}"));
            let null = sb * &g[0] - sa * &g[1];
            assert!(
                null.variance_si(&model) <= 16.0 * f64::EPSILON * (sa * sb).powi(2),
                "null variance too large for ({sa}, {sb}): {}",
                null.variance_si(&model)
            );
        }
    }

    // 3x3 rank-1 outer product.
    let s = [0.3_f64, 0.7, 1.3];
    let cov3 = [
        [s[0] * s[0], s[0] * s[1], s[0] * s[2]],
        [s[1] * s[0], s[1] * s[1], s[1] * s[2]],
        [s[2] * s[0], s[2] * s[1], s[2] * s[2]],
    ];
    let g3 = model
        .correlated_group(["a", "b", "c"], [0.0_f64; 3], cov3)
        .unwrap();
    let sum = &g3[0] + &g3[1] + &g3[2];
    assert!((sum.standard_uncertainty_si(&model) - (s[0] + s[1] + s[2])).abs() < 1e-13);
}

#[test]
fn variance_budget_handles_tiny_and_huge_correlated_scales() {
    for scale in [1e-200_f64, 1e150_f64] {
        let mut model = UncertaintyModel::new();
        let (a, b) = model
            .correlated_pair("a", 0.0_f64, scale, "b", 0.0_f64, scale, 0.5)
            .unwrap();
        let sum = &a + &b;
        let budget = sum.try_variance_budget(&model).unwrap();
        assert_eq!(budget.len(), 2);
        let total_frac: f64 = budget.entries().iter().map(|e| e.fraction).sum();
        assert!(
            (total_frac - 1.0).abs() < 1e-12,
            "scale={scale:e}: total_frac={total_frac}"
        );
        for entry in budget.entries() {
            assert!((entry.fraction - 0.5).abs() < 1e-12);
        }
    }
}

#[test]
fn elementary_functions_match_finite_differences() {
    let mut model = UncertaintyModel::new();
    let x = model.independent("x", 0.4_f64, 1e-3).unwrap();
    let y = model.independent("y", 1.7_f64, 2e-3).unwrap();
    let check_deriv = |actual: &Uncertain<f64>, f: fn(f64) -> f64, x0: f64, name: &str| {
        let h = 1e-7;
        let expected_d = (f(x0 + h) - f(x0 - h)) / (2.0 * h);
        let actual_d = actual.sensitivity_si(x.sensitivities_si()[0].0);
        assert!(
            (actual_d - expected_d).abs() < 1e-7 * expected_d.abs().max(1.0),
            "{name}: actual={actual_d}, expected={expected_d}"
        );
    };

    check_deriv(&x.tan(), f64::tan, 0.4, "tan");
    check_deriv(&x.asin(), f64::asin, 0.4, "asin");
    check_deriv(&x.acos(), f64::acos, 0.4, "acos");
    check_deriv(&x.atan(), f64::atan, 0.4, "atan");
    check_deriv(&x.sinh(), f64::sinh, 0.4, "sinh");
    check_deriv(&x.cosh(), f64::cosh, 0.4, "cosh");
    check_deriv(&x.tanh(), f64::tanh, 0.4, "tanh");
    check_deriv(&x.exp2(), f64::exp2, 0.4, "exp2");
    check_deriv(&x.log10(), f64::log10, 0.4, "log10");
    check_deriv(&x.log2(), f64::log2, 0.4, "log2");

    // powf with uncertain base and uncertain exponent
    let p = y.powf(&x);
    let h = 1e-7;
    let dy_num = ((1.7 + h_f(h)).powf(0.4) - (1.7 - h_f(h)).powf(0.4)) / (2.0 * h);
    let dx_num = (1.7_f64.powf(0.4 + h) - 1.7_f64.powf(0.4 - h)) / (2.0 * h);
    assert!((p.sensitivity_si(y.sensitivities_si()[0].0) - dy_num).abs() < 1e-7);
    assert!((p.sensitivity_si(x.sensitivities_si()[0].0) - dx_num).abs() < 1e-7);

    // Typed angle tan & inverse angle functions
    let angle = model
        .independent("theta", 0.4 * radian, 0.01 * radian)
        .unwrap();
    let t = angle.tan();
    let expected_t_std = 0.01 / (0.4_f64.cos().powi(2));
    assert!((t.standard_uncertainty_si(&model) - expected_t_std).abs() < 1e-12);
    let recovered = x.sin().asin_angle();
    assert!((recovered.nominal().in_unit(radian) - 0.4).abs() < 1e-12);
    assert!((recovered.standard_uncertainty_si(&model) - 1e-3).abs() < 1e-12);

    // Typed hypot & abs
    let lx = model.independent("lx", 3.0 * meter, 0.03 * meter).unwrap();
    let ly = model.independent("ly", -4.0 * meter, 0.04 * meter).unwrap();
    let hyp = lx.hypot(&ly);
    assert!((hyp.nominal().in_unit(meter) - 5.0).abs() < 1e-12);
    let expected_hyp_u = ((0.6 * 0.03_f64).powi(2) + (0.8 * 0.04_f64).powi(2)).sqrt();
    assert!((hyp.standard_uncertainty_si(&model) - expected_hyp_u).abs() < 1e-12);

    let abs_y = ly.abs();
    assert_eq!(abs_y.nominal(), 4.0 * meter);
    assert!((abs_y.standard_uncertainty_si(&model) - 0.04).abs() < 1e-12);
    assert_eq!(abs_y.correlation(&model, &ly), Some(-1.0));
}

fn h_f(h: f64) -> f64 {
    h
}

#[test]
fn gum_type_a_type_b_expanded_and_welch_satterthwaite() {
    let mut model = UncertaintyModel::new();
    let samples = [
        10.1 * volt,
        10.2 * volt,
        9.9 * volt,
        10.0 * volt,
        10.3 * volt,
    ];
    let (v_a, dof_a) = model.type_a_mean("V_meas", &samples).unwrap();
    assert_eq!(dof_a, 4.0);
    assert!((v_a.nominal().in_unit(volt) - 10.1).abs() < 1e-12);
    // Sample variance s^2 = (0 + 0.01 + 0.04 + 0.01 + 0.04)/4 = 0.025; u_mean = sqrt(0.025/5) = sqrt(0.005)
    assert!((v_a.standard_uncertainty_si(&model) - 0.005_f64.sqrt()).abs() < 1e-12);

    let v_b_rect = model
        .type_b_rectangular("V_spec", 0.0 * volt, 0.05 * volt)
        .unwrap();
    assert!((v_b_rect.standard_uncertainty_si(&model) - 0.05 / 3.0_f64.sqrt()).abs() < 1e-12);

    let v_b_tri = model
        .type_b_triangular("V_tri", 0.0 * volt, 0.06 * volt)
        .unwrap();
    assert!((v_b_tri.standard_uncertainty_si(&model) - 0.06 / 6.0_f64.sqrt()).abs() < 1e-12);

    let combined = &v_a + &v_b_rect + &v_b_tri;
    let expanded = combined.expanded_uncertainty(&model, 2.0).unwrap();
    assert!(
        (expanded.in_unit(volt) - 2.0 * combined.standard_uncertainty_si(&model)).abs() < 1e-12
    );
    assert_eq!(
        combined.expanded_uncertainty(&model, -1.0),
        Err(UncertaintyError::NegativeUncertainty)
    );

    let src_a = v_a.sensitivities_si()[0].0;
    let nu_eff = combined
        .welch_satterthwaite_dof(&model, |id| if id == src_a { dof_a } else { f64::INFINITY })
        .unwrap();
    let u_c = combined.standard_uncertainty_si(&model);
    let u_a = v_a.standard_uncertainty_si(&model);
    let expected_nu = u_c.powi(4) / (u_a.powi(4) / dof_a);
    assert!((nu_eff - expected_nu).abs() < 1e-10);

    // Pure Type B gives infinite DOF.
    let pure_b_dof = v_b_rect
        .welch_satterthwaite_dof(&model, |_| f64::INFINITY)
        .unwrap();
    assert!(pure_b_dof.is_infinite());
}

#[test]
fn from_sensitivities_and_fast_sum_coalescing() {
    let mut model = UncertaintyModel::new();
    let sources: Vec<_> = (0..64)
        .map(|i| {
            model
                .independent(format!("x{i}"), 1.0 * volt, 0.01 * volt)
                .unwrap()
        })
        .collect();
    let total: Uncertain<Voltage> = sources.iter().sum();
    assert!((total.nominal().in_unit(volt) - 64.0).abs() < 1e-12);
    assert!((total.standard_uncertainty_si(&model) - 0.08).abs() < 1e-12);

    // Cancellation in Sum produces zero uncertainty.
    let cancel: Uncertain<Voltage> = [sources[0].clone(), -&sources[0]].into_iter().sum();
    assert_eq!(cancel.standard_uncertainty_si(&model), 0.0);

    // from_sensitivities merges duplicates and rejects non-finite entries.
    let id0 = sources[0].sensitivities_si()[0].0;
    let id1 = sources[1].sensitivities_si()[0].0;
    let custom = Uncertain::from_sensitivities(
        5.0 * volt,
        [(id1, 3.0), (id0, 2.0), (id0, 2.0), (id1, -3.0)],
    )
    .unwrap();
    assert_eq!(custom.sensitivities_si(), &[(id0, 4.0)]);
    assert_eq!(
        Uncertain::from_sensitivities(5.0 * volt, [(id0, f64::NAN)]).unwrap_err(),
        UncertaintyError::NonFinite
    );

    // Covariance matrix is bit-for-bit symmetric.
    let cov = model.covariance_matrix_si(&[&sources[0] + &sources[1], &sources[1] - &sources[0]]);
    assert_eq!(cov[(0, 1)], cov[(1, 0)]);
}

#[cfg(feature = "serde")]
#[test]
fn variance_budget_serde_roundtrip() {
    let mut model = UncertaintyModel::new();
    let a = model.independent("a", 2.0 * volt, 0.1 * volt).unwrap();
    let b = model.independent("b", 3.0 * volt, 0.2 * volt).unwrap();
    let sum = a + b;
    let budget = sum.try_variance_budget(&model).unwrap();
    let json = serde_json::to_string(&budget).unwrap();
    let decoded: thaum_uncertainty::VarianceBudget = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded.len(), budget.len());
    assert!((decoded.total_variance_si() - budget.total_variance_si()).abs() <= 1e-15);
    assert!((decoded.standard_uncertainty_si() - budget.standard_uncertainty_si()).abs() <= 1e-15);
    for (d, b) in decoded.entries().iter().zip(budget.entries()) {
        assert_eq!(d.source, b.source);
        assert_eq!(d.label, b.label);
        assert!((d.sensitivity_si - b.sensitivity_si).abs() <= 1e-15);
        assert!((d.self_variance_si - b.self_variance_si).abs() <= 1e-15);
        assert!((d.variance_contribution_si - b.variance_contribution_si).abs() <= 1e-15);
        assert!((d.fraction - b.fraction).abs() <= 1e-15);
    }
}
