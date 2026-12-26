//! Integration tests for nonlinear and custom.

use thaum::f32 as q32;
use thaum::f64::*;
use thaum::{Quantity, SqrtKind, define_quantity};
use thaum_uncertainty::{Uncertain, UncertaintyError, UncertaintyModel};

fn assert_rel_close(actual: f64, expected: f64, rtol: f64) {
    let scale = expected.abs().max(1e-12);
    assert!(
        (actual - expected).abs() <= rtol * scale,
        "expected {expected}, got {actual} (rel diff = {})",
        (actual - expected).abs() / scale
    );
}

#[test]
fn nonlinear_gum_uncertainties_match_central_finite_differences() {
    let mut model = UncertaintyModel::new();
    let cov = [[0.04_f64, 0.015], [0.015, 0.09]];
    let vars = model
        .correlated_group(["x", "y"], [1.3_f64, 0.7_f64], cov)
        .unwrap();
    let x = &vars[0];
    let y = &vars[1];

    // Smooth nonlinear expression exercising exp, ln, sin_cos, tan, atan2, powi, powf, recip, sqrt.
    let eval_f64 = |xv: f64, yv: f64| {
        let (s, c) = xv.sin_cos();
        (xv.exp() * (yv + 1.0).ln())
            + s * c
            + (yv * 0.4).tan()
            + yv.atan2(xv)
            + xv.powi(3) / yv
            + (xv * yv).sqrt()
            + xv.powf(yv + 0.5)
    };

    let (s_u, c_u) = x.sin_cos();
    let out = (x.exp() * (y + 1.0).ln())
        + &s_u * &c_u
        + (y * 0.4).tan()
        + y.atan2(x)
        + x.powi(3) * y.recip()
        + (x * y).sqrt()
        + x.powf(y + 0.5);

    let h = 1e-6;
    let df_dx = (eval_f64(1.3 + h, 0.7) - eval_f64(1.3 - h, 0.7)) / (2.0 * h);
    let df_dy = (eval_f64(1.3, 0.7 + h) - eval_f64(1.3, 0.7 - h)) / (2.0 * h);
    let expected_var =
        df_dx * df_dx * cov[0][0] + 2.0 * df_dx * df_dy * cov[0][1] + df_dy * df_dy * cov[1][1];

    assert_rel_close(out.nominal(), eval_f64(1.3, 0.7), 1e-12);
    assert_rel_close(out.standard_uncertainty(&model), expected_var.sqrt(), 1e-6);

    // Correlated identity: sin(x)^2 + cos(x)^2 has identically zero first-order uncertainty.
    let unit_circle = s_u.powi(2) + c_u.powi(2);
    assert!(unit_circle.standard_uncertainty(&model) < 1e-14);
}

#[test]
fn typed_angle_hypot_abs_ratio_sqrt_and_custom_sqrt_kind() {
    let mut model = UncertaintyModel::new();
    let dx = model.independent("dx", 3.0 * meter, 0.03 * meter).unwrap();
    let dy = model.independent("dy", 4.0 * meter, 0.04 * meter).unwrap();

    let r = dx.hypot(&dy);
    let theta = dy.atan2_angle(&dx);
    let neg_dx = -&dx;
    let abs_dx = neg_dx.abs();

    assert_rel_close(r.nominal().in_unit(meter), 5.0, 1e-12);
    // dr = (3*0.03)^2/25 + (4*0.04)^2/25 => sqrt((0.0081 + 0.0256)/25)
    let expected_dr = ((0.09_f64.powi(2) + 0.16_f64.powi(2)) / 25.0).sqrt();
    assert_rel_close(
        r.standard_uncertainty(&model).in_unit(meter),
        expected_dr,
        1e-12,
    );

    assert_rel_close(theta.nominal().in_unit(radian), 4.0_f64.atan2(3.0), 1e-12);
    assert_rel_close(abs_dx.nominal().in_unit(meter), 3.0, 1e-12);
    assert_rel_close(
        abs_dx.standard_uncertainty(&model).in_unit(meter),
        0.03,
        1e-12,
    );

    // Exact deterministic arguments work directly via UncertainArg without wrapping in Uncertain::exact().
    let r_exact = dx.hypot(4.0 * meter);
    let theta_exact = dy.atan2_angle(3.0 * meter);
    let base = model.independent("base", 4.0_f64, 0.08_f64).unwrap();
    let pow_exact = base.powf(1.5);

    assert_rel_close(r_exact.nominal().in_unit(meter), 5.0, 1e-12);
    assert_rel_close(
        r_exact.standard_uncertainty(&model).in_unit(meter),
        0.03 * 3.0 / 5.0,
        1e-12,
    );
    assert_rel_close(
        theta_exact.nominal().in_unit(radian),
        4.0_f64.atan2(3.0),
        1e-12,
    );
    assert_rel_close(pow_exact.nominal(), 8.0, 1e-12);
    assert_rel_close(
        pow_exact.standard_uncertainty(&model),
        1.5 * 4.0_f64.powf(0.5) * 0.08,
        1e-12,
    );

    // Ratio::sqrt() now uses generic SqrtKind.
    let gain = model.independent("gain", 4.0 * one, 0.08 * one).unwrap();
    let root_gain: Uncertain<Ratio> = gain.sqrt();
    assert_rel_close(root_gain.nominal().in_unit(one), 2.0, 1e-12);
    assert_rel_close(
        root_gain.standard_uncertainty(&model).in_unit(one),
        0.02,
        1e-12,
    );

    // Custom define_quantity! kinds implementing SqrtKind work directly through Uncertain::sqrt()
    // with zero extra trait boilerplate.
    define_quantity!(CustomLength, "custom length", "cl");
    define_quantity!(CustomArea, "custom area", "ca");

    impl SqrtKind for CustomArea {
        type Output = CustomLength;
    }

    let area = model
        .independent(
            "custom_area",
            <Quantity<CustomArea, f64> as thaum::Coordinate>::from_si(9.0),
            <Quantity<CustomArea, f64> as thaum::Coordinate>::from_si(0.6),
        )
        .unwrap();
    let side: Uncertain<Quantity<CustomLength, f64>> = area.sqrt();

    assert_rel_close(thaum::Coordinate::into_si(side.nominal()), 3.0, 1e-12);
    assert_rel_close(
        thaum::Coordinate::into_si(side.standard_uncertainty(&model)),
        0.1,
        1e-12,
    );
}

#[test]
fn extreme_scale_quotients_f32_parity_and_covariance_validation_errors() {
    let mut model = UncertaintyModel::new();

    // Extreme scale division avoids intermediate 1/r^2 overflow or underflow.
    let tiny_num = model
        .independent("tn", 6e-200 * joule, 6e-202 * joule)
        .unwrap();
    let tiny_den = model
        .independent("td", 2e-200 * second, 2e-202 * second)
        .unwrap();
    let tiny_p = &tiny_num / &tiny_den;

    assert_rel_close(tiny_p.nominal().in_unit(watt), 3.0, 1e-12);
    assert_rel_close(
        tiny_p.standard_uncertainty(&model).in_unit(watt),
        3.0 * 2.0_f64.sqrt() * 1e-2,
        1e-12,
    );

    let huge_num = model
        .independent("hn", 6e200 * joule, 6e198 * joule)
        .unwrap();
    let huge_den = model
        .independent("hd", 2e200 * second, 2e198 * second)
        .unwrap();
    let huge_p = &huge_num / &huge_den;

    assert_rel_close(huge_p.nominal().in_unit(watt), 3.0, 1e-12);
    assert_rel_close(
        huge_p.standard_uncertainty(&model).in_unit(watt),
        3.0 * 2.0_f64.sqrt() * 1e-2,
        1e-12,
    );

    // f32 parity
    let mut m32 = UncertaintyModel::new();
    let a32 = m32
        .independent("a32", 9.0 * q32::square_meter, 0.6 * q32::square_meter)
        .unwrap();
    let s32 = a32.sqrt();
    assert!((s32.nominal().in_unit(q32::meter) - 3.0).abs() < 1e-6);
    assert!((s32.standard_uncertainty(&m32).in_unit(q32::meter) - 0.1).abs() < 1e-6);

    // Validation & PSD boundary errors
    assert_eq!(
        model
            .independent("neg", 1.0 * volt, -0.1 * volt)
            .unwrap_err(),
        UncertaintyError::NegativeUncertainty
    );
    assert_eq!(
        model
            .independent("nan", f64::NAN * volt, 0.1 * volt)
            .unwrap_err(),
        UncertaintyError::NonFinite
    );
    assert!(
        model
            .correlated_group(
                ["a", "b"],
                [1.0 * volt, 2.0 * volt],
                [[1.0, 2.0], [2.0, 1.0]]
            )
            .is_err()
    );
    assert!(
        model
            .correlated_group(["a", "b"], [1.0 * volt], [[1.0, 0.0], [0.0, 1.0]])
            .is_err()
    );

    // Rank-deficient PSD (correlation = +1.0) is accepted and cancels cleanly.
    let perfect = model
        .correlated_group(
            ["p1", "p2"],
            [10.0 * volt, 10.0 * volt],
            [[0.25, 0.25], [0.25, 0.25]],
        )
        .unwrap();
    let diff = &perfect[0] - &perfect[1];
    assert!(diff.standard_uncertainty(&model).in_unit(volt) < 1e-14);
    assert_rel_close(
        perfect[0]
            .try_correlation(&model, &perfect[1])
            .unwrap()
            .unwrap(),
        1.0,
        1e-12,
    );

    // Foreign model rejects unknown SourceId on checked queries.
    let other_model = UncertaintyModel::new();
    assert!(perfect[0].try_standard_uncertainty(&other_model).is_err());
}
