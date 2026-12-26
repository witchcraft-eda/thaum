//! Integration tests for uncertainty.

use thaum::f64::*;
use thaum_uncertainty::{
    PhysicalConstant, Uncertain, UncertainOutput, UncertaintyError, UncertaintyModel,
};

#[test]
fn self_correlation_identities_hold_exactly() {
    let mut model = UncertaintyModel::new();
    let x = model.independent("x", 12.5 * meter, 0.25 * meter).unwrap();

    // (x - x) has identically zero standard uncertainty, while (x + x) has 2 * sigma_x.
    let diff = x.clone() - x.clone();
    assert_eq!(diff.nominal(), 0.0 * meter);
    assert_eq!(diff.standard_uncertainty(&model), 0.0 * meter);
    assert!(diff.sensitivities_si().is_empty());
    assert!(diff.variance_budget(&model).is_empty());
    assert_eq!(diff.correlation(&model, &x), None);

    let doubled = x.clone() + x.clone();
    assert_eq!(doubled.nominal(), 25.0 * meter);
    assert!(
        (doubled.standard_uncertainty(&model) - 0.5 * meter)
            .in_unit(meter)
            .abs()
            < 1e-15
    );
    assert_eq!(doubled.correlation(&model, &x), Some(1.0));
    assert_eq!((-x.clone()).correlation(&model, &x), Some(-1.0));

    // Ratio x / x cancels first-order sensitivity identically to 1 with 0 uncertainty.
    let unit_ratio: Uncertain<Number> = x.clone() / x.clone();
    assert!((unit_ratio.nominal().into_inner() - 1.0).abs() < 1e-15);
    assert_eq!(unit_ratio.standard_uncertainty(&model), Number::from(0.0));
}

#[test]
fn resistive_divider_preserves_repeated_variable_sensitivity_and_budget() {
    let mut model = UncertaintyModel::new();
    let v_in = model.independent("Vin", 10.0 * volt, 0.1 * volt).unwrap();
    let r1 = model.independent("R1", 1.0 * kiloohm, 10.0 * ohm).unwrap();
    let r2 = model.independent("R2", 3.0 * kiloohm, 30.0 * ohm).unwrap();

    // Vout = Vin * R2 / (R1 + R2)
    // Partial derivatives at Vin=10, R1=1000, R2=3000:
    //   dVout/dVin = 3000 / 4000 = 0.75
    //   dVout/dR1  = -10 * 3000 / 4000^2 = -30000 / 16e6 = -0.001875 V/Ohm
    //   dVout/dR2  = +10 * 1000 / 4000^2 = +10000 / 16e6 = +0.000625 V/Ohm
    let v_out: Uncertain<Voltage> = &v_in * (&r2 / (&r1 + &r2));
    assert!((v_out.nominal().in_unit(volt) - 7.5).abs() < 1e-12);

    let var_vin = (0.75_f64 * 0.1).powi(2);
    let var_r1 = (-0.001875_f64 * 10.0).powi(2);
    let var_r2 = (0.000625_f64 * 30.0).powi(2);
    let expected_var = var_vin + var_r1 + var_r2;
    let expected_std = expected_var.sqrt();

    assert!((v_out.variance_si(&model) - expected_var).abs() < 1e-15);
    assert!((v_out.standard_uncertainty(&model).in_unit(volt) - expected_std).abs() < 1e-15);

    let budget = v_out.variance_budget(&model);
    assert_eq!(budget.len(), 3);
    let sum_frac: f64 = budget.entries().iter().map(|e| e.fraction).sum();
    assert!((sum_frac - 1.0).abs() < 1e-14);
    assert!((budget.entries()[0].fraction - var_vin / expected_var).abs() < 1e-14);
    assert!((budget.entries()[1].fraction - var_r1 / expected_var).abs() < 1e-14);
    assert!((budget.entries()[2].fraction - var_r2 / expected_var).abs() < 1e-14);
}

#[test]
fn correlated_group_gum_matrix_propagation_matches_j_cin_jt() {
    let mut model = UncertaintyModel::new();
    // 3 correlated resistors (matched array on a die with positive tracking correlation).
    let cov = [[4.0, 2.4, 1.6], [2.4, 9.0, 3.6], [1.6, 3.6, 16.0]];
    let r = model
        .correlated_group(
            ["R1", "R2", "R3"],
            [100.0 * ohm, 200.0 * ohm, 400.0 * ohm],
            cov,
        )
        .unwrap();
    let i_bias = model
        .independent("Ibias", 0.01 * ampere, 1e-4 * ampere)
        .unwrap();

    // Parallel combination of R1 and R2 via .recip(), in series with R3:
    let r_par: Uncertain<Resistance> = (r[0].recip() + r[1].recip()).recip();
    let r_tot: Uncertain<Resistance> = &r_par + &r[2];
    let v_tot: Uncertain<Voltage> = &i_bias * &r_tot;
    let p_tot: Uncertain<Power> = &v_tot * &i_bias;

    // Verify full 3x3 joint output covariance C_out = J * C_in * J^T for (r_tot, v_tot, p_tot)
    // against the exact analytical Jacobian J * C_in * J^T.
    let c_in = [
        [4.0, 2.4, 1.6, 0.0],
        [2.4, 9.0, 3.6, 0.0],
        [1.6, 3.6, 16.0, 0.0],
        [0.0, 0.0, 0.0, 1e-8],
    ];
    let (r1_v, r2_v, r3_v, ib_v) = (100.0_f64, 200.0_f64, 400.0_f64, 0.01_f64);
    let rp_v = (r1_v * r2_v) / (r1_v + r2_v);
    let rt_v = rp_v + r3_v;
    let dr_dr1 = (r2_v / (r1_v + r2_v)).powi(2);
    let dr_dr2 = (r1_v / (r1_v + r2_v)).powi(2);
    let j_exact = [
        [dr_dr1, dr_dr2, 1.0, 0.0],
        [ib_v * dr_dr1, ib_v * dr_dr2, ib_v, rt_v],
        [
            ib_v * ib_v * dr_dr1,
            ib_v * ib_v * dr_dr2,
            ib_v * ib_v,
            2.0 * ib_v * rt_v,
        ],
    ];

    let mut expected_c_out = [[0.0_f64; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            let mut sum = 0.0;
            for p in 0..4 {
                for q in 0..4 {
                    sum += j_exact[a][p] * c_in[p][q] * j_exact[b][q];
                }
            }
            expected_c_out[a][b] = sum;
        }
    }

    let outputs: [&dyn UncertainOutput; 3] = [&r_tot, &v_tot, &p_tot];
    let actual_c_out = model.propagate_covariance_si(&outputs);
    for a in 0..3 {
        for b in 0..3 {
            let expected = expected_c_out[a][b];
            let actual = actual_c_out[(a, b)];
            let rel_err = (actual - expected).abs() / expected.abs().max(1e-30);
            assert!(
                rel_err < 1e-13,
                "C_out[{a},{b}] mismatch: actual={actual}, expected={expected}, rel_err={rel_err}"
            );
        }
    }

    // Pairwise correlation matches C_out[0,1] / sqrt(C_out[0,0] * C_out[1,1]).
    let expected_rho =
        expected_c_out[0][1] / (expected_c_out[0][0].sqrt() * expected_c_out[1][1].sqrt());
    let actual_rho = r_tot.correlation(&model, &v_tot).unwrap();
    assert!((actual_rho - expected_rho).abs() < 1e-10);

    // Correlated variance budget still sums to 1.0.
    let budget = v_tot.variance_budget(&model);
    let frac_sum: f64 = budget.entries().iter().map(|e| e.fraction).sum();
    assert!((frac_sum - 1.0).abs() < 1e-14);
}

#[test]
fn rank_deficient_perfectly_correlated_sources_cancel_and_reinforce() {
    let mut model = UncertaintyModel::new();
    // rho = +1 rank-1 PSD covariance matrix: [[4.0, 6.0], [6.0, 9.0]] (sigmas 2 and 3).
    let pair = model
        .correlated_group(
            ["a", "b"],
            [10.0 * volt, 15.0 * volt],
            [[4.0, 6.0], [6.0, 9.0]],
        )
        .unwrap();

    // 3*a - 2*b lies in the exact nullspace of C_in: 3*2 - 2*3 = 0 -> zero uncertainty!
    let null_comb = 3.0 * &pair[0] - 2.0 * &pair[1];
    assert!(null_comb.standard_uncertainty(&model).in_unit(volt) < 1e-14);

    // a + b has sigma = 2 + 3 = 5 V.
    let sum_comb = &pair[0] + &pair[1];
    assert!((sum_comb.standard_uncertainty(&model).in_unit(volt) - 5.0).abs() < 1e-13);
    assert!((pair[0].correlation(&model, &pair[1]).unwrap() - 1.0).abs() < 1e-14);
}

#[test]
fn covariance_validation_rejects_invalid_and_non_psd_matrices() {
    let mut model = UncertaintyModel::new();

    assert_eq!(
        model
            .independent("nan", f64::NAN * meter, 1.0 * meter)
            .unwrap_err(),
        UncertaintyError::NonFinite
    );
    assert_eq!(
        model
            .independent("neg", 1.0 * meter, -0.1 * meter)
            .unwrap_err(),
        UncertaintyError::NegativeUncertainty
    );
    assert_eq!(
        model
            .correlated_group(["a", "b"], [1.0 * meter], [[1.0]])
            .unwrap_err(),
        UncertaintyError::DimensionMismatch
    );
    assert_eq!(
        model
            .correlated_group(
                ["a", "b"],
                [1.0 * meter, 2.0 * meter],
                [[1.0, 0.5], [0.2, 1.0]]
            )
            .unwrap_err(),
        UncertaintyError::AsymmetricCovariance
    );
    assert_eq!(
        model
            .correlated_group(
                ["a", "b"],
                [1.0 * meter, 2.0 * meter],
                [[1.0, 1.2], [1.2, 1.0]]
            )
            .unwrap_err(),
        UncertaintyError::NotPositiveSemidefinite
    );

    // 3x3 matrix where EVERY 2x2 principal minor is positive definite (|rho_ij| = 0.9 < 1),
    // yet the full 3x3 matrix has a negative eigenvalue (det = 1 - 1.458 - 2.43 = -2.888 < 0)!
    let sneaky_indefinite = [[1.0, 0.9, 0.9], [0.9, 1.0, -0.9], [0.9, -0.9, 1.0]];
    assert_eq!(
        model
            .correlated_group(
                ["x", "y", "z"],
                [1.0 * meter, 2.0 * meter, 3.0 * meter],
                sneaky_indefinite
            )
            .unwrap_err(),
        UncertaintyError::NotPositiveSemidefinite
    );

    // Multi-scale indefinite check: megaohm variance (1e12) paired with picofarad variance (1e-24)
    // and |rho| = 1.05 must NOT have its negative eigenvalue masked by the 1e36 diagonal ratio!
    let multiscale_indefinite = [[1.0e12, 1.05e-6], [1.05e-6, 1.0e-24]];
    assert_eq!(
        model
            .correlated_sources(["R", "C"], multiscale_indefinite)
            .unwrap_err(),
        UncertaintyError::NotPositiveSemidefinite
    );
}

#[test]
fn elementary_functions_sqrt_recip_and_trig_propagate_accurately() {
    let mut model = UncertaintyModel::new();

    // Typed Area -> Length square root: A = 9 m^2 +/- 0.18 m^2 => L = 3 m +/- 0.03 m.
    let area = model
        .independent("area", 9.0 * meter * meter, 0.18 * meter * meter)
        .unwrap();
    let side: Uncertain<Length> = area.sqrt();
    assert!((side.nominal().in_unit(meter) - 3.0).abs() < 1e-14);
    assert!((side.standard_uncertainty(&model).in_unit(meter) - 0.03).abs() < 1e-14);
    // Squaring `side` back recovers `area` nominal and uncertainty!
    let recovered_area: Uncertain<Area> = &side * &side;
    assert!(
        (recovered_area
            .standard_uncertainty(&model)
            .in_unit(meter * meter)
            - 0.18)
            .abs()
            < 1e-14
    );

    // Dimensionless exp/ln round-trip cancels back to identity!
    let u = model
        .independent("u", Number::from(1.25), Number::from(0.04))
        .unwrap();
    let roundtrip = u.exp().ln();
    assert!((roundtrip.nominal().into_inner() - 1.25).abs() < 1e-14);
    assert!((roundtrip.standard_uncertainty(&model).into_inner() - 0.04).abs() < 1e-14);
    assert!(
        ((roundtrip - &u).standard_uncertainty(&model))
            .into_inner()
            .abs()
            < 1e-15
    );

    // Dimensionless sin^2(x) + cos^2(x) == 1 has ZERO propagated uncertainty!
    let theta_num = model
        .independent("theta_num", Number::from(0.7), Number::from(0.05))
        .unwrap();
    let pythagorean = theta_num.sin().powi(2) + theta_num.cos().powi(2);
    assert!((pythagorean.nominal().into_inner() - 1.0).abs() < 1e-14);
    assert!(pythagorean.standard_uncertainty(&model).into_inner() < 1e-15);

    // Typed Angle sin_cos + atan2 round-trip in polar -> Cartesian -> polar!
    let radius = model.independent("r", 5.0 * meter, 0.1 * meter).unwrap();
    let angle = model
        .independent("angle", 36.0 * degree, 0.5 * degree)
        .unwrap();
    let (s, c) = angle.sin_cos();
    let px: Uncertain<Length> = &radius * &c;
    let py: Uncertain<Length> = &radius * &s;

    // Recovered radius sqrt(px^2 + py^2) depends ONLY on `radius`, independent of `angle`!
    let r_rec: Uncertain<Length> = (&px * &px + &py * &py).sqrt();
    assert!((r_rec.nominal().in_unit(meter) - 5.0).abs() < 1e-13);
    assert!((r_rec.standard_uncertainty(&model).in_unit(meter) - 0.1).abs() < 1e-13);
    let r_budget = r_rec.variance_budget(&model);
    assert_eq!(r_budget.len(), 1);
    assert_eq!(r_budget.entries()[0].label, "r");

    // Recovered angle atan2(py, px) depends ONLY on `angle`, independent of `radius`!
    let angle_rec = py.atan2_angle(&px);
    assert!((angle_rec.nominal().in_unit(degree) - 36.0).abs() < 1e-12);
    assert!((angle_rec.standard_uncertainty(&model).in_unit(degree) - 0.5).abs() < 1e-12);

    // Dimensionless atan2 and powi(0), powi(-2)
    let yn = py.nominal().in_unit(meter);
    let xn = px.nominal().in_unit(meter);
    let y_dim = model.independent("yd", yn, 0.02).unwrap();
    let x_dim = model.independent("xd", xn, 0.03).unwrap();
    let phi = y_dim.atan2(&x_dim);
    let r2 = yn * yn + xn * xn;
    let expected_phi_var = (xn / r2 * 0.02).powi(2) + (-yn / r2 * 0.03).powi(2);
    assert!((phi.variance_si(&model) - expected_phi_var).abs() < 1e-15);
    assert_eq!(y_dim.powi(0).standard_uncertainty(&model), 0.0);
    assert!(
        (u.powi(-2).standard_uncertainty(&model).into_inner() - (2.0 * 1.25_f64.powi(-3) * 0.04))
            .abs()
            < 1e-15
    );
}

#[test]
fn affine_temperature_points_and_differences_preserve_offset_rules() {
    let mut model = UncertaintyModel::new();
    let t_ambient = model
        .independent("Tamb", celsius.at(25.0), 0.3 * delta_kelvin)
        .unwrap();
    let delta_t = model
        .independent("dT", 40.0 * delta_celsius, 0.4 * delta_kelvin)
        .unwrap();

    // Point + Difference -> Point with combined TemperatureDifference uncertainty sqrt(0.3^2 + 0.4^2) = 0.5 K.
    let t_hot: Uncertain<Temperature> = &t_ambient + &delta_t;
    assert!((t_hot.nominal().in_unit(celsius) - 65.0).abs() < 1e-12);
    let u_hot: TemperatureDifference = t_hot.standard_uncertainty(&model);
    assert!((u_hot.in_unit(delta_kelvin) - 0.5).abs() < 1e-14);

    // Subtracting t_ambient from t_hot cancels t_ambient's correlation, recovering delta_t's 0.4 K uncertainty!
    let recovered_rise: Uncertain<TemperatureDifference> = &t_hot - &t_ambient;
    assert!((recovered_rise.nominal().in_unit(delta_celsius) - 40.0).abs() < 1e-12);
    assert!(
        (recovered_rise
            .standard_uncertainty(&model)
            .in_unit(delta_kelvin)
            - 0.4)
            .abs()
            < 1e-14
    );

    // Deterministic point + uncertain difference and uncertain point - deterministic difference:
    let shifted = celsius.at(10.0) + &delta_t - 5.0 * delta_kelvin;
    assert!((shifted.nominal().in_unit(celsius) - 45.0).abs() < 1e-12);
    assert!((shifted.standard_uncertainty(&model).in_unit(delta_kelvin) - 0.4).abs() < 1e-14);
}

#[test]
fn physical_constants_bridge_propagates_codata_and_si2019_uncertainties() {
    use constants::{codata2022, si2019};

    let mut model = UncertaintyModel::new();
    let g = model
        .physical_constant(PhysicalConstant::new(
            "G",
            codata2022::gravitational_constant,
            codata2022::info::gravitational_constant,
        ))
        .unwrap();
    let c = model
        .physical_constant(PhysicalConstant::new(
            "c",
            si2019::speed_of_light,
            si2019::info::speed_of_light,
        ))
        .unwrap();
    let m_e = model
        .constant_from_metadata(
            "m_e",
            codata2022::electron_mass,
            codata2022::info::electron_mass,
        )
        .unwrap();
    let m_p = model
        .constant_from_metadata(
            "m_p",
            codata2022::proton_mass,
            codata2022::info::proton_mass,
        )
        .unwrap();

    // Exact SI 2019 defining constant contributes zero uncertainty.
    assert_eq!(c.standard_uncertainty_si(&model), 0.0);
    assert!((g.standard_uncertainty_si(&model) - 1.5e-15).abs() < 1e-28);

    // Atomic-scale electron-to-proton mass ratio (sigmas ~ 1e-40 and 1e-37 kg)
    // computes both standard uncertainty and variance budget without underflow!
    let mass_ratio: Uncertain<Number> = &m_e / &m_p;
    assert!(mass_ratio.standard_uncertainty_si(&model) > 0.0);
    let budget = mass_ratio.variance_budget(&model);
    assert_eq!(budget.len(), 2);
    let total_frac: f64 = budget.entries().iter().map(|e| e.fraction).sum();
    assert!((total_frac - 1.0).abs() < 1e-14);
}

#[test]
fn f32_namespace_uncertainties_preserve_precision_and_correlations() {
    use thaum::f32 as u32_ns;

    let mut model = UncertaintyModel::new();
    let v = model
        .independent("V", 5.0 * u32_ns::volt, 0.05 * u32_ns::volt)
        .unwrap();
    let i = model
        .independent("I", 2.0 * u32_ns::ampere, 0.02 * u32_ns::ampere)
        .unwrap();

    assert_eq!(
        (v.clone() - &v).standard_uncertainty(&model),
        0.0 * u32_ns::volt
    );
    let p: Uncertain<u32_ns::Power> = &v * &i;
    assert!((p.nominal().in_unit(u32_ns::watt) - 10.0).abs() < 1e-5);
    // Relative uncertainty of V*I with 1% each is sqrt(2)% -> 0.14142136 W
    let expected = (0.1_f32).hypot(0.1_f32);
    assert!((p.standard_uncertainty(&model).in_unit(u32_ns::watt) - expected).abs() < 1e-5);
}

#[test]
fn new_sources_in_divergent_clones_have_distinct_ids() {
    let mut a = UncertaintyModel::new();
    let shared = a.independent("shared", 1.0 * volt, 0.25 * volt).unwrap();
    let mut b = a.clone();
    assert_eq!(shared.standard_uncertainty_si(&b), 0.25);
    let x = a.independent("x", 2.0 * volt, 0.1 * volt).unwrap();
    let y = b.independent("y", 1.0 * volt, 0.5 * volt).unwrap();
    let xid = x.sensitivities_si()[0].0;
    let yid = y.sensitivities_si()[0].0;
    assert_ne!(xid, yid);
    assert_eq!((x - y).sensitivities_si().len(), 2);
    assert_eq!(a.source_label(yid), None);
    assert_eq!(b.source_standard_uncertainty_si(xid), None);
    assert_eq!(a.source_covariance_si(xid, yid), None);
    assert!(matches!(
        b.bind_source(2.0 * volt, xid),
        Err(UncertaintyError::UnknownSource)
    ));
    let left = a
        .correlated_sources(["p", "q"], [[1., 0.], [0., 1.]])
        .unwrap();
    let right = b
        .correlated_sources(["p", "q"], [[1., 0.], [0., 1.]])
        .unwrap();
    assert_ne!(left, right);
    assert_eq!(a.source_label(right[1]), None);
}

#[test]
fn tiny_correlated_std_devs_survive_registration() {
    let mut m = UncertaintyModel::new();
    let (x, y) = m
        .correlated_pair(
            "x",
            1.0 * volt,
            1e-200 * volt,
            "y",
            2.0 * ampere,
            1e-200 * ampere,
            0.5,
        )
        .unwrap();
    assert!(
        (x.standard_uncertainty_si(&m) / 1e-200 - 1.).abs() < 1e-14,
        "sigma = {}",
        x.standard_uncertainty_si(&m)
    );
    assert!((x.correlation(&m, &y).unwrap() - 0.5).abs() < 1e-14);
}

#[test]
fn covariance_restores_both_scales_before_rounding() {
    let mut model = UncertaintyModel::new();
    let x = model.independent("x", 0. * volt, 1e-200 * volt).unwrap();
    let z = model.independent("z", 0. * volt, 1e200 * volt).unwrap();
    let y: Uncertain<Voltage> = &x * 1e200_f64 + z;
    let xy = x.covariance_si(&model, &y);
    assert!((xy / 1e-200 - 1.).abs() < 1e-12);
    assert_eq!(y.covariance_si(&model, &x), xy);
    for values in [[x.clone(), y.clone()], [y, x]] {
        let cov = model.covariance_matrix_si(&values);
        assert_eq!(cov[(0, 1)], xy);
        assert_eq!(cov[(1, 0)], xy);
    }
}

#[test]
fn nearly_identical_measurements_still_have_a_resolvable_difference() {
    let mut model = UncertaintyModel::new();
    let rho = 1.0_f64.next_down();
    let (a, b) = model
        .correlated_pair("a", 1.0, 1.0, "b", 1.0, 1.0, rho)
        .unwrap();
    let difference = a - b;
    let budget = difference.variance_budget(&model);
    let expected = 2.0 * (1.0 - rho);
    assert!((difference.variance_si(&model) / expected - 1.0).abs() < 1e-14);
    assert_eq!(budget.entries().len(), 2);
    for entry in budget.entries() {
        assert!((entry.fraction - 0.5).abs() < 1e-14);
    }
}

#[test]
fn a_large_scale_keeps_zero_variance_contributions_zero() {
    let mut model = UncertaintyModel::new();
    let (a, b) = model
        .correlated_pair("a", 0.0, 1.0, "b", 0.0, 1.0, 1.0)
        .unwrap();
    let c = model.independent("c", 0.0, 1.0).unwrap();
    let result: Uncertain<f64> = (a - b + c) * 1e200_f64;
    let budget = result.variance_budget(&model);
    assert_eq!(budget.entries()[0].variance_contribution_si, 0.0);
    assert_eq!(budget.entries()[1].fraction, 0.0);
    assert_eq!(budget.entries()[2].fraction, 1.0);
}

#[test]
fn uncertainty_handles_invalid_sources_overflow_and_the_minimum_integer_power() {
    let mut model = UncertaintyModel::new();
    let x = model.independent("x", 1.0_f64, 2.0).unwrap();
    let power = x.powi(i32::MIN);
    assert_eq!(power.nominal(), 1.0);
    assert_eq!(
        power.standard_uncertainty_si(&model),
        -2.0 * f64::from(i32::MIN)
    );
    let other = UncertaintyModel::new();
    let huge = &x * f64::MAX;
    for (value, context) in [(&x, &other), (&huge, &model)] {
        assert!(value.standard_uncertainty_si(context).is_nan());
        assert!(value.covariance_si(context, &x).is_nan());
        assert!(value.correlation(context, &x).is_none());
    }
}

#[test]
fn finite_rank_one_covariance() {
    let mut m = UncertaintyModel::new();
    m.correlated_pair(
        "c",
        1. * volt,
        1e154 * volt,
        "d",
        1. * volt,
        1e154 * volt,
        1.0,
    )
    .unwrap();
    let result = m.correlated_group(["a", "b"], [1. * volt, 1. * volt], [[1e308; 2]; 2]);
    assert!(result.is_ok(), "observed {result:?}");
}

#[test]
fn weak_correlations_retain_their_sign_and_scale() {
    let mut model = UncertaintyModel::new();
    for rho in [1e-20, -1e-20] {
        let (a, b) = model
            .correlated_pair("a", 0.0, 1e10, "b", 0.0, 1e10, rho)
            .unwrap();
        let expected = model
            .source_covariance_si(a.sensitivities_si()[0].0, b.sensitivities_si()[0].0)
            .unwrap();
        assert!((expected - rho.signum()).abs() < 1e-14);
        assert!((a.covariance_si(&model, &b) - expected).abs() < 1e-14);
        assert_eq!(b.covariance_si(&model, &a), a.covariance_si(&model, &b));
        assert_eq!(a.correlation(&model, &b), Some(rho));

        let group = model
            .correlated_group(
                ["a", "b", "c"],
                [0.0; 3],
                [
                    [1e20, expected, 0.0],
                    [expected, 1e20, 0.0],
                    [0.0, 0.0, 1.0],
                ],
            )
            .unwrap();
        assert!((group[0].covariance_si(&model, &group[1]) - expected).abs() < 1e-14);
    }
}

#[test]
fn perfectly_matched_sources_cancel_inside_a_larger_group() {
    let mut model = UncertaintyModel::new();
    for sign in [1.0, -1.0] {
        for variance in [1.0, 2.0] {
            let cross = 0.8 * variance;
            let group = model
                .correlated_group(
                    ["a", "b", "c"],
                    [0.0; 3],
                    [
                        [variance, sign * variance, cross],
                        [sign * variance, variance, sign * cross],
                        [cross, sign * cross, variance],
                    ],
                )
                .unwrap();
            let null: Uncertain<f64> = &group[0] - sign * &group[1];
            assert_eq!(null.standard_uncertainty_si(&model), 0.0);
            assert!(null.variance_budget(&model).is_empty());
            assert_eq!(null.covariance_si(&model, &group[2]), 0.0);
            let sum = &group[0] + sign * &group[1];
            assert!((sum.variance_si(&model) - 4.0 * variance).abs() < 1e-14);
            assert!((sum.covariance_si(&model, &group[2]) - 2.0 * cross).abs() < 1e-14);
            let budget = sum.variance_budget(&model);
            assert_eq!(budget.len(), 2);
            for item in budget.entries() {
                assert!((item.fraction - 0.5).abs() < 1e-14);
            }
        }
    }

    // A unit correlation is insufficient to identify equivalent sources
    // when the rest of the two rows disagree.
    let bad = [[1., 1., 0.8], [1., 1., 0.2], [0.8, 0.2, 1.]];
    assert_eq!(
        model.correlated_sources(["x", "y", "z"], bad).unwrap_err(),
        UncertaintyError::NotPositiveSemidefinite
    );
}

#[test]
fn division_with_a_deterministic_numerator_avoids_reciprocal_overflow_and_underflow() {
    let mut model = UncertaintyModel::new();
    for x in [1e200_f64, 1e-200] {
        let value = model.independent("x", x, x * 0.01).unwrap();
        let expected = Uncertain::exact(x) / &value;
        assert!((expected.standard_uncertainty_si(&model) - 0.01).abs() < 1e-16);
        for actual in [x / &value, x / value] {
            assert_eq!(actual.nominal(), expected.nominal());
            assert_eq!(actual.sensitivities_si(), expected.sensitivities_si());
        }

        let r = model.independent("R", x * ohm, (x * 0.01) * ohm).unwrap();
        for inverse in [Number::from(x) / &r, Number::from(x) / r] {
            assert_eq!(inverse.nominal(), 1.0 * siemens);
            assert!((inverse.standard_uncertainty_si(&model) - 0.01).abs() < 1e-16);
        }
    }
}

#[test]
fn covariance_validation_resolves_both_sides_of_the_rank_boundary() {
    let mut model = UncertaintyModel::new();
    for sign in [1.0_f64, -1.0] {
        let v = 3.0_f64;
        let cross = sign * v.next_down();
        let g = model
            .correlated_group(["a", "b"], [0.0_f64; 2], [[v, cross], [cross, v]])
            .unwrap();
        let difference = &g[0] - sign * &g[1];
        let expected = 2.0 * (v - cross.abs());
        assert!((difference.variance_si(&model) / expected - 1.0).abs() < 1e-14);
        assert!((difference.covariance_si(&model, &g[0]) / expected - 0.5).abs() < 1e-14);
        let budget = difference.variance_budget(&model);
        assert_eq!(budget.len(), 2);
        for entry in budget.entries() {
            assert!((entry.fraction - 0.5).abs() < 1e-14);
            assert!((entry.variance_contribution_si / expected - 0.5).abs() < 1e-14);
        }

        let invalid = sign * v.next_up();
        assert_eq!(
            model.correlated_sources(["x", "y"], [[v, invalid], [invalid, v]]),
            Err(UncertaintyError::NotPositiveSemidefinite)
        );

        for ratio in [2.0_f64, 3.0] {
            let cross = sign * 2.0 * ratio;
            let g = model
                .correlated_group(
                    ["p", "q"],
                    [0.0_f64; 2],
                    [[2.0, cross], [cross, 2.0 * ratio * ratio]],
                )
                .unwrap();
            let null = &g[1] - sign * ratio * &g[0];
            assert_eq!(null.standard_uncertainty_si(&model), 0.0);
            assert!(null.variance_budget(&model).is_empty());
        }
    }
}

#[test]
fn subnormal_covariances_keep_their_determinant_sign() {
    let mut model = UncertaintyModel::new();
    let d = f64::from_bits(1);
    let matrix = |v| [[d, 2.0 * d], [2.0 * d, v]];
    assert_eq!(
        model.correlated_sources(["x", "y"], matrix(3.0 * d)),
        Err(UncertaintyError::NotPositiveSemidefinite)
    );
    assert_eq!(model.num_sources(), 0);
    for v in [4.0 * d, 5.0 * d] {
        let g = model
            .correlated_group(["x", "y"], [0.0_f64; 2], matrix(v))
            .unwrap();
        let residual = &g[1] - 2.0_f64 * &g[0];
        assert_eq!(residual.variance_si(&model), v - 4.0 * d);
    }
}

#[test]
fn quotient_rule_scales_each_derivative_before_rounding() {
    let mut model = UncertaintyModel::new();
    let x = model.independent("x", 1.0_f64, 0.01).unwrap();
    let source = x.sensitivities_si()[0].0;
    for k in [1e200_f64, 1e-200] {
        let scaled = &x * k;
        for result in [
            scaled.recip(),
            1.0_f64 / &scaled,
            Uncertain::exact(1.0_f64) / &scaled,
        ] {
            assert!((result.sensitivity_si(source) * k + 1.0).abs() < 1e-14);
            assert!((result.standard_uncertainty_si(&model) / (0.01 / k) - 1.0).abs() < 1e-14);
            let budget = result.variance_budget(&model);
            assert_eq!(budget.fraction_for(source), 1.0);
        }
        assert!((&scaled / &scaled).sensitivities_si().is_empty());
    }
    // Both derivative terms overflow independently, yet their difference is zero.
    let tiny = &x * 1e-320_f64;
    assert_eq!((&tiny / 1e-320_f64).sensitivity_si(source), 1.0);
    let small_nominal = &x - 1.0_f64 + 1e-320_f64;
    assert!(
        (&small_nominal / &small_nominal)
            .sensitivities_si()
            .is_empty()
    );
}

#[test]
fn large_cancelled_sources_preserve_the_small_independent_budget() {
    let mut model = UncertaintyModel::new();
    let (a, b) = model
        .correlated_pair("a", 0.0_f64, 1e150, "b", 0.0_f64, 1e150, 1.0)
        .unwrap();
    let c = model.independent("c", 0.0_f64, 1e-20).unwrap();
    let y = a - b + &c;
    assert_eq!(y.standard_uncertainty_si(&model), 1e-20);
    assert_eq!(y.correlation(&model, &c), Some(1.0));
    let budget = y.variance_budget(&model);
    assert_eq!(budget.standard_uncertainty_si(), 1e-20);
    assert_eq!(budget.total_variance_si(), c.variance_si(&model));
    let entries = budget.entries();
    assert_eq!(entries.len(), 3);
    for entry in &entries[..2] {
        assert_eq!(entry.fraction, 0.0);
        assert_eq!(entry.variance_contribution_si, 0.0);
        assert!((entry.self_variance_si / 1e300 - 1.0).abs() < 1e-14);
    }
    assert_eq!(entries[2].fraction, 1.0);
    assert_eq!(entries[2].variance_contribution_si, c.variance_si(&model));
}

#[test]
fn tiny_shared_covariance_survives_unrelated_large_sources() {
    let mut model = UncertaintyModel::new();
    let x = model.independent("x", 0.0_f64, 1e150).unwrap();
    let shared = model.independent("shared", 0.0_f64, 1e-20).unwrap();
    let y = model.independent("y", 0.0_f64, 1e150).unwrap();
    let a = x + &shared;
    let b = y + &shared;
    let expected = shared.variance_si(&model);
    assert!((expected / 1e-40 - 1.0).abs() < 1e-14);
    assert_eq!(a.covariance_si(&model, &b), expected);
    assert_eq!(b.covariance_si(&model, &a), expected);
    let matrix = model.propagate_covariance_si(&[&a, &b]);
    assert_eq!(matrix[(0, 1)], expected);
    assert_eq!(matrix[(1, 0)], expected);
}

#[test]
fn proportional_rows_remain_dependent_after_pivoting_a_larger_group() {
    let mut model = UncertaintyModel::new();
    let g = model
        .correlated_group(
            ["x", "y", "z"],
            [0.0_f64; 3],
            [[2.0, 6.0, 1.0], [6.0, 18.0, 3.0], [1.0, 3.0, 3.8]],
        )
        .unwrap();
    let null = &g[0] * 3.0_f64 - &g[1];
    assert_eq!(null.standard_uncertainty_si(&model), 0.0);
    assert_eq!(null.covariance_si(&model, &g[2]), 0.0);
}

#[test]
fn covariance_restores_tiny_and_large_projection_scales() {
    let mut model = UncertaintyModel::new();
    let (a, b) = model
        .correlated_pair("a", 0.0_f64, 1e150, "b", 0.0_f64, 1e-250, 1e-100)
        .unwrap();
    assert!((a.covariance_si(&model, &b) / 1e-200 - 1.0).abs() < 1e-14);
    assert!((a.correlation(&model, &b).unwrap() / 1e-100 - 1.0).abs() < 1e-14);

    let (a, b) = model
        .correlated_pair("a", 0.0_f64, 1e154, "b", 0.0_f64, 1e154, 1.0)
        .unwrap();
    let large = (&a + b) * 1e154_f64;
    let small = a * 1e-308_f64;
    assert!((large.covariance_si(&model, &small) / 2e154 - 1.0).abs() < 1e-14);
    assert_eq!(large.correlation(&model, &small), Some(1.0));

    let g = model
        .correlated_group(["p", "q", "r"], [0.0_f64; 3], [[1.0; 3]; 3])
        .unwrap();
    let null3 = &g[0] + &g[1] - 2.0_f64 * &g[2];
    assert_eq!(null3.standard_uncertainty_si(&model), 0.0);
    let budget3 = null3.variance_budget(&model);
    assert_eq!(budget3.total_variance_si(), 0.0);
    assert!(budget3.entries().is_empty());
}
