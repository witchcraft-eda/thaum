//! Integration tests for dsi uncertainty.

#![cfg(feature = "d-si")]

use thaum::f64::{Resistance, Voltage, ampere, kiloohm, ohm, volt};
use thaum_uncertainty::dsi::{DsiDistribution, DsiReal};
use thaum_uncertainty::{
    ExecutionMode, McInputSet, MonteCarloConfig, Uncertain, UncertaintyModel, monte_carlo,
};

#[test]
fn gum_confidence_interval_infinite_dof_roundtrips_as_normal_dsi() {
    let mut model = UncertaintyModel::new();
    let r1 = model.independent("R1", 100.0 * ohm, 1.0 * ohm).expect("R1");
    let r2 = model.independent("R2", 100.0 * ohm, 1.0 * ohm).expect("R2");
    let v_in = model
        .independent("Vin", 10.0 * volt, 0.05 * volt)
        .expect("Vin");

    let v_out: Uncertain<Voltage> = &v_in * (&r2 / (&r1 + &r2));
    let ci = v_out
        .confidence_interval(&model, 0.95)
        .expect("95% confidence interval");

    assert!(ci.effective_dof.is_infinite());

    let dsi = ci
        .to_dsi_real(Some("Voltage divider output"))
        .expect("to_dsi_real");
    let xml = dsi.to_dsi_xml().expect("to_dsi_xml");
    let json = dsi.to_dsi_json().expect("to_dsi_json");

    let parsed_xml = DsiReal::<Voltage>::from_dsi_xml(&xml).expect("from_dsi_xml");
    let parsed_json = DsiReal::<Voltage>::from_dsi_json(&json).expect("from_dsi_json");

    assert!(xml.contains("<si:distribution>normal</si:distribution>"));
    assert!(json.contains(r#""si:distribution":"normal""#));
    assert_eq!(parsed_xml.label(), Some("Voltage divider output"));
    assert_eq!(parsed_xml.value(), ci.nominal);
    assert_eq!(
        parsed_xml.expanded_uncertainty_quantity(),
        Some(ci.expanded_uncertainty)
    );
    assert_eq!(
        parsed_xml.expanded_uncertainty().unwrap().coverage_factor,
        ci.coverage_factor
    );
    assert_eq!(
        parsed_xml
            .expanded_uncertainty()
            .unwrap()
            .coverage_probability,
        ci.confidence
    );
    assert_eq!(
        parsed_xml.expanded_uncertainty().unwrap().distribution,
        Some(DsiDistribution::Normal)
    );
    assert_eq!(parsed_json, parsed_xml);
}

#[test]
fn gum_confidence_interval_finite_dof_roundtrips_as_student_t_dsi() {
    let mut model = UncertaintyModel::new();
    let v_a = model
        .independent_with_dof("Va", 5.0 * volt, 0.02 * volt, Some(9.0))
        .expect("Va");
    let v_b = model
        .independent_with_dof("Vb", 1.25 * volt, 0.015 * volt, Some(12.0))
        .expect("Vb");

    let v_sum: Uncertain<Voltage> = &v_a + &v_b;
    let ci = v_sum
        .confidence_interval(&model, 0.95)
        .expect("Welch-Satterthwaite CI");

    assert!(ci.effective_dof.is_finite());

    let dsi = ci
        .to_dsi_real(Some("Series voltage sum"))
        .expect("to_dsi_real");
    let xml = ci
        .to_dsi_xml(Some("Series voltage sum"))
        .expect("to_dsi_xml");
    let json = ci
        .to_dsi_json(Some("Series voltage sum"))
        .expect("to_dsi_json");

    let parsed_xml = DsiReal::<Voltage>::from_dsi_xml(&xml).expect("from_dsi_xml");
    let parsed_json = DsiReal::<Voltage>::from_dsi_json(&json).expect("from_dsi_json");

    assert!(xml.contains("<si:distribution>t</si:distribution>"));
    assert!(json.contains(r#""si:distribution":"t""#));
    assert_eq!(parsed_xml, dsi);
    assert_eq!(parsed_json, dsi);
    assert_eq!(parsed_xml.value(), ci.nominal);
    assert_eq!(
        parsed_xml.expanded_uncertainty_quantity(),
        Some(ci.expanded_uncertainty)
    );
    assert_eq!(
        parsed_xml.expanded_uncertainty().unwrap().distribution,
        Some(DsiDistribution::StudentT)
    );
}

#[test]
fn monte_carlo_asymmetric_nonlinear_resistance_roundtrips_coverage_interval() {
    let mut inputs = McInputSet::new();
    inputs
        .add_normal("V", 10.0 * volt, 0.1 * volt)
        .expect("voltage input");
    inputs
        .add_rectangular_bounds("I", 0.06 * ampere, 0.14 * ampere)
        .expect("current input");

    let config = MonteCarloConfig::new(4_096)
        .with_confidence(0.95)
        .with_execution(ExecutionMode::Sequential);

    // R = V / I is strictly convex in I, yielding an asymmetric output distribution.
    let report = monte_carlo::<Resistance>(&inputs, &config, |x| x[0] / x[1])
        .expect("Monte Carlo propagation");

    let dsi_shortest = report
        .to_dsi_real_shortest(Some("Nonlinear resistance (shortest 95%)"))
        .expect("to_dsi_real_shortest");
    let xml = dsi_shortest.to_dsi_xml().expect("shortest XML");
    let json = dsi_shortest.to_dsi_json().expect("shortest JSON");

    let parsed_xml = DsiReal::<Resistance>::from_dsi_xml(&xml).expect("parse shortest XML");
    let parsed_json = DsiReal::<Resistance>::from_dsi_json(&json).expect("parse shortest JSON");

    assert_eq!(parsed_xml, dsi_shortest);
    assert_eq!(parsed_json, dsi_shortest);
    assert_eq!(parsed_xml.value(), report.mean);
    assert_eq!(
        parsed_xml.coverage_interval_quantities(),
        Some((
            report.std_uncertainty,
            report.shortest_interval.0,
            report.shortest_interval.1,
        ))
    );
    assert_eq!(
        parsed_xml.coverage_interval().unwrap().coverage_probability,
        report.confidence
    );

    let sym_json = report
        .to_dsi_json_symmetric(Some("Nonlinear resistance (symmetric 95%)"))
        .expect("symmetric JSON");
    let sym_xml = report
        .to_dsi_xml_symmetric(Some("Nonlinear resistance (symmetric 95%)"))
        .expect("symmetric XML");

    let parsed_sym_json =
        DsiReal::<Resistance>::from_dsi_json(&sym_json).expect("parse symmetric JSON");
    let parsed_sym_xml =
        DsiReal::<Resistance>::from_dsi_xml(&sym_xml).expect("parse symmetric XML");

    assert_eq!(parsed_sym_json, parsed_sym_xml);
    assert_eq!(
        parsed_sym_xml.coverage_interval_quantities(),
        Some((
            report.std_uncertainty,
            report.symmetric_interval.0,
            report.symmetric_interval.1,
        ))
    );

    let in_kohm = dsi_shortest
        .with_unit(r"\kilo\ohm")
        .expect("rescale to kiloohm");
    let kohm_xml = in_kohm.to_dsi_xml().expect("kohm XML");
    let parsed_kohm = DsiReal::<Resistance>::from_dsi_xml(&kohm_xml).expect("parse kohm XML");
    let (std_q, min_q, max_q) = parsed_kohm.coverage_interval_quantities().unwrap();

    assert_eq!(parsed_kohm.unit(), r"\kilo\ohm");
    assert!((parsed_kohm.value().in_unit(kiloohm) - report.mean.in_unit(kiloohm)).abs() < 1e-12);
    assert!((std_q.in_unit(ohm) - report.std_uncertainty.in_unit(ohm)).abs() < 1e-12);
    assert!((min_q.in_unit(ohm) - report.shortest_interval.0.in_unit(ohm)).abs() < 1e-12);
    assert!((max_q.in_unit(ohm) - report.shortest_interval.1.in_unit(ohm)).abs() < 1e-12);
}
