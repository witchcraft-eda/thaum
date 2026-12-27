//! Integration tests for dsi interchange.

#![cfg(feature = "d-si")]

use thaum_core::dsi::{
    DSI_XML_NAMESPACE, DsiCoverageInterval, DsiDistribution, DsiError, DsiExpandedUncertainty,
    DsiReal, DsiRealDyn, DsiRealList, DsiUnitFormat, dsi_unit_to_ucum, format_dsi_unit,
    parse_dsi_unit,
};
use thaum_core::f64::{
    AbsorbedDose, Force, Mass, Resistance, Velocity, Voltage, kilogram, kiloohm, meter, millivolt,
    newton, ohm, second, volt,
};
use thaum_core::parsing::Dimension;
use thaum_core::{DynQuantity, QuantityKind};

#[test]
fn parses_ptb_dsi_v2_2_xml_and_json_fixtures() {
    let xml_volt = r#"<?xml version="1.0" encoding="UTF-8"?>
<!-- Official PTB D-SI v2.2 real quantity fixture -->
<si:real xmlns:si="https://ptb.de/si">
  <si:label>DC Voltage Standard</si:label>
  <si:value>10.000024</si:value>
  <si:unit>\volt</si:unit>
  <si:dateTime>2026-04-15T10:30:00Z</si:dateTime>
  <si:expandedUnc>
    <si:uncertainty>0.000012</si:uncertainty>
    <si:coverageFactor>2</si:coverageFactor>
    <si:coverageProbability>0.95</si:coverageProbability>
    <si:distribution>normal</si:distribution>
  </si:expandedUnc>
</si:real>"#;

    let parsed_v = DsiReal::<Voltage>::from_dsi_xml(xml_volt).expect("valid D-SI volt XML");

    assert_eq!(parsed_v.label(), Some("DC Voltage Standard"));
    assert_eq!(parsed_v.unit(), r"\volt");
    assert_eq!(parsed_v.date_time(), Some("2026-04-15T10:30:00Z"));
    assert_eq!(parsed_v.value(), 10.000_024 * volt);
    assert_eq!(
        parsed_v.expanded_uncertainty_quantity(),
        Some(0.000_012 * volt)
    );
    assert_eq!(
        parsed_v.expanded_uncertainty().unwrap().distribution,
        Some(DsiDistribution::Normal)
    );

    let json_mv = r#"{
        "si:real": {
            "si:label": "Shunt drop",
            "si:value": 250.5,
            "si:unit": "\\milli\\volt"
        }
    }"#;

    let parsed_mv = DsiReal::<Voltage>::from_dsi_json(json_mv).expect("valid D-SI mV JSON");

    assert_eq!(parsed_mv.label(), Some("Shunt drop"));
    assert_eq!(parsed_mv.value(), 250.5 * millivolt);

    let json_kohm = r#"{ "si:value": 4.7, "si:unit": "\\kilo\\ohm" }"#;

    let parsed_kohm =
        DsiReal::<Resistance>::from_dsi_json(json_kohm).expect("valid unwrapped kOhm JSON");

    assert_eq!(parsed_kohm.value(), 4.7 * kiloohm);

    let xml_kg = r#"<real><value>1.5</value><unit>\kilogram</unit></real>"#;

    let parsed_kg = DsiReal::<Mass>::from_dsi_xml(xml_kg).expect("valid unprefixed kg XML");

    assert_eq!(parsed_kg.value(), 1.5 * kilogram);

    let json_vel_pow =
        r#"{ "si:real": { "si:value": 12.5, "si:unit": "\\metre\\second\\tothe{-1}" } }"#;
    let json_vel_per = r#"{ "si:real": { "si:value": 12.5, "si:unit": "\\metre\\per\\second" } }"#;

    let vel_pow = DsiReal::<Velocity>::from_dsi_json(json_vel_pow).expect("valid m s^-1 JSON");
    let vel_per = DsiReal::<Velocity>::from_dsi_json(json_vel_per).expect("valid m/s JSON");

    assert_eq!(vel_pow.value(), 12.5 * meter / second);
    assert_eq!(vel_per.value(), 12.5 * meter / second);

    let ucum_mv = DsiReal::<Voltage>::from_dsi_json(r#"{ "si:value": 50.0, "si:unit": "mV" }"#)
        .expect("UCUM mV");
    let ucum_kohm =
        DsiReal::<Resistance>::from_dsi_json(r#"{ "si:value": 2.2, "si:unit": "kOhm" }"#)
            .expect("UCUM kOhm");
    let ucum_force =
        DsiReal::<Force>::from_dsi_json(r#"{ "si:value": 9.81, "si:unit": "kg.m/s2" }"#)
            .expect("UCUM kg.m/s2");

    assert_eq!(ucum_mv.value(), 50.0 * millivolt);
    assert_eq!(ucum_kohm.value(), 2.2 * kiloohm);
    assert_eq!(ucum_force.value(), 9.81 * newton);

    let dyn_cel = DsiRealDyn::from_dsi_json(r#"{ "si:value": 20.0, "si:unit": "Cel" }"#)
        .expect("UCUM Cel in DsiRealDyn");
    let dyn_dsi_cel =
        DsiRealDyn::from_dsi_json(r#"{ "si:value": 20.0, "si:unit": "\\degreeCelsius" }"#)
            .expect("D-SI degreeCelsius in DsiRealDyn");

    assert!((dyn_cel.value().si() - 293.15).abs() < 1e-12);
    assert!((dyn_dsi_cel.value().si() - 293.15).abs() < 1e-12);
    assert_eq!(dyn_dsi_cel.value().kind(), Some(QuantityKind::Temperature));
}

#[test]
fn translates_and_formats_dsi_and_ucum_units() {
    assert_eq!(dsi_unit_to_ucum(r"\volt").unwrap(), "V");
    assert_eq!(dsi_unit_to_ucum(r"\milli\volt").unwrap(), "mV");
    assert_eq!(dsi_unit_to_ucum(r"\kilo\ohm").unwrap(), "kOhm");
    assert_eq!(dsi_unit_to_ucum(r"\kilogram").unwrap(), "kg");
    assert_eq!(
        dsi_unit_to_ucum(r"\metre\second\tothe{-1}").unwrap(),
        "m.s-1"
    );
    assert_eq!(dsi_unit_to_ucum(r"\metre\per\second").unwrap(), "m/s");
    assert_eq!(dsi_unit_to_ucum(r"\degreeCelsius").unwrap(), "Cel");
    assert_eq!(dsi_unit_to_ucum(r"\one").unwrap(), "1");
    assert_eq!(dsi_unit_to_ucum("kOhm").unwrap(), "kOhm");

    let parsed = parse_dsi_unit(r"\milli\volt").expect("parse mV");

    assert_eq!(parsed.dimension(), Dimension::VOLTAGE);
    assert_eq!(parsed.kind(), Some(QuantityKind::Voltage));
    assert_eq!(parsed.to_si(125.0), 0.125);

    assert_eq!(
        format_dsi_unit(
            Dimension::VOLTAGE,
            Some(QuantityKind::Voltage),
            DsiUnitFormat::DsiBackslash
        ),
        r"\volt"
    );
    assert_eq!(
        format_dsi_unit(
            Dimension::VOLTAGE,
            Some(QuantityKind::Voltage),
            DsiUnitFormat::Ucum
        ),
        "V"
    );
    assert_eq!(
        format_dsi_unit(
            Dimension::VELOCITY,
            Some(QuantityKind::Velocity),
            DsiUnitFormat::DsiBackslash
        ),
        r"\metre\second\tothe{-1}"
    );
    assert_eq!(
        format_dsi_unit(
            Dimension::VELOCITY,
            Some(QuantityKind::Velocity),
            DsiUnitFormat::Ucum
        ),
        "m/s"
    );
}

#[test]
fn lossless_json_and_xml_roundtrip_preserves_metadata_scaling_and_uncertainties() {
    let label = r#"Channel A <1> & "ref" 'cal'"#;
    let timestamp = "2026-04-15T12:34:56Z";

    let record = DsiReal::new(125.5 * millivolt)
        .expect("finite voltage")
        .with_label(label)
        .with_date_time(timestamp)
        .with_unit(r"\milli\volt")
        .expect("millivolt unit")
        .with_expanded_uncertainty(0.25 * millivolt, 2.0, 0.95, Some(DsiDistribution::Normal))
        .expect("valid expanded uncertainty")
        .with_coverage_interval(
            0.125 * millivolt,
            125.25 * millivolt,
            125.75 * millivolt,
            0.95,
            Some(DsiDistribution::StudentT),
        )
        .expect("valid coverage interval");

    let json = record.to_dsi_json().expect("serialize JSON");
    let from_json = DsiReal::<Voltage>::from_dsi_json(&json).expect("deserialize JSON");

    let xml = record.to_dsi_xml().expect("serialize XML");
    let from_xml = DsiReal::<Voltage>::from_dsi_xml(&xml).expect("deserialize XML");

    assert!(xml.contains(DSI_XML_NAMESPACE));
    assert!(xml.contains("&lt;1&gt; &amp; &quot;ref&quot; &apos;cal&apos;"));
    assert_eq!(from_json, record);
    assert_eq!(from_xml, record);
    assert_eq!(from_xml.label(), Some(label));
    assert_eq!(from_xml.date_time(), Some(timestamp));
    assert_eq!(from_xml.value(), 125.5 * millivolt);
    assert_eq!(from_xml.expanded_uncertainty().unwrap().uncertainty, 0.25);
    assert_eq!(
        from_xml.expanded_uncertainty_quantity(),
        Some(0.25 * millivolt)
    );
    assert_eq!(
        from_xml.coverage_interval_quantities(),
        Some((0.125 * millivolt, 125.25 * millivolt, 125.75 * millivolt))
    );

    let rescaled = record.with_unit(r"\volt").expect("rescale to volt");

    assert_eq!(rescaled.unit(), r"\volt");
    assert_eq!(
        rescaled.expanded_uncertainty().unwrap().uncertainty,
        0.000_25
    );
    assert_eq!(
        rescaled.expanded_uncertainty_quantity(),
        Some(0.25 * millivolt)
    );
    assert_eq!(
        rescaled.coverage_interval_quantities(),
        Some((0.125 * millivolt, 125.25 * millivolt, 125.75 * millivolt))
    );
}

#[test]
fn dynamic_and_typed_conversion_roundtrips_and_rejects_mismatches() {
    let typed = DsiReal::new(3.3 * volt)
        .expect("finite voltage")
        .with_label("Rail 3V3")
        .with_unit(r"\milli\volt")
        .expect("mV unit")
        .with_expanded_uncertainty(5.0 * millivolt, 2.0, 0.95, Some(DsiDistribution::Normal))
        .expect("valid expanded unc");

    let dynamic = typed.to_dynamic();
    let xml = dynamic.to_dsi_xml().expect("dyn XML");
    let json = dynamic.to_dsi_json().expect("dyn JSON");

    let dyn_from_xml = DsiRealDyn::from_dsi_xml(&xml).expect("parse dyn XML");
    let dyn_from_json = DsiRealDyn::from_dsi_json(&json).expect("parse dyn JSON");
    let back_from_xml =
        DsiReal::<Voltage>::try_from_dynamic(&dyn_from_xml).expect("back to Voltage");
    let back_from_json = dyn_from_json
        .try_into_typed::<Voltage>()
        .expect("try_into_typed Voltage");

    assert_eq!(back_from_xml, typed);
    assert_eq!(back_from_json, typed);

    let time_dyn = DsiRealDyn::from_dsi_xml(
        r#"<si:real xmlns:si="https://ptb.de/si"><si:value>2.5</si:value><si:unit>\second</si:unit></si:real>"#,
    )
    .expect("valid time D-SI XML");

    let mismatch = DsiReal::<Voltage>::try_from_dynamic(&time_dyn);

    assert!(matches!(mismatch, Err(DsiError::DimensionMismatch { .. })));

    let direct_mismatch = DsiReal::<Voltage>::from_dsi_json(
        r#"{ "si:real": { "si:value": 1.0, "si:unit": "\\second" } }"#,
    );

    assert!(matches!(
        direct_mismatch,
        Err(DsiError::DimensionMismatch { .. })
    ));

    let kind_mismatch = DsiReal::<AbsorbedDose>::from_dsi_json(
        r#"{ "si:real": { "si:value": 1.0, "si:unit": "\\sievert" } }"#,
    );

    assert!(matches!(
        kind_mismatch,
        Err(DsiError::DimensionMismatch { .. })
    ));

    let temp_dyn = DsiRealDyn::new(DynQuantity::from_kind(298.15, QuantityKind::Temperature))
        .expect("valid temp dyn")
        .with_unit(r"\degreeCelsius")
        .expect("Cel unit");
    let temp_xml = temp_dyn.to_dsi_xml().expect("temp XML");
    let temp_parsed = DsiRealDyn::from_dsi_xml(&temp_xml).expect("parse temp XML");

    assert!((temp_parsed.value().si() - 298.15).abs() < 1e-12);
    assert_eq!(temp_parsed.unit(), r"\degreeCelsius");
}

#[test]
fn real_list_roundtrips_through_json_and_xml() {
    let p1 = DsiReal::new(1.0 * volt)
        .expect("p1")
        .with_label("Point 1")
        .with_expanded_uncertainty(0.001 * volt, 2.0, 0.95, Some(DsiDistribution::Normal))
        .expect("p1 unc");
    let p2 = DsiReal::new(250.0 * millivolt)
        .expect("p2")
        .with_label("Point 2")
        .with_unit(r"\milli\volt")
        .expect("p2 unit");
    let p3 = DsiReal::new(5.0 * volt)
        .expect("p3")
        .with_date_time("2026-04-15T13:00:00Z");

    let list = DsiRealList::new(vec![p1, p2, p3]).with_label("Calibration Sweep <DC>");

    let json = list.to_dsi_json().expect("list JSON");
    let from_json = DsiRealList::<Voltage>::from_dsi_json(&json).expect("parse list JSON");

    let xml = list.to_dsi_xml().expect("list XML");
    let from_xml = DsiRealList::<Voltage>::from_dsi_xml(&xml).expect("parse list XML");

    assert_eq!(list.len(), 3);
    assert!(!list.is_empty());
    assert!(xml.starts_with(r#"<si:realList xmlns:si="https://ptb.de/si">"#));
    assert_eq!(from_json, list);
    assert_eq!(from_xml, list);
}

#[test]
fn rejects_malformed_xml_invalid_values_uncertainties_and_units() {
    let mismatched_tag = r#"<si:real xmlns:si="https://ptb.de/si"><si:value>1.0</si:unit><si:unit>\volt</si:unit></si:real>"#;
    let prefix_mismatch = r#"<si:real xmlns:si="https://ptb.de/si"><si:value>1.0</value><si:unit>\volt</si:unit></si:real>"#;
    let unclosed = r#"<si:real xmlns:si="https://ptb.de/si"><si:value>1.0</si:value>"#;
    let bad_entity = r#"<si:real><si:label>&bogus;</si:label><si:value>1.0</si:value><si:unit>\volt</si:unit></si:real>"#;
    let bad_comment =
        r#"<!-- unclosed <si:real><si:value>1.0</si:value><si:unit>\volt</si:unit></si:real>"#;

    assert!(matches!(
        DsiReal::<Voltage>::from_dsi_xml(mismatched_tag),
        Err(DsiError::InvalidXml(_))
    ));
    assert!(matches!(
        DsiReal::<Voltage>::from_dsi_xml(prefix_mismatch),
        Err(DsiError::InvalidXml(_))
    ));
    assert!(matches!(
        DsiReal::<Voltage>::from_dsi_xml(unclosed),
        Err(DsiError::InvalidXml(_))
    ));
    assert!(matches!(
        DsiReal::<Voltage>::from_dsi_xml(bad_entity),
        Err(DsiError::InvalidXml(_))
    ));
    assert!(matches!(
        DsiReal::<Voltage>::from_dsi_xml(bad_comment),
        Err(DsiError::InvalidXml(_))
    ));

    assert!(matches!(
        DsiReal::new(f64::NAN * volt),
        Err(DsiError::NonFinite)
    ));
    assert!(matches!(
        DsiReal::new(f64::INFINITY * volt),
        Err(DsiError::NonFinite)
    ));
    assert!(matches!(
        DsiReal::<Voltage>::from_dsi_xml(
            r#"<si:real><si:value>NaN</si:value><si:unit>\volt</si:unit></si:real>"#
        ),
        Err(DsiError::NonFinite)
    ));

    assert!(matches!(
        DsiExpandedUncertainty::new(-0.1, 2.0, 0.95, None),
        Err(DsiError::InvalidUncertainty(_))
    ));
    assert!(matches!(
        DsiExpandedUncertainty::new(0.1, 0.0, 0.95, None),
        Err(DsiError::InvalidUncertainty(_))
    ));
    assert!(matches!(
        DsiExpandedUncertainty::new(0.1, 2.0, 0.0, None),
        Err(DsiError::InvalidCoverageProbability(_))
    ));
    assert!(matches!(
        DsiExpandedUncertainty::new(0.1, 2.0, 1.0, None),
        Err(DsiError::InvalidCoverageProbability(_))
    ));

    assert!(matches!(
        DsiCoverageInterval::new(-0.01, 1.0, 2.0, 0.95, None),
        Err(DsiError::InvalidUncertainty(_))
    ));
    assert!(matches!(
        DsiCoverageInterval::new(0.1, 3.0, 2.0, 0.95, None),
        Err(DsiError::InvalidUncertainty(_))
    ));
    assert!(matches!(
        DsiCoverageInterval::new(0.1, 1.0, 2.0, 1.05, None),
        Err(DsiError::InvalidCoverageProbability(_))
    ));

    assert!(matches!(
        parse_dsi_unit(r"\unknownUnit"),
        Err(DsiError::InvalidUnit(_))
    ));
    assert!(matches!(
        parse_dsi_unit(r"\kilo\kilogram"),
        Err(DsiError::InvalidUnit(_))
    ));
    assert!(matches!(parse_dsi_unit(""), Err(DsiError::InvalidUnit(_))));
    assert!(matches!(
        DsiReal::<Resistance>::new(100.0 * ohm)
            .unwrap()
            .with_unit("not_a_unit"),
        Err(DsiError::InvalidUnit(_))
    ));
}

#[test]
fn streaming_xml_and_json_handle_v2_2_mu_custom_xmlns_cdata_and_strict_errors() {
    // 1. Custom xmlns prefix inheritance, XML comments, CDATA, PI, and D-SI v2.2
    //    measurementUncertaintyUnivariate (expandedMU + coverageIntervalMU).
    let v2_xml = "\u{feff}<?xml version=\"1.0\"?>\
<!-- header comment -->\
<ptb:real xmlns:ptb=\"https://ptb.de/si\" extra=\"a &amp; b\">\
  <ptb:label><![CDATA[Ref <V> & 1]]></ptb:label>\
  <ptb:value> 12.5 <!-- inline comment --> </ptb:value>\
  <ptb:unit>\\milli\\volt</ptb:unit>\
  <ptb:measurementUncertaintyUnivariate>\
    <ptb:expandedMU>\
      <ptb:valueExpandedMU>0.25</ptb:valueExpandedMU>\
      <ptb:coverageFactor>2</ptb:coverageFactor>\
      <ptb:coverageProbability>0.95</ptb:coverageProbability>\
      <ptb:distribution>rectangular</ptb:distribution>\
    </ptb:expandedMU>\
    <ptb:coverageIntervalMU>\
      <ptb:valueStandardMU>0.125</ptb:valueStandardMU>\
      <ptb:intervalMin>12.25</ptb:intervalMin>\
      <ptb:intervalMax>12.75</ptb:intervalMax>\
      <ptb:coverageProbability>0.95</ptb:coverageProbability>\
      <ptb:distribution>custom-dist</ptb:distribution>\
    </ptb:coverageIntervalMU>\
  </ptb:measurementUncertaintyUnivariate>\
  <other:ignored xmlns:other=\"https://example.org/x\" k=\"1\"><other:child/></other:ignored>\
</ptb:real>";

    let parsed = DsiReal::<Voltage>::from_dsi_xml(v2_xml).expect("valid v2.2 XML");
    assert_eq!(parsed.label(), Some("Ref <V> & 1"));
    assert_eq!(parsed.value(), 12.5 * millivolt);
    let eu = parsed.expanded_uncertainty().unwrap();
    assert_eq!(eu.uncertainty, 0.25);
    assert_eq!(eu.distribution, Some(DsiDistribution::Rectangular));
    let ci = parsed.coverage_interval().unwrap();
    assert_eq!(ci.standard_uncertainty, 0.125);
    assert_eq!(
        ci.distribution,
        Some(DsiDistribution::Other("custom-dist".to_owned()))
    );

    // 2. D-SI v2.2 JSON with measurementUncertaintyUnivariate + null optional fields.
    let v2_json = r#"{
        "si:real": {
            "si:label": null,
            "si:value": 12.5,
            "si:unit": "\\milli\\volt",
            "si:dateTime": null,
            "si:expandedUnc": null,
            "si:measurementUncertaintyUnivariate": {
                "si:expandedMU": {
                    "si:valueExpandedMU": 0.25,
                    "si:coverageFactor": 2,
                    "si:coverageProbability": 0.95,
                    "si:distribution": "rectangular"
                },
                "si:coverageIntervalMU": {
                    "si:valueStandardMU": 0.125,
                    "si:intervalMin": 12.25,
                    "si:intervalMax": 12.75,
                    "si:coverageProbability": 0.95,
                    "si:distribution": null
                }
            }
        }
    }"#;
    let parsed_j = DsiReal::<Voltage>::from_dsi_json(v2_json).expect("valid v2.2 JSON");
    assert_eq!(parsed_j.label(), None);
    assert_eq!(parsed_j.value(), 12.5 * millivolt);
    assert_eq!(parsed_j.expanded_uncertainty().unwrap().uncertainty, 0.25);
    assert_eq!(parsed_j.coverage_interval().unwrap().interval_max, 12.75);

    // 3. Strict duplicate prefixed + unprefixed JSON key rejection & duplicate uncertainty rejection.
    assert!(matches!(
        DsiReal::<Voltage>::from_dsi_json(r#"{"si:value": 1.0, "value": 2.0, "si:unit": "V"}"#),
        Err(DsiError::InvalidJson(_))
    ));
    assert!(matches!(
        DsiReal::<Voltage>::from_dsi_json(
            r#"{"si:value": 1.0, "si:unit": "V",
                "si:expandedUnc": {"si:uncertainty": 0.1, "si:coverageFactor": 2, "si:coverageProbability": 0.95},
                "si:measurementUncertaintyUnivariate": {"si:expandedMU": {"si:valueExpandedMU": 0.1, "si:coverageFactor": 2, "si:coverageProbability": 0.95}}}"#
        ),
        Err(DsiError::InvalidJson(_))
    ));
    assert!(matches!(
        DsiReal::<Voltage>::from_dsi_json(r#"{"si:value": 1.0, "si:unit": "V"} trailing"#),
        Err(DsiError::InvalidJson(_))
    ));

    // 4. XML mixed content, duplicate attributes, illegal ']]>', and >64 nesting rejection.
    assert!(matches!(
        DsiReal::<Voltage>::from_dsi_xml(
            r#"<si:real>stray<si:value>1.0</si:value><si:unit>V</si:unit></si:real>"#
        ),
        Err(DsiError::InvalidXml(_))
    ));
    assert!(matches!(
        DsiReal::<Voltage>::from_dsi_xml(
            r#"<si:real a="1" a="2"><si:value>1.0</si:value><si:unit>V</si:unit></si:real>"#
        ),
        Err(DsiError::InvalidXml(_))
    ));
    assert!(matches!(
        DsiReal::<Voltage>::from_dsi_xml(
            r#"<si:real><si:label>bad]]>text</si:label><si:value>1.0</si:value><si:unit>V</si:unit></si:real>"#
        ),
        Err(DsiError::InvalidXml(_))
    ));
    let deep = format!(
        "{}<si:value>1</si:value><si:unit>V</si:unit>{}",
        "<si:real>".repeat(65),
        "</si:real>".repeat(65)
    );
    assert!(matches!(
        DsiReal::<Voltage>::from_dsi_xml(&deep),
        Err(DsiError::InvalidXml(_))
    ));
}
