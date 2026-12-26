//! Integration tests for serde prefixed.

#![cfg(feature = "serde")]

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use thaum::SiPrefix;
use thaum::f64::*;
use thaum_series::{PrefixedSeries, UnitSeries};
use thaum_signals::{Decibel, VoltageNoiseDensity};

#[test]
fn degree_series_rejects_overflow_in_any_element() {
    assert!(
        thaum_series::serde_series::deg_f64::deserialize(serde_json::json!({
            "unit": "rad", "prefix": "", "values": [0.0, 1e308]
        }))
        .is_err()
    );
}

#[test]
fn prefixed_series_and_unit_series_emit_headered_objects_and_reject_bare_arrays() {
    let freqs = PrefixedSeries::<Frequency>::from_quantities(&[
        1.0 * megahertz,
        10.0 * megahertz,
        100.0 * megahertz,
    ]);
    let json = serde_json::to_string(&freqs).unwrap();
    let v: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(
        v,
        serde_json::json!({
            "kind": "inverse_time",
            "prefix": "M",
            "unit": "Hz",
            "values": [1.0, 10.0, 100.0]
        })
    );
    let decoded: PrefixedSeries<Frequency> = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded, freqs);
    assert_eq!(
        decoded.to_quantities(),
        vec![1.0 * megahertz, 10.0 * megahertz, 100.0 * megahertz]
    );

    let lengths = PrefixedSeries::<Length>::from_quantities(&[
        1.6 * micrometer,
        2.4 * micrometer,
        3.2 * micrometer,
        12.8 * micrometer,
    ]);
    assert_eq!(lengths.prefix(), "u");
    assert_eq!(lengths.unit(), "m");
    assert_eq!(lengths.values(), &[1.6, 2.4, 3.2, 12.8]);
    assert_eq!(lengths.exp10(), -6);

    let time_explicit =
        PrefixedSeries::<Time>::from_parts("n", "s", vec![0.0, 0.25, 0.5, 0.75]).unwrap();
    assert_eq!(time_explicit.get_quantity(1), Some(0.25 * nanosecond));
    assert_eq!(
        time_explicit.to_si_vec()[2].to_bits(),
        (0.5_f64 / 1e9).to_bits()
    );
    let time_with_prefix = PrefixedSeries::<Time>::from_quantities_with_prefix(
        &[0.0 * second, 0.25 * nanosecond, 0.5 * nanosecond],
        Some(SiPrefix::Nano),
    )
    .unwrap();
    assert_eq!(time_with_prefix.prefix(), "n");
    assert_eq!(time_with_prefix.values(), &[0.0, 0.25, 0.5]);

    // Angle series in degrees
    let phase = PrefixedSeries::<Angle>::from_degree_values(vec![0.0, -45.0, -90.0]).unwrap();
    let phase_json = serde_json::to_string(&phase).unwrap();
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&phase_json).unwrap(),
        serde_json::json!({ "kind": "angle", "prefix": "", "unit": "deg", "values": [0.0, -45.0, -90.0] })
    );
    let phase_back: PrefixedSeries<Angle> = serde_json::from_str(&phase_json).unwrap();
    assert_eq!(phase_back.to_deg_vec(), vec![0.0, -45.0, -90.0]);

    // UnitSeries for dB, dBc/Hz, noise density
    let mag = UnitSeries::from_db(vec![64.2, 44.2, 24.1]).unwrap();
    let mag_json = serde_json::to_string(&mag).unwrap();
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&mag_json).unwrap(),
        serde_json::json!({ "prefix": "", "unit": "dB", "values": [64.2, 44.2, 24.1] })
    );
    let mag_back: UnitSeries = serde_json::from_str(&mag_json).unwrap();
    assert_eq!(mag_back, mag);

    let noise = UnitSeries::from_voltage_noise(&[
        VoltageNoiseDensity::from_nv_per_rthz(4.2),
        VoltageNoiseDensity::from_nv_per_rthz(8.5),
    ])
    .unwrap();
    assert_eq!(noise.prefix(), "n");
    assert_eq!(noise.unit(), "V/rtHz");
    assert_eq!(noise.values(), &[4.2, 8.5]);
    assert_eq!(
        noise.to_si_vec().unwrap()[1].to_bits(),
        (8.5_f64 / 1e9).to_bits()
    );

    // Negative tests: reject bare arrays, wrong dimensions, bad prefixes, unknown fields, non-finite
    assert!(serde_json::from_str::<PrefixedSeries<Time>>("[0.0, 1e-9, 2e-9]").is_err());
    assert!(serde_json::from_str::<UnitSeries>("[64.2, 44.2]").is_err());
    assert!(
        serde_json::from_str::<PrefixedSeries<Time>>(
            r#"{ "prefix": "n", "unit": "F", "values": [1.0] }"#
        )
        .is_err()
    );
    assert!(
        serde_json::from_str::<PrefixedSeries<Time>>(
            r#"{ "prefix": "bogus", "unit": "s", "values": [1.0] }"#
        )
        .is_err()
    );
    assert!(
        serde_json::from_str::<PrefixedSeries<Time>>(
            r#"{ "prefix": "n", "unit": "s", "values": [1.0], "extra": true }"#
        )
        .is_err()
    );
    assert!(
        serde_json::from_str::<UnitSeries>(r#"{ "prefix": "m", "unit": "dB", "values": [1.0] }"#)
            .is_err()
    );
    assert!(
        serde_json::from_str::<UnitSeries>(
            r#"{ "prefix": "", "unit": "furlongs", "values": [1.0] }"#
        )
        .is_err()
    );
    assert!(PrefixedSeries::<Time>::from_parts("n", "s", vec![f64::NAN]).is_err());
    assert!(UnitSeries::from_db(vec![f64::INFINITY]).is_err());
}

#[test]
fn serde_series_and_scalar_f64_adapters_roundtrip_and_reject_bare_values() {
    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct StudyWire {
        #[serde(with = "thaum_series::serde_series")]
        freqs: Vec<Frequency>,
        #[serde(with = "thaum_series::serde_series::time_s")]
        time: Vec<f64>,
        #[serde(with = "thaum_series::serde_series::deg_f64")]
        phase: Vec<f64>,
        #[serde(with = "thaum_series::serde_series::decibels")]
        s21: Vec<Decibel>,
        #[serde(with = "thaum_series::serde_series::voltage_noise")]
        noise: Vec<VoltageNoiseDensity>,
        #[serde(with = "thaum_series::serde_series::voltage_v_map")]
        waves: BTreeMap<String, Vec<f64>>,
        #[serde(with = "thaum_signals::serde_prefixed::scalar_f64::db")]
        gain: f64,
        #[serde(with = "thaum_signals::serde_prefixed::scalar_f64::dbfs")]
        fund: f64,
        #[serde(with = "thaum_signals::serde_prefixed::scalar_f64::bits")]
        enob: f64,
        #[serde(with = "thaum::serde_prefixed::scalar_f64::v_per_us::option")]
        slew: Option<f64>,
        #[serde(with = "thaum::serde_prefixed::scalar_f64::current_ma::btree_map")]
        net_i: BTreeMap<String, f64>,
    }

    let mut waves = BTreeMap::new();
    waves.insert("v(out)".to_string(), vec![0.0, 0.5, 1.25]);
    let mut net_i = BTreeMap::new();
    net_i.insert("vdd".to_string(), 4.2);

    let orig = StudyWire {
        freqs: vec![1.0 * megahertz, 10.0 * megahertz],
        time: vec![0.0, 2.5e-9, 5.0e-9],
        phase: vec![0.0, -45.0, -90.0],
        s21: vec![Decibel::new(20.0), Decibel::new(14.0)],
        noise: vec![VoltageNoiseDensity::from_nv_per_rthz(4.5)],
        waves,
        gain: 62.5,
        fund: -0.5,
        enob: 7.88,
        slew: Some(25.0),
        net_i,
    };

    let val = serde_json::to_value(&orig).unwrap();
    assert_eq!(
        val["freqs"],
        serde_json::json!({ "kind": "inverse_time", "prefix": "M", "unit": "Hz", "values": [1.0, 10.0] })
    );
    assert_eq!(
        val["time"],
        serde_json::json!({ "kind": "time", "prefix": "n", "unit": "s", "values": [0.0, 2.5, 5.0] })
    );
    assert_eq!(
        val["phase"],
        serde_json::json!({ "kind": "angle", "prefix": "", "unit": "deg", "values": [0.0, -45.0, -90.0] })
    );
    assert_eq!(
        val["s21"],
        serde_json::json!({ "prefix": "", "unit": "dB", "values": [20.0, 14.0] })
    );
    assert_eq!(
        val["noise"],
        serde_json::json!({ "prefix": "n", "unit": "V/rtHz", "values": [4.5] })
    );
    assert_eq!(
        val["waves"]["v(out)"],
        serde_json::json!({ "kind": "voltage", "prefix": "", "unit": "V", "values": [0.0, 0.5, 1.25] })
    );
    assert_eq!(val["gain"], serde_json::json!("62.5 dB"));
    assert_eq!(val["fund"], serde_json::json!("-0.5 dBFS"));
    assert_eq!(val["enob"], serde_json::json!("7.88 bits"));
    assert_eq!(val["slew"], serde_json::json!("25 V/us"));
    assert_eq!(val["net_i"]["vdd"], serde_json::json!("4.2 mA"));

    let decoded: StudyWire = serde_json::from_value(val.clone()).unwrap();
    assert_eq!(decoded, orig);

    // Reject bare arrays and bare scalars
    let mut bad_arr = val.clone();
    bad_arr["time"] = serde_json::json!([0.0, 2.5e-9]);
    assert!(serde_json::from_value::<StudyWire>(bad_arr).is_err());

    let mut bad_scalar = val.clone();
    bad_scalar["gain"] = serde_json::json!(62.5);
    assert!(serde_json::from_value::<StudyWire>(bad_scalar).is_err());

    let mut bad_unit = val;
    bad_unit["s21"] = serde_json::json!({ "prefix": "", "unit": "dBm", "values": [20.0] });
    assert!(serde_json::from_value::<StudyWire>(bad_unit).is_err());
}

#[test]
fn shared_dimensions_do_not_erase_the_declared_kind() {
    use thaum::Coordinate;
    let u = SpecificInternalEnergy::from_si(100_000.0);
    let series = UnitSeries::from_samples(&[u]).unwrap();
    let mut json = serde_json::to_value(&series).unwrap();
    assert_eq!(json["kind"], "specific_internal_energy");
    let restored: UnitSeries = serde_json::from_value(json.clone()).unwrap();
    assert_eq!(
        restored.to_samples::<SpecificInternalEnergy>().unwrap(),
        [u]
    );
    assert!(restored.to_samples::<SpecificEnthalpy>().is_err());
    assert!(restored.to_samples::<AbsorbedDose>().is_err());
    assert!(restored.into_prefixed::<SpecificEnthalpy>().is_err());
    assert!(serde_json::from_value::<PrefixedSeries<SpecificEnthalpy>>(json.clone()).is_err());
    json["kind"] = "voltage".into();
    assert!(serde_json::from_value::<UnitSeries>(json.clone()).is_err());
    json["kind"] = "unknown_kind".into();
    assert!(serde_json::from_value::<UnitSeries>(json).is_err());

    let torque = PrefixedSeries::<Torque>::from_quantities(&[1.0 * newton_meter]);
    let restored: UnitSeries =
        serde_json::from_value(serde_json::to_value(torque).unwrap()).unwrap();
    assert!(restored.to_samples::<Energy>().is_err());
    assert!(restored.to_samples::<thaum::f32::Torque>().is_ok());
    let raw = UnitSeries::new("", "J/kg", vec![1.0]).unwrap();
    assert!(raw.to_samples::<SpecificEnthalpy>().is_ok());
}
