//! Integration tests for serde.

#![cfg(feature = "serde")]

#[test]
fn pendulum_configuration_accepts_inches_and_typed_angular_input() {
    #[derive(Debug, serde::Serialize, serde::Deserialize, PartialEq)]
    struct Config {
        length: thaum::f64::Length,
        frequency: thaum::f64::AngularFrequency,
        amplitude: thaum::f64::AngularAcceleration,
    }

    let config: Config = serde_json::from_str(
        r#"{
        "length": "30in", "frequency": "1.5rad/s", "amplitude": "0.4rad/s^2"
    }"#,
    )
    .unwrap();
    assert!((config.length.in_unit(thaum::f64::meter) - 0.762).abs() < 1e-15);
    let encoded = serde_json::to_string(&config).unwrap();
    assert_eq!(serde_json::from_str::<Config>(&encoded).unwrap(), config);
}

use serde::{Deserialize, Serialize};
use thaum::f64::*;

#[derive(Debug, Serialize, Deserialize, PartialEq)]
struct ReactionConfig {
    rate_constant: SecondOrderRateConstant,
    initial_a: MolarConcentration,
    duration: Time,
}

#[test]
fn configuration_deserializes_with_plain_serde_derive() {
    let config: ReactionConfig = serde_json::from_str(
        r#"{
        "rate_constant": "0.1L/(mol*s)",
        "initial_a": "0.1mol/L",
        "duration": "100s"
    }"#,
    )
    .unwrap();
    assert_eq!(config.initial_a, 0.1 * mole / liter);
    assert_eq!(config.duration, 100.0 * second);
    let encoded = serde_json::to_string(&config).unwrap();
    let fields: serde_json::Value = serde_json::from_str(&encoded).unwrap();
    assert_eq!(fields["initial_a"], "100 mol/m^3");
    assert_eq!(fields["duration"], "100 s");
    assert_eq!(
        serde_json::from_str::<ReactionConfig>(&encoded).unwrap(),
        config
    );
}

#[test]
fn serde_rejects_ambiguous_numbers_and_incompatible_units() {
    for json in ["4", "null", r#""4""#, r#""4s""#] {
        assert!(serde_json::from_str::<MolarConcentration>(json).is_err());
    }

    let error = serde_json::from_str::<MolarConcentration>(r#""4s""#)
        .unwrap_err()
        .to_string();
    assert!(error.contains("molar concentration"));
}

#[test]
fn f32_serialization_roundtrips() {
    let original: thaum::f32::MolarConcentration = "0.1234mol/L".parse().unwrap();
    let encoded = serde_json::to_string(&original).unwrap();
    assert_eq!(
        serde_json::from_str::<thaum::f32::MolarConcentration>(&encoded).unwrap(),
        original
    );
}

#[test]
fn thermal_configuration_preserves_points_and_differences() {
    #[derive(Debug, Serialize, Deserialize, PartialEq)]
    struct ThermalConfig {
        ambient: Temperature,
        rise: TemperatureDifference,
        capacity: HeatCapacity,
        conductance: ThermalConductance,
        diffusivity: ThermalDiffusivity,
    }

    let config: ThermalConfig = serde_json::from_str(
        r#"{
        "ambient": "20degC", "rise": "5delta_degC",
        "capacity": "4200J/K", "conductance": "5W/K",
        "diffusivity": "1e-5m^2/s"
    }"#,
    )
    .unwrap();
    assert_eq!(config.ambient, celsius.at(20.0));
    assert_eq!(config.rise, 5.0 * delta_kelvin);
    let encoded = serde_json::to_string(&config).unwrap();
    let fields: serde_json::Value = serde_json::from_str(&encoded).unwrap();
    assert_eq!(fields["ambient"], "293.15 K");
    assert_eq!(fields["rise"], "5 delta_K");
    assert_eq!(
        serde_json::from_str::<ThermalConfig>(&encoded).unwrap(),
        config
    );
    assert!(serde_json::from_str::<Temperature>(r#""5delta_K""#).is_err());
    assert!(serde_json::from_str::<TemperatureDifference>(r#""20degC""#).is_err());
    let single = thaum::f32::celsius.at(20.0);
    let encoded = serde_json::to_string(&single).unwrap();
    assert_eq!(
        serde_json::from_str::<thaum::f32::Temperature>(&encoded).unwrap(),
        single
    );
}

#[test]
fn nonfinite_quantities_fail_serialization_at_every_shape_boundary() {
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(serde_json::to_string(&(value * meter)).is_err());
        assert!(serde_json::to_string(&kelvin.at(value)).is_err());
        #[cfg(feature = "linear")]
        {
            assert!(serde_json::to_string(&([value, 1.0] * meter)).is_err());
            assert!(serde_json::to_string(&([[value, 1.0]] * meter)).is_err());
        }
    }

    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(serde_json::to_string(&(value * thaum::f32::meter)).is_err());
        assert!(serde_json::to_string(&thaum::f32::kelvin.at(value)).is_err());
    }

    for value in [f64::MAX, f64::MIN_POSITIVE, f64::from_bits(1), 0.0, -0.0] {
        let quantity = value * meter;
        let encoded = serde_json::to_string(&quantity).unwrap();
        assert_eq!(serde_json::from_str::<Length>(&encoded).unwrap(), quantity);
    }
}

#[test]
fn serde_rejects_deep_delta_input() {
    let input = serde_json::to_string(&format!("1 {}K", "delta_".repeat(100_000))).unwrap();
    assert!(serde_json::from_str::<TemperatureDifference>(&input).is_err());
}

#[test]
fn nested_fields_use_engineering_prefixes_and_allow_explicit_si() {
    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct Layout {
        corners: Option<Vec<[Length; 2]>>,
        #[serde(with = "thaum::serde_canonical")]
        pitch: Length,
    }

    let layout = Layout {
        corners: Some(vec![[5.0 * millimeter, 20.0 * micrometer]]),
        pitch: 5.0 * millimeter,
    };
    let encoded = serde_json::to_value(&layout).unwrap();

    assert_eq!(encoded["corners"][0], serde_json::json!(["5 mm", "20 um"]));
    assert_eq!(encoded["pitch"], "0.005 m");
    assert_eq!(serde_json::from_value::<Layout>(encoded).unwrap(), layout);
}

#[test]
fn pressure_references_are_explicit_and_checked_on_input() {
    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct Boiler {
        supply: AbsolutePressure,
        relief: GaugePressure,
    }

    let boiler: Boiler =
        serde_json::from_str(r#"{"supply":"12 bara","relief":"-2 psig"}"#).unwrap();
    let json = serde_json::to_value(&boiler).unwrap();
    assert!(json["supply"].as_str().unwrap().ends_with("Pa(a)"));
    assert!(json["relief"].as_str().unwrap().ends_with("Pa(g)"));
    assert_eq!(serde_json::from_value::<Boiler>(json).unwrap(), boiler);
    for invalid in ["-1 bar(a)", "1 bar(g)", "1 Pa", "1 V(a)", "NaN kPa(a)"] {
        assert!(invalid.parse::<AbsolutePressure>().is_err(), "{invalid}");
    }
    assert!("10 psia".parse::<GaugePressure>().is_err());
    assert_eq!(
        "0 Pa(a)".parse::<AbsolutePressure>().unwrap().in_unit(bar),
        0.0
    );
}
