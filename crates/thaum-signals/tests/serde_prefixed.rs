//! Integration tests for serde prefixed.

#![cfg(feature = "serde")]

use serde::{Deserialize, Serialize};
use thaum::f64::*;
use thaum::{Percent, Ppm};
use thaum_signals::{
    CurrentNoiseDensity, Dbc, DbcPerHz, Dbm, Decibel, TempCoPpm, VoltageNoiseDensity,
};

#[test]
fn unicode_and_alternate_unit_inputs_are_accepted_and_canonicalized_to_ascii() {
    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct Inputs {
        len: Length,
        res: Resistance,
        #[serde(with = "thaum::serde_prefixed::celsius")]
        temp_c: Temperature,
        #[serde(with = "thaum::serde_prefixed::celsius")]
        temp_k: Temperature,
        #[serde(with = "thaum::serde_prefixed::degree")]
        angle_deg: Angle,
        #[serde(with = "thaum::serde_prefixed::degree")]
        angle_rad: Angle,
        #[serde(with = "thaum::serde_prefixed::mv_um")]
        avt: VoltageLength,
        #[serde(with = "thaum::serde_prefixed::ff_per_um2")]
        cap_area: CapacitancePerArea,
        vn: VoltageNoiseDensity,
        in_: CurrentNoiseDensity,
        tc: TempCoPpm,
    }

    let raw = r#"{
        "len": "2.4 µm",
        "res": "10 kΩ",
        "temp_c": "27 °C",
        "temp_k": "300.15 K",
        "angle_deg": "62.5°",
        "angle_rad": "3.141592653589793 rad",
        "avt": "18 mV·μm",
        "cap_area": "0.56 fF/µm²",
        "vn": "8.5 nV/√Hz",
        "in_": "1.2 pA/sqrt(Hz)",
        "tc": "18.5 ppm/°C"
    }"#;

    let parsed: Inputs = serde_json::from_str(raw).unwrap();
    assert_eq!(parsed.len, 2.4 * micrometer);
    assert_eq!(parsed.res, 10.0 * kiloohm);
    assert_eq!(parsed.temp_c, degree_celsius.at(27.0));
    assert_eq!(parsed.temp_k, kelvin.at(300.15));
    assert_eq!(parsed.angle_deg, 62.5 * degree);
    assert!((parsed.angle_rad.in_unit(degree) - 180.0).abs() < 1e-12);
    assert_eq!(parsed.avt, 18.0 * millivolt_micrometer);
    assert_eq!(parsed.cap_area, 0.56 * femtofarad_per_square_micrometer);
    assert_eq!(parsed.vn.v_per_rthz().to_bits(), (8.5_f64 / 1e9).to_bits());
    assert_eq!(
        parsed.in_.a_per_rthz().to_bits(),
        (1.2_f64 / 1e12).to_bits()
    );
    assert_eq!(parsed.tc, TempCoPpm::new(18.5));

    let reserialized: serde_json::Value =
        serde_json::from_str(&serde_json::to_string(&parsed).unwrap()).unwrap();
    assert_eq!(reserialized["len"], "2.4 um");
    assert_eq!(reserialized["res"], "10 kohm");
    assert_eq!(reserialized["temp_c"], "27 degC");
    assert_eq!(reserialized["temp_k"], "27 degC");
    assert_eq!(reserialized["angle_deg"], "62.5 deg");
    assert_eq!(reserialized["avt"], "18 mV*um");
    assert_eq!(reserialized["cap_area"], "0.56 fF/um^2");
    assert_eq!(reserialized["vn"], "8.5 nV/rtHz");
    assert_eq!(reserialized["in_"], "1.2 pA/rtHz");
    assert_eq!(reserialized["tc"], "18.5 ppm/degC");
}

#[test]
fn log_noise_and_ratio_types_use_strict_string_serde() {
    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct DomainScalars {
        gain: Decibel,
        pout: Dbm,
        hd3: Dbc,
        pn: DbcPerHz,
        vn: VoltageNoiseDensity,
        in_: CurrentNoiseDensity,
        eff: Percent,
        drift: Ppm,
        tc: TempCoPpm,
    }

    let orig = DomainScalars {
        gain: Decibel::new(60.0),
        pout: Dbm::new(-10.0),
        hd3: Dbc::new(-72.0),
        pn: DbcPerHz::new(-118.0),
        vn: VoltageNoiseDensity::from_nv_per_rthz(8.5),
        in_: CurrentNoiseDensity::from_pa_per_rthz(1.2),
        eff: Percent::new(84.5),
        drift: Ppm::new(12.0),
        tc: TempCoPpm::new(18.5),
    };

    let json = serde_json::to_string(&orig).unwrap();
    let v: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(v["gain"], "60 dB");
    assert_eq!(v["pout"], "-10 dBm");
    assert_eq!(v["hd3"], "-72 dBc");
    assert_eq!(v["pn"], "-118 dBc/Hz");
    assert_eq!(v["vn"], "8.5 nV/rtHz");
    assert_eq!(v["in_"], "1.2 pA/rtHz");
    assert_eq!(v["eff"], "84.5 %");
    assert_eq!(v["drift"], "12 ppm");
    assert_eq!(v["tc"], "18.5 ppm/degC");

    let decoded: DomainScalars = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded, orig);

    // Reject bare JSON floats on every domain scalar type
    assert!(serde_json::from_str::<Decibel>("60.0").is_err());
    assert!(serde_json::from_str::<Dbm>("-10.0").is_err());
    assert!(serde_json::from_str::<Dbc>("-72.0").is_err());
    assert!(serde_json::from_str::<DbcPerHz>("-118.0").is_err());
    assert!(serde_json::from_str::<VoltageNoiseDensity>("8.5e-9").is_err());
    assert!(serde_json::from_str::<CurrentNoiseDensity>("1.2e-12").is_err());
    assert!(serde_json::from_str::<Percent>("84.5").is_err());
    assert!(serde_json::from_str::<Ppm>("12.0").is_err());
    assert!(serde_json::from_str::<TempCoPpm>("18.5").is_err());

    // Reject non-finite serialization
    assert!(serde_json::to_string(&Decibel::new(f64::NAN)).is_err());
    assert!(serde_json::to_string(&Dbm::new(f64::INFINITY)).is_err());
    assert!(serde_json::to_string(&VoltageNoiseDensity::from_v_per_rthz(f64::NAN)).is_err());
    assert!(serde_json::to_string(&Percent::new(f64::NEG_INFINITY)).is_err());
}

#[test]
fn raw_signal_collections_keep_their_unit_and_reject_bare_elements() {
    use thaum_signals::serde_prefixed::scalar_f64::{db, v_per_rthz};

    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct Sweep {
        #[serde(with = "db::option_vec")]
        gains: Option<Vec<f64>>,
        #[serde(with = "v_per_rthz::option")]
        noise: Option<f64>,
    }

    let sweep = Sweep {
        gains: Some(vec![-3.0, 6.0]),
        noise: Some(5e-9),
    };
    let mut json = serde_json::to_value(&sweep).unwrap();

    assert_eq!(json["gains"], serde_json::json!(["-3 dB", "6 dB"]));
    assert_eq!(json["noise"], "5 nV/rtHz");
    assert_eq!(
        serde_json::from_value::<Sweep>(json.clone()).unwrap(),
        sweep
    );

    json["gains"][1] = serde_json::json!(6.0);
    assert!(serde_json::from_value::<Sweep>(json).is_err());
}
