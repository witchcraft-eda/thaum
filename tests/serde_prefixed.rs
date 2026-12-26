//! Integration tests for serde prefixed.

#![cfg(feature = "serde")]

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use thaum::f64::*;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct ScalarContract {
    vdd: Voltage,
    cl: Capacitance,
    r_load: Resistance,
    lead_r: Resistance,
    min_w: Length,
    node: Length,
    id: Current,
    gm: ElectricalConductance,
    ugf: Frequency,
    tstop: Time,
    bondwire_l: Inductance,
    power: Power,
    energy: Energy,
    charge: Charge,
    #[serde(with = "thaum::serde_prefixed::celsius")]
    temp: Temperature,
    #[serde(with = "thaum::serde_prefixed::delta_celsius")]
    self_heat: TemperatureDifference,
    #[serde(with = "thaum::serde_prefixed::degree")]
    phase_margin: Angle,
    #[serde(with = "thaum::serde_prefixed::mv_um")]
    avt: VoltageLength,
    #[serde(with = "thaum::serde_prefixed::ff_per_um2")]
    cap_area: CapacitancePerArea,
    #[serde(with = "thaum::serde_prefixed::ff_per_um")]
    cap_fringe: CapacitancePerLength,
    #[serde(with = "thaum::serde_prefixed::ma_per_um")]
    jmax_line: CurrentPerLength,
    #[serde(with = "thaum::serde_prefixed::ma_per_um2")]
    jmax_area: CurrentDensity,
    #[serde(with = "thaum::serde_prefixed::um2")]
    die_area: Area,
    #[serde(with = "thaum::serde_prefixed::v_per_us")]
    slew_rate: VoltageRate,
    #[serde(with = "thaum::serde_prefixed::ohm_per_mm")]
    r_line: ResistancePerLength,
    #[serde(with = "thaum::serde_prefixed::nh_per_mm")]
    l_line: InductancePerLength,
    #[serde(with = "thaum::serde_prefixed::k_per_w")]
    rth: ThermalResistance,
    opt_cap: Option<Capacitance>,
    opt_none: Option<Voltage>,
    #[serde(with = "thaum::serde_prefixed::celsius::vec")]
    pvt_temps: Vec<Temperature>,
    ac_span: [Frequency; 2],
    branch_currents: BTreeMap<String, Current>,
}

#[test]
fn scalar_prefixed_wire_format_emits_exact_compact_ascii_and_roundtrips() {
    let mut branch_currents = BTreeMap::new();
    branch_currents.insert("M1".into(), 120.0 * microampere);
    branch_currents.insert("M2".into(), 0.0 * ampere);

    let orig = ScalarContract {
        vdd: 3.3 * volt,
        cl: 5.0 * picofarad,
        r_load: 10.0 * kiloohm,
        lead_r: 85.0 * milliohm,
        min_w: 2.4 * micrometer,
        node: 500.0 * nanometer,
        id: 120.0 * microampere,
        gm: 1.45 * millisiemens,
        ugf: 15.0 * megahertz,
        tstop: 2.0 * microsecond,
        bondwire_l: 2.0 * nanohenry,
        power: 450.0 * microwatt,
        energy: 12.5 * femtojoule,
        charge: 35.0 * femtocoulomb,
        temp: degree_celsius.at(27.0),
        self_heat: 5.5 * delta_celsius,
        phase_margin: 62.5 * degree,
        avt: 18.0 * millivolt_micrometer,
        cap_area: 0.56 * femtofarad_per_square_micrometer,
        cap_fringe: 0.045 * femtofarad_per_micrometer,
        jmax_line: 2.5 * milliampere_per_micrometer,
        jmax_area: 1.2 * milliampere_per_square_micrometer,
        die_area: 12.5 * square_micrometer,
        slew_rate: 25.0 * volt_per_microsecond,
        r_line: 250.0 * ohm_per_millimeter,
        l_line: 0.5 * nanohenry_per_millimeter,
        rth: 40.0 * kelvin_per_watt,
        opt_cap: Some(350.0 * femtofarad),
        opt_none: None,
        pvt_temps: vec![
            degree_celsius.at(-40.0),
            degree_celsius.at(27.0),
            degree_celsius.at(125.0),
        ],
        ac_span: [1.0 * hertz, 10.0 * gigahertz],
        branch_currents,
    };

    let json = serde_json::to_string_pretty(&orig).unwrap();
    let v: serde_json::Value = serde_json::from_str(&json).unwrap();

    assert_eq!(v["vdd"], "3.3 V");
    assert_eq!(v["cl"], "5 pF");
    assert_eq!(v["r_load"], "10 kohm");
    assert_eq!(v["lead_r"], "85 mohm");
    assert_eq!(v["min_w"], "2.4 um");
    assert_eq!(v["node"], "500 nm");
    assert_eq!(v["id"], "120 uA");
    assert_eq!(v["gm"], "1.45 mS");
    assert_eq!(v["ugf"], "15 MHz");
    assert_eq!(v["tstop"], "2 us");
    assert_eq!(v["bondwire_l"], "2 nH");
    assert_eq!(v["power"], "450 uW");
    assert_eq!(v["energy"], "12.5 fJ");
    assert_eq!(v["charge"], "35 fC");
    assert_eq!(v["temp"], "27 degC");
    assert_eq!(v["self_heat"], "5.5 delta_degC");
    assert_eq!(v["phase_margin"], "62.5 deg");
    assert_eq!(v["avt"], "18 mV*um");
    assert_eq!(v["cap_area"], "0.56 fF/um^2");
    assert_eq!(v["cap_fringe"], "0.045 fF/um");
    assert_eq!(v["jmax_line"], "2.5 mA/um");
    assert_eq!(v["jmax_area"], "1.2 mA/um^2");
    assert_eq!(v["die_area"], "12.5 um^2");
    assert_eq!(v["slew_rate"], "25 V/us");
    assert_eq!(v["r_line"], "250 ohm/mm");
    assert_eq!(v["l_line"], "0.5 nH/mm");
    assert_eq!(v["rth"], "40 K/W");
    assert_eq!(v["opt_cap"], "350 fF");
    assert!(v["opt_none"].is_null());
    assert_eq!(
        v["pvt_temps"],
        serde_json::json!(["-40 degC", "27 degC", "125 degC"])
    );
    assert_eq!(v["ac_span"], serde_json::json!(["1 Hz", "10 GHz"]));
    assert_eq!(v["branch_currents"]["M1"], "120 uA");
    assert_eq!(v["branch_currents"]["M2"], "0 A");

    let decoded: ScalarContract = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded, orig);
}

#[test]
fn raw_scalars_keep_the_declared_reading_even_outside_the_si_range() {
    use thaum::serde_prefixed::scalar_f64::*;

    macro_rules! check {
        ($adapter:ident, $symbol:literal, $value:expr) => {{
            let value: f64 = $value;
            let wire = $adapter::serialize(&value, serde_json::value::Serializer).unwrap();
            let (reading, unit) = thaum::parsing::split_quantity(wire.as_str().unwrap()).unwrap();
            assert_eq!(unit, $symbol);
            assert_eq!(reading, value);
            assert_eq!($adapter::deserialize(wire).unwrap(), value);
            assert!($adapter::serialize(&f64::INFINITY, serde_json::value::Serializer).is_err());
            assert!($adapter::deserialize(serde_json::json!("1 kg")).is_err());
            assert!($adapter::deserialize(serde_json::json!(1.0)).is_err());
        }};
    }

    check!(temp_c, "degC", 1e-14);
    check!(voltage_mv, "mV", f64::from_bits(1));
    check!(current_ma, "mA", f64::from_bits(1));
    check!(length_um, "um", f64::from_bits(1));
    check!(deg, "deg", f64::from_bits(1));
    check!(v_per_us, "V/us", f64::MAX);
    check!(ma_per_um, "mA/um", f64::MAX);
    assert_eq!(
        temp_c::deserialize(serde_json::json!("1e-14 °C")).unwrap(),
        1e-14
    );
    assert_eq!(
        length_um::deserialize(serde_json::json!("5e-324 µm")).unwrap(),
        f64::from_bits(1)
    );
    assert_eq!(
        deg::deserialize(serde_json::json!("5e-324 °")).unwrap(),
        f64::from_bits(1)
    );
}

#[test]
fn raw_scalars_check_the_target_unit_on_input_including_collections() {
    use thaum::serde_prefixed::scalar_f64::*;
    assert_eq!(
        voltage_mv::deserialize(serde_json::json!("1 V")).unwrap(),
        1000.
    );
    assert_eq!(
        temp_c::deserialize(serde_json::json!("273.15 K")).unwrap(),
        0.
    );
    assert!(voltage_mv::deserialize(serde_json::json!("1e308 V")).is_err());
    assert!(temp_c::deserialize(serde_json::json!("1e-20 K")).is_err());
    assert!(deg::deserialize(serde_json::json!("1e308 rad")).is_err());
    assert!(v_per_us::deserialize(serde_json::json!("1e-320 V/s")).is_err());
    assert!(deg::option::deserialize(serde_json::json!("1e308 rad")).is_err());
    assert!(
        current_ma::btree_map::deserialize::<String, _>(serde_json::json!({"branch": "1e308 A"}))
            .is_err()
    );
}

#[test]
fn preferred_wire_units_fall_back_to_si_before_losing_information() {
    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct Extremes {
        #[serde(with = "thaum::serde_prefixed::celsius")]
        cold: Temperature,
        #[serde(with = "thaum::serde_prefixed::degree")]
        angle: Angle,
        #[serde(with = "thaum::serde_prefixed::um2")]
        area: Area,
        #[serde(with = "thaum::serde_prefixed::v_per_us")]
        rate: VoltageRate,
    }

    let sample = Extremes {
        cold: kelvin.at(1e-20),
        angle: f64::MAX * radian,
        area: 1e300 * square_meter,
        rate: 1e-320 * volt / second,
    };
    let json = serde_json::to_value(&sample).unwrap();
    assert!(json["cold"].as_str().unwrap().ends_with(" K"));
    assert_eq!(json["angle"], format!("{:e} rad", f64::MAX));
    assert_eq!(json["area"], "1e300 m^2");
    assert_eq!(json["rate"], "1e-320 V/s");
    assert_eq!(serde_json::from_value::<Extremes>(json).unwrap(), sample);
}

#[test]
fn prefixed_roundtrip_is_bit_exact_across_all_engineering_prefixes_and_extremes() {
    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct Cap(Capacitance);

    let test_values = [
        0.0 * farad,
        -0.0 * farad,
        1.0 * attofarad,
        42.75 * attofarad,
        0.56 * femtofarad,
        350.0 * femtofarad,
        5.0 * picofarad,
        12.345 * picofarad,
        4.7 * nanofarad,
        10.0 * microfarad,
        2.2 * millifarad,
        1.0 * farad,
        3.3 * kilofarad,
        15.0 * megafarad,
        2.4 * gigafarad,
        9.5 * terafarad,
        -5.0 * picofarad,
        1e-25 * farad,
        1e16 * farad,
        f64::MIN_POSITIVE * farad,
        f64::MAX * farad,
    ];

    for q in test_values {
        let encoded = serde_json::to_string(&Cap(q)).unwrap();
        let decoded: Cap = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded.0, q, "round-trip mismatch for {encoded}");
    }

    // Check 0.1..=10.0 across pF, fF, nF, uF for exact IEEE-754 bit equality
    for k in 1..=100 {
        let x = k as f64 / 10.0;
        for q in [
            x * attofarad,
            x * femtofarad,
            x * picofarad,
            x * nanofarad,
            x * microfarad,
            x * millifarad,
        ] {
            let encoded = serde_json::to_string(&Cap(q)).unwrap();
            let decoded: Cap = serde_json::from_str(&encoded).unwrap();
            assert_eq!(
                decoded.0.in_unit(farad).to_bits(),
                q.in_unit(farad).to_bits(),
                "bit drift on {encoded}"
            );
        }
    }
}

#[test]
fn serde_prefixed_rejects_bare_floats_unitless_strings_wrong_units_and_nonfinite() {
    #[derive(Debug, Serialize, Deserialize)]
    struct Cap(Capacitance);
    #[derive(Debug, Serialize, Deserialize)]
    struct Temp(#[serde(with = "thaum::serde_prefixed::celsius")] Temperature);
    #[derive(Debug, Serialize, Deserialize)]
    struct DeltaT(#[serde(with = "thaum::serde_prefixed::delta_celsius")] TemperatureDifference);
    #[derive(Debug, Serialize, Deserialize)]
    struct OptV(Option<Voltage>);
    #[derive(Debug, Serialize, Deserialize)]
    struct VecV(Vec<Voltage>);

    for bad in ["5.0", "0", r#""5.0""#, r#""5 Hz""#, r#""5 V""#, "null"] {
        assert!(
            serde_json::from_str::<Cap>(bad).is_err(),
            "Cap should reject {bad}"
        );
    }
    for bad in [
        "27.0",
        r#""27""#,
        r#""5 delta_K""#,
        r#""5 delta_degC""#,
        r#""27 V""#,
    ] {
        assert!(
            serde_json::from_str::<Temp>(bad).is_err(),
            "Temp should reject {bad}"
        );
    }
    for bad in ["5.0", r#""5""#, r#""27 degC""#, r#""27 °C""#] {
        assert!(
            serde_json::from_str::<DeltaT>(bad).is_err(),
            "DeltaT should reject {bad}"
        );
    }
    assert!(serde_json::from_str::<OptV>("3.3").is_err());
    assert!(serde_json::from_str::<VecV>("[3.3, 5.0]").is_err());
    assert!(serde_json::to_string(&Cap(f64::NAN * farad)).is_err());
    assert!(serde_json::to_string(&Temp(kelvin.at(f64::INFINITY))).is_err());
}
