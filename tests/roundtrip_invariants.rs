//! Integration tests for roundtrip invariants.

use thaum::f32 as q32;
use thaum::f64::*;

#[test]
fn si_derived_and_imperial_units_round_trip_display_and_parse() {
    let cases: Vec<(String, f64, &str)> = vec![
        ((12.5 * meter).to_string(), 12.5, "m"),
        ((3.25 * second).to_string(), 3.25, "s"),
        ((4.5 * kilogram).to_string(), 4.5, "kg"),
        (
            (2.2 * kiloohm).display_in(kiloohm).to_string(),
            2_200.0,
            "kohm",
        ),
        ((3.3 * volt).display_si().to_string(), 3.3, "V"),
        ((15.0 * milliampere).display_si().to_string(), 0.015, "mA"),
        ((47.0 * microfarad).display_si().to_string(), 47e-6, "uF"),
        ((10.0 * nanohenry).display_si().to_string(), 10e-9, "nH"),
        ((2.4 * gigahertz).display_si().to_string(), 2.4e9, "GHz"),
        (
            (101.325 * kilopascal).display_in(kilopascal).to_string(),
            101_325.0,
            "kPa",
        ),
        (
            (10.0 * imperial::inch)
                .display_in(imperial::inch)
                .to_string(),
            0.254,
            "in",
        ),
        (
            (100.0 * imperial::psi)
                .display_in(imperial::psi)
                .to_string(),
            (100.0 * imperial::psi).in_unit(pascal),
            "psi",
        ),
    ];

    for (rendered, expected_si, label) in cases {
        let parsed: thaum::DynQuantity = rendered
            .parse()
            .unwrap_or_else(|e| panic!("failed to parse {label} string '{rendered}': {e}"));
        let rel = (parsed.si() - expected_si).abs() / expected_si.abs().max(1.0);
        assert!(
            rel < 1e-9,
            "{label}: '{rendered}' parsed to {} instead of {expected_si}",
            parsed.si()
        );
    }

    // Typed roundtrip for all common f64 & f32 quantities.
    let v64: Voltage = format!("{}", (3.3 * volt).display_si()).parse().unwrap();
    assert!((v64 - 3.3 * volt).in_unit(volt).abs() < 1e-12);

    let r32: q32::Resistance = format!("{}", (4.7 * q32::kiloohm).display_in(q32::kiloohm))
        .parse()
        .unwrap();
    assert!((r32 - 4.7 * q32::kiloohm).in_unit(q32::ohm).abs() < 1e-2);

    // Temperature points roundtrip across kelvin, celsius, and fahrenheit.
    let t_c = celsius.at(25.0);
    let t_c_parsed: Temperature = format!("{}", t_c.display_in(celsius)).parse().unwrap();
    assert!((t_c_parsed - t_c).in_unit(delta_kelvin).abs() < 1e-12);

    let t_f = imperial::fahrenheit.at(68.0);
    let t_f_parsed: Temperature = format!("{}", t_f.display_in(imperial::fahrenheit))
        .parse()
        .unwrap();
    assert!((t_f_parsed - t_f).in_unit(delta_kelvin).abs() < 1e-12);
}

#[test]
fn all_24_si_prefixes_round_trip_on_meter_and_volt() {
    let prefixes = [
        ("Q", 1e30),
        ("R", 1e27),
        ("Y", 1e24),
        ("Z", 1e21),
        ("E", 1e18),
        ("P", 1e15),
        ("T", 1e12),
        ("G", 1e9),
        ("M", 1e6),
        ("k", 1e3),
        ("h", 1e2),
        ("da", 1e1),
        ("d", 1e-1),
        ("c", 1e-2),
        ("m", 1e-3),
        ("u", 1e-6),
        ("n", 1e-9),
        ("p", 1e-12),
        ("f", 1e-15),
        ("a", 1e-18),
        ("z", 1e-21),
        ("y", 1e-24),
        ("r", 1e-27),
        ("q", 1e-30),
    ];

    for (sym, scale) in prefixes {
        let len: Length = format!("2.5 {sym}m").parse().unwrap();
        let rel_len = (len.in_unit(meter) - 2.5 * scale).abs() / (2.5 * scale);
        assert!(rel_len < 1e-12, "prefix {sym}m drifted: {rel_len}");

        let v: Voltage = format!("1.25 {sym}V").parse().unwrap();
        let rel_v = (v.in_unit(volt) - 1.25 * scale).abs() / (1.25 * scale);
        assert!(rel_v < 1e-12, "prefix {sym}V drifted: {rel_v}");
    }
}

#[test]
fn ratio_sqrt_works_in_both_f64_and_f32() {
    let r64: Ratio = (9.0 * one).sqrt();
    assert!((r64 - 3.0 * one).in_unit(one).abs() < 1e-14);

    let r32: q32::Ratio = (16.0 * q32::one).sqrt();
    assert!((r32 - 4.0 * q32::one).in_unit(q32::one).abs() < 1e-6);
}
