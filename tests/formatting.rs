//! Integration tests for formatting.

use thaum::f64::*;
use thaum::format::{display_si, try_roundtrip_value};
use thaum::{format_ascii_prefixed, format_si};

#[test]
fn prefixes_never_change_a_power_or_compound_unit() {
    let area = 0.001 * square_meter;
    let rendered = area.display_si().to_string();
    assert_eq!(rendered.parse::<Area>().unwrap(), area);
    assert_eq!(rendered, "1.00e-3 m^2");
    for symbol in ["m^2", "m^3", "V^-1", "kg", "kg/m^3", "delta_K"] {
        for value in [0.001, 12.0, 1000.0] {
            let human = format_si(value, symbol, 2);
            assert_eq!(human, format!("{:.2}", display_si(value, symbol)));
            let wire = format_ascii_prefixed(value, symbol).unwrap();
            for output in [human, wire] {
                let (number, unit) = thaum::parsing::split_quantity(&output).unwrap();
                assert_eq!(unit, symbol);
                assert_eq!(number, value);
            }
        }
    }
}

#[test]
fn prefixable_symbols_preserve_sign_precision_and_wire_spelling() {
    assert_eq!(format!("{:+.3}", display_si(2.5e-6, "V")), "+2.500 µV");
    assert_eq!(format_ascii_prefixed(2.5e-6, "V").unwrap(), "2.5 uV");
    assert_eq!(format_si(2200., "Ω", 1), "2.2 kΩ");
    assert_eq!(format_si(0.0, "kg", 1), "0.0 kg");
    assert_eq!(format!("{:+.1}", display_si(1e-6, "m^2")), "+1.0e-6 m^2");
    assert_eq!(format_si(1e-6, "", 2), "1.00e-6");
    assert_eq!(format_si(f64::INFINITY, "A", 2), "—");
}

#[test]
fn checked_decimal_conversion_rejects_loss_and_nonfinite_results() {
    assert_eq!(try_roundtrip_value(1., 1f64.next_up(), |v| v), Some(1.));
    assert_eq!(try_roundtrip_value(-0., 0., |_| -0.), Some(0.));
    assert_eq!(try_roundtrip_value(1e-20, -273.15, |v| v + 273.15), None);
    assert_eq!(
        try_roundtrip_value(f64::INFINITY, 1., |_| f64::INFINITY),
        None
    );
    assert_eq!(try_roundtrip_value(1., f64::INFINITY, |_| 1.), None);
}

#[test]
fn quantities_display_in_the_requested_unit() {
    let f = 2.45 * gigahertz;
    assert_eq!(format!("{:.2}", f.display_si()), "2.45 GHz");
    assert_eq!(format!("{:.2}", f.display_si_as("Hz")), "2.45 GHz");
    assert_eq!(format!("{:.1}", (2200.0 * ohm).display_si()), "2.2 kΩ");
    assert_eq!(
        format!("{:.1}", (3.2 * micrometer).display_in(micrometer)),
        "3.2 µm"
    );
    assert_eq!(
        format!("{:.1}", (62.5 * degree).display_in_as(degree, "°")),
        "62.5°"
    );
}
