//! Public input and display behavior shared by both precision namespaces.
use thaum::f64::*;

#[test]
fn parse_errors_name_the_quantity_and_the_bad_unit() {
    let bad = "12 kg/mispelled"
        .parse::<MassDensity>()
        .unwrap_err()
        .to_string();
    assert!(
        bad.contains("mispelled") && bad.contains("mass density") && bad.contains("byte 3"),
        "{bad}"
    );
    let delta = "5 °C"
        .parse::<TemperatureDifference>()
        .unwrap_err()
        .to_string();
    assert!(delta.contains("delta_degC"), "{delta}");
    assert_eq!(
        format!("{:.1}", celsius.at(21.5).display_in_as(celsius, "°C")),
        "21.5 °C"
    );
}

#[test]
fn minimum_exponents_do_not_overflow_during_parsing() {
    assert!("1 km^-32768".parse::<Length>().is_err());
}
