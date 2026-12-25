//! Reject malformed nominal declarations before generating Rust implementations.
#[allow(dead_code)]
#[path = "../build/registry.rs"]
mod registry;

const QUANTITIES: &str = include_str!("../data/quantities.csv");
const RELATIONSHIPS: &str = include_str!("../data/relationships.csv");

#[test]
fn registry_rejects_unknown_and_conflicting_relationships() {
    for extra in [
        "mul,Length,Typo,Area",
        "mul,Length,Length,Energy",
        "mul,Length,Length,Area",
        "product,Length,Time,",
        "invented,Length,Time,Energy",
        "mul,Temperature,Length,WavelengthTemperature",
        "mul,Number,Length,Length",
        "reciprocal,Number,Length,",
    ] {
        assert!(
            registry::Registry::parse(QUANTITIES, &format!("{RELATIONSHIPS}\n{extra}\n")).is_err(),
            "{extra}"
        );
    }
}

#[test]
fn registry_rejects_duplicate_kinds_aliases_and_unknown_rates() {
    for extra in [
        "Length,length,LENGTH,m,,",
        "Extra,extra,LENGTH,m,Unknown,",
        "Extra,extra,LENGTH,m,,Length",
        "Extra,extra,LENGTH,m,,Frequency",
        "Bad-Kind,extra,LENGTH,m,,",
    ] {
        assert!(
            registry::Registry::parse(&format!("{QUANTITIES}\n{extra}\n"), RELATIONSHIPS).is_err(),
            "{extra}"
        );
    }
}

#[test]
fn thermodynamic_products_share_their_inverse_with_all_emitters() {
    let registry = registry::Registry::parse(QUANTITIES, RELATIONSHIPS).unwrap();
    for (coefficient, output) in [
        ("HeatCapacity", "Energy"),
        ("MolarHeatCapacity", "MolarEnergy"),
        ("Length", "WavelengthTemperature"),
        ("FrequencyPerTemperature", "InverseTime"),
    ] {
        assert!(registry.operations.contains(&(
            output.into(),
            "Div",
            "Temperature".into(),
            coefficient.into()
        )));
    }
}
