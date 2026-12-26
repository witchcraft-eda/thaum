//! Integration tests for runtime.

use thaum::{RuntimeUnit, f64::*};

#[test]
fn headers_check_kinds_origins_precision_and_range() {
    let voltage = RuntimeUnit::parse("mV").unwrap();
    assert_eq!(voltage.parts().1, "V");
    assert_eq!(voltage.read(10.0).unwrap().in_unit(volt).unwrap(), 0.01);
    let sample: thaum::f32::Voltage = voltage.read(125.0).unwrap().try_into().unwrap();
    assert_eq!(sample, 0.125 * thaum::f32::volt);
    assert!(voltage.read(f64::INFINITY).is_err());
    assert!(
        voltage
            .read(1e-80)
            .unwrap()
            .try_quantity::<thaum::f32::Voltage>()
            .is_err()
    );
    assert!(!RuntimeUnit::parse("Bq").unwrap().is_compatible_with(hertz));
    assert!(RuntimeUnit::parse("W/A").unwrap().is_compatible_with(volt));
    assert!(RuntimeUnit::parse("min").unwrap().parts().0.is_none());

    let point = RuntimeUnit::parse("degC").unwrap();
    assert!(point.is_compatible_with(celsius));
    assert!(!point.is_compatible_with(delta_celsius));
    assert_eq!(
        point
            .read(0.0)
            .unwrap()
            .try_quantity::<Temperature>()
            .unwrap(),
        celsius.at(0.0)
    );
    assert!(
        RuntimeUnit::parse("delta_K")
            .unwrap()
            .is_compatible_with(delta_kelvin)
    );
    assert!(RuntimeUnit::parse("K").unwrap().is_point());
    assert!(RuntimeUnit::parse("wrong").is_err());
}

#[test]
fn runtime_catalog_units_keep_the_declared_kind() {
    let custom = UnitDefinition::scaled("cyx", "customcycle", 2.0, hertz).unwrap();
    let catalog = Catalog::si().with(custom).unwrap();
    let header = catalog.runtime_unit("cyx").unwrap();
    assert!(header.is_compatible_with(hertz));
    assert!(!header.is_compatible_with(becquerel));
    assert_eq!(header.read(2.0).unwrap().in_unit(hertz).unwrap(), 4.0);
}

#[test]
fn runtime_references_are_mandatory_and_checked() {
    for s in ["bar(a)", "bara", "psia", "kPa(a)"] {
        let header = RuntimeUnit::parse(s).unwrap();
        assert!(header.accepts::<AbsolutePressure>());
        assert!(!header.accepts::<Pressure>());
        assert!(header.read(-1.0).is_err());
        let _: AbsolutePressure = header.read(2.0).unwrap().try_into().unwrap();
    }
    let gauge = RuntimeUnit::parse("psig").unwrap();
    assert!(
        gauge
            .read(-0.1)
            .unwrap()
            .try_quantity::<GaugePressure>()
            .is_ok()
    );
    assert!(!gauge.accepts::<AbsolutePressure>());
    assert!(
        !RuntimeUnit::parse("Pa")
            .unwrap()
            .accepts::<AbsolutePressure>()
    );
    assert!(RuntimeUnit::parse("m(a)").is_err());
}

#[test]
fn dynamic_scales_respect_origins_and_references() {
    let celsius_header = RuntimeUnit::parse("degC").unwrap();
    let kelvin_header = RuntimeUnit::parse("K").unwrap();
    assert_eq!(
        celsius_header
            .read(0.0)
            .unwrap()
            .in_runtime_unit(&kelvin_header)
            .unwrap(),
        273.15
    );
    assert_eq!(celsius_header.difference_symbol(), "delta_degC");
    let gauge = RuntimeUnit::parse("barg").unwrap();
    let absolute = RuntimeUnit::parse("Pa(a)").unwrap();
    assert_eq!(gauge.difference_symbol(), "bar");
    assert!(gauge.read(1.0).unwrap().in_runtime_unit(&absolute).is_err());
}
