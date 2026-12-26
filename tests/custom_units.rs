//! Integration tests for user-defined custom units via `define_unit!`.

use thaum::{Catalog, define_unit, f64::*};

define_unit! {
    /// One full crankshaft revolution (`360°`).
    pub crank_revolution as CrankRevolution: Angle {
        symbol: "rev_crank",
        scale: 360.0 * degree,
    }
}

define_unit! {
    pitch as Pitch: Length {
        symbol: "pitch",
        scale: 2.54 * millimeter,
    }
}

#[test]
fn typed_custom_units_share_the_catalog_arithmetic() {
    type Turns = Reading<Angle, CrankRevolution>;
    assert_eq!(size_of_val(&crank_revolution), 0);
    assert_eq!(size_of::<Turns>(), size_of::<f64>());

    let turns: Turns = "1.5 rev_crank".parse().unwrap();
    assert_eq!(turns, crank_revolution.reading(1.5));
    assert_eq!(turns.to_string(), "1.5 rev_crank");
    assert_eq!("540 deg".parse::<Turns>().unwrap(), turns);
    assert!("1.5 s".parse::<Turns>().is_err());

    let gap: Reading<thaum::f32::Length, Pitch> = pitch.as_f32().reading(2.0);
    assert_eq!(gap.in_unit(thaum::f32::millimeter), 5.08);
    let area = (pitch * pitch).reading(2.0);
    assert_eq!(area.to_string(), "2 pitch*pitch");
    assert_eq!(area.raw(), 2.0);
}

#[test]
fn symbols_are_local_to_the_owning_catalog() {
    let catalog = Catalog::si()
        .with(crank_revolution.definition("crank_revolution").unwrap())
        .unwrap();
    let angle: Angle = catalog.parse("1.5 rev_crank").unwrap();
    assert_eq!(angle, 1.5 * crank_revolution);
    assert!("1.5 rev_crank".parse::<Angle>().is_err());
}

#[test]
fn pressure_difference_accepts_a_retyped_scale() {
    let reading: Reading<PressureDifference, thaum::scales::Bar> = "2 bar".parse().unwrap();
    assert_eq!(reading, bar.difference().reading(2.0));
}

#[cfg(feature = "serde")]
#[test]
fn custom_readings_keep_the_original_bits() {
    type Turns = Reading<Angle, CrankRevolution>;
    let turns = crank_revolution.reading(1.5_f64.next_up());
    let json = serde_json::to_string(&turns).unwrap();
    assert!(json.ends_with(" rev_crank\""));
    let decoded: Turns = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded.raw().to_bits(), turns.raw().to_bits());
}
