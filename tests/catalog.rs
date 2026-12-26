//! Integration tests for catalog.

use thaum::f64::*;
use thaum::{CatalogError, UnitScale};

fn pitch() -> UnitDefinition<Length> {
    UnitDefinition::exact_ratio("fpitch", "fixture pitch", 1, 50, meter).unwrap()
}

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-12 * expected.abs().max(1e-300),
        "{actual} != {expected}"
    );
}

#[test]
fn custom_units_use_existing_arithmetic_ranges_and_shapes() {
    let definition = pitch();
    let unit = definition.unit().erase();
    let catalog = Catalog::si().with(definition).unwrap();
    let distance: Length = catalog.parse("3fpitch").unwrap();
    close(distance.in_unit(meter), 0.06);
    assert_eq!(distance, 3.0 * unit);
    assert_eq!(unit * 3.0, distance);
    assert!(((2.0..=4.0) * unit).contains(&distance));
    #[cfg(feature = "linear")]
    assert_eq!(([1.0, 2.0, 3.0] * unit)[2], distance);
    #[cfg(feature = "linear")]
    assert_eq!(([[1.0, 2.0], [3.0, 4.0]] * unit)[(1, 0)], distance);
    close(Energy::from(distance * (2.0 * newton)).in_unit(joule), 0.12);
    assert_eq!(distance.in_unit(unit), 3.0);
}

#[test]
fn compounds_powers_and_mixed_precision_definitions_share_one_catalog() {
    let beat = UnitDefinition::exact_ratio("beat", "beat", 1, 4, thaum::f32::second).unwrap();
    let catalog = Catalog::si().with(pitch()).unwrap().with(beat).unwrap();
    close(
        catalog
            .parse::<Velocity>("3fpitch/beat")
            .unwrap()
            .in_unit(meter / second),
        0.24,
    );

    for text in ["2 fpitch2", "2 fpitch^2", "2 (fpitch)²", "2 fpitch fpitch"] {
        close(
            catalog.parse::<Area>(text).unwrap().in_unit(meter * meter),
            0.0008,
        );
    }
    close(
        catalog
            .parse::<Volume>("2fpitch3")
            .unwrap()
            .in_unit(meter * meter * meter),
        0.000016,
    );
    close(
        catalog
            .parse::<Acceleration>("2(fpitch/beat)/beat")
            .unwrap()
            .in_unit(meter / second / second),
        0.64,
    );
    assert_eq!(
        catalog
            .parse::<Ratio>("1 fpitch/fpitch")
            .unwrap()
            .in_unit(one),
        1.0
    );
    let v: thaum::f32::Velocity = catalog.parse("3fpitch/beat").unwrap();
    assert!((v.in_unit(thaum::f32::meter / thaum::f32::second) - 0.24).abs() < 1e-7);
    assert!(catalog.parse::<Time>("3fpitch").is_err());
    assert!(catalog.parse::<Length>("3beat").is_err());
}

#[test]
fn prefixes_aliases_and_normalized_names_are_explicit() {
    let definition = pitch().alias("pitches").unwrap().with_prefixes();
    let catalog = Catalog::si().with(definition).unwrap();

    for text in ["1 fpitch", "1 fixture_pitch", "1 pitches"] {
        close(catalog.parse::<Length>(text).unwrap().in_unit(meter), 0.02);
    }

    for text in [
        "1 ufpitch",
        "1 µfpitch",
        "1 μfpitch",
        "1 microfpitch",
        "1 micropitches",
    ] {
        close(catalog.parse::<Length>(text).unwrap().in_unit(meter), 2e-8);
    }

    for text in ["1 dafpitch", "1 decafpitch", "1 dekafpitch"] {
        close(catalog.parse::<Length>(text).unwrap().in_unit(meter), 0.2);
    }

    for prefix in thaum::SiPrefix::ALL {
        close(
            catalog
                .parse::<Length>(&format!("1 {}fpitch", prefix.symbol()))
                .unwrap()
                .in_unit(meter),
            0.02 * prefix.factor(),
        );
    }

    for text in [
        "1 kkilofpitch",
        "1 millimfpitch",
        "1 FPITCH",
        "1 fixture_pitchs",
        "1 fixture pitch",
    ] {
        assert!(catalog.parse::<Length>(text).is_err(), "{text}");
    }

    let unprefixed = Catalog::si().with(pitch()).unwrap();
    assert!(unprefixed.parse::<Length>("1 kfpitch").is_err());
}

#[test]
fn builtin_aliases_and_affine_names_cannot_be_shadowed() {
    let base = Catalog::si();

    for name in [
        "m",
        "meter",
        "meters",
        "cm",
        "centimeters",
        "sec",
        "in",
        "inch",
        "foot",
        "mK",
        "degC",
        "barg",
        "psia",
    ] {
        let definition = UnitDefinition::exact_ratio(name, "custom", 1, 1, meter).unwrap();
        assert!(
            matches!(base.with(definition), Err(CatalogError::ReservedName(_))),
            "{name}"
        );
    }
    assert!(matches!(
        base.with(pitch().alias("metre").unwrap()),
        Err(CatalogError::ReservedName(_))
    ));
    // A generated prefixed alias must not capture an existing SI input, either.
    let definition = UnitDefinition::exact_ratio("ol", "custom length", 1, 1, meter).unwrap();
    assert!(matches!(
        base.with(definition.with_prefixes()),
        Err(CatalogError::ReservedName(_))
    ));
    assert_eq!(base.parse::<Length>("1inch").unwrap(), 1.0 * imperial::inch);
    assert_eq!(
        base.parse::<Temperature>("20degC").unwrap(),
        celsius.at(20.0)
    );
    assert_eq!(
        base.parse::<TemperatureDifference>("1delta_mK").unwrap(),
        0.001 * delta_kelvin
    );
}

#[test]
fn prefix_collisions_are_detected_in_both_orders_and_within_a_definition() {
    let prefixed = Catalog::si().with(pitch().with_prefixes()).unwrap();
    let direct = UnitDefinition::exact_ratio("mfpitch", "different pitch", 1, 1, meter).unwrap();
    assert!(matches!(
        prefixed.with(direct.clone()),
        Err(CatalogError::DuplicateName(_))
    ));
    let direct = Catalog::si().with(direct).unwrap();
    assert!(matches!(
        direct.with(pitch().with_prefixes()),
        Err(CatalogError::DuplicateName(_))
    ));
    let ambiguous = UnitDefinition::exact_ratio("fpitch", "mfpitch", 1, 1, meter)
        .unwrap()
        .with_prefixes();
    assert!(matches!(
        Catalog::si().with(ambiguous),
        Err(CatalogError::DuplicateName(_))
    ));
    assert!(matches!(
        pitch().alias("fpitch"),
        Err(CatalogError::DuplicateName(_))
    ));
    close(
        prefixed.parse::<Length>("1mfpitch").unwrap().in_unit(meter),
        0.00002,
    );
}

#[test]
fn catalogs_merge_deterministically_without_mutating_inputs() {
    let left = Catalog::si().with(pitch()).unwrap();
    let right = Catalog::si()
        .with(UnitDefinition::exact_ratio("beat", "beat", 1, 4, second).unwrap())
        .unwrap();
    assert_eq!(
        left.merge(&right)
            .unwrap()
            .parse::<Velocity>("1fpitch/beat")
            .unwrap(),
        right
            .merge(&left)
            .unwrap()
            .parse::<Velocity>("1fpitch/beat")
            .unwrap()
    );
    assert!(left.parse::<Time>("1beat").is_err());
    assert!(right.parse::<Length>("1fpitch").is_err());
    assert!(left.merge(&left).is_err());
    assert_eq!(left.definitions().len(), 1);
    assert_eq!(Catalog::si().definitions().len(), 0);
}

#[test]
fn merged_catalogs_retain_prefixes_dimensions_and_definition_order() {
    let lengths = Catalog::si().with(pitch().with_prefixes()).unwrap();
    let times = Catalog::si()
        .with(
            UnitDefinition::exact_ratio("beat", "beat", 1, 4, second)
                .unwrap()
                .with_prefixes(),
        )
        .unwrap();
    let merged = lengths
        .merge(&times)
        .unwrap()
        .with(UnitDefinition::exact_ratio("parcel", "parcel", 2, 1, kilogram).unwrap())
        .unwrap();
    assert_eq!(
        merged
            .definitions()
            .map(|unit| unit.symbol())
            .collect::<Vec<_>>(),
        ["fpitch", "beat", "parcel"]
    );
    close(
        merged
            .parse::<Velocity>("1 kfpitch/mbeat")
            .unwrap()
            .in_unit(meter / second),
        80_000.0,
    );
    close(
        merged.parse::<Length>("1 µfpitch").unwrap().in_unit(meter),
        2e-8,
    );
    assert_eq!(merged.parse::<Mass>("1parcel").unwrap(), 2.0 * kilogram);
    assert!(merged.parse::<Time>("1fpitch").is_err());
    assert_eq!(lengths.definitions().len(), 1);
    assert_eq!(times.definitions().len(), 1);
}

#[test]
fn merging_rejects_collisions_with_expanded_prefixes_in_both_orders() {
    let prefixed = Catalog::si().with(pitch().with_prefixes()).unwrap();
    let alias = Catalog::si()
        .with(
            UnitDefinition::scaled("other", "other", 1.0, second)
                .unwrap()
                .alias("ufpitch")
                .unwrap(),
        )
        .unwrap();

    for result in [prefixed.merge(&alias), alias.merge(&prefixed)] {
        assert!(matches!(result, Err(CatalogError::DuplicateName(name)) if name == "ufpitch"));
    }
    assert_eq!(alias.parse::<Time>("1ufpitch").unwrap(), 1.0 * second);
    close(
        prefixed.parse::<Length>("1ufpitch").unwrap().in_unit(meter),
        2e-8,
    );
}

#[test]
fn exact_metadata_survives_and_approximate_definitions_are_distinct() {
    let definition = UnitDefinition::exact_ratio("fpitch", "fixture pitch", 2, 100, meter).unwrap();
    let catalog = Catalog::si().with(definition).unwrap();
    let metadata = catalog.definitions().next().unwrap();
    assert_eq!(metadata.symbol(), "fpitch");
    assert_eq!(metadata.name(), "fixture pitch");
    assert_eq!(metadata.aliases(), ["fpitch", "fixture_pitch"]);
    assert_eq!(
        metadata.scale(),
        UnitScale::ExactRatio {
            numerator: 1,
            denominator: 50
        }
    );
    assert!(!metadata.accepts_prefixes());
    let calibrated =
        UnitDefinition::scaled("calpitch", "calibrated pitch", 2.0, imperial::inch).unwrap();
    assert_eq!(
        calibrated.description().scale(),
        UnitScale::Approximate(0.0508)
    );
    let big = UnitDefinition::exact_ratio("big", "big", u128::MAX, u128::MAX, meter).unwrap();
    assert_eq!(
        big.description().scale(),
        UnitScale::ExactRatio {
            numerator: 1,
            denominator: 1
        }
    );
    assert!(matches!(
        UnitDefinition::exact_ratio("bad", "bad", 1, 1, imperial::inch),
        Err(CatalogError::NonCoherentReference)
    ));
}

#[test]
fn invalid_definitions_and_unrepresentable_prefixed_scales_are_rejected() {
    for name in [
        "",
        "1",
        "_foo",
        "foo2",
        "foo3",
        "a*b",
        "a/b",
        "a^2",
        "a²",
        "foo-bar",
        " x",
        "delta_foo",
        "Δfoo",
    ] {
        assert!(
            matches!(
                UnitDefinition::exact_ratio(name, "valid", 1, 1, meter),
                Err(CatalogError::InvalidName(_))
            ),
            "{name}"
        );
    }

    for name in ["", " ", "bad/name"] {
        assert!(UnitDefinition::exact_ratio("valid", name, 1, 1, meter).is_err());
    }

    for (n, d) in [(0, 1), (1, 0), (0, 0)] {
        assert!(matches!(
            UnitDefinition::exact_ratio("bad", "bad", n, d, meter),
            Err(CatalogError::InvalidScale)
        ));
    }

    for factor in [0.0, -0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            UnitDefinition::scaled("bad", "bad", factor, meter),
            Err(CatalogError::InvalidScale)
        ));
    }
    assert!(UnitDefinition::scaled("bad", "bad", f64::MAX, kilometer).is_err());
    let huge = UnitDefinition::scaled("huge", "huge", 1e300, meter).unwrap();
    assert!(Catalog::si().with(huge.with_prefixes()).is_err());
    let tiny = UnitDefinition::scaled("tiny", "tiny", 1e-320, meter).unwrap();
    assert!(Catalog::si().with(tiny.with_prefixes()).is_err());
}

#[test]
fn parsing_checks_storage_precision_and_quantity_range() {
    let catalog = Catalog::si()
        .with(UnitDefinition::scaled("huge", "huge", 1e300, meter).unwrap())
        .unwrap()
        .with(UnitDefinition::scaled("tiny", "tiny", 1e-320, meter).unwrap())
        .unwrap();
    assert!(catalog.parse::<Length>("1tiny").is_ok());
    assert!(catalog.parse::<Length>("1e-10tiny").is_err());
    assert!(catalog.parse::<Length>("1e10huge").is_err());
    assert!(catalog.parse::<thaum::f32::Length>("1tiny").is_err());
    assert!(catalog.parse::<thaum::f32::Length>("1huge").is_err());
    assert_eq!(
        catalog.parse::<thaum::f32::Length>("0huge").unwrap(),
        thaum::f32::Length::ZERO
    );

    for text in ["1 huge^32768", "1 (huge^32767)^2", "1 tiny^2", "1 huge^2"] {
        assert!(catalog.parse::<Area>(text).is_err(), "{text}");
    }
}

#[test]
fn custom_linear_temperature_units_do_not_become_points() {
    let custom =
        UnitDefinition::exact_ratio("thermal_tick", "thermal tick", 2, 1, delta_kelvin).unwrap();
    let catalog = Catalog::si().with(custom).unwrap();
    assert_eq!(
        catalog
            .parse::<TemperatureDifference>("3thermal_tick")
            .unwrap(),
        6.0 * delta_kelvin
    );
    assert!(catalog.parse::<Temperature>("3thermal_tick").is_err());
    assert!(catalog.parse::<HeatCapacity>("1J/degC").is_err());
    assert_eq!(
        catalog.parse::<HeatCapacity>("2J/thermal_tick").unwrap(),
        1.0 * joule / delta_kelvin
    );
}

#[test]
fn malformed_inputs_remain_bounded_and_builtin_parsing_stays_local() {
    let catalog = Catalog::si().with(pitch()).unwrap();
    assert!("1 fpitch".parse::<Length>().is_err());

    for prefix in ["delta_", "Δ"] {
        let input = format!("1 {}K", prefix.repeat(100_000));
        assert!(catalog.parse::<TemperatureDifference>(&input).is_err());
        assert!(catalog.parse::<Temperature>(&input).is_err());
    }

    let input = format!("1 {}fpitch{}", "(".repeat(33), ")".repeat(33));
    assert!(catalog.parse::<Length>(&input).is_err());

    for text in [
        "1",
        "NaN fpitch",
        "inf fpitch",
        "1 fpitch ** s",
        "1 fpitch trailing",
    ] {
        assert!(catalog.parse::<Length>(text).is_err(), "{text}");
    }
}

#[test]
fn independent_catalogs_can_use_the_same_symbol_concurrently() {
    let a = Catalog::si().with(pitch()).unwrap();
    let b = Catalog::si()
        .with(UnitDefinition::exact_ratio("fpitch", "fixture pitch", 1, 100, meter).unwrap())
        .unwrap();
    std::thread::scope(|scope| {
        let first = scope.spawn(|| a.parse::<Length>("1fpitch").unwrap());
        let other = scope.spawn(|| b.parse::<Length>("1fpitch").unwrap());
        close(first.join().unwrap().in_unit(meter), 0.02);
        close(other.join().unwrap().in_unit(meter), 0.01);
    });
    assert!("1fpitch".parse::<Length>().is_err());
}

#[cfg(feature = "serde")]
#[test]
fn serde_requires_explicit_catalog_context_and_writes_canonical_units() {
    use serde::de::DeserializeSeed;
    let catalog = Catalog::si().with(pitch()).unwrap();
    let mut deserializer = serde_json::Deserializer::from_str("\"3fpitch\"");
    let distance = catalog
        .seed::<Length>()
        .deserialize(&mut deserializer)
        .unwrap();
    close(distance.in_unit(meter), 0.06);
    let json = serde_json::to_string(&distance).unwrap();
    assert_eq!(serde_json::from_str::<Length>(&json).unwrap(), distance);
    assert!(serde_json::from_str::<Length>("\"3fpitch\"").is_err());

    for input in ["3", "null", "true", "\"3seconds\"", "\"1e999fpitch\""] {
        let mut deserializer = serde_json::Deserializer::from_str(input);
        assert!(
            catalog
                .seed::<Length>()
                .deserialize(&mut deserializer)
                .is_err()
        );
    }
}
