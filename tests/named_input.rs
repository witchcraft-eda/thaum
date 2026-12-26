//! Integration tests for named input.

use thaum::{ParseQuantityError, f64::*};

#[test]
fn explicit_kind_check_preserves_compound_input() {
    assert!(matches!(
        Frequency::parse_strict("1 kBq"),
        Err(ParseQuantityError::KindMismatch { .. })
    ));
    assert!(AbsorbedDose::parse_strict("1 Sv").is_err());
    assert_eq!(Frequency::parse_strict("2 Hz").unwrap(), 2.0 * hertz);
    assert_eq!(Frequency::parse_strict("2 s^-1").unwrap(), 2.0 * hertz);
    for text in ["1 Bq", "1 (Bq)", "1 Bq^1", "1 Bq*1", "1 (kBq)/1"] {
        assert!(text.parse::<Frequency>().is_err(), "{text}");
        assert!(
            text.parse::<Reading<Frequency, thaum::scales::Hertz>>()
                .is_err()
        );
        assert!(thaum::Catalog::si().parse::<Frequency>(text).is_err());
        let symbol = text.split_once(' ').unwrap().1;
        assert!(
            !thaum::RuntimeUnit::parse(symbol)
                .unwrap()
                .is_compatible_with(hertz)
        );
        #[cfg(feature = "serde")]
        assert!(serde_json::from_value::<Frequency>(serde_json::json!(text)).is_err());
    }
}

#[test]
fn named_display_uses_the_catalog_scale_and_symbol() {
    assert_eq!(
        format!("{:.1}", (1.0 * meter).display_in(centimeter)),
        "100.0 cm"
    );
    assert_eq!(
        format!(
            "{:.1}",
            (1.0 * meter).display_in_as(centimeter, "centimeters")
        ),
        "100.0 centimeters"
    );
}

#[test]
fn display_preserves_compound_scale_and_grouping() {
    let speed = 3.0 * meter / second;
    let reading = speed.display_in(millimeter / second);
    assert_eq!(reading.value(), speed.in_unit(millimeter / second));
    assert_eq!(reading.symbol(), "mm/s");
    assert_eq!(format!("{reading:.1}"), "3000.0 mm/s");

    let acceleration = speed / second;
    assert_eq!(
        acceleration
            .display_in(millimeter / (second * second))
            .to_string(),
        "3000 mm/(s*s)"
    );
}

#[test]
fn custom_labels_can_be_borrowed_and_are_never_truncated() {
    let pitch = UnitDefinition::exact_ratio("fpitch", "fixture pitch", 1, 50, meter).unwrap();
    let x = 3.0 * pitch.unit();
    assert_eq!(x.display_in(&pitch).to_string(), "3 fpitch");
    assert_eq!(x.display_in(pitch.unit()).to_string(), "3 fpitch");
    let label = String::from("fixture pitches");
    assert_eq!(
        x.display_in_as(pitch.unit(), &label).to_string(),
        "3 fixture pitches"
    );

    let symbol = "long_fixture_pitch_instrument";
    let long = UnitDefinition::exact_ratio(symbol, "long pitch", 1, 50, meter).unwrap();
    assert_eq!(x.display_in(&long).symbol(), symbol);
    assert_eq!(x.display_in(long.unit()).to_string(), format!("3 {symbol}"));

    let acceleration = x / second / second;
    let expression = long.unit() / (second * second);
    let reading = acceleration.display_in(expression);
    assert_eq!(format!("{reading:.1}"), format!("3.0 {symbol}/(s*s)"));
    assert_eq!(expression.symbol(), format!("{symbol}/(s*s)"));
}

#[test]
fn catalog_expressions_store_no_scale_or_label() {
    use std::mem::{size_of, size_of_val};

    assert_eq!(size_of_val(&meter), 0);
    assert_eq!(size_of_val(&thaum::f32::millimeter), 0);
    assert_eq!(size_of_val(&imperial::inch), 0);
    assert_eq!(size_of_val(&(millimeter / (second * second))), 0);

    let speed = 3.0 * meter / second;
    let reading = speed.display_in(millimeter / second);
    assert_eq!(size_of_val(&speed), size_of::<f64>());
    assert_eq!(size_of_val(&reading), size_of::<f64>());
}

#[test]
fn runtime_units_preserve_conversions_and_accept_explicit_labels() {
    use thaum::{Unit, UnitSpec};

    fn read(speed: Velocity, unit: Unit<Velocity, impl UnitSpec>) -> f64 {
        speed.in_unit(unit)
    }

    let choices: [Unit<Length>; 2] = [meter.erase(), millimeter.erase()];
    let speed = 3.0 * meter / second;
    let runtime = choices[1] / second;
    let known = millimeter / second;
    assert_eq!(read(speed, runtime), read(speed, known));
    assert_eq!(read(speed, known.erase()), 3000.0);
    assert_eq!(
        speed.display_in_as(runtime, "mm/s").to_string(),
        "3000 mm/s"
    );

    #[cfg(feature = "exact")]
    {
        assert!(known.exact_scale().is_some());
        assert_eq!(runtime.exact_scale(), known.exact_scale());
        assert_eq!(known.erase().exact_scale(), known.exact_scale());
    }
}
