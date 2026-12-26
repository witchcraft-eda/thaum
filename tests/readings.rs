//! Integration tests for readings.

use std::mem::{align_of, size_of, size_of_val};

use thaum::{
    ReadingError,
    f32::*,
    scales::{Celsius, Millimeter, Quotient, Second},
};

#[test]
fn raw_readings_preserve_every_integer_millimeter_without_si_rounding() {
    type Bore = Reading<Length, Millimeter>;
    const BORE: Bore = millimeter.reading(86.0);
    let stroke = millimetre.reading(92.0);

    assert_eq!(size_of::<Bore>(), size_of::<f32>());
    assert_eq!(align_of::<Bore>(), align_of::<f32>());
    assert_eq!(
        size_of_val(&thaum::f64::millimeter.reading(86.0)),
        size_of::<f64>()
    );
    assert_eq!((stroke - BORE).raw(), 6.0);
    assert_eq!(BORE.into_quantity(), 86.0 * millimeter);

    for n in 1..=1_000_000 {
        let reading = millimeter.reading(n as f32);
        assert_eq!(reading.raw(), n as f32);
        assert_eq!(reading.in_unit(millimeter), n as f32);
    }
}

#[test]
fn conversion_and_formatting_preserve_the_scale() {
    let speed: Reading<Velocity, Quotient<Millimeter, Second>> =
        (millimeter / second).reading(127.0);
    assert_eq!(speed.in_unit(meter / second), 0.127);
    assert_eq!(speed.into_quantity(), 127.0 * (millimeter / second));
    assert_eq!(format!("{speed:.1}"), "127.0 mm/s");
    assert_eq!(millimeter.reading(0.1).to_string(), "0.1 mm");
    assert_eq!(millimeter.reading_from(2.0 * meter).raw(), 2000.0);

    let mut distance = millimeter.reading(127.0);
    distance += millimeter.reading(2.0);
    distance -= millimeter.reading(1.0);
    assert_eq!((-distance).raw(), -128.0);
    assert!(distance > millimeter.reading(127.0));
}

#[test]
fn point_differences_avoid_rounding_through_absolute_kelvin() {
    let original: Reading<Temperature, Celsius> = celsius.reading(20.0);
    let warm = degree_celsius.reading(20.00001);
    let delta = warm - original;

    assert_eq!(size_of_val(&warm), size_of::<f32>());
    assert_eq!(delta.raw(), 20.00001_f32 - 20.0);
    assert_ne!(
        delta.into_quantity(),
        warm.into_quantity() - original.into_quantity()
    );
    assert_eq!(delta.unit().symbol(), "Δ°C");
    assert_eq!(original.in_unit(millidegree_celsius), 20_000.0);
    assert_eq!(original.in_unit(kelvin), 293.15);
    assert_eq!(format!("{original:.1}"), "20.0 °C");
    assert_eq!(original.into_quantity(), celsius.at(20.0));
    assert_eq!(original.in_unit(celsius.erase()), 20.0);
    assert_eq!(
        thaum::f64::celsius
            .reading(-273.15)
            .try_into_quantity()
            .unwrap(),
        thaum::f64::Temperature::ABSOLUTE_ZERO
    );
}

#[test]
fn checked_conversions_detect_range_errors_after_narrowing() {
    let tiny = f32::from_bits(1);
    assert_eq!(
        millimeter.reading(tiny).try_into_quantity(),
        Err(ReadingError::Underflow)
    );
    assert_eq!(
        kilometer.reading(f32::MAX).try_into_quantity(),
        Err(ReadingError::Overflow)
    );
    assert_eq!(
        millimeter.try_reading_from(f32::MAX * meter),
        Err(ReadingError::Overflow)
    );
    assert_eq!(
        kilometer.try_reading_from(tiny * meter),
        Err(ReadingError::Underflow)
    );
    assert_eq!(
        meter.reading(f32::NAN).try_into_quantity(),
        Err(ReadingError::NonFinite)
    );
    assert!(
        millimeter
            .reading(-0.0)
            .try_into_quantity()
            .unwrap()
            .in_unit(meter)
            .is_sign_negative()
    );
}

#[test]
fn compound_arithmetic_uses_native_values_before_converting() {
    let speed = millimeter.reading(10.0) / millisecond.reading(1.0);
    assert_eq!(speed.raw(), 10.0);
    assert_eq!(speed.into_quantity(), 10.0 * meter / second);
    assert_eq!(speed.to_string(), "10 mm/ms");
    assert_eq!(size_of_val(&speed), size_of::<f32>());

    let area = millimeter.reading(127.0) * millimeter.reading(251.0);
    assert_eq!(area.raw(), 127.0 * 251.0);
    assert_eq!(area.in_unit(square_millimeter), area.raw());
}

#[test]
fn converting_between_scales_does_not_require_a_representable_si_value() {
    use thaum::f64::{kilometer, megameter, micrometer, millimeter};

    let large = kilometer.reading(1e307);
    assert_eq!(large.try_into_quantity(), Err(ReadingError::Overflow));
    assert_eq!(large.in_unit(megameter), 1e304);

    let miles = thaum::f64::imperial::mile.reading(1e307);
    let megameters = miles.in_unit(megameter);
    assert!((megameters / 1e307 - 0.001609344).abs() < 1e-18);

    let tiny = millimeter.reading(f64::from_bits(1));
    assert_eq!(tiny.try_into_quantity(), Err(ReadingError::Underflow));
    assert_eq!(tiny.in_unit(micrometer).to_bits(), 1000);
}

#[test]
fn nanoseconds_retain_the_original_bits_before_si_conversion() {
    use thaum::f64::{Time, nanosecond};
    use thaum::scales::Nanosecond;

    let time: Reading<Time, Nanosecond> = nanosecond.reading(0.3);

    assert_eq!(time.raw().to_bits(), 0.3_f64.to_bits());
    assert_eq!(time.in_unit(nanosecond).to_bits(), 0.3_f64.to_bits());
    assert!((time.into_quantity().in_unit(nanosecond) - 0.3).abs() < 1e-15);
}

#[test]
fn minimum_decimal_exponent_does_not_overflow_when_reversed() {
    let scale = thaum::conversion::LinearScale::decimal(i8::MIN);
    let si = scale.apply(1.0);

    assert!((si / 1e-128 - 1.0).abs() < 1e-14);
    assert_eq!(scale.inverse().apply(si), 1.0);
}

#[test]
fn parse_readings_without_rounding_through_si() {
    type Bore = Reading<Length, Millimeter>;
    type Ambient = Reading<Temperature, Celsius>;

    assert_eq!("86 mm".parse::<Bore>().unwrap(), millimeter.reading(86.0));
    assert_eq!("1 m".parse::<Bore>().unwrap().raw(), 1000.0);
    for invalid in ["1", "2 s", "1e38 m", "1e-49 mm", "NaN mm"] {
        assert!(invalid.parse::<Bore>().is_err(), "{invalid}");
    }

    assert_eq!("273.15 K".parse::<Ambient>().unwrap().raw(), 0.0);
    assert!("10 delta_K".parse::<Ambient>().is_err());
    let speed = (millimeter / second).reading(15.0);
    assert_eq!(
        speed
            .to_string()
            .parse::<Reading<Velocity, Quotient<Millimeter, Second>>>()
            .unwrap(),
        speed
    );
}

#[cfg(feature = "serde")]
#[test]
fn serde_preserves_native_bits_including_subnormals_and_negative_zero() {
    use thaum::f64::{Length, micrometer};
    use thaum::scales::Micrometer;

    for x in [-0.0, f64::from_bits(1), 0.3, f64::MAX] {
        let json = serde_json::to_string(&micrometer.reading(x)).unwrap();
        assert!(json.ends_with(" um\""));
        let decoded: Reading<Length, Micrometer> = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded.raw().to_bits(), x.to_bits());
    }

    let point = celsius.reading(1e-14);
    let json = serde_json::to_string(&point).unwrap();
    assert!(json.ends_with(" degC\""));
    assert_eq!(
        serde_json::from_str::<Reading<Temperature, Celsius>>(&json).unwrap(),
        point
    );
    assert!(serde_json::from_str::<Reading<Length, Micrometer>>("42").is_err());
    assert!(serde_json::to_string(&micrometer.reading(f64::NAN)).is_err());
}

#[test]
fn arithmetic_and_comparisons_keep_native_precision() {
    let bore = millimeter.reading(86.0);
    let radius = bore / 2.0;
    assert_eq!(radius * 2.0, bore);
    assert_eq!(2.0 * radius, bore);
    assert_eq!((-radius).abs(), radius);
    assert_eq!(bore.min(radius), radius);
    assert_eq!(bore.max(radius), bore);
    assert_eq!(bore.clamp(-radius, radius), Ok(radius));
    assert_eq!(
        bore.clamp(radius, -radius),
        Err(ReadingError::InvalidBounds)
    );
    assert!(radius.is_close(radius, Tolerance::from_absolute(0.0 * meter).unwrap()));

    let pieces = [1e10, 1.0, -1e10].map(|x| millimeter.reading(x));
    assert_eq!(
        pieces.iter().sum::<Reading<Length, Millimeter>>().raw(),
        1.0
    );
    assert_eq!(bore.convert_to(meter).raw(), 0.086);
    let ratio = (bore / centimeter.reading(4.3)).into_inner();
    assert_eq!(ratio, (86.0 / (f64::from(4.3_f32) * 10.0)) as f32);
    assert_eq!(
        meter.reading(f32::MAX).try_convert_to(millimeter),
        Err(ReadingError::Overflow)
    );
    assert_eq!(
        millimeter.reading(f32::from_bits(1)).try_convert_to(meter),
        Err(ReadingError::Underflow)
    );

    let a = thaum::f64::kilometer.reading(1e307);
    let b = thaum::f64::megameter.reading(1e304);
    assert_eq!(a.try_convert_to(thaum::f64::megameter), Ok(b));
    assert!(((a / b).into_inner() - 1.0).abs() < 1e-14);
}

#[test]
fn point_readings_shift_by_differences_in_the_same_scale() {
    let point = celsius.reading(20.0);
    let delta = delta_celsius.reading(1.0);
    assert_eq!(point + delta, celsius.reading(21.0));
    assert_eq!(point - delta, celsius.reading(19.0));
    assert_eq!(point.try_convert_to(kelvin).unwrap().raw(), 293.15);
    assert!(point.is_close(
        point + delta,
        Tolerance::from_absolute(1.0 * delta_kelvin).unwrap()
    ));
}

#[test]
fn temperature_tolerance_uses_absolute_zero_in_every_scale() {
    let relative = Tolerance::from_relative(0.01).unwrap();
    for (x, y, expected) in [(0., 1., true), (20., 21., true), (-272., -271., false)] {
        let a = celsius.reading(x);
        let b = celsius.reading(y);
        assert_eq!(a.is_close(b, relative), expected);
        assert_eq!(
            relative.is_close(a.convert_to(kelvin), b.convert_to(kelvin)),
            expected
        );
        assert_eq!(
            a.into_quantity().is_close(b.into_quantity(), relative),
            expected
        );
        assert_eq!(
            a.convert_to(millidegree_celsius)
                .is_close(b.convert_to(millidegree_celsius), relative),
            expected
        );
    }

    // Converting both points to kelvin first would erase this difference.
    let a = thaum::f64::celsius.reading(0.0);
    let b = thaum::f64::celsius.reading(1e-16);
    assert!(!a.is_close(b, thaum::f64::Tolerance::from_relative(0.0).unwrap()));
    assert!(!a.is_close(b, thaum::f64::Tolerance::from_relative(1e-20).unwrap()));
}
