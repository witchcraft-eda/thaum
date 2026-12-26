//! Integration tests for enclosures.

use thaum_interval::{BoundsCheck, CertifiedUnit, Enclosure, EnclosureError};

macro_rules! precision_tests {
    ($module:ident,$float:ident) => {
        mod $module {
            use super::*;
            use thaum::Coordinate;
            use thaum::$float::*;
            type E = Enclosure<$float>;
            fn e(a: $float, b: $float) -> E {
                E::from_bounds(a, b).unwrap()
            }
            #[test]
            fn sets_and_strict_domains() {
                let empty = E::empty();
                let all = E::entire();
                let x = e(1.0, 2.0);
                assert!(empty.is_subset_of(empty) && empty.is_subset_of(x));
                assert!(!x.is_subset_of(empty) && !empty.overlaps(all));
                assert_eq!(empty.bounds(), None);
                assert_eq!(empty.midpoint(), None);
                assert_eq!(all.midpoint(), None);
                assert!(!all.contains($float::INFINITY));
                assert_eq!(x.hull(empty), x);
                assert_eq!(x.intersection(e(2.0, 3.0)), e(2.0, 2.0));
                assert!(x.intersection(e(3.0, 4.0)).is_empty());
                assert_eq!(x - x, e(-1.0, 1.0));
                assert_eq!(e(-2.0, 1.0).square(), e(0.0, 4.0));
                assert_eq!(e(-2.0, 1.0) * e(-2.0, 1.0), e(-2.0, 4.0));
                assert_eq!(
                    x.checked_div(e(-1.0, 1.0)),
                    Err(EnclosureError::DivisionByZero)
                );
                assert!(empty.checked_div(e(0.0, 0.0)).unwrap().is_empty());
                assert!(e(0.0, 0.0).checked_div(empty).unwrap().is_empty());
                assert!(empty.sqrt().unwrap().is_empty());
                assert_eq!(e(-1.0, 4.0).sqrt(), Err(EnclosureError::OutsideDomain));
                assert_eq!(e(1.0, 4.0).sqrt().unwrap(), e(1.0, 2.0));
                assert_eq!(empty.require_nonempty(), Err(EnclosureError::Empty));
                assert_eq!(
                    E::from_bounds(2.0, 1.0),
                    Err(EnclosureError::ReversedBounds)
                );
                assert_eq!(
                    E::point($float::INFINITY),
                    Err(EnclosureError::InfinitePoint)
                );
                assert_eq!(E::point($float::NAN), Err(EnclosureError::NaN));
                assert_eq!(
                    E::from_bounds(-$float::INFINITY, -$float::INFINITY),
                    Err(EnclosureError::InfinitePoint)
                );
            }
            #[test]
            fn unbounded_zero_overflow_and_signed_zero() {
                let zero = e(-0.0, 0.0);
                let all = E::entire();
                assert_eq!(zero * all, zero);
                assert_eq!(all * zero, zero);
                let positive = e(1.0, $float::INFINITY);
                assert_eq!(positive * positive, positive);
                assert_eq!(-positive, e(-$float::INFINITY, -1.0));
                assert_eq!(
                    positive.checked_div(positive).unwrap(),
                    e(0.0, $float::INFINITY)
                );
                let max = e($float::MAX, $float::MAX);
                assert_eq!(max + max, e($float::MAX, $float::INFINITY));
                let sub = $float::from_bits(1);
                assert_eq!(e(sub, sub) * e(0.5, 0.5), e(0.0, sub));
                assert_eq!(e(-sub, -sub) * e(0.5, 0.5), e(-sub, 0.0));
                assert!(e(0.0, sub).contains(sub));
                assert!(!zero.contains(sub));
                let (lo, hi) = zero.bounds().unwrap();
                assert!(lo.is_sign_negative());
                assert!(!hi.is_sign_negative());
                assert_eq!(max.midpoint(), Some($float::MAX));
            }
            #[test]
            fn midpoint_rounds_the_exact_average_once() {
                let tiny = $float::from_bits(1);
                let half_max = $float::MAX * 0.5;
                for (lo, hi, expected) in [
                    (tiny, tiny, tiny),
                    (-tiny, -tiny, -tiny),
                    (0.0, tiny, -0.0),
                    (-tiny, 0.0, -tiny),
                    (tiny, tiny + tiny, tiny),
                    (-tiny - tiny, -tiny, -tiny - tiny),
                    ($float::MAX, $float::MAX, $float::MAX),
                    (
                        $float::MAX.next_down(),
                        $float::MAX,
                        $float::MAX.next_down(),
                    ),
                    (-$float::MAX, -$float::MAX.next_down(), -$float::MAX),
                    (-$float::MAX, $float::MAX, -0.0),
                    (tiny, $float::MAX, half_max),
                    (-tiny, $float::MAX, half_max.next_down()),
                    (-$float::MAX, tiny, -half_max),
                    (-$float::MAX, -tiny, (-half_max).next_down()),
                    (1.0, (1.0 as $float).next_up(), 1.0),
                    (-(1.0 as $float).next_up(), -1.0, -(1.0 as $float).next_up()),
                    (
                        $float::MIN_POSITIVE.next_down(),
                        $float::MIN_POSITIVE,
                        $float::MIN_POSITIVE.next_down(),
                    ),
                ] {
                    assert_eq!(
                        e(lo, hi).midpoint().unwrap().to_bits(),
                        expected.to_bits(),
                        "[{lo}, {hi}]"
                    );
                }
                assert!(E::empty().midpoint().is_none());
                assert!(E::entire().midpoint().is_none());
                assert!(e(0.0, $float::INFINITY).midpoint().is_none());
            }
            #[test]
            fn exactly_representable_decimal_limits_remain_points() {
                for n in [11, 12, 13, 99, 1100] {
                    let text = n.to_string();
                    let point = E::point(n as $float).unwrap();
                    assert_eq!(E::parse_bounds(&text, &text), Ok(point));
                    assert_eq!(point.check_bounds("0", &text), Ok(BoundsCheck::Within));
                }
                let point = Enclosure::point(11.0 * meter).unwrap();
                for text in ["11 m", "1100 cm", "0.011 km", "1.1e1 m"] {
                    assert_eq!(Enclosure::parse_bounds(text, text), Ok(point));
                    assert_eq!(point.check_bounds("0 m", text), Ok(BoundsCheck::Within));
                    assert_eq!(point.check_bounds(text, text), Ok(BoundsCheck::Within));
                }
                assert_eq!(
                    (-point).check_bounds("-11 m", "0 m"),
                    Ok(BoundsCheck::Within)
                );
            }
            #[test]
            fn decimal_limits_cannot_be_widened_to_certify_compliance() {
                let just_over = "0.1100000000000000001 m";
                let value = Enclosure::<Length>::parse_bounds(just_over, just_over).unwrap();
                let rounded = Enclosure::<Length>::parse_bounds("0 m", "0.11 m").unwrap();
                assert!(value.is_subset_of(rounded));
                assert_eq!(
                    value.check_bounds("0 m", "0.11 m"),
                    Ok(BoundsCheck::Inconclusive)
                );
                assert_eq!(
                    (-value).check_bounds("-0.11 m", "0 m"),
                    Ok(BoundsCheck::Inconclusive)
                );
                assert_eq!(
                    value.check_bounds(just_over, "0.11 m"),
                    Err(EnclosureError::ReversedBounds)
                );
                assert_eq!(value.check_bounds("0 m", "0.12 m"), Ok(BoundsCheck::Within));
                assert_eq!(value.check_bounds("1 m", "2 m"), Ok(BoundsCheck::Outside));
                assert_eq!(value.check_bounds("0 m", "1 cm"), Ok(BoundsCheck::Outside));
                assert!(value.check_bounds("0 m", "1 s").is_err());
            }
            #[test]
            fn decimal_limits_are_inclusive_and_require_nonempty_evidence() {
                let value = Enclosure::<Length>::parse_bounds("0 m", "1 m").unwrap();
                assert_eq!(
                    value.check_bounds("0 cm", "100 cm"),
                    Ok(BoundsCheck::Within)
                );
                assert_eq!(
                    value.check_bounds("1 m", "2 m"),
                    Ok(BoundsCheck::Inconclusive)
                );
                assert_eq!(
                    Enclosure::<Length>::empty().check_bounds("0 m", "1 m"),
                    Err(EnclosureError::Empty)
                );
                assert_eq!(
                    Enclosure::<Length>::entire().check_bounds("0 m", "1 m"),
                    Ok(BoundsCheck::Inconclusive)
                );
            }
            #[test]
            fn decimal_physics_compounds_and_certified_output() {
                let distance = Enclosure::<Length>::parse_bounds("1.99 cm", "2.01 cm").unwrap();
                let duration = Enclosure::<Time>::parse_bounds("0.9 s", "1.1 s").unwrap();
                let speed = distance.checked_div(duration).unwrap();
                assert_eq!(
                    speed.check_bounds("0 m/s", "0.03 m/s"),
                    Ok(BoundsCheck::Within)
                );
                assert!(speed.in_unit(meter / second).unwrap().contains(0.02));
                let ratio = distance.checked_div(distance).unwrap();
                assert!(ratio.contains(Number::from_inner(1.0)));
                let area = distance.square();
                let root: Enclosure<Length> = area.sqrt().unwrap();
                assert!(distance.is_subset_of(root));
                let force = Enclosure::<Force>::parse_bounds("2 N", "3 N").unwrap();
                let acceleration: Enclosure<Acceleration> = force
                    .checked_div(Enclosure::<Mass>::parse_bounds("1 kg", "2 kg").unwrap())
                    .unwrap();
                assert!(acceleration.contains(Acceleration::from_si(2.0)));
                let compound =
                    Enclosure::<MolarConcentration>::parse_bounds("0.1 mol/L", "0.1 mol/L")
                        .unwrap();
                assert!(compound.contains(MolarConcentration::from_si(100.0)));
                let tiny = Enclosure::<Volume>::parse_bounds("1 quectometer^3", "1 qm³").unwrap();
                assert!(tiny.in_unit(cubic_meter).unwrap().lower().unwrap() >= 0.0);
                assert!(Enclosure::<Length>::parse_bounds("2 cm", "1 cm").is_err());
                assert!(Enclosure::<Length>::parse_bounds("1 s", "2 s").is_err());
                assert!(Enclosure::<Time>::parse_bounds("1 rad", "2 rad").is_err());
            }
            #[test]
            fn decimal_and_unit_exponents_cancel_before_endpoint_rounding() {
                for text in ["1e720 qm^12/Qm^12", "1e-720 Qm^12/qm^12"] {
                    let x = E::parse_bounds(text, text).unwrap();
                    assert_eq!(x, E::point(1.0).unwrap(), "{text}");
                }
                for (text, expected) in [("100 cm", 1.0), ("0.1 km", 100.0), ("-1000 mm", -1.0)] {
                    let x = Enclosure::<Length>::parse_bounds(text, text).unwrap();
                    assert_eq!(x, Enclosure::point(expected * meter).unwrap(), "{text}");
                }
                assert_eq!(
                    E::parse_bounds(
                        "1.00000000000000000000000000000000000000000000002",
                        "1.00000000000000000000000000000000000000000000001"
                    ),
                    Err(EnclosureError::ReversedBounds)
                );
                let equal = Enclosure::<Length>::parse_bounds("1 m", "100 cm").unwrap();
                assert!(equal.contains(1.0 * meter));
                let tiny =
                    CertifiedUnit::enclosing_scale(f64::from_bits(1), f64::from_bits(2), meter)
                        .unwrap();
                let zero = Enclosure::<Length>::from_readings(0.0, 0.0, tiny).unwrap();
                assert!(zero.in_unit(tiny).unwrap().contains(0.0));
            }
            #[test]
            fn equivalent_units_establish_exact_order() {
                for (a, b) in [
                    ("1 in", "2.54 cm"),
                    ("1 ft", "12 in"),
                    ("-1 in", "-2.54 cm"),
                    ("0 in", "0 cm"),
                ] {
                    for (lower, upper) in [(a, b), (b, a)] {
                        let x = Enclosure::<Length>::parse_bounds(lower, upper).unwrap();
                        assert!(x.overlaps(Enclosure::<Length>::parse_bounds(a, a).unwrap()));
                        assert!(x.overlaps(Enclosure::<Length>::parse_bounds(b, b).unwrap()));
                    }
                }
                for (lower, upper) in [
                    ("1.000000000000000000000000001 in", "2.54 cm"),
                    ("-2.54 cm", "-1.000000000000000000000000001 in"),
                ] {
                    assert_eq!(
                        Enclosure::<Length>::parse_bounds(lower, upper),
                        Err(EnclosureError::ReversedBounds)
                    );
                    assert!(Enclosure::<Length>::parse_bounds(upper, lower).is_ok());
                }
                for (a, b) in [
                    ("0 degC", "273.15 K"),
                    ("-273.15 degC", "0 K"),
                    ("20 degC", "293.15 K"),
                ] {
                    assert!(Enclosure::<Temperature>::parse_bounds(a, b).is_ok());
                    assert!(Enclosure::<Temperature>::parse_bounds(b, a).is_ok());
                }
                assert_eq!(
                    Enclosure::<Temperature>::parse_bounds(
                        "0.000000000000000000001 degC",
                        "273.15 K"
                    ),
                    Err(EnclosureError::ReversedBounds)
                );
                let definition =
                    UnitDefinition::exact_ratio("hundredth", "hundredth meter", 1, 100, meter)
                        .unwrap();
                let catalog = Catalog::si().with(definition).unwrap();
                assert_eq!(
                    Enclosure::<Length>::parse_bounds("1 cm", "2 cm")
                        .unwrap()
                        .check_bounds_with_catalog("0 m", "3 hundredth", &catalog),
                    Ok(BoundsCheck::Within)
                );
                assert!(
                    Enclosure::<Length>::parse_bounds_with_catalog("1 hundredth", "1 cm", &catalog)
                        .is_ok()
                );
                assert!(
                    Enclosure::<Length>::parse_bounds_with_catalog("1 cm", "1 hundredth", &catalog)
                        .is_ok()
                );
                assert_eq!(
                    Enclosure::<Length>::parse_bounds(
                        "1.0000000000000000000000000000000000000001 in",
                        "2.540000000000000000000000000000000000000254 cm"
                    ),
                    Err(EnclosureError::AmbiguousBounds)
                );
                assert_eq!(
                    Enclosure::<Angle>::parse_bounds("1 deg", "0.017453292519943295 rad"),
                    Err(EnclosureError::AmbiguousBounds)
                );
            }
            #[test]
            fn prepared_units_are_copyable_and_borrowable() {
                let unit = CertifiedUnit::exact_ratio(1, 3, meter).unwrap();
                let copies = [unit; 2];
                let x = Enclosure::<Length>::from_readings(1.0, 2.0, copies[0]).unwrap();
                assert_eq!(
                    x,
                    Enclosure::<Length>::from_readings(1.0, 2.0, copies[1]).unwrap()
                );
                let borrowed: &dyn thaum_interval::EnclosureUnit<Length> = &unit;
                assert_eq!(
                    x,
                    Enclosure::<Length>::from_readings(1.0, 2.0, borrowed).unwrap()
                );
                assert_eq!(x.in_unit(unit).unwrap(), x.in_unit(borrowed).unwrap());
            }
            #[test]
            fn affine_temperature_uses_differences() {
                let cold = Enclosure::<Temperature>::parse_bounds("0 degC", "0 degC").unwrap();
                let warm = Enclosure::<Temperature>::parse_bounds("20 °C", "20 ℃").unwrap();
                let difference: Enclosure<TemperatureDifference> = warm - cold;
                assert!(difference.contains(20.0 * delta_kelvin));
                assert!(warm.in_unit(celsius).unwrap().contains(20.0));
                let shifted: Enclosure<Temperature> =
                    cold + Enclosure::point(20.0 * delta_kelvin).unwrap();
                assert!(shifted.in_unit(celsius).unwrap().contains(20.0));
                let width: TemperatureDifference = warm.width().unwrap();
                assert!(width >= TemperatureDifference::ZERO);
                assert!(Enclosure::<Temperature>::parse_bounds("1 delta_K", "1 delta_K").is_err());
            }
            #[test]
            fn decimal_limits_enforce_the_requested_kind() {
                let frequency = Enclosure::<Frequency>::parse_bounds("1 Hz", "2 s^-1").unwrap();
                for wrong in ["3 Bq", "3 (Bq)", "3 kBq", "3 Bq^1", "3 Bq/1"] {
                    assert!(matches!(
                        frequency.check_bounds("0 Hz", wrong),
                        Err(EnclosureError::Parse(
                            thaum::ParseQuantityError::KindMismatch { .. }
                        ))
                    ));
                    assert!(Enclosure::<Frequency>::parse_bounds(wrong, wrong).is_err());
                }
                assert!(Enclosure::<AbsorbedDose>::parse_bounds("1 Sv", "2 Gy").is_err());
                let activity =
                    UnitDefinition::exact_ratio("countdecay", "decay rate", 1, 1, becquerel)
                        .unwrap();
                let catalog = Catalog::si().with(activity).unwrap();
                assert!(
                    frequency
                        .check_bounds_with_catalog("0 Hz", "3 countdecay", &catalog)
                        .is_err()
                );
                assert!(
                    Enclosure::<Activity>::parse_bounds_with_catalog(
                        "0 countdecay",
                        "3 Bq",
                        &catalog
                    )
                    .is_ok()
                );
            }

            #[test]
            fn affine_cancellation_precedes_endpoint_quantization() {
                for (text, expected) in [
                    ("-273.15 degC", 0.0),
                    ("-273150 mdegC", 0.0),
                    ("-273.15e30 qdegC", 0.0),
                    ("-273.15e-30 QdegC", 0.0),
                    ("-173.15 degC", 100.0),
                    ("-272.15 degC", 1.0),
                    ("-274.15 degC", -1.0),
                    ("-273.025 degC", 0.125),
                    ("-273.275 degC", -0.125),
                    ("19.975 degC", 293.125),
                ] {
                    assert_eq!(
                        Enclosure::<Temperature>::parse_bounds(text, text).unwrap(),
                        Enclosure::point(kelvin.at(expected)).unwrap(),
                        "{text}"
                    );
                }
                let padded = format!("-273.15{} degC", "0".repeat(1000));
                assert_eq!(
                    Enclosure::<Temperature>::parse_bounds(&padded, &padded).unwrap(),
                    Enclosure::point(kelvin.at(0.0)).unwrap()
                );
                let positive = "-273.14999999999999999999 degC";
                let negative = "-273.15000000000000000001 degC";
                assert!(
                    Enclosure::<Temperature>::parse_bounds(positive, positive)
                        .unwrap()
                        .lower()
                        .unwrap()
                        > kelvin.at(0.0)
                );
                assert!(
                    Enclosure::<Temperature>::parse_bounds(negative, negative)
                        .unwrap()
                        .upper()
                        .unwrap()
                        < kelvin.at(0.0)
                );
                let long = "20.0000000000000000000000000000000000000001 degC";
                let nominal = Enclosure::<Temperature>::parse_bounds("20 degC", "20 degC").unwrap();
                assert!(
                    nominal
                        .is_subset_of(Enclosure::<Temperature>::parse_bounds(long, long).unwrap())
                );
                // Binary readings retain their stored values: the rounded
                // float -273.15 is not the exact decimal absolute-zero input.
                assert_ne!(
                    Enclosure::<Temperature>::from_readings(-273.15, -273.15, celsius).unwrap(),
                    Enclosure::point(kelvin.at(0.0)).unwrap()
                );
            }
            #[test]
            fn custom_exact_and_uncertain_scales_are_distinct() {
                let pitch = UnitDefinition::exact_ratio("fpitch", "fixture pitch", 1, 50, meter)
                    .unwrap()
                    .with_prefixes();
                let unit = pitch.unit().erase();
                let catalog = Catalog::si().with(pitch).unwrap();
                let travel = Enclosure::<Length>::parse_bounds_with_catalog(
                    "3 fpitch", "3 fpitch", &catalog,
                )
                .unwrap();
                assert!(travel.in_unit(unit).unwrap().contains(3.0));
                let prefixed = Enclosure::<Length>::parse_bounds_with_catalog(
                    "3 mfpitch",
                    "3 mfpitch",
                    &catalog,
                )
                .unwrap();
                assert!(prefixed.in_unit(unit).unwrap().contains(0.003));
                let approximate =
                    UnitDefinition::scaled("rough", "rough pitch", 0.1, meter).unwrap();
                assert_eq!(
                    travel.in_unit(approximate.unit()),
                    Err(EnclosureError::UnsupportedConversion)
                );
                let approximate_catalog = Catalog::si().with(approximate).unwrap();
                assert!(matches!(
                    Enclosure::<Length>::parse_bounds_with_catalog(
                        "1 rough",
                        "2 rough",
                        &approximate_catalog
                    ),
                    Err(EnclosureError::UnsupportedConversion)
                ));
                let exact = CertifiedUnit::exact_ratio(1, 3, meter).unwrap();
                let third = Enclosure::<Length>::from_readings(1.0, 1.0, exact).unwrap();
                assert!(third.in_unit(exact).unwrap().contains(1.0));
                let uncertain = CertifiedUnit::enclosing_scale(0.09, 0.11, meter).unwrap();
                let readings = Enclosure::<Length>::from_readings(2.0, 3.0, uncertain).unwrap();
                assert!(
                    readings.contains(Length::from_si(0.2))
                        && readings.contains(Length::from_si(0.3))
                );
                assert!(CertifiedUnit::<Length>::enclosing_scale(0.0, 1.0, meter).is_err());
            }
            #[test]
            fn sine_preserves_tiny_negative_angles() {
                for tiny in [$float::MIN_POSITIVE, $float::from_bits(1)] {
                    let angle = Enclosure::<Angle>::point(Angle::from_si(-tiny)).unwrap();
                    let sine = angle.sin();
                    assert_eq!(
                        sine.bounds().unwrap(),
                        (
                            Number::from_inner(-tiny),
                            Number::from_inner((-tiny).next_up())
                        )
                    );
                    assert_eq!(sine, -(-angle).sin());
                    assert_eq!(angle.cos(), (-angle).cos());
                }
            }
            #[test]
            fn angles_have_certified_pi_and_extrema() {
                let right = Enclosure::<Angle>::parse_bounds("90 deg", "90 deg").unwrap();
                assert!(right.sin().contains(Number::from_inner(1.0)));
                assert!(right.cos().contains(Number::from_inner(0.0)));
                let full = Enclosure::<Angle>::parse_bounds("-360 deg", "360 deg").unwrap();
                assert_eq!(
                    full.sin().bounds().unwrap(),
                    (Number::from_inner(-1.0), Number::from_inner(1.0))
                );
                let half = Enclosure::<Angle>::parse_bounds("0 rad", "180 deg").unwrap();
                assert!(half.sin().contains(Number::from_inner(1.0)));
                assert!(half.cos().contains(Number::from_inner(-1.0)));
                let degrees = right.in_unit(degree).unwrap();
                assert!(degrees.contains(90.0));
                assert!(Enclosure::<Angle>::empty().sin().is_empty());
            }
            #[test]
            fn serialization_preserves_sets_and_rejects_ambiguity() {
                for x in [
                    E::empty(),
                    E::entire(),
                    e(-0.0, $float::from_bits(1)),
                    e(-$float::MAX, $float::MAX),
                    e(1.0, $float::INFINITY),
                ] {
                    let text = x.to_string();
                    assert_eq!(text.parse::<E>().unwrap(), x);
                    assert_eq!(format!("{x:.1}"), text);
                    #[cfg(feature = "serde")]
                    {
                        let json = serde_json::to_string(&x).unwrap();
                        assert_eq!(serde_json::from_str::<E>(&json).unwrap(), x);
                    }
                }
                let x = Enclosure::<Length>::parse_bounds("1 cm", "2 cm").unwrap();
                assert!(x.to_string().parse::<Enclosure<Time>>().is_err());
                assert!("[1,2]".parse::<E>().is_err());
                assert!("enclosure/v2;scalar;64;empty".parse::<E>().is_err());
            }
        }
    };
}
precision_tests!(single, f32);
precision_tests!(double, f64);

#[test]
fn parsing_errors_expose_the_underlying_error() {
    use std::error::Error;

    for error in [
        Enclosure::<thaum::f32::Length>::parse_bounds("1 no_such_unit", "2 no_such_unit")
            .unwrap_err(),
        Enclosure::<thaum::f64::Length>::parse_bounds("1 no_such_unit", "2 no_such_unit")
            .unwrap_err(),
    ] {
        let source = error.source().unwrap();
        assert!(source.downcast_ref::<thaum::ParseQuantityError>().is_some());
        assert_eq!(source.to_string(), error.to_string());
        assert!(source.source().is_none());
    }
    assert!(EnclosureError::DivisionByZero.source().is_none());
}
