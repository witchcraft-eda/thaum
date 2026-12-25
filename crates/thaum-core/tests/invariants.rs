//! Comprehensive invariant, wire-roundtrip, DisplayStyle, DynQuantity, SPICE-dialect,
//! and DbuScale verification tests for `thaum-core`.

use thaum_core::f32 as u32f;
use thaum_core::f64 as u64f;
use thaum_core::format::{DisplayStyle, display_with, normalize_ascii_unit_symbol};
use thaum_core::parsing::Dimension;
use thaum_core::parsing::spice::{
    parse_spice, parse_spice_leading, parse_spice_leading_quantity, parse_spice_scalar,
};
use thaum_core::{
    Coordinate, DbuScale, DynQuantity, PrefixedUnit, QuantityKind, Rounding, format_ascii_prefixed,
    format_ascii_prefixed_f32,
};

#[test]
fn f64_and_f32_wire_roundtrip_bit_exact_across_boundaries() {
    let f64_samples = [
        0.0_f64,
        -0.0,
        1e-18,
        9.999999999999999e-16,
        1e-15,
        4.7e-12,
        180e-9,
        24e-6,
        0.001,
        0.1,
        0.3,
        1.0,
        3.3,
        999.9999999999999,
        1000.0,
        2.2e3,
        15.5e6,
        2.4e9,
        1.5e12,
        9.99e14,
        1e15,
        1e-19,
        -55.55e-6,
        f64::MIN_POSITIVE,
        f64::from_bits(1),
        f64::MAX / 4.0,
    ];
    for &raw in &f64_samples {
        for v in [raw.next_down(), raw, raw.next_up()] {
            if !v.is_finite() {
                continue;
            }
            let q = u64f::Voltage::from_si(v);
            let wire = q.format_wire().unwrap();
            let parsed = u64f::Voltage::parse_wire(&wire).unwrap();
            let expected = if v == 0.0 { 0.0 } else { v };
            assert_eq!(
                parsed.into_si().to_bits(),
                expected.to_bits(),
                "f64 wire roundtrip failed for {v:e} -> {wire:?} -> {:e}",
                parsed.into_si()
            );
        }
    }

    let f32_samples = [
        0.0_f32,
        -0.0,
        1e-18,
        1e-15,
        4.7e-12,
        180e-9,
        24e-6,
        0.001,
        0.1,
        0.3,
        1.0,
        3.3,
        999.9999,
        1000.0,
        2.2e3,
        15.5e6,
        2.4e9,
        1.5e12,
        1e15,
        1e-19,
        -55.55e-6,
        f32::MIN_POSITIVE,
    ];
    for &raw in &f32_samples {
        for v in [raw.next_down(), raw, raw.next_up()] {
            if !v.is_finite() {
                continue;
            }
            let q = u32f::Voltage::from_si(v);
            let wire = q.format_wire().unwrap();
            let parsed = u32f::Voltage::parse_wire(&wire).unwrap();
            let expected = if v == 0.0 { 0.0_f32 } else { v };
            assert_eq!(
                parsed.into_si().to_bits(),
                expected.to_bits(),
                "f32 wire roundtrip failed for {v:e} -> {wire:?} -> {:e}",
                parsed.into_si()
            );
            // Verify f32 formatting stays compact (never 17-digit f64 widening noise).
            if v == 0.3_f32 {
                assert_eq!(wire, "300 mV");
            }
        }
    }

    assert!(format_ascii_prefixed(f64::NAN, "V").is_err());
    assert!(format_ascii_prefixed(f64::INFINITY, "V").is_err());
    assert!(format_ascii_prefixed_f32(f32::NAN, "V").is_err());
}

#[test]
fn display_style_notations_decade_promotion_and_non_finite() {
    assert_eq!(
        display_with(1.5e-6, "V", DisplayStyle::ENGINEERING).to_string(),
        "1.50 µV"
    );
    assert_eq!(
        display_with(1.5e-6, "V", DisplayStyle::ASCII).to_string(),
        "1.50 uV"
    );
    assert_eq!(
        display_with(2.2e3, "Ω", DisplayStyle::ASCII).to_string(),
        "2.20 kohm"
    );
    assert_eq!(
        display_with(2.2e6, "Ω", DisplayStyle::SPICE).to_string(),
        "2.2meg"
    );
    assert_eq!(
        display_with(2.2e6, "Ω", DisplayStyle::SPICE_WITH_UNIT).to_string(),
        "2.2megohm"
    );
    assert_eq!(
        display_with(1.5e-6, "V", DisplayStyle::LATEX).to_string(),
        r"1.50\,\mu\mathrm{V}"
    );
    assert_eq!(
        display_with(2.2e3, "Ω", DisplayStyle::LATEX).to_string(),
        r"2.20\,\mathrm{k}\Omega"
    );

    // Rounding across prefix decade boundary (999.999 mV at 2 decimals -> 1.00 V, not 1000.00 mV).
    assert_eq!(
        display_with(0.999_999, "V", DisplayStyle::ENGINEERING.with_precision(2)).to_string(),
        "1.00 V"
    );
    assert_eq!(
        display_with(-0.0, "A", DisplayStyle::ENGINEERING).to_string(),
        "0 A"
    );
    assert_eq!(
        display_with(f64::NAN, "V", DisplayStyle::ENGINEERING).to_string(),
        "—"
    );
    assert_eq!(
        display_with(f64::INFINITY, "V", DisplayStyle::LATEX).to_string(),
        r"\text{—}"
    );

    // ASCII normalization including negative superscripts.
    assert_eq!(normalize_ascii_unit_symbol("V⁻¹"), "V^-1");
    assert_eq!(normalize_ascii_unit_symbol("fF/µm²"), "fF/um^2");
    assert_eq!(normalize_ascii_unit_symbol("nV/√Hz"), "nV/rtHz");
    assert_eq!(normalize_ascii_unit_symbol("24 MΩ"), "24 Mohm");
}

#[test]
fn dyn_quantity_algebra_points_and_spice_parsing() {
    let v = DynQuantity::parse("3.3 V").unwrap();
    let r = DynQuantity::parse("2.2 kΩ").unwrap();
    let i = v.try_div(&r).unwrap();
    assert_eq!(i.dimension(), Dimension::CURRENT);
    let i_typed: u64f::Current = i.try_as().unwrap();
    assert!((i_typed.in_unit(u64f::milliampere) - 1.5).abs() < 1e-12);

    let p = v.try_mul(&i).unwrap();
    assert_eq!(p.dimension(), Dimension::POWER);
    let p_typed: u64f::Power = p.try_as().unwrap();
    assert!((p_typed.in_unit(u64f::milliwatt) - 4.95).abs() < 1e-12);

    // Dimension mismatch rejected on add and extraction.
    assert!(v.try_add(&r).is_err());
    assert!(i.try_as::<u64f::Voltage>().is_err());

    // Affine temperature subtraction produces a temperature difference; addition rejected.
    let t_hot = DynQuantity::parse("85 degC").unwrap();
    let t_cold = DynQuantity::parse("25 degC").unwrap();
    assert!(t_hot.try_add(&t_cold).is_err());
    let dt = t_hot.try_sub(&t_cold).unwrap();
    assert_eq!(dt.kind(), Some(QuantityKind::TemperatureDifference));
    let dt_typed: u64f::TemperatureDifference = dt.try_as().unwrap();
    assert!((dt_typed.in_unit(u64f::delta_kelvin) - 60.0).abs() < 1e-12);

    // Wire roundtrip of DynQuantity.
    let wire = v.to_wire_string().unwrap();
    assert_eq!(DynQuantity::parse(&wire).unwrap().si(), v.si());

    // SPICE parsing into DynQuantity.
    let c_dyn = DynQuantity::parse_spice("4.7pF").unwrap();
    let c_typed: u64f::Capacitance = c_dyn.try_as().unwrap();
    assert!((c_typed.in_unit(u64f::picofarad) - 4.7).abs() < 1e-12);
}

#[test]
fn spice_parser_conventions_and_typed_guards() {
    // SPICE uppercase M suffixes parse as milli while SI display tails (MHz, MΩ, MW) stay Mega.
    assert!((parse_spice_scalar("500MV").unwrap() - 0.5).abs() < 1e-15);
    assert!((parse_spice_scalar("10MA").unwrap() - 10e-3).abs() < 1e-15);
    assert!((parse_spice_scalar("10MHZ").unwrap() - 10e-3).abs() < 1e-15);
    assert!((parse_spice_scalar("15.50 MHz").unwrap() - 15.5e6).abs() < 1e-6);
    assert!((parse_spice_scalar("24.00 MΩ").unwrap() - 24e6).abs() < 1e-6);
    assert!((parse_spice_scalar("2.5 MW").unwrap() - 2.5e6).abs() < 1e-6);
    assert!((parse_spice_scalar("1.2meg").unwrap() - 1.2e6).abs() < 1e-6);
    assert!((parse_spice_scalar("10mil").unwrap() - 254e-6).abs() < 1e-12);
    assert!((parse_spice_scalar("10aF").unwrap() - 10e-18).abs() < 1e-30);
    assert!((parse_spice_scalar("1A").unwrap() - 1.0).abs() < 1e-15);
    assert!((parse_spice_leading("dc 10 mV ac 1").unwrap() - 0.01).abs() < 1e-15);

    assert_eq!(
        parse_spice::<u64f::Resistance>("10kΩ").unwrap(),
        10.0 * u64f::kiloohm
    );
    assert!(parse_spice::<u64f::Resistance>("10pF").is_err());
    assert_eq!(
        parse_spice_leading_quantity::<u64f::Voltage>("DC 1.8V AC 1").unwrap(),
        1.8 * u64f::volt
    );
    assert!(parse_spice_leading_quantity::<u64f::Voltage>("dc 10mA").is_err());
}

#[test]
fn dbu_scale_exact_rounding_and_overflow_guards() {
    use thaum_core::{Quantity, kinds};

    // 1 DBU = 1 nm (typical GDSII database unit).
    let scale = DbuScale::new(1.0 * u64f::nanometer).unwrap();
    let dbu = |n: i64| Quantity::<kinds::Length, i64>::from_raw(n);
    let q = scale.to_quantity(dbu(1_250));
    assert!((q.in_unit(u64f::micrometer) - 1.25).abs() < 1e-15);

    assert_eq!(
        scale
            .try_from_quantity(1.25 * u64f::micrometer, Rounding::Nearest)
            .unwrap(),
        dbu(1_250)
    );
    assert_eq!(
        scale
            .try_from_quantity(1.6 * u64f::nanometer, Rounding::Floor)
            .unwrap(),
        dbu(1)
    );
    assert_eq!(
        scale
            .try_from_quantity(1.2 * u64f::nanometer, Rounding::Ceil)
            .unwrap(),
        dbu(2)
    );
    assert_eq!(
        scale
            .try_from_quantity(-1.6 * u64f::nanometer, Rounding::TowardZero)
            .unwrap(),
        dbu(-1)
    );
    assert_eq!(
        scale
            .try_from_quantity(-1.6 * u64f::nanometer, Rounding::Floor)
            .unwrap(),
        dbu(-2)
    );

    // Non-finite and i64-overflowing lengths must fail cleanly.
    assert!(
        scale
            .try_from_quantity(u64f::Length::from_si(f64::NAN), Rounding::Nearest)
            .is_err()
    );
    assert!(
        scale
            .try_from_quantity(1e30 * u64f::meter, Rounding::Nearest)
            .is_err()
    );
}
