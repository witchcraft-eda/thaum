//! Integration tests for `SpiceDialect`, hardened `DynQuantity`, and engineering unit packs.

use core::mem::size_of;

use thaum_core::f64::*;
use thaum_core::packs::{aerospace, cgs, chemistry, information, optics_semiconductor};

fn assert_rel_close(actual: f64, expected: f64, rel_tol: f64) {
    let scale = actual.abs().max(expected.abs()).max(1e-30);
    assert!(
        (actual - expected).abs() <= rel_tol * scale,
        "expected {expected}, got {actual} (rel diff = {})",
        (actual - expected).abs() / scale
    );
}

#[cfg(feature = "alloc")]
mod spice_dialect_tests {
    use thaum_core::f32 as f32q;
    use thaum_core::f64::*;
    use thaum_core::parsing::spice::{
        SpiceCaseMode, SpiceDialect, SpiceUnitTail, parse_spice, parse_spice_leading_quantity,
        parse_spice_scalar,
    };
    use thaum_core::{ParseQuantityError, PrefixedUnit};

    #[test]
    fn strict_vs_hybrid_milli_and_mega_rules() {
        let strict = SpiceDialect::strict();
        let hybrid = SpiceDialect::hybrid();

        assert_eq!(strict.mode(), SpiceCaseMode::StrictSpice);
        assert_eq!(hybrid.mode(), SpiceCaseMode::SiRoundTrip);
        assert_eq!(SpiceDialect::default(), hybrid);

        // Classic SPICE `m`/`M` vs `meg`/`MEG` rules agree in both dialects for bare suffixes.
        assert_eq!(strict.parse_scalar("1m"), Some(1e-3));
        assert_eq!(strict.parse_scalar("1M"), Some(1e-3));
        assert_eq!(hybrid.parse_scalar("1m"), Some(1e-3));
        assert_eq!(hybrid.parse_scalar("1M"), Some(1e-3));
        assert_eq!(strict.parse_scalar("1meg"), Some(1e6));
        assert_eq!(strict.parse_scalar("1MEG"), Some(1e6));
        assert_eq!(hybrid.parse_scalar("1meg"), Some(1e6));
        assert_eq!(hybrid.parse_scalar("1MEG"), Some(1e6));

        // Explicit `meg` with unit tails is mega in both dialects.
        assert_eq!(
            strict.parse_scalar_with_tail("1.5megHz"),
            Some((1.5e6, Some(SpiceUnitTail::Frequency)))
        );
        assert_eq!(
            hybrid.parse_scalar_with_tail("1.5megHz"),
            Some((1.5e6, Some(SpiceUnitTail::Frequency)))
        );
        assert_eq!(
            strict.parse_scalar_with_tail("2.2megOhm"),
            Some((2.2e6, Some(SpiceUnitTail::Resistance)))
        );
        assert_eq!(
            hybrid.parse_scalar_with_tail("2.2megOhm"),
            Some((2.2e6, Some(SpiceUnitTail::Resistance)))
        );

        // `MHz`, `Mohm`, `MΩ`, and `MW` diverge explicitly between strict SPICE and hybrid SI round-trip.
        assert_eq!(strict.parse_scalar("1Mohm"), Some(1e-3));
        assert_eq!(strict.parse_scalar("1MHz"), Some(1e-3));
        assert_eq!(strict.parse_scalar("15.50 MHz"), Some(15.5e-3));
        assert_eq!(strict.parse_scalar("24 MΩ"), Some(24e-3));
        assert_eq!(strict.parse_scalar("2MW"), Some(2e-3));

        assert_eq!(hybrid.parse_scalar("1Mohm"), Some(1e6));
        assert_eq!(hybrid.parse_scalar("1MHz"), Some(1e6));
        assert_eq!(hybrid.parse_scalar("15.50 MHz"), Some(15.5e6));
        assert_eq!(hybrid.parse_scalar("24 MΩ"), Some(24e6));
        assert_eq!(hybrid.parse_scalar("2MW"), Some(2e6));

        // SPICE uppercase suffixes with non-SI-mega tails stay milli in both dialects.
        assert_eq!(strict.parse_scalar("500MV"), Some(0.5));
        assert_eq!(hybrid.parse_scalar("500MV"), Some(0.5));
        assert_eq!(strict.parse_scalar("10MHZ"), Some(10e-3));
        assert_eq!(hybrid.parse_scalar("10MHZ"), Some(10e-3));

        // Engineering suffixes (`mil`, `pF`, `uH`, `µH`, `aF`, `A`).
        assert_eq!(
            strict.parse_scalar_with_tail("10mil"),
            Some((254e-6, Some(SpiceUnitTail::Length)))
        );
        assert_eq!(
            strict.parse_scalar_with_tail("4.7pF"),
            Some((4.7 / 1e12, Some(SpiceUnitTail::Capacitance)))
        );
        assert_eq!(
            strict.parse_scalar_with_tail("100uH"),
            Some((100e-6, Some(SpiceUnitTail::Inductance)))
        );
        assert_eq!(
            hybrid.parse_scalar_with_tail("100µH"),
            Some((100e-6, Some(SpiceUnitTail::Inductance)))
        );
        assert_eq!(
            strict.parse_scalar_with_tail("25aF"),
            Some((25e-18, Some(SpiceUnitTail::Capacitance)))
        );
        assert_eq!(
            strict.parse_scalar_with_tail("2A"),
            Some((2.0, Some(SpiceUnitTail::Current)))
        );
    }

    #[test]
    fn parse_quantity_accepts_matching_tails_and_rejects_mismatches() {
        let strict = SpiceDialect::strict();
        let hybrid = SpiceDialect::hybrid();

        let cap: Capacitance = strict.parse_quantity("4.7pF").unwrap();
        let ind: Inductance = strict.parse_quantity("100uH").unwrap();
        let len: Length = strict.parse_quantity("10mil").unwrap();
        let freq_strict: Frequency = strict.parse_quantity("15.5 MHz").unwrap();
        let freq_hybrid: Frequency = hybrid.parse_quantity("15.5 MHz").unwrap();
        let res_strict: Resistance = strict.parse_quantity("24 MΩ").unwrap();
        let res_hybrid: Resistance = hybrid.parse_quantity("24 MΩ").unwrap();

        assert_eq!(cap, 4.7 * picofarad);
        assert_eq!(ind, 100.0 * microhenry);
        assert!((len.in_unit(micrometer) - 254.0).abs() < 1e-12);
        assert_eq!(freq_strict, 15.5 * millihertz);
        assert_eq!(freq_hybrid, 15.5 * megahertz);
        assert_eq!(res_strict, 24.0 * milliohm);
        assert_eq!(res_hybrid, 24.0 * megaohm);

        let mismatch = strict.parse_quantity::<Resistance>("4.7pF");
        assert!(matches!(
            mismatch,
            Err(ParseQuantityError::DimensionMismatch { .. })
        ));

        let f32_overflow = strict.parse_quantity::<f32q::Length>("1e100");
        let f32_underflow = strict.parse_quantity::<f32q::Length>("1e-100");
        assert!(f32_overflow.is_err());
        assert!(f32_underflow.is_err());
    }

    #[test]
    fn format_scalar_never_emits_ambiguous_m_and_round_trips_both_dialects() {
        let strict = SpiceDialect::strict();
        let hybrid = SpiceDialect::hybrid();

        assert_eq!(strict.format_scalar(0.0), "0");
        assert_eq!(strict.format_scalar(-0.0), "0");
        assert_eq!(strict.format_scalar(1e-15), "1f");
        assert_eq!(strict.format_scalar(4.7 / 1e12), "4.7p");
        assert_eq!(strict.format_scalar(2.5e-9), "2.5n");
        assert_eq!(strict.format_scalar(100e-6), "100u");
        assert_eq!(strict.format_scalar(1e-3), "1m");
        assert_eq!(strict.format_scalar(42.5), "42.5");
        assert_eq!(strict.format_scalar(10e3), "10k");
        assert_eq!(strict.format_scalar(1e6), "1meg");
        assert_eq!(strict.format_scalar(1.5e6), "1.5meg");
        assert_eq!(strict.format_scalar(2.4e9), "2.4g");
        assert_eq!(strict.format_scalar(1.2e12), "1.2t");

        let samples = [
            0.0,
            -0.0,
            1e-20,
            1e-18,
            3.3e-15,
            4.7e-12,
            -2.5e-9,
            100e-6,
            1e-3,
            1.234_567_89,
            10e3,
            1e6,
            1.5e6,
            -24e6,
            2.4e9,
            1.2e12,
            3.5e18,
        ];

        for value in samples {
            let formatted = strict.format_scalar(value);
            assert!(
                !formatted.contains('M'),
                "SPICE scalar formatting must never emit ambiguous 'M': {formatted}"
            );

            let expected = if value == 0.0 { 0.0 } else { value };
            assert_eq!(
                strict.parse_scalar(&formatted).map(f64::to_bits),
                Some(expected.to_bits()),
                "strict round-trip failed for {value} -> '{formatted}'"
            );
            assert_eq!(
                hybrid.parse_scalar(&formatted).map(f64::to_bits),
                Some(expected.to_bits()),
                "hybrid round-trip failed for {value} -> '{formatted}'"
            );
        }
    }

    #[test]
    fn format_quantity_round_trips_cleanly_under_both_dialects() {
        fn check_round_trip<Q: PrefixedUnit + PartialEq + core::fmt::Debug>(
            dialect: SpiceDialect,
            other: SpiceDialect,
            q: Q,
            expected_text: Option<&str>,
        ) {
            let text = dialect.format_quantity(q);
            assert!(
                !text.contains('M'),
                "SPICE quantity formatting must never emit ambiguous 'M': {text}"
            );

            if let Some(expected) = expected_text {
                assert_eq!(text, expected);
            }

            let parsed_same: Q = dialect.parse_quantity(&text).unwrap();
            let parsed_other: Q = other.parse_quantity(&text).unwrap();

            assert_eq!(parsed_same.to_si_f64().to_bits(), q.to_si_f64().to_bits());
            assert_eq!(parsed_other.to_si_f64().to_bits(), q.to_si_f64().to_bits());
        }

        let strict = SpiceDialect::strict();
        let hybrid = SpiceDialect::hybrid();

        check_round_trip(strict, hybrid, 10e3 * ohm, Some("10kohm"));
        check_round_trip(strict, hybrid, 1e6 * ohm, Some("1megohm"));
        check_round_trip(strict, hybrid, 4.7 * picofarad, Some("4.7pF"));
        check_round_trip(strict, hybrid, 500.0 * attofarad, Some("500aF"));
        check_round_trip(strict, hybrid, 1.0 * farad, Some("1"));
        check_round_trip(strict, hybrid, 1.5 * megahertz, Some("1.5megHz"));
        check_round_trip(strict, hybrid, 100.0 * microhenry, Some("100uH"));
        check_round_trip(strict, hybrid, 3.3 * volt, Some("3.3V"));
        check_round_trip(strict, hybrid, 12.5 * milliampere, Some("12.5mA"));
        check_round_trip(strict, hybrid, 25.0 * micrometer, Some("25um"));
        check_round_trip(strict, hybrid, 1.5 * meter, Some("1.5"));
        check_round_trip(strict, hybrid, 1e-20 * farad, None);
        check_round_trip(strict, hybrid, 1e-20 * volt, None);
        check_round_trip(strict, hybrid, 1e20 * ohm, None);
        check_round_trip(strict, hybrid, 250.0 * joule, Some("250"));
    }

    #[test]
    fn leading_parsers_and_legacy_free_functions_work() {
        let strict = SpiceDialect::strict();
        let hybrid = SpiceDialect::hybrid();

        let f_strict: Frequency = strict.parse_leading_quantity("dc 10 MHz ac 1").unwrap();
        let f_hybrid: Frequency = hybrid.parse_leading_quantity("dc 10 MHz ac 1").unwrap();
        let r_both: Resistance = strict.parse_leading_quantity("dc 2.5megOhm ac 1").unwrap();

        assert_eq!(f_strict, 10.0 * millihertz);
        assert_eq!(f_hybrid, 10.0 * megahertz);
        assert_eq!(r_both, 2.5 * megaohm);

        assert_eq!(parse_spice_scalar("15.50 MHz"), Some(15.5e6));
        assert_eq!(parse_spice::<Resistance>("24 MΩ").unwrap(), 24.0 * megaohm);
        assert_eq!(
            parse_spice_leading_quantity::<Voltage>("dc 3.3V ac 1").unwrap(),
            3.3 * volt
        );
    }

    #[test]
    fn unicode_whitespace_vertical_tab_and_asymmetric_quote_trimming() {
        let hybrid = SpiceDialect::hybrid();

        // Leading ASCII whitespace + Unicode whitespace before quotes.
        assert_eq!(hybrid.parse_scalar(" \u{00A0}'10k' "), Some(10_000.0));
        assert_eq!(
            hybrid.parse_scalar(" \u{2003}\"24 MΩ\"\u{00A0} "),
            Some(24e6)
        );
        assert_eq!(
            hybrid.parse_scalar(" '\u{00A0}4.7 pF\u{00A0}' "),
            Some(4.7 / 1e12)
        );
        // Vertical tab (0x0B) is Unicode whitespace even though u8::is_ascii_whitespace omits it.
        assert_eq!(hybrid.parse_scalar("\x0b'10k'\x0b"), Some(10_000.0));
        assert_eq!(hybrid.parse_leading("\x0bdc\x0b3.3V\x0bac 1"), Some(3.3));
        // Trailing-only and leading-only quotes in both scalar and leading parsers.
        assert_eq!(hybrid.parse_scalar("10k'"), Some(10_000.0));
        assert_eq!(hybrid.parse_leading("10k'"), Some(10_000.0));
        assert_eq!(hybrid.parse_leading("dc 10k'"), Some(10_000.0));
        assert_eq!(hybrid.parse_leading(" \u{00A0}'10k' "), Some(10_000.0));
        assert_eq!(
            hybrid.parse_leading_with_tail("dc \u{00A0}'10 mV' "),
            Some((0.01, Some(SpiceUnitTail::Voltage)))
        );
        // Trailing quoted directive after a valid leading scalar must still parse the leading scalar.
        assert_eq!(hybrid.parse_leading("10k 'ac'"), Some(10_000.0));
    }
}

#[cfg(feature = "alloc")]
mod dyn_quantity_tests {
    use thaum_core::f32 as f32q;
    use thaum_core::f64::*;
    use thaum_core::parsing::Dimension;
    use thaum_core::parsing::spice::SpiceDialect;
    use thaum_core::{DynQuantity, ParseQuantityError, QuantityKind};

    #[test]
    fn from_and_try_from_linear_quantities_f64_and_f32() {
        let v64 = 3.3 * volt;
        let dyn_v = DynQuantity::from(v64);
        let back_ref = Voltage::try_from(&dyn_v).unwrap();
        let back_f32_ref = f32q::Voltage::try_from(&dyn_v).unwrap();
        let back_owned = Voltage::try_from(dyn_v).unwrap();

        assert_eq!(back_ref, v64);
        assert_eq!(back_owned, v64);
        assert!((back_f32_ref.in_unit(f32q::volt) - 3.3_f32).abs() < 1e-6);

        let r32 = 4.7_f32 * f32q::kiloohm;
        let dyn_r = DynQuantity::from(r32);
        let r32_ref = f32q::Resistance::try_from(&dyn_r).unwrap();
        let r64_owned = Resistance::try_from(dyn_r).unwrap();

        assert_eq!(r32_ref, r32);
        assert!((r64_owned.in_unit(kiloohm) - 4.7).abs() < 1e-5);
    }

    #[test]
    fn from_and_try_from_point_quantities_f64_and_f32() {
        let temp64 = celsius.at(25.0);
        let dyn_t = DynQuantity::from(temp64);
        let temp64_ref = Temperature::try_from(&dyn_t).unwrap();
        let temp32_ref = f32q::Temperature::try_from(&dyn_t).unwrap();
        let temp64_owned = Temperature::try_from(dyn_t).unwrap();

        assert_eq!(temp64_ref, temp64);
        assert_eq!(temp64_owned, temp64);
        assert!((temp32_ref.in_unit(f32q::celsius) - 25.0_f32).abs() < 1e-4);

        let temp32 = f32q::celsius.at(100.0_f32);
        let dyn_t32 = DynQuantity::from(temp32);
        assert_eq!(f32q::Temperature::try_from(dyn_t32).unwrap(), temp32);

        let abs64 = (101_325.0 * pascal).absolute().unwrap();
        let dyn_abs = DynQuantity::from(abs64);
        assert_eq!(AbsolutePressure::try_from(&dyn_abs).unwrap(), abs64);
        assert!(
            (f32q::AbsolutePressure::try_from(&dyn_abs)
                .unwrap()
                .in_unit(f32q::pascal)
                - 101_325.0_f32)
                .abs()
                < 1e-1
        );
        assert_eq!(AbsolutePressure::try_from(dyn_abs).unwrap(), abs64);

        let abs32 = (2.0_f32 * f32q::bar).absolute().unwrap();
        let dyn_abs32 = DynQuantity::from(abs32);
        assert_eq!(f32q::AbsolutePressure::try_from(dyn_abs32).unwrap(), abs32);

        let gauge64 = (-15.0 * kilopascal).gauge().unwrap();
        let dyn_gauge = DynQuantity::from(gauge64);
        assert_eq!(GaugePressure::try_from(&dyn_gauge).unwrap(), gauge64);
        assert!(
            (f32q::GaugePressure::try_from(&dyn_gauge)
                .unwrap()
                .in_unit(f32q::kilopascal)
                + 15.0_f32)
                .abs()
                < 1e-4
        );
        assert_eq!(GaugePressure::try_from(dyn_gauge).unwrap(), gauge64);

        let gauge32 = (30.0_f32 * f32q::kilopascal).gauge().unwrap();
        let dyn_gauge32 = DynQuantity::from(gauge32);
        assert_eq!(f32q::GaugePressure::try_from(dyn_gauge32).unwrap(), gauge32);
    }

    #[test]
    fn rejects_dimensional_nominal_kind_and_point_mismatches() {
        // Dimensional mismatch.
        let dyn_len = DynQuantity::from(5.0 * meter);
        assert!(matches!(
            Time::try_from(&dyn_len),
            Err(ParseQuantityError::DimensionMismatch { .. })
        ));

        // Nominal-kind mismatches with identical dimensions.
        let dyn_gy = DynQuantity::from(1.0 * gray);
        let dyn_sv = DynQuantity::from(1.0 * sievert);
        assert!(matches!(
            EquivalentDose::try_from(&dyn_gy),
            Err(ParseQuantityError::KindMismatch { .. })
        ));
        assert!(matches!(
            AbsorbedDose::try_from(&dyn_sv),
            Err(ParseQuantityError::KindMismatch { .. })
        ));

        let dyn_hz = DynQuantity::from(60.0 * hertz);
        let dyn_bq = DynQuantity::from(60.0 * becquerel);
        assert!(matches!(
            Activity::try_from(&dyn_hz),
            Err(ParseQuantityError::KindMismatch { .. })
        ));
        assert!(matches!(
            Frequency::try_from(&dyn_bq),
            Err(ParseQuantityError::KindMismatch { .. })
        ));

        let dyn_j = DynQuantity::from(10.0 * joule);
        let dyn_nm = DynQuantity::from(10.0 * newton_meter);
        assert!(matches!(
            Torque::try_from(&dyn_j),
            Err(ParseQuantityError::KindMismatch { .. })
        ));
        assert!(matches!(
            Energy::try_from(&dyn_nm),
            Err(ParseQuantityError::KindMismatch { .. })
        ));

        // Point-vs-linear and pressure-reference mismatches.
        let dyn_temp = DynQuantity::from(celsius.at(20.0));
        let dyn_dt = DynQuantity::from(20.0 * delta_kelvin);
        assert!(matches!(
            TemperatureDifference::try_from(&dyn_temp),
            Err(ParseQuantityError::KindMismatch { .. })
        ));
        assert!(matches!(
            Temperature::try_from(&dyn_dt),
            Err(ParseQuantityError::KindMismatch { .. })
        ));

        let dyn_abs = DynQuantity::from((100.0 * kilopascal).absolute().unwrap());
        let dyn_gauge = DynQuantity::from((100.0 * kilopascal).gauge().unwrap());
        let dyn_p = DynQuantity::from(100.0 * kilopascal);
        assert!(Pressure::try_from(&dyn_abs).is_err());
        assert!(GaugePressure::try_from(&dyn_abs).is_err());
        assert!(AbsolutePressure::try_from(&dyn_gauge).is_err());
        assert!(Pressure::try_from(&dyn_gauge).is_err());
        assert!(AbsolutePressure::try_from(&dyn_p).is_err());
        assert!(GaugePressure::try_from(&dyn_p).is_err());

        // Negative absolute pressure fails AbsolutePressure validation.
        let neg_abs = DynQuantity::from_kind(-10.0, QuantityKind::AbsolutePressure);
        assert!(AbsolutePressure::try_from(&neg_abs).is_err());
    }

    #[test]
    fn rejects_f32_overflow_and_underflow() {
        let huge_len = DynQuantity::from(1e100 * meter);
        let tiny_len = DynQuantity::from(1e-100 * meter);
        let zero_len = DynQuantity::from(0.0 * meter);

        assert!(f32q::Length::try_from(&huge_len).is_err());
        assert!(f32q::Length::try_from(&tiny_len).is_err());
        assert_eq!(
            f32q::Length::try_from(&zero_len).unwrap(),
            0.0_f32 * f32q::meter
        );

        let huge_t = DynQuantity::from(Temperature::from_kelvin(1e100));
        let tiny_t = DynQuantity::from(Temperature::from_kelvin(1e-100));
        assert!(f32q::Temperature::try_from(&huge_t).is_err());
        assert!(f32q::Temperature::try_from(&tiny_t).is_err());

        let huge_abs = DynQuantity::from((1e100 * pascal).absolute().unwrap());
        let tiny_abs = DynQuantity::from((1e-100 * pascal).absolute().unwrap());
        assert!(f32q::AbsolutePressure::try_from(&huge_abs).is_err());
        assert!(f32q::AbsolutePressure::try_from(&tiny_abs).is_err());

        let huge_gauge = DynQuantity::from((1e100 * pascal).gauge().unwrap());
        let tiny_gauge = DynQuantity::from((1e-100 * pascal).gauge().unwrap());
        assert!(f32q::GaugePressure::try_from(&huge_gauge).is_err());
        assert!(f32q::GaugePressure::try_from(&tiny_gauge).is_err());
    }

    #[test]
    fn parse_spice_with_respects_dialect() {
        let f_strict = DynQuantity::parse_spice_with(SpiceDialect::strict(), "15.5 MHz").unwrap();
        let f_hybrid = DynQuantity::parse_spice_with(SpiceDialect::hybrid(), "15.5 MHz").unwrap();
        let r_strict = DynQuantity::parse_spice_with(SpiceDialect::strict(), "24 MΩ").unwrap();
        let r_hybrid = DynQuantity::parse_spice_with(SpiceDialect::hybrid(), "24 MΩ").unwrap();
        let t_strict = DynQuantity::parse_spice_with(SpiceDialect::strict(), "25°C").unwrap();

        assert_eq!(Frequency::try_from(f_strict).unwrap(), 15.5 * millihertz);
        assert_eq!(Frequency::try_from(f_hybrid).unwrap(), 15.5 * megahertz);
        assert_eq!(Resistance::try_from(r_strict).unwrap(), 24.0 * milliohm);
        assert_eq!(Resistance::try_from(r_hybrid).unwrap(), 24.0 * megaohm);
        assert_eq!(Temperature::try_from(t_strict).unwrap(), celsius.at(25.0));
    }

    #[test]
    fn try_powi_sqrt_and_recip_algebra_and_guards() {
        let len = DynQuantity::from(3.0 * meter);
        let area = len.try_powi(2).unwrap();
        let volume = len.try_powi(3).unwrap();
        let unity = len.try_powi(0).unwrap();

        assert_eq!(Area::try_from(&area).unwrap(), 9.0 * square_meter);
        assert_eq!(Volume::try_from(&volume).unwrap(), 27.0 * cubic_meter);
        assert_eq!(unity.dimension(), Dimension::DIMENSIONLESS);
        assert_eq!(unity.si(), 1.0);

        let root_len = area.try_sqrt().unwrap();
        assert_eq!(Length::try_from(root_len).unwrap(), 3.0 * meter);

        let zero_area = DynQuantity::from(0.0 * square_meter);
        assert_eq!(
            Length::try_from(zero_area.try_sqrt().unwrap()).unwrap(),
            0.0 * meter
        );

        // Exponent 1 preserves nominal kind.
        let dose = DynQuantity::from(2.0 * gray).try_powi(1).unwrap();
        assert_eq!(AbsorbedDose::try_from(&dose).unwrap(), 2.0 * gray);
        assert!(EquivalentDose::try_from(&dose).is_err());

        // Reciprocals invert dimensions and values.
        let period = DynQuantity::from(0.5 * second);
        let freq = period.try_recip().unwrap();
        assert_eq!(Frequency::try_from(freq).unwrap(), 2.0 * hertz);

        let res = DynQuantity::from(100.0 * ohm);
        let cond = res.try_recip().unwrap();
        assert_eq!(
            ElectricalConductance::try_from(cond).unwrap(),
            0.01 * siemens
        );

        // Error guards: odd exponents, negative/non-finite sqrt, zero recip/neg-pow, overflow, points.
        assert!(len.try_sqrt().is_err());
        assert!(volume.try_sqrt().is_err());
        assert!(DynQuantity::from(-9.0 * square_meter).try_sqrt().is_err());
        assert!(
            DynQuantity::from(f64::NAN * square_meter)
                .try_sqrt()
                .is_err()
        );
        assert!(DynQuantity::from(0.0 * ohm).try_recip().is_err());
        assert!(DynQuantity::from(0.0 * second).try_powi(-1).is_err());
        assert!(DynQuantity::from(1e200 * meter).try_powi(2).is_err());
        assert!(DynQuantity::from(f64::NAN * meter).try_powi(0).is_err());

        let point = DynQuantity::from(celsius.at(25.0));
        assert!(point.try_powi(2).is_err());
        assert!(point.try_sqrt().is_err());
        assert!(point.try_recip().is_err());
    }
}

#[test]
fn aerospace_pack_conversions() {
    let span = 12.0 * aerospace::inch;
    let altitude = 10_000.0 * aerospace::foot;
    let stress = 2.5 * aerospace::ksi;
    let airspeed = 100.0 * aerospace::knot;
    let distance = 100.0 * aerospace::nautical_mile;
    let climb = 6_000.0 * aerospace::feet_per_minute;
    let heat = 1.0 * aerospace::btu;
    let thrust = 1.0 * aerospace::pound_force;
    let power = 1.0 * aerospace::horsepower;
    let atm = 1.0 * aerospace::standard_atmosphere;

    assert_rel_close(span.in_unit(aerospace::foot), 1.0, 1e-15);
    assert_rel_close(altitude.in_unit(meter), 3_048.0, 1e-15);
    assert_rel_close(stress.in_unit(aerospace::psi), 2_500.0, 1e-15);
    assert_rel_close((distance / hour).in_unit(aerospace::knot), 100.0, 1e-15);
    assert_rel_close(
        airspeed.in_unit(meter_per_second),
        185_200.0 / 3_600.0,
        1e-15,
    );
    assert_rel_close(climb.in_unit(aerospace::foot / second), 100.0, 1e-15);
    assert_rel_close(heat.in_unit(joule), 1_055.055_852_62, 1e-15);
    assert_rel_close(thrust.in_unit(newton), 4.448_221_615_260_5, 1e-15);
    assert_rel_close(power.in_unit(watt), 745.699_871_582_270_2, 1e-15);
    assert_eq!(atm.in_unit(pascal), 101_325.0);
}

#[test]
fn optics_semiconductor_pack_conversions() {
    let bandgap = 1.12 * optics_semiconductor::electronvolt;
    let wavelength = 5_500.0 * optics_semiconductor::angstrom;
    let trace_width = 10.0 * optics_semiconductor::mil;
    let doping = 1e16 * optics_semiconductor::per_cubic_centimeter;
    let brightness = 450.0 * optics_semiconductor::nit;
    let efficacy = 120.0 * optics_semiconductor::lumen_per_watt;
    let rho = 10.0 * optics_semiconductor::ohm_centimeter;
    let mu_n = 1_400.0 * optics_semiconductor::cm2_per_volt_second;

    assert_rel_close(bandgap.in_unit(joule), 1.12 * 1.602_176_634e-19, 1e-15);
    assert_rel_close(wavelength.in_unit(nanometer), 550.0, 1e-15);
    assert_rel_close(trace_width.in_unit(micrometer), 254.0, 1e-15);
    assert_rel_close(doping.in_unit(reciprocal_cubic_meter), 1e22, 1e-15);
    assert_eq!(
        brightness.in_unit(optics_semiconductor::candela_per_square_meter),
        450.0
    );
    assert_eq!(efficacy.in_unit(lumen / watt), 120.0);
    assert_rel_close(rho.in_unit(ohm_meter), 0.1, 1e-15);
    assert_rel_close(mu_n.in_unit(square_meter_per_volt_second), 0.14, 1e-15);
}

#[test]
fn cgs_mechanical_and_gaussian_magnetic_units() {
    let force = 1e5 * cgs::dyne;
    let energy = 1e7 * cgs::erg;
    let pressure = 10.0 * cgs::barye;
    let mu = 10.0 * cgs::poise;
    let nu = 1e4 * cgs::stokes;
    let b_field = 1e4 * cgs::gauss;
    let flux = 1e8 * cgs::maxwell;
    let h_field = (4.0 * core::f64::consts::PI) * cgs::oersted;

    assert_eq!(force.in_unit(newton), 1.0);
    assert_eq!(energy.in_unit(joule), 1.0);
    assert_eq!(pressure.in_unit(pascal), 1.0);
    assert_eq!(mu.in_unit(pascal_second), 1.0);
    assert_eq!(nu.in_unit(square_meter_per_second_kinematic), 1.0);
    assert_eq!(b_field.in_unit(tesla), 1.0);
    assert_eq!(flux.in_unit(weber), 1.0);
    assert_rel_close(h_field.in_unit(ampere_per_meter), 1_000.0, 1e-15);

    // Cross-unit CGS consistency: 1 G * 1 cm² == 1 Mx.
    let area = 1.0 * square_centimeter;
    let phi: MagneticFlux = (1.0 * cgs::gauss) * area;
    assert_rel_close(phi.in_unit(cgs::maxwell), 1.0, 1e-15);
}

#[test]
fn cgs_esu_and_emu_exact_c_identities() {
    let c_si = 299_792_458.0_f64;
    let c_cm = 100.0 * c_si;

    // Exact SI-2019 speed-of-light identities for ESU.
    assert_eq!(cgs::coulomb_to_statcoulomb(1.0 * coulomb), 10.0 * c_si);
    assert_eq!(cgs::statvolt_to_volt(1.0).in_unit(volt), c_si / 1e6);
    assert_rel_close(
        cgs::statcoulomb_to_coulomb(1.0).in_unit(coulomb),
        1.0 / (10.0 * c_si),
        1e-15,
    );
    assert_rel_close(
        cgs::statohm_to_ohm(1.0).in_unit(ohm),
        c_si * c_si / 1e5,
        1e-15,
    );
    assert_rel_close(
        cgs::statfarad_to_farad(1.0).in_unit(farad),
        1e5 / (c_si * c_si),
        1e-15,
    );

    // Exact ESU circuit laws: RC = 1 s, Q/V = C, V/R = Q/t.
    let rc_time: Time = cgs::statohm_to_ohm(1.0) * cgs::statfarad_to_farad(1.0);
    let q_over_v: Capacitance = cgs::statcoulomb_to_coulomb(1.0) / cgs::statvolt_to_volt(1.0);
    let v_over_r: Current = cgs::statvolt_to_volt(1.0) / cgs::statohm_to_ohm(1.0);
    let q_over_t: Current = cgs::statcoulomb_to_coulomb(1.0) / (1.0 * second);

    assert_rel_close(rc_time.in_unit(second), 1.0, 1e-15);
    assert_rel_close(
        q_over_v.in_unit(farad),
        cgs::statfarad_to_farad(1.0).in_unit(farad),
        1e-15,
    );
    assert_rel_close(v_over_r.in_unit(ampere), q_over_t.in_unit(ampere), 1e-15);

    // Exact EMU powers of ten and circuit laws.
    assert_eq!(cgs::abcoulomb_to_coulomb(1.0), 10.0 * coulomb);
    assert_eq!(cgs::abampere_to_ampere(1.0), 10.0 * ampere);
    assert_eq!(cgs::abvolt_to_volt(1.0), 1e-8 * volt);
    assert_eq!(cgs::abohm_to_ohm(1.0), 1e-9 * ohm);

    let emu_current: Current = cgs::abvolt_to_volt(1.0) / cgs::abohm_to_ohm(1.0);
    let emu_charge: Charge = cgs::abampere_to_ampere(1.0) * (1.0 * second);
    assert_rel_close(emu_current.in_unit(ampere), 10.0, 1e-15);
    assert_eq!(emu_charge, cgs::abcoulomb_to_coulomb(1.0));

    // ESU <-> EMU ratios equal powers of c in cm/s.
    assert_rel_close(
        cgs::coulomb_to_statcoulomb(cgs::abcoulomb_to_coulomb(1.0)),
        c_cm,
        1e-15,
    );
    assert_rel_close(cgs::volt_to_abvolt(cgs::statvolt_to_volt(1.0)), c_cm, 1e-15);
    assert_rel_close(
        cgs::ohm_to_abohm(cgs::statohm_to_ohm(1.0)),
        c_cm * c_cm,
        1e-15,
    );

    // Round-trip all 8 pairs.
    assert_rel_close(
        cgs::coulomb_to_statcoulomb(cgs::statcoulomb_to_coulomb(3.5)),
        3.5,
        1e-15,
    );
    assert_rel_close(
        cgs::volt_to_statvolt(cgs::statvolt_to_volt(2.25)),
        2.25,
        1e-15,
    );
    assert_rel_close(cgs::ohm_to_statohm(cgs::statohm_to_ohm(1.75)), 1.75, 1e-15);
    assert_rel_close(
        cgs::farad_to_statfarad(cgs::statfarad_to_farad(4.2)),
        4.2,
        1e-15,
    );
    assert_eq!(
        cgs::coulomb_to_abcoulomb(cgs::abcoulomb_to_coulomb(7.0)),
        7.0
    );
    assert_eq!(cgs::ampere_to_abampere(cgs::abampere_to_ampere(6.0)), 6.0);
    assert_eq!(cgs::volt_to_abvolt(cgs::abvolt_to_volt(5.0)), 5.0);
    assert_eq!(cgs::ohm_to_abohm(cgs::abohm_to_ohm(9.0)), 9.0);
}

#[test]
fn chemistry_pack_conversions() {
    let conc_m = 1.0 * chemistry::molar;
    let conc_mm = 1_000.0 * chemistry::millimolar;
    let conc_um = 1_000_000.0 * chemistry::micromolar;
    let protein_mass = 66.5 * chemistry::kilodalton;
    let water_molar_mass = 18.015 * chemistry::gram_per_mole;
    let bond_energy = 100.0 * chemistry::kilocalorie_per_mole;
    let pct = 1.0 * chemistry::percent;
    let ppm_val = 10_000.0 * chemistry::ppm;
    let ppb_val = 10_000_000.0 * chemistry::ppb;

    assert_eq!(conc_m, 1.0 * mole / liter);
    assert_eq!(conc_m.in_unit(mole_per_cubic_meter), 1_000.0);
    assert_eq!(conc_mm, conc_m);
    assert_eq!(conc_um, conc_m);
    assert_rel_close(protein_mass.in_unit(chemistry::dalton), 66_500.0, 1e-15);
    assert_rel_close(
        (1.0 * chemistry::dalton).in_unit(kilogram),
        1.660_539_068_92e-27,
        1e-15,
    );
    assert_rel_close(
        water_molar_mass.in_unit(kilogram_per_mole),
        0.018_015,
        1e-15,
    );
    assert_eq!(bond_energy.in_unit(joule_per_mole), 418_400.0);
    assert_rel_close(pct.in_unit(one), 0.01, 1e-15);
    assert_rel_close(ppm_val.in_unit(one), 0.01, 1e-15);
    assert_rel_close(ppb_val.in_unit(one), 0.01, 1e-15);
}

#[test]
fn information_pack_sizes_rates_and_kinematics() {
    use information::{
        DataRate, DataSize, bit, bps, byte, bytes_per_second, gbps, gibibyte, gigabit, gigabyte,
        gigabytes_per_second, kbps, kibibyte, kilobit, kilobyte, kilobytes_per_second, mbps,
        mebibyte, megabit, megabyte, megabytes_per_second, tebibyte, terabyte,
    };

    assert_eq!(size_of::<DataSize>(), size_of::<f64>());
    assert_eq!(size_of::<DataRate>(), size_of::<f64>());

    // Bit, byte, decimal SI, and binary IEC exact relationships.
    assert_eq!(byte, 8.0 * bit);
    assert_eq!(kilobit, 1e3 * bit);
    assert_eq!(kilobyte, 1e3 * byte);
    assert_eq!(kibibyte, 1024.0 * byte);
    assert_eq!(megabit, 1e6 * bit);
    assert_eq!(megabyte, 1e6 * byte);
    assert_eq!(mebibyte, 1024.0 * kibibyte);
    assert_eq!(gigabit, 1e9 * bit);
    assert_eq!(gigabyte, 1e9 * byte);
    assert_eq!(gibibyte, 1024.0 * mebibyte);
    assert_eq!(terabyte, 1e12 * byte);
    assert_eq!(tebibyte, 1024.0 * gibibyte);

    assert_eq!(DataSize::from_gibibytes(2.0), 2.0 * gibibyte);
    assert_eq!((2.0 * megabyte).as_bytes(), 2e6);
    assert_eq!((2.0 * byte).as_bits(), 16.0);
    assert_eq!((4.0 * kibibyte).in_unit(byte), 4_096.0);

    // Rate unit relationships.
    assert_eq!(kbps, 1e3 * bps);
    assert_eq!(mbps, 1e6 * bps);
    assert_eq!(gbps, 1e9 * bps);
    assert_eq!(bytes_per_second, 8.0 * bps);
    assert_eq!(kilobytes_per_second, 8.0 * kbps);
    assert_eq!(megabytes_per_second, 8.0 * mbps);
    assert_eq!(gigabytes_per_second, 8.0 * gbps);
    assert_eq!(DataRate::from_gbps(10.0), 10.0 * gbps);

    // Typed DataSize / Time == DataRate, DataRate * Time == DataSize, DataSize / DataRate == Time.
    let transfer_rate: DataRate = (1.0 * gigabyte) / (1.0 * second);
    let transferred_lr: DataSize = (100.0 * mbps) * (8.0 * second);
    let transferred_rl: DataSize = (8.0 * second) * (100.0 * mbps);
    let elapsed: Time = (500.0 * megabyte) / (100.0 * mbps);

    assert_eq!(transfer_rate, 8.0 * gbps);
    assert_eq!(transfer_rate, 1.0 * gigabytes_per_second);
    assert_eq!(transferred_lr, 100.0 * megabyte);
    assert_eq!(transferred_rl, 100.0 * megabyte);
    assert_eq!(elapsed, 40.0 * second);

    // Arithmetic and formatting.
    let combined = (1.0 * kibibyte + 512.0 * byte - 256.0 * byte) * 2.0 / 4.0;
    assert_eq!(combined.as_bytes(), 640.0);
    assert_eq!((10.0 * megabyte) / megabyte, 10.0);
    assert_eq!((10.0 * gbps) / gbps, 10.0);
    assert_eq!(format!("{}", 1.0 * byte), "8 bit");
    assert_eq!(format!("{}", 1.0 * kbps), "1000 bit/s");
}
