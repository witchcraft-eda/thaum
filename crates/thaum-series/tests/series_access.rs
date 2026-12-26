//! Integration tests for series access.

use thaum::f64::{Angle, Voltage, volt};
use thaum_series::{PrefixedSeries, UnitSeries};

#[test]
fn series_access_agrees_for_si_prefix_expression_and_degree_headers() {
    for (prefix, unit, factor) in [
        ("", "V", 1.0),
        ("m", "V", 0.001),
        ("k", "V", 1e3),
        ("", "W/A", 1.0),
    ] {
        let series =
            PrefixedSeries::<Voltage>::from_parts(prefix, unit, vec![0.0, 1.0, -2.5, 17.0])
                .unwrap();
        let mut out = [0.0; 4];
        series.copy_si_into(&mut out).unwrap();
        assert_eq!(series.to_si_vec(), out);
        assert_eq!(
            series.iter_si().rev().collect::<Vec<_>>(),
            out.into_iter().rev().collect::<Vec<_>>()
        );
        for (i, q) in series.iter_quantities().enumerate() {
            assert_eq!(q, out[i] * volt);
            assert_eq!(series.get_quantity(i), Some(q));
            assert_eq!(series.get_si(i), Some(out[i]));
        }
        assert_eq!(out[1], factor);
        assert_eq!(series.get_si(4), None);
        let mut wrong = [42.0; 3];
        assert!(series.copy_si_into(&mut wrong).is_err());
        assert_eq!(wrong, [42.0; 3]);
        #[cfg(feature = "serde")]
        {
            let encoded = serde_json::to_string(&series).unwrap();
            let decoded: PrefixedSeries<Voltage> = serde_json::from_str(&encoded).unwrap();
            assert_eq!(series, decoded);
            assert_eq!(decoded.to_si_vec(), out);
        }
    }
    let deg = PrefixedSeries::<Angle>::from_degree_values(vec![90., 180.]).unwrap();
    assert_eq!(deg.iter_si().next(), Some(std::f64::consts::FRAC_PI_2));
    assert_eq!(deg.to_si_vec()[1], std::f64::consts::PI);
}

#[test]
fn checked_constructors_locate_bad_samples_while_in_memory_readings_retain_them() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let values = [1., bad];
        let unchecked = PrefixedSeries::<Voltage>::from_si_slice(&values);
        assert!(!unchecked.get_si(1).unwrap().is_finite());
        assert!(!unchecked.mean_si().unwrap().is_finite());
        assert!(!unchecked.rms_si().unwrap().is_finite());
        for err in [
            PrefixedSeries::<Voltage>::try_from_si_slice(&values).unwrap_err(),
            PrefixedSeries::<Voltage>::try_from_quantities(&[1. * volt, bad * volt]).unwrap_err(),
            UnitSeries::try_from_prefixed(&unchecked).unwrap_err(),
        ] {
            assert!(err.to_string().contains("index 1"), "{err}");
        }
    }
    let checked = PrefixedSeries::<Voltage>::try_from_quantities(&[0.125 * volt]).unwrap();
    assert_eq!(
        UnitSeries::try_from_prefixed(&checked)
            .unwrap()
            .to_si_vec()
            .unwrap(),
        [0.125]
    );
}

#[test]
fn streaming_reductions_preserve_compensation_and_range() {
    let mut readings = vec![0.; 4097];
    readings[0] = 1e20;
    readings[512] = 1000.;
    readings[4096] = -1e20;
    let series = PrefixedSeries::<Voltage>::from_parts("m", "V", readings).unwrap();
    assert_eq!(series.mean_si(), Some(1. / 4097.));
    let huge = PrefixedSeries::<Voltage>::from_si_slice(&[1e308; 8]);
    assert_eq!(huge.mean_si(), Some(1e308));
    assert_eq!(huge.rms_si(), Some(1e308));
    let small = PrefixedSeries::<Voltage>::from_si_slice(&[f64::from_bits(1); 5]);
    assert_eq!(small.rms_si(), Some(f64::from_bits(1)));
    let line = PrefixedSeries::<Voltage>::from_parts("m", "V", vec![0., 1000., 2000.]).unwrap();
    assert_eq!(line.trapezoidal_integral_si(&[0., 1., 2.]).unwrap(), 2.);
}

#[test]
fn headers_reuse_the_unit_parser_and_preserve_native_signals() {
    use thaum_series::SeriesUnit;

    for (label, prefix, symbol) in [
        ("ns", "n", "s"),
        ("µA", "u", "A"),
        ("min", "", "min"),
        ("nV/√Hz", "n", "V/rtHz"),
        ("dBm", "", "dBm"),
        ("°C", "", "degC"),
    ] {
        let header = SeriesUnit::parse(label).unwrap();
        assert_eq!((header.prefix(), header.unit()), (prefix, symbol));
        assert_eq!(header.series(vec![1.0]).unwrap().values(), &[1.0]);
        assert!(header.series(vec![f64::NAN]).is_err());
    }

    let volts = UnitSeries::from_label_auto("mV", &[5.0]).unwrap();
    assert_eq!(volts.unprefixed_values(), vec![0.005]);
    let phase = UnitSeries::from_label_auto("deg", &[90.0]).unwrap();
    assert_eq!(phase.unprefixed_values(), vec![90.0]);
    assert!(SeriesUnit::parse("invalid-unit").is_err());
}

#[test]
fn series_check_named_kinds_in_both_precisions() {
    use thaum_series::UnitSeries;
    for label in ["Bq", "kBq", "(Bq)", "Bq^1"] {
        let series = UnitSeries::new("", label, vec![1.0]).unwrap();
        assert!(
            series
                .clone()
                .into_prefixed::<thaum::f32::Frequency>()
                .is_err()
        );
        assert!(series.into_prefixed::<thaum::f64::Activity>().is_ok());
    }
}

fn scalar_reference_to_samples<T: thaum::SeriesSample>(
    series: &UnitSeries,
) -> Result<Vec<T>, thaum::ParseQuantityError> {
    let label = series.unit_label();
    let header = thaum::RuntimeUnit::parse(&label)?;

    if !header.accepts::<T::Quantity>() {
        return Err(thaum::ParseQuantityError::KindMismatch {
            expected: core::any::type_name::<T::Quantity>(),
            unit: label,
        });
    }

    series
        .values()
        .iter()
        .enumerate()
        .map(|(index, &v)| {
            header
                .read(v)
                .and_then(T::from_reading)
                .map_err(|e| thaum::ParseQuantityError::new(format!("sample {index}: {e}")))
        })
        .collect()
}

#[test]
fn simd_unit_series_to_samples_and_from_samples_exact_parity() {
    use thaum::Reading;
    use thaum::f32 as t32;
    use thaum::f64 as t64;

    let vals: Vec<f64> = (0..131)
        .map(|i| match i {
            0 => 0.0,
            1 => -0.0,
            2 => 1.0,
            3 => -2.5,
            4 => 123.456_789,
            _ => ((i as f64) - 65.0) * 0.375,
        })
        .collect();

    // 1. Coherent SI and prefixed SI units (f64 and f32) -> exact bit-for-bit parity.
    for (prefix, unit) in [
        ("", "V"),
        ("m", "V"),
        ("u", "V"),
        ("n", "V"),
        ("k", "V"),
        ("", "W/A"),
    ] {
        let series = UnitSeries::new(prefix, unit, vals.clone()).unwrap();

        let got_f64 = series.to_samples::<t64::Voltage>().unwrap();
        let ref_f64 = scalar_reference_to_samples::<t64::Voltage>(&series).unwrap();
        assert_eq!(got_f64.len(), ref_f64.len());

        for (a, b) in got_f64.iter().zip(&ref_f64) {
            assert_eq!(
                a.in_unit(t64::volt).to_bits(),
                b.in_unit(t64::volt).to_bits()
            );
        }

        let got_f32 = series.to_samples::<t32::Voltage>().unwrap();
        let ref_f32 = scalar_reference_to_samples::<t32::Voltage>(&series).unwrap();

        for (a, b) in got_f32.iter().zip(&ref_f32) {
            assert_eq!(
                a.in_unit(t32::volt).to_bits(),
                b.in_unit(t32::volt).to_bits()
            );
        }
    }

    // 2. Scaled non-decimal & dimensionless ratio units ("deg", "min", "in", "%", "ppm", "ppb").
    let deg_series = UnitSeries::new("", "deg", vals.clone()).unwrap();
    let got_deg = deg_series.to_samples::<t64::Angle>().unwrap();
    let ref_deg = scalar_reference_to_samples::<t64::Angle>(&deg_series).unwrap();

    for (a, b) in got_deg.iter().zip(&ref_deg) {
        assert_eq!(
            a.in_unit(t64::radian).to_bits(),
            b.in_unit(t64::radian).to_bits()
        );
    }

    let min_series = UnitSeries::new("", "min", vals.clone()).unwrap();
    assert_eq!(
        min_series.to_samples::<t64::Time>().unwrap(),
        scalar_reference_to_samples::<t64::Time>(&min_series).unwrap()
    );

    let in_series = UnitSeries::new("", "in", vals.clone()).unwrap();
    assert_eq!(
        in_series.to_samples::<t64::Length>().unwrap(),
        scalar_reference_to_samples::<t64::Length>(&in_series).unwrap()
    );

    for ratio_unit in ["1", "V/V", "m/m"] {
        let rs = UnitSeries::new("", ratio_unit, vals.clone()).unwrap();
        assert_eq!(
            rs.to_samples::<t64::Ratio>().unwrap(),
            scalar_reference_to_samples::<t64::Ratio>(&rs).unwrap()
        );
    }

    // Domain ratio units ("%", "ppm", "ppb") are not RuntimeUnit SI expressions so both
    // SIMD and scalar reference reject to_samples consistently while to_si_vec scales cleanly.
    for (ratio_unit, div) in [("%", 100.0), ("ppm", 1e6), ("ppb", 1e9)] {
        let rs = UnitSeries::new("", ratio_unit, vals.clone()).unwrap();
        assert!(rs.to_samples::<t64::Ratio>().is_err());
        assert!(scalar_reference_to_samples::<t64::Ratio>(&rs).is_err());
        assert_eq!(
            rs.to_si_vec().unwrap(),
            vals.iter().map(|&v| v / div).collect::<Vec<_>>()
        );
    }

    // 3. Typed Reading<Q, S> targets: same scale, coherent<->scaled, pow10<->pow10, and non-pow10.
    let mm_series = UnitSeries::new("m", "m", vals.clone()).unwrap();
    assert_eq!(
        mm_series
            .to_samples::<Reading<t64::Length, thaum::scales::Millimeter>>()
            .unwrap(),
        scalar_reference_to_samples::<Reading<t64::Length, thaum::scales::Millimeter>>(&mm_series)
            .unwrap()
    );
    assert_eq!(
        mm_series
            .to_samples::<Reading<t64::Length, thaum::scales::Meter>>()
            .unwrap(),
        scalar_reference_to_samples::<Reading<t64::Length, thaum::scales::Meter>>(&mm_series)
            .unwrap()
    );
    assert_eq!(
        mm_series
            .to_samples::<Reading<t64::Length, thaum::scales::Micrometer>>()
            .unwrap(),
        scalar_reference_to_samples::<Reading<t64::Length, thaum::scales::Micrometer>>(&mm_series)
            .unwrap()
    );
    assert_eq!(
        in_series
            .to_samples::<Reading<t64::Length, thaum::scales::Millimeter>>()
            .unwrap(),
        scalar_reference_to_samples::<Reading<t64::Length, thaum::scales::Millimeter>>(&in_series)
            .unwrap()
    );

    let m_series = UnitSeries::new("", "m", vals.clone()).unwrap();
    assert_eq!(
        m_series
            .to_samples::<Reading<t32::Length, thaum::scales::Millimeter>>()
            .unwrap(),
        scalar_reference_to_samples::<Reading<t32::Length, thaum::scales::Millimeter>>(&m_series)
            .unwrap()
    );

    // 4. Local application-defined unit through from_samples + to_samples.
    thaum::define_unit! {
        pitch_u as PitchU: Length {
            symbol: "pitch_u",
            scale: 2.54 * t64::millimeter,
        }
    }

    let local_readings: Vec<_> = vals.iter().map(|&v| pitch_u.reading(v)).collect();
    let local_series = UnitSeries::from_samples(&local_readings).unwrap();
    let local_back = local_series
        .to_samples::<Reading<t64::Length, PitchU>>()
        .unwrap();

    for (a, b) in local_back.iter().zip(&local_readings) {
        assert!((a.raw() - b.raw()).abs() <= 1e-12 * b.raw().abs().max(1.0));
    }

    // 5. Referenced pressure units (Absolute and Gauge).
    let pos_vals: Vec<f64> = vals.iter().map(|v| v.abs()).collect();

    for (prefix, unit) in [("", "Pa(a)"), ("k", "Pa(a)"), ("", "bara")] {
        let ps = UnitSeries::new(prefix, unit, pos_vals.clone()).unwrap();
        assert_eq!(
            ps.to_samples::<t64::AbsolutePressure>().unwrap(),
            scalar_reference_to_samples::<t64::AbsolutePressure>(&ps).unwrap()
        );
    }

    for (prefix, unit) in [("", "Pa(g)"), ("k", "Pa(g)"), ("", "barg")] {
        let ps = UnitSeries::new(prefix, unit, vals.clone()).unwrap();
        assert_eq!(
            ps.to_samples::<t64::GaugePressure>().unwrap(),
            scalar_reference_to_samples::<t64::GaugePressure>(&ps).unwrap()
        );
    }

    // 6. Affine & Kelvin temperature units (degC, degF, K, mK) into Temperature & Reading.
    for (prefix, unit) in [("", "K"), ("m", "K"), ("", "degC"), ("", "degF")] {
        let ts = UnitSeries::new(prefix, unit, vals.clone()).unwrap();

        assert_eq!(
            ts.to_samples::<t64::Temperature>().unwrap(),
            scalar_reference_to_samples::<t64::Temperature>(&ts).unwrap()
        );
        assert_eq!(
            ts.to_samples::<t32::Temperature>().unwrap(),
            scalar_reference_to_samples::<t32::Temperature>(&ts).unwrap()
        );
        assert_eq!(
            ts.to_samples::<Reading<t64::Temperature, thaum::scales::Celsius>>()
                .unwrap(),
            scalar_reference_to_samples::<Reading<t64::Temperature, thaum::scales::Celsius>>(&ts)
                .unwrap()
        );
    }

    // 7. Logarithmic units (scalar fallback parity).
    let dbm_series = UnitSeries::new("", "dBm", vec![-30.0, 0.0, 10.0, 30.0]).unwrap();
    assert_eq!(
        dbm_series.to_samples::<t64::Power>().unwrap(),
        scalar_reference_to_samples::<t64::Power>(&dbm_series).unwrap()
    );

    // 8. Empty series & exact error index parity (NaN, f32 overflow/underflow, f64 underflow).
    let empty_v = UnitSeries::new("m", "V", Vec::new()).unwrap();
    assert!(empty_v.to_samples::<t64::Voltage>().unwrap().is_empty());
    assert!(empty_v.to_samples::<t64::Current>().is_err());

    let unchecked_nan =
        UnitSeries::from_prefixed(&PrefixedSeries::<t64::Voltage>::from_si_slice(&[
            1.0,
            2.0,
            f64::NAN,
            4.0,
        ]));
    let nan_err = unchecked_nan.to_samples::<t64::Voltage>().unwrap_err();
    assert!(nan_err.to_string().contains("sample 2"), "{nan_err}");

    let f32_underflow = UnitSeries::new("", "V", vec![1.0, 1e-100, 2.0]).unwrap();
    let uf_err = f32_underflow.to_samples::<t32::Voltage>().unwrap_err();
    assert!(uf_err.to_string().contains("sample 1"), "{uf_err}");

    let f32_overflow = UnitSeries::new("", "V", vec![1.0, 2.0, 1e100]).unwrap();
    let of_err = f32_overflow.to_samples::<t32::Voltage>().unwrap_err();
    assert!(of_err.to_string().contains("sample 2"), "{of_err}");
}
