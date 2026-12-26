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
