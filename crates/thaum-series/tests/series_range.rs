//! Checked SI conversions, range limits and waveform statistics.
use thaum::SiPrefix;
use thaum::f64::{Voltage, volt};
use thaum_series::{PrefixedSeries, UnitSeries};
use thaum_signals::{CurrentNoiseDensity, VoltageNoiseDensity};

#[test]
fn percent_si() {
    let p = thaum::Percent::new(12.);
    let si = UnitSeries::from_percent(&[p]).unwrap().to_si_vec().unwrap();
    assert_eq!(si, [p.to_fraction()]);
    for (unit, divisor) in [("%", 100.), ("%/V", 100.), ("ppm", 1e6), ("ppm/degC", 1e6)] {
        let series = UnitSeries::new("", unit, vec![12.]).unwrap();
        assert_eq!(series.values(), &[12.]);
        assert_eq!(series.to_si_vec().unwrap(), [12. / divisor]);
    }
}

#[test]
fn noise_numerators_are_case_sensitive_single_symbols() {
    for bad in [
        "Pa/√Hz",
        "pa/rtHz",
        "m A/rtHz",
        "p a / sqrt(Hz)",
        "m V/√Hz",
        "mv/rtHz",
    ] {
        let input = format!("1 {bad}");
        assert!(input.parse::<CurrentNoiseDensity>().is_err(), "{bad}");
        assert!(input.parse::<VoltageNoiseDensity>().is_err(), "{bad}");
        assert!(UnitSeries::new("", bad, vec![1.]).is_err(), "{bad}");
    }
    for (unit, expected) in [
        ("PA/√Hz", 1e15),
        ("pA / sqrt(Hz)", 1e-12),
        ("µA/rtHz", 1e-6),
    ] {
        let quantity: CurrentNoiseDensity = format!("1 {unit}").parse().unwrap();
        assert_eq!(quantity.a_per_rthz(), expected);
        let series = UnitSeries::new("", unit, vec![1.]).unwrap();
        assert_eq!(series.to_si_vec().unwrap(), [expected]);
        assert!(UnitSeries::new("m", unit, vec![1.]).is_err());
    }
}

#[test]
fn auto_prefix_falls_back_when_an_ordinary_reading_cannot_round_trip() {
    let si = [3.97, 1500.];
    let s = PrefixedSeries::<Voltage>::try_from_si_slice(&si).unwrap();
    assert_eq!(s.prefix(), "");
    assert_eq!(s.to_si_vec(), si);
    assert_eq!(
        UnitSeries::from_si_auto("V", &si)
            .unwrap()
            .to_si_vec()
            .unwrap(),
        si
    );
    assert_eq!(
        UnitSeries::from_voltage_noise_si(&si)
            .unwrap()
            .to_si_vec()
            .unwrap(),
        si
    );
    #[cfg(feature = "serde")]
    {
        let wire = serde_json::to_string(&s).unwrap();
        let back: PrefixedSeries<Voltage> = serde_json::from_str(&wire).unwrap();
        assert_eq!(back.to_si_vec(), si);
    }
}

#[test]
fn auto_prefix_preserves_small_values() {
    let si = [1e12, 1e-315];
    let subnormal = [1e12, 4e-312];
    assert_eq!(
        PrefixedSeries::<Voltage>::from_si_slice(&subnormal).to_si_vec(),
        subnormal
    );
    let series = PrefixedSeries::<Voltage>::from_si_slice(&si);
    let decoded = series.to_si_vec();
    assert_eq!(decoded, si);
    assert_eq!(
        UnitSeries::from_si_auto("V", &si)
            .unwrap()
            .to_si_vec()
            .unwrap(),
        si
    );
    assert_eq!(
        UnitSeries::from_voltage_noise_si(&si)
            .unwrap()
            .to_si_vec()
            .unwrap(),
        si
    );
}

#[test]
fn finite_mean() {
    let s = PrefixedSeries::<Voltage>::from_si_slice(&[1e308, 1e308]);
    assert_eq!(s.mean_si(), Some(1e308));
    let s_parts = PrefixedSeries::<Voltage>::from_parts("", "V", vec![1e308, 1e308]).unwrap();
    assert_eq!(s_parts.mean_si(), Some(1e308));

    for cancelling in [
        [1e308, 1e308, -1e308, -1e308],
        [1e308, -1e308, 1e308, -1e308],
    ] {
        let s_cancel = PrefixedSeries::<Voltage>::from_si_slice(&cancelling);
        assert_eq!(s_cancel.mean_si(), Some(0.0));
        assert_eq!(thaum_simd::sum_blocked_neumaier(&cancelling), 0.0);
        let mut acc = thaum::Accumulator::<f64>::with_algorithm(thaum::BlockedNeumaier);
        for &v in &cancelling {
            acc.add(v);
        }
        assert_eq!(acc.total(), 0.0);
    }
}

#[test]
fn finite_trapezoid() {
    let s = PrefixedSeries::<Voltage>::from_parts("", "V", vec![1e308, 1e308]).unwrap();
    let integral = s.trapezoidal_integral_si(&[0., 0.5]);
    assert!(
        matches!(integral,Ok(v) if v==5e307),
        "observed {integral:?}"
    );
}

#[test]
fn keep_prefix_and_unit_distinct() {
    // An inch cannot have a milli prefix. The minute is valid only as its own symbol.
    let mins = PrefixedSeries::<thaum::f64::Time>::from_parts("", "min", vec![1.]).unwrap();
    assert_eq!(mins.to_si_vec(), [60.]);
    let split = PrefixedSeries::<thaum::f64::Time>::from_parts("m", "in", vec![1.]);
    assert!(
        split.is_err(),
        "observed {split:?} -> {:?} s",
        split.as_ref().unwrap().to_si_vec()
    );
}

#[test]
fn reject_ambiguous_or_scaled_bases_for_si_input() {
    for base in ["g", "in", "mV", "deg", "degC"] {
        for value in [1., 0.001] {
            assert!(
                UnitSeries::from_si_auto(base, &[value]).is_err(),
                "{value} {base}"
            );
        }
    }
    assert_eq!(
        UnitSeries::new("k", "g", vec![2.])
            .unwrap()
            .to_si_vec()
            .unwrap(),
        [2.]
    );
    assert_eq!(
        UnitSeries::from_si_auto("ohm", &[0.001]).unwrap().prefix(),
        "m"
    );
}

#[test]
fn series_check_display_and_si_ranges() {
    assert!(
        PrefixedSeries::<Voltage>::from_quantities_with_prefix(
            &[1e300 * volt],
            Some(SiPrefix::Nano)
        )
        .is_err()
    );
    assert!(
        PrefixedSeries::<Voltage>::from_quantities_with_prefix(
            &[1e-315 * volt],
            Some(SiPrefix::Tera)
        )
        .is_err()
    );
    assert!(PrefixedSeries::<Voltage>::from_parts("p", "V", vec![1e-315]).is_err());
    assert!(UnitSeries::new("k", "V", vec![1e307]).is_err());
    assert!(UnitSeries::new("k", "V/rtHz", vec![1e307]).is_err());
    #[cfg(feature = "serde")]
    assert!(
        serde_json::from_str::<UnitSeries>(r#"{"prefix":"m","unit":"in","values":[1.0]}"#).is_err()
    );
}

#[test]
fn explicit_kelvin_differences_stay_linear_after_type_erasure() {
    use thaum::f64::TemperatureDifference;

    for (prefix, symbol, canonical, si) in [
        ("", "K", "delta_K", 5.),
        ("m", "K", "delta_mK", 0.005),
        ("", "mK", "delta_mK", 0.005),
        ("", "kelvin", "delta_kelvin", 5.),
        ("", "delta_K", "delta_K", 5.),
    ] {
        let delta =
            PrefixedSeries::<TemperatureDifference>::from_parts(prefix, symbol, vec![5.]).unwrap();
        assert_eq!(delta.unit_label(), canonical);
        for series in [
            UnitSeries::from_prefixed(&delta),
            UnitSeries::try_from_prefixed(&delta).unwrap(),
        ] {
            assert!(series.to_celsius_vec().is_err());
            assert_eq!(series.to_si_vec().unwrap(), [si]);
            assert_eq!(
                series.into_prefixed::<TemperatureDifference>().unwrap(),
                delta
            );
        }
        #[cfg(feature = "serde")]
        {
            let json = serde_json::to_string(&delta).unwrap();
            let runtime: UnitSeries = serde_json::from_str(&json).unwrap();
            assert!(runtime.to_celsius_vec().is_err());
            assert_eq!(runtime.to_si_vec().unwrap(), [si]);
        }
    }
}

#[test]
fn celsius_conversion_requires_a_temperature_point() {
    let delta = PrefixedSeries::<thaum::f64::TemperatureDifference>::from_si_slice(&[10.]);
    let series = UnitSeries::from_prefixed(&delta);
    assert!(series.to_celsius_vec().is_err());
    #[cfg(feature = "serde")]
    {
        let json = serde_json::to_string(&series).unwrap();
        let parsed: UnitSeries = serde_json::from_str(&json).unwrap();
        assert!(parsed.to_celsius_vec().is_err());
    }
    for (prefix, value) in [("", 283.15), ("m", 283150.)] {
        let point = UnitSeries::new(prefix, "K", vec![value]).unwrap();
        assert!((point.to_celsius_vec().unwrap()[0] - 10.).abs() < 1e-12);
    }
    assert_eq!(
        UnitSeries::from_celsius(vec![10.])
            .unwrap()
            .to_celsius_vec()
            .unwrap(),
        [10.]
    );
}

#[test]
fn typed_series_rejects_out_of_range_values_at_the_original_index() {
    type Series = PrefixedSeries<thaum::f32::Voltage>;
    for value in [1e-100, 1e100] {
        let err = Series::try_from_si_slice(&[0.0, value]).unwrap_err();
        assert!(err.to_string().contains("index 1"));
        assert!(Series::from_parts("m", "V", vec![value]).is_err());
        #[cfg(feature = "serde")]
        {
            let unchecked = Series::from_si_slice(&[value]);
            assert!(serde_json::to_string(&unchecked).is_err());
            let json = serde_json::json!({"prefix":"", "unit":"V", "values":[value]});
            assert!(serde_json::from_value::<Series>(json).is_err());
        }
    }
    assert_eq!(
        Series::from_parts(" μ ", "V", vec![1.0]).unwrap().exp10(),
        -6
    );
    let tiny = PrefixedSeries::<Voltage>::from_quantities_with_prefix(
        &[0.0 * volt, 1e-315 * volt],
        Some(SiPrefix::Tera),
    )
    .unwrap_err();
    assert!(tiny.to_string().contains("index 1"));
}

#[cfg(feature = "serde")]
#[test]
fn wire_points_cannot_be_deserialized_as_differences() {
    use thaum::f64::{TemperatureDifference, celsius};
    type Deltas = PrefixedSeries<TemperatureDifference>;

    let points = UnitSeries::from_samples(&[celsius.at(20.)]).unwrap();
    assert!(serde_json::from_value::<Deltas>(serde_json::to_value(points).unwrap()).is_err());
    for (prefix, symbol) in [
        ("", "K"),
        ("m", "K"),
        ("", "mK"),
        ("", "kelvin"),
        ("m", "degC"),
    ] {
        let point = UnitSeries::new(prefix, symbol, vec![1.0]).unwrap();
        assert!(
            point
                .clone()
                .into_prefixed::<TemperatureDifference>()
                .is_err()
        );
        assert!(serde_json::from_value::<Deltas>(serde_json::to_value(point).unwrap()).is_err());
    }
    let wire = serde_json::json!({"prefix":"", "unit":"delta_mK", "values":[1.0]});
    assert_eq!(
        serde_json::from_value::<Deltas>(wire).unwrap().to_si_vec(),
        [0.001]
    );
}

#[test]
fn absolute_logarithmic_units_have_a_physical_conversion() {
    let levels = UnitSeries::new("", "dBm", vec![0.0, 30.0]).unwrap();
    assert_eq!(levels.to_si_vec().unwrap(), [0.001, 1.0]);
    assert_eq!(levels.plot_values(), [0.0, 30.0]);
    let power = levels.to_samples::<thaum::f64::Power>().unwrap();
    assert_eq!(power[0], 1.0 * thaum::f64::milliwatt);
    let volts = thaum::RuntimeUnit::parse("V").unwrap();
    let dbv = thaum::RuntimeUnit::parse("dBV").unwrap();
    assert_eq!(
        volts.read(10.0).unwrap().in_runtime_unit(&dbv).unwrap(),
        20.0
    );
    assert_eq!(
        dbv.read(20.0).unwrap().in_runtime_unit(&volts).unwrap(),
        10.0
    );
    assert!(volts.read(0.0).unwrap().in_runtime_unit(&dbv).is_err());
    for unit in ["dB", "dBFS", "dBc", "UI", "LSB"] {
        assert!(
            UnitSeries::new("", unit, vec![1.0])
                .unwrap()
                .to_si_vec()
                .is_err()
        );
    }
}
