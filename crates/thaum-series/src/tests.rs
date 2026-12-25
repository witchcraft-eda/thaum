use super::*;
use thaum::f64::*;

#[test]
fn simd_finiteness_validation_preserves_exact_error_index() {
    for len in 1..=19 {
        for bad_idx in 0..len {
            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let mut vals: Vec<f64> = (0..len).map(|i| i as f64 * 0.5).collect();
                vals[bad_idx] = bad;
                let err = PrefixedSeries::<Voltage>::from_parts("m", "V", vals).unwrap_err();
                assert_eq!(
                    err.to_string(),
                    format!("series contains non-finite value at index {bad_idx}")
                );
            }
        }
    }
}

#[test]
fn prefixed_series_blocked_neumaier_mean_rms_and_trapezoidal_integral() {
    let empty = PrefixedSeries::<Voltage>::empty();
    assert_eq!(empty.mean_si(), None);
    assert_eq!(empty.rms_si(), None);
    assert_eq!(empty.trapezoidal_integral_si(&[]).unwrap(), 0.0);

    let single = PrefixedSeries::<Voltage>::from_quantities(&[2.5 * volt]);
    assert_eq!(single.mean_si(), Some(2.5));
    assert_eq!(single.rms_si(), Some(2.5));
    assert_eq!(single.trapezoidal_integral_si(&[1e-9]).unwrap(), 0.0);
    assert!(single.trapezoidal_integral_si(&[1e-9, 2e-9]).is_err());
    assert!(single.trapezoidal_integral_si(&[f64::NAN]).is_err());

    // Catastrophic cancellation test where naive summation loses low-order terms:
    let cancel = PrefixedSeries::<Voltage>::from_si_slice(&[1e16, 1.0, 2.0, -1e16, 5.0]);
    assert!((cancel.mean_si().unwrap() - 8.0 / 5.0).abs() < 1e-14);

    // Full-period sine wave RMS: V_peak = 2 mV -> V_rms = 2 mV / sqrt(2)
    let n = 1000usize;
    let v_peak = 2.0e-3_f64;
    let samples: Vec<Voltage> = (0..n)
        .map(|k| {
            let theta = 2.0 * core::f64::consts::PI * (k as f64) / (n as f64);
            (v_peak * theta.sin()) * volt
        })
        .collect();
    // Some sine samples cannot round-trip through millivolts. Automatic
    // scaling must retain every sample; also exercise a requested prefix.
    let auto = PrefixedSeries::<Voltage>::from_quantities(&samples);
    assert_eq!(auto.to_quantities(), samples);
    let wave =
        PrefixedSeries::<Voltage>::from_quantities_with_prefix(&samples, Some(SiPrefix::Milli))
            .unwrap();
    assert_eq!(wave.prefix(), "m");
    assert!(wave.mean_si().unwrap().abs() < 1e-17);
    let expected_rms = v_peak / 2.0_f64.sqrt();
    assert!((wave.rms_si().unwrap() - expected_rms).abs() < 1e-15);

    // Extreme sub-atto / near-MIN_POSITIVE RMS never underflows to zero:
    let tiny = PrefixedSeries::<Current>::from_si_slice(&[1e-200, -1e-200, 1e-200, -1e-200]);
    assert!((tiny.rms_si().unwrap() - 1e-200).abs() <= 1e-214);

    // Trapezoidal integral of i(t) = 4 mA * (t / 10 ns) from 0 to 10 ns => Q = 0.5 * 4e-3 * 10e-9 = 20 pC
    let steps = 256usize;
    let t_end = 10.0e-9_f64;
    let t_si: Vec<f64> = (0..=steps)
        .map(|k| t_end * (k as f64) / (steps as f64))
        .collect();
    let i_qs: Vec<Current> = t_si
        .iter()
        .map(|&t| (4.0e-3 * (t / t_end)) * ampere)
        .collect();
    let i_series =
        PrefixedSeries::<Current>::from_quantities_with_prefix(&i_qs, Some(SiPrefix::Milli))
            .unwrap();
    let q_coulombs = i_series.trapezoidal_integral_si(&t_si).unwrap();
    assert!((q_coulombs - 20.0e-12).abs() < 1e-24);
}

#[test]
fn simd_temperature_and_angle_series_conversions_roundtrip_cleanly() {
    let temps = [
        degree_celsius.at(-40.0),
        degree_celsius.at(0.0),
        degree_celsius.at(27.0),
        degree_celsius.at(85.0),
        degree_celsius.at(125.0),
    ];
    let c_series = UnitSeries::from_temperatures_celsius(&temps).unwrap();
    assert_eq!(c_series.unit(), "degC");
    assert_eq!(c_series.values(), &[-40.0, 0.0, 27.0, 85.0, 125.0]);

    let k_si = c_series.to_si_vec().unwrap();
    assert!((k_si[2] - 300.15).abs() < 1e-12);

    let from_k = UnitSeries::from_kelvin_as_celsius(&k_si).unwrap();
    for (&a, &b) in from_k.values().iter().zip(c_series.values()) {
        assert!((a - b).abs() < 1e-12);
    }

    let k_series = UnitSeries::new("", "K", k_si).unwrap();
    let c_back = k_series.to_celsius_vec().unwrap();
    for (&a, &b) in c_back.iter().zip(c_series.values()) {
        assert!((a - b).abs() < 1e-12);
    }

    let angles = [
        0.0 * degree,
        -45.0 * degree,
        90.0 * degree,
        -135.0 * degree,
        180.0 * degree,
    ];
    let a_series = PrefixedSeries::<Angle>::from_angles_deg(&angles).unwrap();
    assert_eq!(a_series.to_deg_vec(), vec![0.0, -45.0, 90.0, -135.0, 180.0]);
    for (got, &exp) in a_series.to_angles().into_iter().zip(&angles) {
        assert!((got - exp).abs() < 1e-14 * radian);
    }
}

#[test]
fn every_linear_kind_round_trips_in_both_precisions() {
    fn check<Q: PrefixedUnit>() {
        let prefix = if Q::WIRE_PREFIXABLE { "m" } else { "" };
        let series =
            PrefixedSeries::<Q>::from_parts(prefix, Q::WIRE_BASE_UNIT, vec![125.0]).unwrap();
        assert_eq!(
            series.get_si(0),
            Some(if Q::WIRE_PREFIXABLE { 0.125 } else { 125.0 }),
            "{}",
            Q::LABEL
        );
    }
    macro_rules! check_kind {
        ($kind:ty, $precision:ident) => {
            check::<$kind>();
        };
    }
    thaum::__thaum_linear_kinds!(f32, check_kind);
    thaum::__thaum_linear_kinds!(f64, check_kind);
}

#[test]
fn shared_scale_and_inverse_match_scalar_conversions_for_every_prefix() {
    let readings = [1.0, -0.25, 0.3, 5e-14, 1e15, 2.5e-7];
    for prefix in SiPrefix::ALL {
        let exponent = prefix.exponent();
        let conversion = LinearScale::decimal(exponent);
        let mut output = [0.0; 6];
        thaum_simd::convert_slice(&readings, conversion, &mut output).unwrap();
        assert_eq!(
            output,
            readings.map(|v| scale_from_prefix_exact(v, exponent))
        );
        thaum_simd::convert_slice(&readings, conversion.inverse(), &mut output).unwrap();
        assert_eq!(output, readings.map(|v| scale_to_prefix_exact(v, exponent)));
    }
}
