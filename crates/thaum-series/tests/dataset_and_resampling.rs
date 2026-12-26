//! Integration tests for dataset and resampling.

use thaum::f64::*;
use thaum_series::{Dataset, EdgeDirection, PrefixedSeries, Trace, UnitSeries};
use thaum_signals::{Dbm, Decibel, VoltageNoiseDensity, VoltagePsd};

#[test]
fn f32_auto_prefix_and_engineering_prefix_and_temperature_wire_guard() {
    // 1. f32 auto-prefix produces clean 1.0 mm rather than 1.0000000474974513 mm
    let s32 = PrefixedSeries::<thaum::f32::Length>::from_quantities(&[
        1.0_f32 * thaum::f32::millimeter,
        2.5_f32 * thaum::f32::millimeter,
    ]);
    assert_eq!(s32.prefix(), "m");
    assert_eq!(s32.values(), &[1.0, 2.5]);
    assert_eq!(
        s32.to_quantities(),
        vec![
            1.0_f32 * thaum::f32::millimeter,
            2.5_f32 * thaum::f32::millimeter
        ]
    );
    assert_eq!(s32.into_values(), vec![1.0, 2.5]);

    // 2. Engineering prefix scales computed waveforms even when exact 1-ULP roundtrip fails
    let samples: Vec<Voltage> = (0..100)
        .map(|k| (2e-3 * ((k as f64) * 0.1).sin()) * volt)
        .collect();
    let eng = PrefixedSeries::<Voltage>::from_quantities_engineering(&samples).unwrap();
    assert_eq!(eng.prefix(), "m");
    assert_eq!(eng.unit(), "V");

    // 3. UnitSeries::from_si_auto works on Pa(a), Pa(g), V/rtHz, A/rtHz
    let pa_abs = UnitSeries::from_si_auto("Pa(a)", &[100_000.0, 200_000.0]).unwrap();
    assert_eq!(pa_abs.to_si_vec().unwrap(), vec![100_000.0, 200_000.0]);
    let vn = UnitSeries::from_si_auto("V/rtHz", &[4e-9, 8e-9]).unwrap();
    assert_eq!(vn.prefix(), "n");
    assert_eq!(vn.unit(), "V/rtHz");
    assert_eq!(vn.into_values(), vec![4.0, 8.0]);

    // 4. PrefixedSeries<TemperatureDifference>::from_wire rejects "(K)", "K^1", "K*1"
    #[cfg(feature = "serde")]
    {
        for bad in [
            r#"{"prefix":"","unit":"(K)","values":[300.0]}"#,
            r#"{"prefix":"","unit":"K^1","values":[300.0]}"#,
            r#"{"prefix":"","unit":"K*1","values":[300.0]}"#,
        ] {
            assert!(
                serde_json::from_str::<PrefixedSeries<TemperatureDifference>>(bad).is_err(),
                "expected rejection for {bad}"
            );
        }
        let ok: PrefixedSeries<TemperatureDifference> =
            serde_json::from_str(r#"{"prefix":"","unit":"delta_K","values":[12.5]}"#).unwrap();
        assert_eq!(ok.to_quantities(), vec![12.5 * delta_kelvin]);
    }
}

#[cfg(feature = "serde")]
#[test]
fn serde_unitless_rejects_angle_kind() {
    use serde::Deserialize;

    #[derive(Deserialize)]
    struct WrapUnitless {
        #[serde(with = "thaum_series::serde_series::unitless_f64")]
        _x: Vec<f64>,
    }
    #[derive(Deserialize)]
    struct WrapGain {
        #[serde(with = "thaum_series::serde_series::v_per_v_f64")]
        _g: Vec<f64>,
    }

    let angle_json = r#"{"_x":{"kind":"angle","prefix":"","unit":"1","values":[1.0]}}"#;
    assert!(serde_json::from_str::<WrapUnitless>(angle_json).is_err());

    let angle_gain = r#"{"_g":{"kind":"angle","prefix":"","unit":"1","values":[1.0]}}"#;
    assert!(serde_json::from_str::<WrapGain>(angle_gain).is_err());

    let ratio_json = r#"{"_x":{"kind":"ratio","prefix":"","unit":"1","values":[1.0]}}"#;
    assert!(serde_json::from_str::<WrapUnitless>(ratio_json).is_ok());
}

#[test]
fn trace_waveform_metrics_window_mean_rms_and_noise_integration() {
    // Rising-then-falling trapezoid pulse:
    // t = [0, 1, 2, 4, 5, 6] ns, v = [0, 0, 1, 1, 0, 0] V
    let t = [0.0, 1.0, 2.0, 4.0, 5.0, 6.0].map(|x| x * nanosecond);
    let v = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0].map(|y| y * volt);
    let tr = Trace::from_slices(&t, &v).unwrap();

    assert_eq!(tr.len(), 6);
    assert!(!tr.is_empty());
    assert_eq!(tr.domain(), (0.0 * nanosecond, 6.0 * nanosecond));
    assert_eq!(tr.min(), 0.0 * volt);
    assert_eq!(tr.max(), 1.0 * volt);
    assert_eq!(tr.peak_to_peak(), 1.0 * volt);
    assert_eq!(tr.argmin(), (0, 0.0 * nanosecond, 0.0 * volt));
    assert_eq!(tr.argmax(), (2, 2.0 * nanosecond, 1.0 * volt));

    // Crossings at 0.5 V: 1.5 ns (rising) and 4.5 ns (falling)
    let all = tr.crossings(0.5 * volt);
    assert_eq!(all.len(), 2);
    assert!((all[0].in_unit(nanosecond) - 1.5).abs() < 1e-12);
    assert!((all[1].in_unit(nanosecond) - 4.5).abs() < 1e-12);
    assert!((tr.first_crossing(0.5 * volt).unwrap().in_unit(nanosecond) - 1.5).abs() < 1e-12);

    // 10%-90% rise time = 0.8 ns, 90%-10% fall time = 0.8 ns, slew rate = ±1 V/ns
    let rt = tr.rise_time(0.1, 0.9).unwrap();
    let ft = tr.fall_time(0.9, 0.1).unwrap();
    assert!((rt.in_unit(nanosecond) - 0.8).abs() < 1e-12);
    assert!((ft.in_unit(nanosecond) - 0.8).abs() < 1e-12);
    let sr_rise = tr
        .slew_rate(0.1 * volt, 0.9 * volt, EdgeDirection::Rising)
        .unwrap();
    let sr_fall = tr
        .slew_rate(0.1 * volt, 0.9 * volt, EdgeDirection::Falling)
        .unwrap();
    assert!((sr_rise.per_si() - 1e9).abs() < 1e-3);
    assert!((sr_fall.per_si() - (-1e9)).abs() < 1e-3);

    // Propagation delay against a 0.25 ns delayed copy
    let t_del = t.map(|x| x + 0.25 * nanosecond);
    let tr_del = Trace::from_slices(&t_del, &v).unwrap();
    let pd = tr
        .propagation_delay(
            &tr_del,
            0.5 * volt,
            0.5 * volt,
            EdgeDirection::Rising,
            EdgeDirection::Rising,
        )
        .unwrap();
    assert!((pd.in_unit(nanosecond) - 0.25).abs() < 1e-12);

    // Settling time onto 0 V ± 0.1 V -> settles at t = 4.9 ns
    let ts = tr.settling_time(0.0 * volt, 0.1 * volt).unwrap();
    assert!((ts.in_unit(nanosecond) - 4.9).abs() < 1e-12);

    // Continuous time-weighted mean = (0.5 + 2.0 + 0.5) / 6 = 0.5 V
    assert!((tr.mean().unwrap().in_unit(volt) - 0.5).abs() < 1e-14);
    // Continuous RMS: ∫ v² dt = 1/3 + 2 + 1/3 = 8/3 ns·V² -> rms = sqrt(8/18) = 2/3 V
    assert!((tr.rms().unwrap().in_unit(volt) - (2.0 / 3.0)).abs() < 1e-14);

    // Window extraction with interpolated endpoints [1.5 ns, 4.5 ns]
    let win = tr.window(1.5 * nanosecond, 4.5 * nanosecond).unwrap();
    assert_eq!(win.first().0, 1.5 * nanosecond);
    assert!((win.first().1 - 0.5 * volt).abs() < 1e-14 * volt);
    assert_eq!(win.last().0, 4.5 * nanosecond);
    assert!((win.last().1 - 0.5 * volt).abs() < 1e-14 * volt);

    // Extended-range integrate on extreme Reading scales (would overflow naive native area!)
    let t_ns = [nanosecond.reading(0.0), nanosecond.reading(1e305)];
    let p_mw = [milliwatt.reading(1e10), milliwatt.reading(1e10)];
    let energy: Energy = Trace::from_slices(&t_ns, &p_mw)
        .unwrap()
        .integrate()
        .unwrap();
    assert!((energy.in_unit(joule) / 1e303 - 1.0).abs() < 1e-12);

    // Trace with thaum-signals types (Bode in Decibel, RF in Dbm, noise integrated_rms)
    let freqs = [1.0 * kilohertz, 10.0 * kilohertz, 100.0 * kilohertz];
    let bode_vals = [Decibel::new(20.0), Decibel::new(0.0), Decibel::new(-20.0)];
    let bode = Trace::from_slices(&freqs, &bode_vals).unwrap();
    assert_eq!(bode.first_crossing(Decibel::ZERO), Some(10.0 * kilohertz));
    let rf_vals = [Dbm::new(-10.0), Dbm::new(-13.0), Dbm::new(-20.0)];
    let rf = Trace::from_slices(&freqs, &rf_vals).unwrap();
    assert_eq!(rf.peak_to_peak(), Decibel::new(10.0));

    // Flat white noise 4 nV/√Hz over [1 kHz, 1.001 MHz] (BW = 1 MHz) -> 4 µVrms
    let noise_freqs = [1.0 * kilohertz, 1.001 * megahertz];
    let noise_vals = [
        VoltageNoiseDensity::from_nv_per_rthz(4.0),
        VoltageNoiseDensity::from_nv_per_rthz(4.0),
    ];
    let noise_trace = Trace::from_slices(&noise_freqs, &noise_vals).unwrap();
    assert!((noise_trace.integrated_rms().unwrap().in_unit(microvolt) - 4.0).abs() < 1e-10);
    let psd_trace = noise_trace.map_values(VoltageNoiseDensity::psd).unwrap();
    let _: Trace<Frequency, VoltagePsd> = psd_trace.clone();
    assert!((psd_trace.integrated_rms().unwrap().in_unit(microvolt) - 4.0).abs() < 1e-10);

    // PrefixedSeries <-> Trace roundtrip
    let (px, py) = tr.to_prefixed();
    let tr_back = Trace::from_prefixed(&px, &py).unwrap();
    assert_eq!(tr_back.values(), tr.values());
}

#[test]
fn multi_column_dataset_shares_one_axis() {
    let mut ds = Dataset::new(vec![0.0 * second, 1.0 * second, 2.0 * second]).unwrap();
    ds.insert_samples("vout", &[0.0 * volt, 1.0 * volt, 2.0 * volt])
        .unwrap();
    ds.insert_samples("iout", &[0.0 * ampere, 0.5 * ampere, 1.0 * ampere])
        .unwrap();
    assert_eq!(ds.column_count(), 2);

    let v_trace = ds.trace::<Voltage>("vout").unwrap();
    let i_trace = ds.trace::<Current>("iout").unwrap();
    // Both extracted traces point to the exact same Arc<[Time]> buffer!
    assert_eq!(v_trace.axis().as_ptr(), i_trace.axis().as_ptr());
    assert_eq!(v_trace.axis().as_ptr(), ds.axis().as_ptr());
    let power: Trace<Time, Power> = v_trace.try_mul(&i_trace).unwrap();
    assert_eq!(power.values()[2], 2.0 * watt);

    #[cfg(feature = "serde")]
    {
        let json = serde_json::to_string(&ds).unwrap();
        let back: Dataset<Time> = serde_json::from_str(&json).unwrap();
        assert_eq!(back, ds);
    }
}
