//! Integration tests for spectral and lod.

use thaum::f64::*;
use thaum_series::{Trace, TraceError, align_traces};

#[test]
fn decimate_minmax_lod_preserves_envelopes_order_and_passthrough() {
    let n = 100usize;
    let xs: Vec<Time> = (0..n).map(|i| (i as f64) * millisecond).collect();
    let ys: Vec<Voltage> = (0..n)
        .map(|i| {
            let phase = 2.0 * core::f64::consts::PI * (i as f64) / 17.0;
            let spike = if i == 33 {
                12.5
            } else if i == 71 {
                -9.25
            } else {
                0.0
            };

            (phase.sin() + spike) * volt
        })
        .collect();
    let trace = Trace::new(xs.clone(), ys.clone()).unwrap();

    // Decimate into 10 buckets (10 samples each).
    let buckets = 10usize;
    let mut out_x = vec![Time::ZERO; 2 * buckets];
    let mut out_y = vec![Voltage::ZERO; 2 * buckets];

    let written = trace
        .decimate_minmax_lod_into(buckets, &mut out_x, &mut out_y)
        .unwrap();

    assert!(written >= buckets && written <= 2 * buckets);

    // Strictly monotonic x-order across emitted samples.
    for pair in out_x[..written].windows(2) {
        assert!(pair[0] < pair[1], "x not strictly increasing: {pair:?}");
    }

    // Global min and max are preserved identically.
    let (global_min, global_max) = trace.min_max();
    let dec_min = out_y[..written]
        .iter()
        .copied()
        .reduce(|a, b| if a < b { a } else { b })
        .unwrap();
    let dec_max = out_y[..written]
        .iter()
        .copied()
        .reduce(|a, b| if a > b { a } else { b })
        .unwrap();

    assert_eq!(dec_min, global_min);
    assert_eq!(dec_max, global_max);

    // Verify per-bucket min/max envelope preservation.
    let mut pos = 0usize;

    for b in 0..buckets {
        let start = b * n / buckets;
        let end = (b + 1) * n / buckets;
        let bucket_min = ys[start..end]
            .iter()
            .copied()
            .reduce(|a, b| if a < b { a } else { b })
            .unwrap();
        let bucket_max = ys[start..end]
            .iter()
            .copied()
            .reduce(|a, b| if a > b { a } else { b })
            .unwrap();

        let emitted_y = if bucket_min == bucket_max {
            let slice = &out_y[pos..pos + 1];
            pos += 1;
            slice
        } else {
            let slice = &out_y[pos..pos + 2];
            pos += 2;
            slice
        };

        assert!(emitted_y.contains(&bucket_min));
        assert!(emitted_y.contains(&bucket_max));
    }

    assert_eq!(pos, written);

    // Constant bucket emits only one point per bucket (min_idx == max_idx).
    let flat = Trace::new(xs.clone(), vec![3.3 * volt; n]).unwrap();
    let mut flat_x = vec![Time::ZERO; 2 * buckets];
    let mut flat_y = vec![Voltage::ZERO; 2 * buckets];

    let flat_written = flat
        .decimate_minmax_lod_into(buckets, &mut flat_x, &mut flat_y)
        .unwrap();

    assert_eq!(flat_written, buckets);
    assert!(flat_y[..flat_written].iter().all(|&v| v == 3.3 * volt));

    // Passthrough when len <= 2 * buckets.
    let mut full_x = vec![Time::ZERO; n + 4];
    let mut full_y = vec![Voltage::ZERO; n + 4];
    let full_written = trace
        .decimate_minmax_lod_into(50, &mut full_x, &mut full_y)
        .unwrap();

    assert_eq!(full_written, n);
    assert_eq!(&full_x[..n], xs.as_slice());
    assert_eq!(&full_y[..n], ys.as_slice());

    // Error handling and output-buffer atomicity.
    assert_eq!(
        trace.decimate_minmax_lod_into(0, &mut out_x, &mut out_y),
        Err(TraceError::Shape)
    );

    let mut short_x = [99.0 * second; 5];
    let mut short_y = [42.0 * volt; 5];

    assert_eq!(
        trace.decimate_minmax_lod_into(10, &mut short_x, &mut short_y),
        Err(TraceError::SampleCount {
            expected: 20,
            actual: 5,
        })
    );
    assert_eq!(short_x, [99.0 * second; 5]);
    assert_eq!(short_y, [42.0 * volt; 5]);

    let mut mismatched_y = [42.0 * volt; 20];

    assert_eq!(
        trace.decimate_minmax_lod_into(10, &mut short_x, &mut mismatched_y),
        Err(TraceError::SampleCount {
            expected: 5,
            actual: 20,
        })
    );
    assert_eq!(short_x, [99.0 * second; 5]);
    assert_eq!(mismatched_y, [42.0 * volt; 20]);
}

#[test]
fn resample_uniform_builds_exact_uniform_grid() {
    let xs = vec![1.0 * second, 1.5 * second, 4.0 * second, 9.0 * second];
    let ys: Vec<Voltage> = xs
        .iter()
        .map(|&t| (2.0 * t.in_unit(second) + 1.0) * volt)
        .collect();
    let trace = Trace::new(xs, ys).unwrap();

    assert_eq!(
        trace.resample_uniform(0),
        Err(TraceError::TooFewKnots { axis: 0, count: 0 })
    );
    assert_eq!(
        trace.resample_uniform(1),
        Err(TraceError::TooFewKnots { axis: 0, count: 1 })
    );

    let two = trace.resample_uniform(2).unwrap();

    assert_eq!(two.len(), 2);
    assert_eq!(two.first(), trace.first());
    assert_eq!(two.last(), trace.last());

    let resampled = trace.resample_uniform(17).unwrap();

    assert_eq!(resampled.len(), 17);
    assert_eq!(resampled.first(), trace.first());
    assert_eq!(resampled.last(), trace.last());

    for (i, (x, y)) in resampled.iter().enumerate() {
        let expected_t = 1.0 + 0.5 * (i as f64);
        let expected_v = 2.0 * expected_t + 1.0;

        assert!((x.in_unit(second) - expected_t).abs() < 1e-14);
        assert!((y.in_unit(volt) - expected_v).abs() < 1e-13);
    }
}

#[test]
fn align_traces_handles_overlapping_identical_and_disjoint_domains() {
    // Overlapping Voltage and Current traces on different knot grids.
    let t_v = [0.0 * second, 2.0 * second, 5.0 * second, 10.0 * second];
    let v_vals = [0.0 * volt, 4.0 * volt, 10.0 * volt, 20.0 * volt];
    let v_trace = Trace::from_slices(&t_v, &v_vals).unwrap();

    let t_i = [1.0 * second, 5.0 * second, 8.0 * second];
    let i_vals = [1.0 * ampere, 5.0 * ampere, 8.0 * ampere];
    let i_trace = Trace::from_slices(&t_i, &i_vals).unwrap();

    let (v_aligned, i_aligned) = align_traces(&v_trace, &i_trace).unwrap();

    let expected_axis = [1.0 * second, 2.0 * second, 5.0 * second, 8.0 * second];

    assert_eq!(v_aligned.axis(), expected_axis);
    assert_eq!(i_aligned.axis(), expected_axis);

    // Linear ramps: v(t) = 2t, i(t) = t => p(t) = 2t^2.
    let power = v_aligned.try_mul(&i_aligned).unwrap();

    for (t, p) in power.iter() {
        let ts = t.in_unit(second);
        assert!((p.in_unit(watt) - 2.0 * ts * ts).abs() < 1e-13);
    }

    // Identical domains preserve exact shared knots without duplication.
    let (v_same_a, v_same_b) = align_traces(&v_trace, &v_trace).unwrap();

    assert_eq!(v_same_a.axis(), v_trace.axis());
    assert_eq!(v_same_b.axis(), v_trace.axis());
    assert_eq!(v_same_a.values(), v_trace.values());

    // Disjoint domains and single-point touching domains are rejected with TraceError::Outside.
    let t_touch = [10.0 * second, 12.0 * second];
    let y_touch = [1.0 * volt, 2.0 * volt];
    let touch_trace = Trace::from_slices(&t_touch, &y_touch).unwrap();

    assert_eq!(
        align_traces(&v_trace, &touch_trace),
        Err(TraceError::Outside)
    );

    let t_disjoint = [11.0 * second, 15.0 * second];
    let disjoint_trace = Trace::from_slices(&t_disjoint, &y_touch).unwrap();

    assert_eq!(
        align_traces(&v_trace, &disjoint_trace),
        Err(TraceError::Outside)
    );
}

#[cfg(feature = "spectral")]
mod spectral_tests {
    use core::f64::consts::TAU;

    use thaum::Complex;
    use thaum::f64::*;
    use thaum_series::spectral::{
        Detrend, SpectralError, StftOptions, ToneMetricsOptions, WelchOptions, Window,
        analyze_tone_spectrum, fft, fft_complex, periodogram_asd, periodogram_psd, rfft, stft,
        welch_asd, welch_psd,
    };
    use thaum_series::{PrefixedSeries, Trace};

    fn uniform_times(n: usize, fs_hz: f64, t0_s: f64) -> Vec<Time> {
        (0..n)
            .map(|k| (t0_s + (k as f64) / fs_hz) * second)
            .collect()
    }

    #[test]
    fn parseval_theorem_holds_for_voltage_and_current_periodogram_psd() {
        let n = 1024usize;
        let fs_hz = 4096.0_f64;
        let df_hz = fs_hz / (n as f64);
        let times = uniform_times(n, fs_hz, 0.0);

        // Multi-tone Voltage waveform on coherent interior bins (no DC, no Nyquist).
        let volts: Vec<Voltage> = times
            .iter()
            .map(|&t| {
                let ts = t.in_unit(second);
                let v = 1.4 * (TAU * 256.0 * ts).sin()
                    + 0.6 * (TAU * 800.0 * ts).cos()
                    + 0.25 * (TAU * 1200.0 * ts + 0.3).sin();
                v * volt
            })
            .collect();
        let v_trace = Trace::new(times.clone(), volts).unwrap();

        let v_rms = PrefixedSeries::from_quantities(v_trace.values())
            .rms()
            .unwrap();
        let v_ms_time = v_rms.in_unit(volt).powi(2);

        let v_psd = periodogram_psd(&v_trace, Window::Rectangular, Detrend::None).unwrap();
        let v_asd = periodogram_asd(&v_trace, Window::Rectangular, Detrend::None).unwrap();

        let v_ms_freq_bins: f64 = v_psd.values().iter().map(|p| p.v2_per_hz() * df_hz).sum();
        let v_ms_freq_trap: f64 = v_psd
            .axis()
            .windows(2)
            .zip(v_psd.values().windows(2))
            .map(|(f, p)| {
                p[0].v2_per_hz().midpoint(p[1].v2_per_hz()) * (f[1] - f[0]).in_unit(hertz)
            })
            .sum();

        let rel_bins = (v_ms_freq_bins - v_ms_time).abs() / v_ms_time;
        let rel_trap = (v_ms_freq_trap - v_ms_time).abs() / v_ms_time;

        assert!(
            rel_bins < 1e-12,
            "Voltage Parseval (bins) rel={rel_bins:.3e}"
        );
        assert!(
            rel_trap < 1e-12,
            "Voltage Parseval (trap) rel={rel_trap:.3e}"
        );

        for (p, a) in v_psd.values().iter().zip(v_asd.values()) {
            let err = (a.v_per_rthz().powi(2) - p.v2_per_hz()).abs();
            assert!(err <= 1e-14 * p.v2_per_hz().max(1.0));
        }

        // Multi-tone Current waveform on coherent interior bins.
        let amps: Vec<Current> = times
            .iter()
            .map(|&t| {
                let ts = t.in_unit(second);
                let i = 0.015 * (TAU * 128.0 * ts).cos() - 0.008 * (TAU * 640.0 * ts).sin();
                i * ampere
            })
            .collect();
        let i_trace = Trace::new(times, amps).unwrap();

        let i_rms = PrefixedSeries::from_quantities(i_trace.values())
            .rms()
            .unwrap();
        let i_ms_time = i_rms.in_unit(ampere).powi(2);

        let i_psd = periodogram_psd(&i_trace, Window::Rectangular, Detrend::None).unwrap();
        let i_asd = periodogram_asd(&i_trace, Window::Rectangular, Detrend::None).unwrap();

        let i_ms_freq: f64 = i_psd.values().iter().map(|p| p.a2_per_hz() * df_hz).sum();
        let rel_i = (i_ms_freq - i_ms_time).abs() / i_ms_time;

        assert!(rel_i < 1e-12, "Current Parseval rel={rel_i:.3e}");

        for (p, a) in i_psd.values().iter().zip(i_asd.values()) {
            let err = (a.a_per_rthz().powi(2) - p.a2_per_hz()).abs();
            assert!(err <= 1e-14 * p.a2_per_hz().max(1.0));
        }
    }

    #[test]
    fn rfft_fft_and_fft_complex_report_typed_bins_and_peaks() {
        let n = 512usize;
        let fs_hz = 2048.0_f64;
        let tone_hz = 256.0_f64;
        let times = uniform_times(n, fs_hz, 0.0);
        let volts: Vec<Voltage> = times
            .iter()
            .map(|&t| (2.0 * (TAU * tone_hz * t.in_unit(second)).cos()) * volt)
            .collect();
        let trace = Trace::new(times, volts).unwrap();

        let spec_r = rfft(&trace).unwrap();

        assert_eq!(spec_r.len(), n / 2 + 1);
        assert!(!spec_r.is_empty());
        assert!((spec_r.sample_rate().in_unit(hertz) - fs_hz).abs() < 1e-9);
        assert!((spec_r.frequency_resolution().in_unit(hertz) - (fs_hz / n as f64)).abs() < 1e-12);
        assert!((spec_r.peak_frequency().unwrap().in_unit(hertz) - tone_hz).abs() < 1e-9);

        let mags_r = spec_r.magnitudes();
        let expected_bin = (tone_hz / (fs_hz / n as f64)).round() as usize;

        assert!((spec_r.frequencies()[expected_bin].in_unit(hertz) - tone_hz).abs() < 1e-12);
        // For A*cos(w*t) with A = 2 V, |X[k]| = A * N / 2 = N.
        assert!((mags_r[expected_bin].in_unit(volt) - n as f64).abs() < 1e-10);

        let spec_c = fft(&trace).unwrap();

        assert_eq!(spec_c.len(), n);
        assert!((spec_c.frequency_resolution().in_unit(hertz) - (fs_hz / n as f64)).abs() < 1e-12);
        assert!((spec_c.peak_frequency().unwrap().in_unit(hertz).abs() - tone_hz).abs() < 1e-9);

        let mags_c = spec_c.magnitudes();

        assert!((mags_c[expected_bin].in_unit(volt) - n as f64).abs() < 1e-10);
        assert!((mags_c[n - expected_bin].in_unit(volt) - n as f64).abs() < 1e-10);
        assert!((spec_c.frequencies()[n - expected_bin].in_unit(hertz) + tone_hz).abs() < 1e-12);

        // Complex exponential at negative frequency -192 Hz verifies signed two-sided peak.
        let neg_hz = -192.0_f64;
        let iq: Vec<Complex<Voltage>> = (0..n)
            .map(|k| {
                let ph = TAU * neg_hz * (k as f64) / fs_hz;
                Complex::new((3.0 * ph.cos()) * volt, (3.0 * ph.sin()) * volt)
            })
            .collect();

        let spec_iq = fft_complex(&iq, fs_hz * hertz).unwrap();

        assert_eq!(spec_iq.len(), n);
        assert!((spec_iq.peak_frequency().unwrap().in_unit(hertz) - neg_hz).abs() < 1e-9);

        // Validation errors on fft_complex.
        assert_eq!(
            fft_complex::<Voltage>(&[], fs_hz * hertz),
            Err(SpectralError::TooShort)
        );
        assert_eq!(
            fft_complex(&iq, 0.0 * hertz),
            Err(SpectralError::InvalidSpacing)
        );
        assert_eq!(
            fft_complex(&iq, -10.0 * hertz),
            Err(SpectralError::InvalidSpacing)
        );

        let bad_iq = [Complex::new(f64::NAN * volt, 0.0 * volt)];

        assert_eq!(
            fft_complex(&bad_iq, fs_hz * hertz),
            Err(SpectralError::NonFinite)
        );
    }

    #[test]
    fn non_uniform_time_axis_is_rejected() {
        let mut times = uniform_times(64, 1000.0, 0.0);
        // Perturb one step by 5% (far above the 1e-6 relative tolerance).
        times[20] += 0.000_05 * second;

        let volts = vec![1.0 * volt; 64];
        let trace = Trace::new(times, volts).unwrap();

        assert_eq!(rfft(&trace), Err(SpectralError::NonUniformAxis));
        assert_eq!(fft(&trace), Err(SpectralError::NonUniformAxis));
        assert_eq!(
            welch_psd(&trace, WelchOptions::new(32)),
            Err(SpectralError::NonUniformAxis)
        );
        assert_eq!(
            welch_asd(&trace, WelchOptions::new(32)),
            Err(SpectralError::NonUniformAxis)
        );
        assert_eq!(
            periodogram_psd(&trace, Window::Hann, Detrend::Constant),
            Err(SpectralError::NonUniformAxis)
        );
        assert_eq!(
            stft(&trace, StftOptions::new(16, 8)),
            Err(SpectralError::NonUniformAxis)
        );
        assert_eq!(
            analyze_tone_spectrum(&trace, ToneMetricsOptions::coherent()),
            Err(SpectralError::NonUniformAxis)
        );
    }

    #[test]
    fn welch_psd_and_asd_are_consistent_for_voltage_and_current() {
        let n = 2048usize;
        let fs_hz = 8192.0_f64;
        let times = uniform_times(n, fs_hz, 0.0);

        let volts: Vec<Voltage> = times
            .iter()
            .map(|&t| {
                let ts = t.in_unit(second);
                (1.0 * (TAU * 512.0 * ts).sin() + 0.2 * (TAU * 1536.0 * ts).cos()) * volt
            })
            .collect();
        let v_trace = Trace::new(times.clone(), volts).unwrap();

        let opts = WelchOptions::new(256)
            .with_overlap(128)
            .with_window(Window::Hann)
            .with_detrend(Detrend::Constant);

        let psd = welch_psd(&v_trace, opts).unwrap();
        let asd = welch_asd(&v_trace, opts).unwrap();

        assert_eq!(psd.axis(), asd.axis());
        assert_eq!(psd.len(), 256 / 2 + 1);

        for (p, a) in psd.values().iter().zip(asd.values()) {
            let p_si = p.v2_per_hz();
            let a_sq = a.v_per_rthz().powi(2);

            assert!((a_sq - p_si).abs() <= 1e-14 * p_si.max(1.0));
        }

        // Peak PSD bin is at 512 Hz.
        let (_, peak_f, _) = psd.argmax();

        assert!((peak_f.in_unit(hertz) - 512.0).abs() < 1e-9);

        // Current trace consistency as well.
        let amps: Vec<Current> = times
            .iter()
            .map(|&t| (0.05 * (TAU * 1024.0 * t.in_unit(second)).sin()) * ampere)
            .collect();
        let i_trace = Trace::new(times, amps).unwrap();

        let i_psd = welch_psd(&i_trace, opts).unwrap();
        let i_asd = welch_asd(&i_trace, opts).unwrap();

        assert_eq!(i_psd.axis(), i_asd.axis());

        for (p, a) in i_psd.values().iter().zip(i_asd.values()) {
            let p_si = p.a2_per_hz();
            let a_sq = a.a_per_rthz().powi(2);

            assert!((a_sq - p_si).abs() <= 1e-14 * p_si.max(1.0));
        }
    }

    #[test]
    fn stft_shifts_frame_times_and_tracks_stepped_tone_frequency() {
        let n = 512usize;
        let fs_hz = 1024.0_f64;
        let t0_s = 0.025_f64;
        let times = uniform_times(n, fs_hz, t0_s);

        // First half at 128 Hz, second half at 320 Hz.
        let volts: Vec<Voltage> = (0..n)
            .map(|k| {
                let t_rel = (k as f64) / fs_hz;
                let freq = if k < n / 2 { 128.0 } else { 320.0 };
                (TAU * freq * t_rel).sin() * volt
            })
            .collect();
        let trace = Trace::new(times, volts).unwrap();

        let opts = StftOptions::new(64, 32)
            .with_window(Window::Hann)
            .with_center(false);
        let spec = stft(&trace, opts).unwrap();

        assert_eq!(spec.signal_len(), n);
        assert_eq!(spec.freq_bins(), 64 / 2 + 1);
        assert_eq!(spec.num_frames(), (n - 64) / 32 + 1);
        assert_eq!(spec.frequencies().len(), spec.freq_bins());
        assert_eq!(spec.times().len(), spec.num_frames());

        // First uncentered frame center is at t0 + (win_len / 2) / fs.
        let expected_first_t = t0_s + 32.0 / fs_hz;

        assert!((spec.times()[0].in_unit(second) - expected_first_t).abs() < 1e-12);

        // Peak frequency in an early frame (frame 2) is 128 Hz; late frame is 320 Hz.
        let peak_freq_of = |frame_idx: usize| -> Frequency {
            let frame = spec.frame(frame_idx);
            let (best_k, _) = frame
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| {
                    let ma = a.re.in_unit(volt).hypot(a.im.in_unit(volt));
                    let mb = b.re.in_unit(volt).hypot(b.im.in_unit(volt));
                    ma.total_cmp(&mb)
                })
                .unwrap();

            spec.frequencies()[best_k]
        };

        assert!((peak_freq_of(2).in_unit(hertz) - 128.0).abs() < 1e-9);
        assert!((peak_freq_of(spec.num_frames() - 2).in_unit(hertz) - 320.0).abs() < 1e-9);
    }

    #[test]
    fn analyze_tone_spectrum_returns_accurate_typed_metrics() {
        let n = 4096usize;
        let fs_hz = 4096.0_f64;
        let times = uniform_times(n, fs_hz, 0.0);

        // Coherent bins (df = 1 Hz):
        // - fundamental at 64 Hz, amplitude 1.0 V (P = 0.5)
        // - 2nd harmonic at 128 Hz, amplitude 0.01 V (-40 dBc)
        // - 3rd harmonic at 192 Hz, amplitude 0.001 V (-60 dBc)
        // - non-harmonic tone at 500 Hz, amplitude 0.001 V (noise power ratio 1e-6 => SNR = 60 dB)
        let volts: Vec<Voltage> = times
            .iter()
            .map(|&t| {
                let ts = t.in_unit(second);
                let v = 1.0 * (TAU * 64.0 * ts).sin()
                    + 0.01 * (TAU * 128.0 * ts).sin()
                    + 0.001 * (TAU * 192.0 * ts).sin()
                    + 0.001 * (TAU * 500.0 * ts).sin();
                v * volt
            })
            .collect();
        let trace = Trace::new(times, volts).unwrap();

        let metrics = analyze_tone_spectrum(&trace, ToneMetricsOptions::coherent()).unwrap();

        let expected_thd_db = 10.0 * (1.01e-4_f64).log10();
        let expected_snr_db = 10.0 * (1.0e6_f64).log10();
        let expected_sinad_db = 10.0 * (1.0 / 1.02e-4_f64).log10();
        let expected_enob = (expected_sinad_db - 1.760_912_590_556_812_4) / 6.020_599_913_279_624;

        assert!((metrics.fundamental_frequency.in_unit(hertz) - 64.0).abs() < 1e-3);
        assert!((metrics.snr.value() - expected_snr_db).abs() < 1e-4);
        assert!((metrics.thd.value() - expected_thd_db).abs() < 1e-4);
        assert!((metrics.sinad.value() - expected_sinad_db).abs() < 1e-4);
        assert!((metrics.sfdr.value() - 40.0).abs() < 1e-4);
        assert!((metrics.enob - expected_enob).abs() < 1e-4);
        assert!((metrics.worst_spur_frequency.in_unit(hertz) - 128.0).abs() < 1e-9);
        assert!((metrics.worst_spur_level.value() - (-40.0)).abs() < 1e-4);

        assert_eq!(metrics.harmonic_frequencies.len(), 4);
        assert_eq!(metrics.harmonic_levels.len(), 4);
        assert!((metrics.harmonic_frequencies[0].in_unit(hertz) - 128.0).abs() < 1e-9);
        assert!((metrics.harmonic_frequencies[1].in_unit(hertz) - 192.0).abs() < 1e-9);
        assert!((metrics.harmonic_levels[0].value() - (-40.0)).abs() < 1e-4);
        assert!((metrics.harmonic_levels[1].value() - (-60.0)).abs() < 1e-4);
    }
}
