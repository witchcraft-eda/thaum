//! Integration tests for `CornerSeries`, `WaveformPyramid`, `EyeGrid`, and opt-in
//! Apache Arrow / Parquet columnar I/O.

use std::sync::Arc;
use std::time::{Duration, Instant};

use thaum::f64::*;
use thaum_series::{
    CornerSeries, CornerTag, EyeGrid, EyeGridOptions, SeriesError, Trace, TraceError,
    WaveformPyramid,
};

#[test]
fn corner_series_pvt_and_monte_carlo_envelopes() {
    // --- Part 1: Aligned PVT corners ---
    let n = 101usize;
    let axis: Vec<Time> = (0..n).map(|i| (i as f64 * 0.1) * nanosecond).collect();

    let mut pvt = CornerSeries::new(axis.clone()).unwrap();

    let v_tt: Vec<Voltage> = (0..n)
        .map(|i| {
            let t_ns = i as f64 * 0.1;
            (1.0 - (-t_ns / 2.0).exp()) * volt
        })
        .collect();

    let mut v_ss: Vec<Voltage> = v_tt.iter().map(|&v| v - 0.12 * volt).collect();
    let mut v_ff: Vec<Voltage> = v_tt.iter().map(|&v| v + 0.08 * volt).collect();

    // Inject clear worst-case global extrema on distinct corners.
    v_ss[15] = -0.35 * volt;
    v_ff[82] = 1.45 * volt;

    pvt.push_corner(CornerTag::pvt("tt_25c"), v_tt.clone())
        .unwrap();
    pvt.push_corner(CornerTag::pvt("ss_125c"), v_ss.clone())
        .unwrap();
    pvt.push_corner(CornerTag::pvt("ff_m40c"), v_ff.clone())
        .unwrap();

    assert_eq!(pvt.len(), n);
    assert!(!pvt.is_empty());
    assert_eq!(pvt.corner_count(), 3);

    let tag_names: Vec<&str> = pvt.tags().map(|t| t.name.as_str()).collect();
    assert_eq!(tag_names, vec!["tt_25c", "ss_125c", "ff_m40c"]);

    let (ss_tag, ss_trace) = pvt.corner_by_name("ss_125c").unwrap();
    assert_eq!(ss_tag.name, "ss_125c");
    assert_eq!(ss_tag.seed, None);
    assert_eq!(ss_trace.values(), v_ss.as_slice());

    let (idx0_tag, _) = pvt.corner(0).unwrap();
    assert_eq!(idx0_tag.name, "tt_25c");
    assert!(pvt.corner(99).is_none());

    let min_trace = pvt.min_trace().unwrap();
    let max_trace = pvt.max_trace().unwrap();
    let mean_trace = pvt.mean_trace().unwrap();

    for i in 0..n {
        let expected_min = v_tt[i]
            .in_unit(volt)
            .min(v_ss[i].in_unit(volt))
            .min(v_ff[i].in_unit(volt));
        let expected_max = v_tt[i]
            .in_unit(volt)
            .max(v_ss[i].in_unit(volt))
            .max(v_ff[i].in_unit(volt));
        let expected_mean =
            (v_tt[i].in_unit(volt) + v_ss[i].in_unit(volt) + v_ff[i].in_unit(volt)) / 3.0;

        assert!((min_trace.values()[i].in_unit(volt) - expected_min).abs() < 1e-15);
        assert!((max_trace.values()[i].in_unit(volt) - expected_max).abs() < 1e-15);
        assert!((mean_trace.values()[i].in_unit(volt) - expected_mean).abs() < 1e-14);
    }

    let (wc_min_tag, wc_min_idx, wc_min_x, wc_min_y) = pvt.worst_case_min_corner().unwrap();
    assert_eq!(wc_min_tag.name, "ss_125c");
    assert_eq!(wc_min_idx, 15);
    assert_eq!(wc_min_x, axis[15]);
    assert_eq!(wc_min_y, -0.35 * volt);

    let (wc_max_tag, wc_max_idx, wc_max_x, wc_max_y) = pvt.worst_case_max_corner().unwrap();
    assert_eq!(wc_max_tag.name, "ff_m40c");
    assert_eq!(wc_max_idx, 82);
    assert_eq!(wc_max_x, axis[82]);
    assert_eq!(wc_max_y, 1.45 * volt);

    // Envelope pyramids share the exact same axis Arc and enclose all corners.
    let (min_pyr, max_pyr) = pvt.envelope_pyramids(4).unwrap();
    assert!(Arc::ptr_eq(&min_pyr.shared_axis(), &pvt.shared_axis()));
    assert!(Arc::ptr_eq(&max_pyr.shared_axis(), &pvt.shared_axis()));

    let (_, min_q) = min_pyr.query_viewport(axis[0], axis[n - 1], 16).unwrap();
    let (_, max_q) = max_pyr.query_viewport(axis[0], axis[n - 1], 16).unwrap();
    let pyr_min = min_q
        .iter()
        .map(|v| v.in_unit(volt))
        .fold(f64::INFINITY, f64::min);
    let pyr_max = max_q
        .iter()
        .map(|v| v.in_unit(volt))
        .fold(f64::NEG_INFINITY, f64::max);
    assert_eq!(pyr_min, -0.35);
    assert_eq!(pyr_max, 1.45);

    // Zero-allocation envelope decimation.
    let mut out_x = vec![0.0 * nanosecond; 10];
    let mut out_min = vec![0.0 * volt; 10];
    let mut out_max = vec![0.0 * volt; 10];
    let written = pvt
        .decimate_envelope_into(10, &mut out_x, &mut out_min, &mut out_max)
        .unwrap();
    assert_eq!(written, 10);

    for w in out_x.windows(2) {
        assert!(w[0] < w[1]);
    }

    let dec_min = out_min
        .iter()
        .map(|v| v.in_unit(volt))
        .fold(f64::INFINITY, f64::min);
    let dec_max = out_max
        .iter()
        .map(|v| v.in_unit(volt))
        .fold(f64::NEG_INFINITY, f64::max);
    assert_eq!(dec_min, -0.35);
    assert_eq!(dec_max, 1.45);

    // --- Part 2: 11 Monte Carlo trials (exact analytical mean, std_dev, 3-sigma, p01-p99) ---
    let mut mc = CornerSeries::from_shared_axis(pvt.shared_axis()).unwrap();

    for k in 0..11u64 {
        let delta_mv = (k as f64 - 5.0) * 10.0;
        let vals: Vec<Voltage> = (0..n)
            .map(|i| (1000.0 + i as f64 + delta_mv) * millivolt)
            .collect();

        mc.push_corner(CornerTag::monte_carlo(k), vals).unwrap();
    }

    assert_eq!(mc.corner_count(), 11);
    assert_eq!(mc.tags().next().unwrap().name, "mc_0000");
    assert_eq!(mc.tags().next().unwrap().seed, Some(0));

    let mc_mean = mc.mean_trace().unwrap();
    let mc_std = mc.std_dev_trace().unwrap();
    let band_3sigma = mc.sigma_band(3.0).unwrap();
    let band_q = mc.quantile_band(0.01, 0.99).unwrap();

    // Sample std dev of [-50, -40, ..., +50] mV with N - 1 = 10 is sqrt(1100) mV.
    let expected_sigma_v = 1100.0_f64.sqrt() * 1e-3;

    for i in 0..n {
        let base_v = (1000.0 + i as f64) * 1e-3;

        assert!((mc_mean.values()[i].in_unit(volt) - base_v).abs() < 1e-12);
        assert!((mc_std.values()[i].in_unit(volt) - expected_sigma_v).abs() < 1e-12);

        assert!(
            (band_3sigma.lower.values()[i].in_unit(volt) - (base_v - 3.0 * expected_sigma_v)).abs()
                < 1e-12
        );
        assert!((band_3sigma.center.values()[i].in_unit(volt) - base_v).abs() < 1e-12);
        assert!(
            (band_3sigma.upper.values()[i].in_unit(volt) - (base_v + 3.0 * expected_sigma_v)).abs()
                < 1e-12
        );

        // R-7 quantiles on 11 sorted offsets [-50..=+50] mV: p01 = -49 mV, p50 = 0, p99 = +49 mV.
        assert!((band_q.lower.values()[i].in_unit(volt) - (base_v - 0.049)).abs() < 1e-12);
        assert!((band_q.center.values()[i].in_unit(volt) - base_v).abs() < 1e-12);
        assert!((band_q.upper.values()[i].in_unit(volt) - (base_v + 0.049)).abs() < 1e-12);
    }

    // --- Part 3: Unaligned corner traces aligned via linear interpolation ---
    let tr_a = Trace::new(
        vec![0.0 * nanosecond, 4.0 * nanosecond, 10.0 * nanosecond],
        vec![0.0 * volt, 0.4 * volt, 1.0 * volt],
    )
    .unwrap();
    let tr_b = Trace::new(
        vec![
            1.0 * nanosecond,
            3.0 * nanosecond,
            7.0 * nanosecond,
            11.0 * nanosecond,
        ],
        vec![0.2 * volt, 0.6 * volt, 1.4 * volt, 2.2 * volt],
    )
    .unwrap();
    let tr_c = Trace::new(
        vec![0.5 * nanosecond, 5.0 * nanosecond, 9.5 * nanosecond],
        vec![0.5 * volt, 0.5 * volt, 0.5 * volt],
    )
    .unwrap();

    let aligned = CornerSeries::from_aligned_traces(&[
        (CornerTag::pvt("a"), tr_a),
        (CornerTag::pvt("b"), tr_b),
        (CornerTag::pvt("c"), tr_c),
    ])
    .unwrap();

    // Overlap domain is [1 ns, 9.5 ns] with merged knots [1, 3, 4, 5, 7, 9.5] ns.
    let expected_knots_ns = [1.0, 3.0, 4.0, 5.0, 7.0, 9.5];
    assert_eq!(aligned.len(), expected_knots_ns.len());

    for (got, &exp_ns) in aligned.axis().iter().zip(&expected_knots_ns) {
        assert!((got.in_unit(nanosecond) - exp_ns).abs() < 1e-12);
    }

    let (_, aligned_a) = aligned.corner_by_name("a").unwrap();
    let (_, aligned_b) = aligned.corner_by_name("b").unwrap();

    for (i, &t_ns) in expected_knots_ns.iter().enumerate() {
        assert!((aligned_a.values()[i].in_unit(volt) - 0.1 * t_ns).abs() < 1e-12);
        assert!((aligned_b.values()[i].in_unit(volt) - 0.2 * t_ns).abs() < 1e-12);
    }

    // --- Part 4: Error validation ---
    let empty = CornerSeries::<Time, Voltage>::new(axis.clone()).unwrap();
    assert!(matches!(
        empty.min_trace(),
        Err(SeriesError::InvalidTrace(TraceError::Shape))
    ));
    assert!(empty.worst_case_min_corner().is_none());
    assert!(matches!(
        mc.sigma_band(-1.0),
        Err(SeriesError::InvalidTrace(TraceError::Outside))
    ));
    assert!(matches!(
        mc.sigma_band(f64::NAN),
        Err(SeriesError::InvalidTrace(TraceError::NonFinite))
    ));
    assert!(matches!(
        mc.quantile_band(0.8, 0.2),
        Err(SeriesError::InvalidTrace(TraceError::Outside))
    ));
}

#[test]
fn waveform_pyramid_exact_containment_with_needle_glitches() {
    let n = 100_000usize;
    let dt_s = 10.0e-12; // 10 ps per sample -> 1 us total

    let xs: Vec<Time> = (0..n).map(|i| (i as f64 * dt_s) * second).collect();
    let mut ys: Vec<Voltage> = (0..n)
        .map(|i| {
            let t = i as f64 / n as f64;
            let sig = 0.6 * (2.0 * std::f64::consts::PI * 17.0 * t).sin()
                + 0.25 * (2.0 * std::f64::consts::PI * 313.0 * t).cos();
            sig * volt
        })
        .collect();

    // Inject narrow 1-sample glitch spikes across interior and bucket-boundary indices.
    let glitches: [(usize, f64); 6] = [
        (17, 4.15),
        (17_321, 5.75),
        (32_768, -4.90),
        (53_889, -4.25),
        (88_003, 6.10),
        (99_991, -3.90),
    ];

    for (idx, v) in glitches {
        ys[idx] = v * volt;
    }

    let trace = Trace::new(xs.clone(), ys.clone()).unwrap();
    let pyr4 = WaveformPyramid::from_trace(&trace, 4).unwrap();
    let pyr8 = WaveformPyramid::from_trace(&trace, 8).unwrap();

    assert_eq!(pyr4.fanout(), 4);
    assert_eq!(pyr4.len(), n);
    assert!(!pyr4.is_empty());
    assert_eq!(pyr4.domain(), (xs[0], xs[n - 1]));
    assert!(pyr4.level_count() >= 8);
    assert_eq!(pyr4.level_len(0), Some(n));
    assert_eq!(pyr4.level_len(pyr4.level_count() - 1), Some(1));
    assert!(pyr4.level_buckets(0).is_none());
    assert!(pyr4.level_buckets(1).is_some());

    // Verify arbitrary viewports strictly contain the exact raw min & max.
    let viewports: [(usize, usize); 10] = [
        (0, n - 1),
        (0, 50_000),
        (17_000, 18_000),
        (17_300, 17_350),
        (32_700, 60_000),
        (53_889, 88_003),
        (1, n - 2),
        (12_345, 98_765),
        (87_990, 99_995),
        (40_000, 40_050),
    ];

    for pyr in [&pyr4, &pyr8] {
        for &(i0, i1) in &viewports {
            let t0 = xs[i0];
            let t1 = xs[i1];

            let mut true_min = f64::INFINITY;
            let mut true_max = f64::NEG_INFINITY;

            for y in &ys[i0..=i1] {
                let v = y.in_unit(volt);
                true_min = true_min.min(v);
                true_max = true_max.max(v);
            }

            for buckets in [16usize, 64, 256, 1024] {
                let (qx, qy) = pyr.query_viewport(t0, t1, buckets).unwrap();

                assert!(!qx.is_empty());
                assert_eq!(qx.len(), qy.len());
                assert!(qx.len() <= 2 * buckets);

                for &x in &qx {
                    assert!(x >= t0 && x <= t1);
                }

                for w in qx.windows(2) {
                    assert!(w[0] < w[1], "viewport output must be strictly ascending");
                }

                let got_min = qy
                    .iter()
                    .map(|y| y.in_unit(volt))
                    .fold(f64::INFINITY, f64::min);
                let got_max = qy
                    .iter()
                    .map(|y| y.in_unit(volt))
                    .fold(f64::NEG_INFINITY, f64::max);

                assert_eq!(
                    got_min, true_min,
                    "missed exact minimum in viewport [{i0}, {i1}] with {buckets} buckets"
                );
                assert_eq!(
                    got_max, true_max,
                    "missed exact maximum in viewport [{i0}, {i1}] with {buckets} buckets"
                );
            }
        }
    }

    // Empty viewport strictly between two adjacent knots returns 0 samples cleanly.
    let between_lo = (1.25 * dt_s) * second;
    let between_hi = (1.75 * dt_s) * second;
    let (empty_x, empty_y) = pyr4.query_viewport(between_lo, between_hi, 32).unwrap();
    assert!(empty_x.is_empty());
    assert!(empty_y.is_empty());

    // Coarse level materialization preserves exact global extrema.
    let top_level = pyr4.level_count() - 1;
    let mut lx = vec![0.0 * second; 4];
    let mut ly = vec![0.0 * volt; 4];
    let top_written = pyr4
        .decimate_level_into(top_level, &mut lx, &mut ly)
        .unwrap();
    assert_eq!(top_written, 2);

    let top_min = ly[..top_written]
        .iter()
        .map(|y| y.in_unit(volt))
        .fold(f64::INFINITY, f64::min);
    let top_max = ly[..top_written]
        .iter()
        .map(|y| y.in_unit(volt))
        .fold(f64::NEG_INFINITY, f64::max);
    assert_eq!(top_min, -4.90);
    assert_eq!(top_max, 6.10);

    // Invalid arguments fail cleanly without mutating caller buffers.
    assert!(matches!(
        WaveformPyramid::from_trace(&trace, 1),
        Err(TraceError::Shape)
    ));
    let mut small_x = vec![99.0 * second; 2];
    let mut small_y = vec![99.0 * volt; 2];
    assert!(matches!(
        pyr4.query_viewport_into(xs[0], xs[n - 1], 16, &mut small_x, &mut small_y),
        Err(TraceError::SampleCount { .. })
    ));
    assert_eq!(small_x, vec![99.0 * second; 2]);
    assert_eq!(small_y, vec![99.0 * volt; 2]);
}

#[test]
fn waveform_pyramid_200k_viewport_query_speed_and_zero_realloc() {
    let n = 200_000usize;
    let xs: Vec<Time> = (0..n).map(|i| (i as f64) * picosecond).collect();
    let mut ys: Vec<Voltage> = (0..n)
        .map(|i| ((i as f64 * 0.013).sin() * 0.5) * volt)
        .collect();

    ys[142_857] = 3.25 * volt;
    ys[57_143] = -2.75 * volt;

    let pyr = WaveformPyramid::new(xs.clone(), ys, 4).unwrap();

    let target_buckets = 1024usize;
    let mut out_x = vec![0.0 * picosecond; target_buckets * 2];
    let mut out_y = vec![0.0 * volt; target_buckets * 2];
    let ptr_x = out_x.as_ptr();
    let ptr_y = out_y.as_ptr();

    let start = Instant::now();
    let written = pyr
        .query_viewport_into(xs[0], xs[n - 1], target_buckets, &mut out_x, &mut out_y)
        .unwrap();
    let elapsed = start.elapsed();

    assert_eq!(out_x.as_ptr(), ptr_x);
    assert_eq!(out_y.as_ptr(), ptr_y);
    assert!(written > 0 && written <= target_buckets * 2);
    assert!(
        elapsed < Duration::from_millis(16),
        "200k pyramid viewport query took {elapsed:?}, expected < 16 ms"
    );

    let got_min = out_y[..written]
        .iter()
        .map(|v| v.in_unit(volt))
        .fold(f64::INFINITY, f64::min);
    let got_max = out_y[..written]
        .iter()
        .map(|v| v.in_unit(volt))
        .fold(f64::NEG_INFINITY, f64::max);
    assert_eq!(got_min, -2.75);
    assert_eq!(got_max, 3.25);
}

#[test]
fn eye_grid_nrz_prbs_eye_height_width_and_validation() {
    // Generate a 63-bit maximal-length PRBS-6 NRZ waveform at 10 Gbps (UI = 100 ps)
    // with 15 ps linear rise/fall transitions, +/-15 mV rail noise, and +/-5 ps edge jitter.
    let ui_ps = 100.0_f64;
    let tr_ps = 15.0_f64;
    let half_tr_ps = tr_ps * 0.5;
    let num_bits = 63usize;

    let mut lfsr: u8 = 0b101_011;
    let mut bits = Vec::with_capacity(num_bits + 2);
    bits.push(0u8);

    for _ in 0..num_bits {
        let bit = lfsr & 1;
        bits.push(bit);
        let feedback = ((lfsr >> 5) ^ (lfsr >> 4)) & 1;
        lfsr = ((lfsr << 1) | feedback) & 0x3F;
    }

    bits.push(1u8);

    // Deterministic per-edge jitter in [-5 ps, +5 ps] and per-bit level offset in [-15 mV, +15 mV].
    let edge_jitter = |k: usize| -> f64 {
        let h = ((k as u64).wrapping_mul(6364136223846793005).wrapping_add(1)) >> 33;
        let u = (h as f64) / ((1u64 << 31) as f64) - 0.5;
        u * 10.0
    };

    let rail_noise = |k: usize| -> f64 {
        let h = ((k as u64)
            .wrapping_mul(2862933555777941757)
            .wrapping_add(3037000493))
            >> 33;
        let u = (h as f64) / ((1u64 << 31) as f64) - 0.5;
        u * 0.030
    };

    let samples_per_ui = 50usize;
    let total_samples = num_bits * samples_per_ui + 1;
    let mut xs = Vec::with_capacity(total_samples);
    let mut ys = Vec::with_capacity(total_samples);

    for s in 0..total_samples {
        let t_ps = (s as f64) * (ui_ps / samples_per_ui as f64);
        let bit_idx = ((t_ps / ui_ps).floor() as usize).min(num_bits - 1);
        let local_ps = t_ps - (bit_idx as f64) * ui_ps;

        let cur_lvl = (bits[bit_idx + 1] as f64) + rail_noise(bit_idx + 1);
        let prev_lvl = (bits[bit_idx] as f64) + rail_noise(bit_idx);
        let next_lvl = (bits[bit_idx + 2] as f64) + rail_noise(bit_idx + 2);

        let left_edge = edge_jitter(bit_idx);
        let right_edge = ui_ps + edge_jitter(bit_idx + 1);

        let v = if local_ps < left_edge + half_tr_ps {
            let alpha = ((local_ps - (left_edge - half_tr_ps)) / tr_ps).clamp(0.0, 1.0);
            prev_lvl + alpha * (cur_lvl - prev_lvl)
        } else if local_ps > right_edge - half_tr_ps {
            let alpha = ((local_ps - (right_edge - half_tr_ps)) / tr_ps).clamp(0.0, 1.0);
            cur_lvl + alpha * (next_lvl - cur_lvl)
        } else {
            cur_lvl
        };

        xs.push(t_ps * picosecond);
        ys.push(v * volt);
    }

    let trace = Trace::new(xs, ys).unwrap();
    let opts = EyeGridOptions::new(ui_ps * picosecond, 200, 100);
    let grid = EyeGrid::from_trace(&trace, opts).unwrap();

    assert_eq!(grid.time_bins(), 200);
    assert_eq!(grid.value_bins(), 100);
    assert_eq!(grid.unit_interval(), ui_ps * picosecond);
    assert_eq!(grid.span_uis(), 2.0);
    assert!(grid.total_hits() > 0);
    assert_eq!(grid.counts().iter().sum::<u64>(), grid.total_hits());
    assert!(grid.max_count() > 0);
    assert!(grid.count_at(0, 0).is_some());
    assert!(grid.count_at(200, 0).is_none());
    assert!(grid.bin_center_x(100).is_some());
    assert!(grid.bin_center_y(50).is_some());

    let eye_h = grid.eye_height().expect("clean NRZ eye must have height");
    let eye_w = grid.eye_width().expect("clean NRZ eye must have width");
    let (t_center, v_center) = grid.eye_center().expect("clean NRZ eye must have center");

    let height_v = eye_h.in_unit(volt);
    let width_ui = eye_w.in_unit(picosecond) / ui_ps;
    let center_v = v_center.in_unit(volt);
    let center_ui = t_center.in_unit(picosecond) / ui_ps;

    assert!(
        (0.80..=1.00).contains(&height_v),
        "expected eye height in [0.80, 1.00] V, got {height_v:.4} V"
    );
    assert!(
        (0.70..=0.95).contains(&width_ui),
        "expected eye width in [0.70, 0.95] UI, got {width_ui:.4} UI"
    );
    assert!(
        (0.45..=0.55).contains(&center_v),
        "expected eye vertical center near 0.50 V, got {center_v:.4} V"
    );
    assert!(
        (0.35..=0.65).contains(&center_ui) || (1.35..=1.65).contains(&center_ui),
        "expected eye horizontal center near 0.5 or 1.5 UI, got {center_ui:.4} UI"
    );

    // Flat DC trace has no enclosed eye opening.
    let dc = Trace::new(
        vec![0.0 * picosecond, 200.0 * picosecond],
        vec![0.5 * volt, 0.5 * volt],
    )
    .unwrap();
    let dc_grid = EyeGrid::from_trace(&dc, opts).unwrap();
    assert!(dc_grid.eye_height().is_none());
    assert!(dc_grid.eye_width().is_none());
    assert!(dc_grid.eye_center().is_none());

    // Invalid option combinations must fail cleanly.
    let mut bad_ui = opts;
    bad_ui.unit_interval = 0.0 * picosecond;
    assert!(matches!(
        EyeGrid::from_trace(&trace, bad_ui),
        Err(TraceError::Outside)
    ));

    let mut bad_bins = opts;
    bad_bins.time_bins = 2;
    assert!(matches!(
        EyeGrid::from_trace(&trace, bad_bins),
        Err(TraceError::Shape)
    ));

    let mut bad_sub = opts;
    bad_sub.subsamples_per_segment = 0;
    assert!(matches!(
        EyeGrid::from_trace(&trace, bad_sub),
        Err(TraceError::Shape)
    ));

    let mut bad_bounds = opts;
    bad_bounds.value_bounds = Some((1.0 * volt, 0.0 * volt));
    assert!(matches!(
        EyeGrid::from_trace(&trace, bad_bounds),
        Err(TraceError::Outside)
    ));
}

#[cfg(feature = "arrow")]
mod arrow_tests {
    use thaum::f64::*;
    use thaum_series::arrow_io::{
        META_AXIS_COLUMN, META_LOD_FANOUT, META_LOD_LEVEL, META_PREFIX, META_QUANTITY_KIND,
        META_UNIT, dataset_from_record_batch, dataset_to_record_batch, pyramid_to_record_batches,
        trace_from_record_batch, trace_to_record_batch,
    };
    use thaum_series::{Dataset, Trace, WaveformPyramid};

    #[test]
    fn arrow_dataset_trace_and_pyramid_roundtrip() {
        let n = 64usize;
        let times: Vec<Time> = (0..n).map(|i| (i as f64 * 2.0) * nanosecond).collect();
        let voltages: Vec<Voltage> = (0..n)
            .map(|i| (100.0 + (i as f64) * 5.0) * millivolt)
            .collect();
        let currents: Vec<Current> = (0..n)
            .map(|i| (2.0 + (i as f64) * 0.5) * milliampere)
            .collect();

        let mut ds = Dataset::new(times.clone()).unwrap();
        ds.insert_samples("vout", &voltages).unwrap();
        ds.insert_samples("iout", &currents).unwrap();

        let batch = dataset_to_record_batch(&ds, "time").unwrap();
        let schema = batch.schema();

        assert_eq!(
            schema.metadata().get(META_AXIS_COLUMN).map(String::as_str),
            Some("time")
        );

        let time_field = schema.field_with_name("time").unwrap();
        assert_eq!(
            time_field.metadata().get(META_UNIT).map(String::as_str),
            Some("s")
        );
        assert_eq!(
            time_field.metadata().get(META_PREFIX).map(String::as_str),
            Some("n")
        );
        assert_eq!(
            time_field
                .metadata()
                .get(META_QUANTITY_KIND)
                .map(String::as_str),
            Some("time")
        );

        let vout_field = schema.field_with_name("vout").unwrap();
        assert_eq!(
            vout_field.metadata().get(META_UNIT).map(String::as_str),
            Some("V")
        );
        assert_eq!(
            vout_field.metadata().get(META_PREFIX).map(String::as_str),
            Some("m")
        );
        assert_eq!(
            vout_field
                .metadata()
                .get(META_QUANTITY_KIND)
                .map(String::as_str),
            Some("voltage")
        );

        let iout_field = schema.field_with_name("iout").unwrap();
        assert_eq!(
            iout_field.metadata().get(META_UNIT).map(String::as_str),
            Some("A")
        );
        assert_eq!(
            iout_field.metadata().get(META_PREFIX).map(String::as_str),
            Some("m")
        );
        assert_eq!(
            iout_field
                .metadata()
                .get(META_QUANTITY_KIND)
                .map(String::as_str),
            Some("current")
        );

        let ds_back = dataset_from_record_batch::<Time>(&batch).unwrap();
        assert_eq!(ds_back, ds);

        let vout_back = ds_back.trace::<Voltage>("vout").unwrap();
        assert_eq!(vout_back.values(), voltages.as_slice());

        // Type safety: requesting Voltage as the Time axis must fail cleanly.
        assert!(dataset_from_record_batch::<Voltage>(&batch).is_err());

        // Single Trace round-trip.
        let trace = Trace::new(times, voltages).unwrap();
        let trace_batch = trace_to_record_batch(&trace, "time", "vout").unwrap();
        let trace_back =
            trace_from_record_batch::<Time, Voltage>(&trace_batch, "time", "vout").unwrap();
        assert_eq!(trace_back, trace);

        // WaveformPyramid multi-level RecordBatch export.
        let pyramid = WaveformPyramid::from_trace(&trace, 4).unwrap();
        let lod_batches = pyramid_to_record_batches(&pyramid, "time", "vout").unwrap();

        assert_eq!(lod_batches.len(), pyramid.level_count());
        assert_eq!(
            lod_batches[0]
                .schema()
                .metadata()
                .get(META_LOD_LEVEL)
                .map(String::as_str),
            Some("0")
        );
        assert_eq!(
            lod_batches[0]
                .schema()
                .metadata()
                .get(META_LOD_FANOUT)
                .map(String::as_str),
            Some("4")
        );

        let l0_trace =
            trace_from_record_batch::<Time, Voltage>(&lod_batches[0], "time", "vout").unwrap();
        assert_eq!(l0_trace, trace);

        for (level, b) in lod_batches
            .iter()
            .enumerate()
            .take(pyramid.level_count())
            .skip(1)
        {
            let s = b.schema();

            assert_eq!(b.num_rows(), pyramid.level_len(level).unwrap());
            assert_eq!(
                s.metadata().get(META_LOD_LEVEL).map(String::as_str),
                Some(level.to_string().as_str())
            );
            assert_eq!(
                s.field_with_name("x_start")
                    .unwrap()
                    .metadata()
                    .get(META_UNIT)
                    .map(String::as_str),
                Some("s")
            );
            assert_eq!(
                s.field_with_name("y_min")
                    .unwrap()
                    .metadata()
                    .get(META_UNIT)
                    .map(String::as_str),
                Some("V")
            );
            assert_eq!(
                s.field_with_name("y_max")
                    .unwrap()
                    .metadata()
                    .get(META_UNIT)
                    .map(String::as_str),
                Some("V")
            );
        }
    }
}

#[cfg(feature = "parquet")]
mod parquet_tests {
    use bytes::Bytes;
    use thaum::f64::*;
    use thaum_series::Dataset;
    use thaum_series::arrow_io::{
        read_dataset_parquet, read_dataset_with_pyramids_parquet, write_dataset_parquet,
        write_dataset_with_pyramids_parquet,
    };

    #[test]
    fn parquet_dataset_and_embedded_lod_pyramids_roundtrip() {
        // Exceed ParquetRecordBatchReader's default 1024-row batch size to exercise multi-batch reads.
        let n = 2_048usize;
        let times: Vec<Time> = (0..n).map(|i| (i as f64 * 0.25) * nanosecond).collect();
        let mut voltages: Vec<Voltage> = (0..n)
            .map(|i| (100.0 + ((i as f64) * 0.05).sin() * 50.0) * millivolt)
            .collect();
        let currents: Vec<Current> = (0..n)
            .map(|i| (5.0 + ((i as f64) * 0.02).cos() * 2.0) * milliampere)
            .collect();

        // Inject a narrow glitch spike in vout to confirm the embedded LOD pyramid captures it.
        voltages[1_337] = 850.0 * millivolt;
        voltages[420] = -250.0 * millivolt;

        let axis_series = thaum_series::UnitSeries::from_samples(&times).unwrap();

        let mut ds = Dataset::new(times).unwrap();
        ds.insert_samples("vout", &voltages).unwrap();
        ds.insert_samples("iout", &currents).unwrap();

        // Plain Parquet round-trip.
        let mut plain_buf = Vec::new();
        write_dataset_parquet(&ds, "time", &mut plain_buf).unwrap();

        let plain_back = read_dataset_parquet::<Time>(Bytes::from(plain_buf.clone())).unwrap();
        assert_eq!(plain_back, ds);

        let (plain_with_empty_pyr, empty_map) =
            read_dataset_with_pyramids_parquet::<Time>(Bytes::from(plain_buf)).unwrap();
        assert_eq!(plain_with_empty_pyr, ds);
        assert!(empty_map.is_empty());

        // Parquet with embedded LOD zoom pyramids round-trip.
        let mut lod_buf = Vec::new();
        write_dataset_with_pyramids_parquet(&ds, "time", 4, &mut lod_buf).unwrap();

        let (ds_back, pyramids) =
            read_dataset_with_pyramids_parquet::<Time>(Bytes::from(lod_buf)).unwrap();
        assert_eq!(ds_back, ds);
        assert!(pyramids.contains_key("vout"));
        assert!(pyramids.contains_key("iout"));

        let vout_buckets = &pyramids["vout"];
        let root = vout_buckets
            .last()
            .expect("embedded pyramid must have a root bucket");
        assert_eq!(root.x_start, axis_series.values()[0]);
        assert_eq!(root.x_end, axis_series.values()[n - 1]);

        // Verify the embedded root bucket captures the exact glitch min/max in vout's stored scale.
        let vout_stored = ds.column("vout").unwrap().values();
        let expected_min = vout_stored.iter().copied().fold(f64::INFINITY, f64::min);
        let expected_max = vout_stored
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);

        assert_eq!(root.y_min, expected_min);
        assert_eq!(root.y_max, expected_max);
    }
}
