//! Integration tests for `CornerSeries`, 4-tuple `WaveformPyramid`, `EyeGrid`, `Pam4EyeGrid`,
//! `DigitalTrack`, and opt-in Apache Arrow / Parquet columnar I/O.

use std::sync::Arc;
use std::time::{Duration, Instant};

use thaum::f64::*;
use thaum_series::{
    CornerSeries, CornerTag, DigitalFormat, DigitalTrack, DigitalTransition, EnvelopeColumn,
    EyeGrid, EyeGridOptions, EyeOpening, LogicBit, LogicValue, Pam4EyeGrid, Pam4EyeOptions,
    SeriesError, Trace, TraceError, WaveformPyramid,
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

    // 4-tuple continuous column query on 200k samples: zero realloc and < 16 ms.
    let mut cols = vec![EnvelopeColumn::single(0.0 * picosecond, 0.0 * volt); target_buckets];
    let cols_ptr = cols.as_ptr();

    let col_start = Instant::now();
    let col_written = pyr
        .query_columns_into(xs[0], xs[n - 1], target_buckets, &mut cols)
        .unwrap();
    let col_elapsed = col_start.elapsed();

    assert_eq!(cols.as_ptr(), cols_ptr);
    assert_eq!(col_written, target_buckets);
    assert!(
        col_elapsed < Duration::from_millis(16),
        "200k 4-tuple column query took {col_elapsed:?}, expected < 16 ms"
    );

    let col_min = cols[..col_written]
        .iter()
        .map(|c| c.y_min.in_unit(volt))
        .fold(f64::INFINITY, f64::min);
    let col_max = cols[..col_written]
        .iter()
        .map(|c| c.y_max.in_unit(volt))
        .fold(f64::NEG_INFINITY, f64::max);
    assert_eq!(col_min, -2.75);
    assert_eq!(col_max, 3.25);

    let total_samples: usize = cols[..col_written].iter().map(|c| c.sample_count).sum();
    assert_eq!(total_samples, n);

    // 4-tuple continuous polyline query on 200k samples: zero realloc and < 16 ms.
    let mut poly_x = vec![0.0 * picosecond; target_buckets * 4];
    let mut poly_y = vec![0.0 * volt; target_buckets * 4];
    let poly_x_ptr = poly_x.as_ptr();
    let poly_y_ptr = poly_y.as_ptr();

    let poly_start = Instant::now();
    let poly_written = pyr
        .query_polyline_4tuple_into(xs[0], xs[n - 1], target_buckets, &mut poly_x, &mut poly_y)
        .unwrap();
    let poly_elapsed = poly_start.elapsed();

    assert_eq!(poly_x.as_ptr(), poly_x_ptr);
    assert_eq!(poly_y.as_ptr(), poly_y_ptr);
    assert!(poly_written > 0 && poly_written <= target_buckets * 4);
    assert!(
        poly_elapsed < Duration::from_millis(16),
        "200k 4-tuple polyline query took {poly_elapsed:?}, expected < 16 ms"
    );

    let poly_min = poly_y[..poly_written]
        .iter()
        .map(|v| v.in_unit(volt))
        .fold(f64::INFINITY, f64::min);
    let poly_max = poly_y[..poly_written]
        .iter()
        .map(|v| v.in_unit(volt))
        .fold(f64::NEG_INFINITY, f64::max);
    assert_eq!(poly_min, -2.75);
    assert_eq!(poly_max, 3.25);
}

#[test]
fn waveform_pyramid_4tuple_continuous_inter_column_edges_and_glitches() {
    // Fast-slew square/chirp waveform with sharp column-boundary edges and 1-sample needle glitches.
    let n = 16_384usize;
    let xs: Vec<Time> = (0..n).map(|i| (i as f64) * picosecond).collect();
    let mut ys: Vec<Voltage> = (0..n)
        .map(|i| {
            let phase = (i as f64) * (0.002 + 0.00001 * (i as f64));
            let v = if phase.sin() >= 0.0 { 1.2 } else { -1.2 };
            v * volt
        })
        .collect();

    // Inject needle glitches right beside column boundaries and in the interior.
    ys[1023] = 5.5 * volt;
    ys[1024] = -5.5 * volt;
    ys[8_191] = 6.25 * volt;
    ys[12_345] = -6.75 * volt;

    let pyr = WaveformPyramid::new(xs.clone(), ys.clone(), 4).unwrap();

    // Coarse buckets preserve exact entry (y_first) and exit (y_last) values at every level.
    let top_level = pyr.level_count() - 1;
    let root = pyr.level_buckets(top_level).unwrap()[0];
    assert_eq!(root.x_start, xs[0]);
    assert_eq!(root.y_first, ys[0]);
    assert_eq!(root.x_end, xs[n - 1]);
    assert_eq!(root.y_last, ys[n - 1]);
    assert_eq!(root.y_min, -6.75 * volt);
    assert_eq!(root.y_max, 6.25 * volt);

    // Query 64 continuous 4-tuple columns across an arbitrary sub-viewport.
    let i0 = 500usize;
    let i1 = 15_000usize;
    let cols = pyr.query_columns(xs[i0], xs[i1], 64).unwrap();
    assert_eq!(cols.len(), 64);

    // Every column is contiguous in raw index space: col[k].y_first starts at the exact raw
    // sample immediately following col[k - 1].y_last (zero dropped fast-slew transitions).
    let mut cursor = i0;

    for col in &cols {
        assert!(col.sample_count >= 1);
        assert_eq!(col.x_first, xs[cursor]);
        assert_eq!(col.y_first, ys[cursor]);

        let last_idx = cursor + col.sample_count - 1;
        assert_eq!(col.x_last, xs[last_idx]);
        assert_eq!(col.y_last, ys[last_idx]);
        assert!(col.y_min <= col.y_first && col.y_first <= col.y_max);
        assert!(col.y_min <= col.y_last && col.y_last <= col.y_max);

        cursor += col.sample_count;
    }

    assert_eq!(cursor, i1 + 1);

    let got_min = cols
        .iter()
        .map(|c| c.y_min.in_unit(volt))
        .fold(f64::INFINITY, f64::min);
    let got_max = cols
        .iter()
        .map(|c| c.y_max.in_unit(volt))
        .fold(f64::NEG_INFINITY, f64::max);
    assert_eq!(got_min, -6.75);
    assert_eq!(got_max, 6.25);

    // Verify 4-tuple polyline is strictly ascending, preserves entry/exit anchors, and catches glitches.
    let (px, py) = pyr.query_polyline_4tuple(xs[i0], xs[i1], 64).unwrap();
    assert!(!px.is_empty() && px.len() <= 64 * 4);
    assert_eq!(px.len(), py.len());
    assert_eq!(px[0], xs[i0]);
    assert_eq!(py[0], ys[i0]);
    assert_eq!(*px.last().unwrap(), xs[i1]);
    assert_eq!(*py.last().unwrap(), ys[i1]);

    for w in px.windows(2) {
        assert!(
            w[0] < w[1],
            "4-tuple polyline x coordinates must ascend strictly"
        );
    }

    let poly_min = py
        .iter()
        .map(|v| v.in_unit(volt))
        .fold(f64::INFINITY, f64::min);
    let poly_max = py
        .iter()
        .map(|v| v.in_unit(volt))
        .fold(f64::NEG_INFINITY, f64::max);
    assert_eq!(poly_min, -6.75);
    assert_eq!(poly_max, 6.25);

    // Tight zoom where raw_count <= target_columns returns single-sample columns verbatim.
    let tight = pyr.query_columns(xs[1020], xs[1027], 32).unwrap();
    assert_eq!(tight.len(), 8);

    for (offset, col) in tight.iter().enumerate() {
        assert_eq!(col.sample_count, 1);
        assert_eq!(col.x_first, xs[1020 + offset]);
        assert_eq!(col.y_first, ys[1020 + offset]);
        assert_eq!(col.y_last, ys[1020 + offset]);
    }

    // Error checks leave caller output buffers completely untouched.
    let sentinel = EnvelopeColumn::single(99.0 * picosecond, 99.0 * volt);
    let mut tiny = vec![sentinel; 2];
    assert!(matches!(
        pyr.query_columns_into(xs[0], xs[n - 1], 16, &mut tiny),
        Err(TraceError::SampleCount { .. })
    ));
    assert_eq!(tiny, vec![sentinel; 2]);
    assert!(matches!(
        pyr.query_columns_into(xs[0], xs[n - 1], 0, &mut tiny),
        Err(TraceError::Shape)
    ));
    assert!(matches!(
        pyr.query_columns_into(xs[10], xs[5], 4, &mut tiny),
        Err(TraceError::Outside)
    ));
    assert!(matches!(
        pyr.query_columns_into(f64::NAN * picosecond, xs[5], 4, &mut tiny),
        Err(TraceError::NonFinite)
    ));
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

fn synth_pam4_trace(levels_v: [f64; 4], ui_ps: f64) -> Trace<Time, Voltage> {
    let tr_ps = 14.0_f64;
    let half_tr_ps = tr_ps * 0.5;

    // Build a deterministic symbol sequence that exercises all 16 ordered PAM-4 transitions
    // (0..4 -> 0..4) multiple times so every sub-eye has complete crossing envelopes.
    let mut symbols = Vec::with_capacity(136);
    symbols.push(0usize);

    for repeat in 0..4usize {
        for prev in 0..4usize {
            for next in 0..4usize {
                let s0 = (prev + repeat) % 4;
                let s1 = (next + repeat) % 4;
                symbols.push(s0);
                symbols.push(s1);
            }
        }
    }

    symbols.push(3usize);

    let num_symbols = symbols.len() - 2;

    let edge_jitter = |k: usize| -> f64 {
        let h = ((k as u64).wrapping_mul(6364136223846793005).wrapping_add(1)) >> 33;
        let u = (h as f64) / ((1u64 << 31) as f64) - 0.5;
        u * 8.0
    };

    let rail_noise = |k: usize| -> f64 {
        let h = ((k as u64)
            .wrapping_mul(2862933555777941757)
            .wrapping_add(3037000493))
            >> 33;
        let u = (h as f64) / ((1u64 << 31) as f64) - 0.5;
        u * 0.024
    };

    let samples_per_ui = 50usize;
    let total_samples = num_symbols * samples_per_ui + 1;
    let mut xs = Vec::with_capacity(total_samples);
    let mut ys = Vec::with_capacity(total_samples);

    for s in 0..total_samples {
        let t_ps = (s as f64) * (ui_ps / samples_per_ui as f64);
        let sym_idx = ((t_ps / ui_ps).floor() as usize).min(num_symbols - 1);
        let local_ps = t_ps - (sym_idx as f64) * ui_ps;

        let cur_lvl = levels_v[symbols[sym_idx + 1]] + rail_noise(sym_idx + 1);
        let prev_lvl = levels_v[symbols[sym_idx]] + rail_noise(sym_idx);
        let next_lvl = levels_v[symbols[sym_idx + 2]] + rail_noise(sym_idx + 2);

        let left_edge = edge_jitter(sym_idx);
        let right_edge = ui_ps + edge_jitter(sym_idx + 1);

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

    Trace::new(xs, ys).unwrap()
}

#[test]
fn pam4_eye_grid_three_sub_eyes_rlm_and_validation() {
    // --- Part 1: Symmetric PAM-4 waveform (-0.75, -0.25, +0.25, +0.75 V) ---
    let ui_ps = 100.0_f64;
    let sym_levels = [-0.75, -0.25, 0.25, 0.75];
    let trace = synth_pam4_trace(sym_levels, ui_ps);

    let auto_opts = Pam4EyeOptions::new(ui_ps * picosecond, 200, 200);
    let pam4_auto = Pam4EyeGrid::from_trace(&trace, auto_opts).unwrap();

    assert_eq!(pam4_auto.grid().time_bins(), 200);
    assert_eq!(pam4_auto.grid().value_bins(), 200);
    assert!(pam4_auto.sub_eye(3).is_none());

    // Auto-estimated nominal levels should track the true rails closely with RLM ~ 1.0.
    for (got, &expected) in pam4_auto.nominal_levels().iter().zip(&sym_levels) {
        assert!(
            (got.in_unit(volt) - expected).abs() < 0.02,
            "expected estimated rail near {expected} V, got {:.4} V",
            got.in_unit(volt)
        );
    }

    assert!(
        pam4_auto.rlm() > 0.96 && pam4_auto.rlm() <= 1.0,
        "expected symmetric PAM-4 RLM near 1.0, got {:.4}",
        pam4_auto.rlm()
    );

    let expected_centers_v = [-0.50, 0.00, 0.50];

    for (idx, sub) in pam4_auto.sub_eyes().iter().enumerate() {
        assert_eq!(sub.index, idx);
        assert_eq!(pam4_auto.sub_eye(idx), Some(*sub));

        let h_v = sub
            .height
            .expect("sub-eye must have vertical opening")
            .in_unit(volt);
        let w_ui = sub
            .width
            .expect("sub-eye must have horizontal opening")
            .in_unit(picosecond)
            / ui_ps;
        let (tc, vc) = sub.center.expect("sub-eye must have center");

        assert!(
            (0.35..=0.50).contains(&h_v),
            "sub-eye {idx}: expected height in [0.35, 0.50] V, got {h_v:.4} V"
        );
        assert!(
            (0.70..=0.92).contains(&w_ui),
            "sub-eye {idx}: expected width in [0.70, 0.92] UI, got {w_ui:.4} UI"
        );
        assert!(
            (vc.in_unit(volt) - expected_centers_v[idx]).abs() < 0.04,
            "sub-eye {idx}: expected vertical center near {} V, got {:.4} V",
            expected_centers_v[idx],
            vc.in_unit(volt)
        );

        let tc_ui = tc.in_unit(picosecond) / ui_ps;
        assert!(
            (0.35..=0.65).contains(&tc_ui) || (1.35..=1.65).contains(&tc_ui),
            "sub-eye {idx}: expected horizontal center near 0.5 or 1.5 UI, got {tc_ui:.4} UI"
        );
    }

    let metrics = pam4_auto.metrics();
    assert_eq!(metrics.nominal_levels, pam4_auto.nominal_levels());
    assert_eq!(metrics.slice_thresholds, pam4_auto.slice_thresholds());
    assert_eq!(metrics.sub_eyes, *pam4_auto.sub_eyes());
    assert_eq!(metrics.rlm, pam4_auto.rlm());
    assert_eq!(metrics.worst_eye_height, pam4_auto.worst_eye_height());
    assert_eq!(metrics.worst_eye_width, pam4_auto.worst_eye_width());

    // Explicit symmetric levels yield exact RLM == 1.0 and exact midpoint thresholds.
    let mut explicit_opts = auto_opts;
    explicit_opts.nominal_levels = Some([-0.75 * volt, -0.25 * volt, 0.25 * volt, 0.75 * volt]);
    let pam4_exact = Pam4EyeGrid::from_trace(&trace, explicit_opts).unwrap();

    assert!((pam4_exact.rlm() - 1.0).abs() < 1e-12);
    assert!((pam4_exact.slice_thresholds()[0].in_unit(volt) - (-0.50)).abs() < 1e-12);
    assert!(pam4_exact.slice_thresholds()[1].in_unit(volt).abs() < 1e-12);
    assert!((pam4_exact.slice_thresholds()[2].in_unit(volt) - 0.50).abs() < 1e-12);

    // --- Part 2: Asymmetric/skewed PAM-4 levels -> RLM < 1.0 and smaller middle eye ---
    let skewed_levels = [-0.75, -0.18, 0.22, 0.75];
    let skewed_trace = synth_pam4_trace(skewed_levels, ui_ps);

    let skewed_auto = Pam4EyeGrid::from_trace(&skewed_trace, auto_opts).unwrap();
    assert!(
        skewed_auto.rlm() < 0.80,
        "expected skewed PAM-4 auto RLM < 0.80, got {:.4}",
        skewed_auto.rlm()
    );

    let mut skewed_explicit_opts = auto_opts;
    skewed_explicit_opts.nominal_levels =
        Some([-0.75 * volt, -0.18 * volt, 0.22 * volt, 0.75 * volt]);
    let skewed_exact = Pam4EyeGrid::from_trace(&skewed_trace, skewed_explicit_opts).unwrap();

    // Analytical IEEE 802.3 RLM for [-0.75, -0.18, +0.22, +0.75]:
    // E_S1 = -0.18 / 0.75 = -0.24 => 3*(-E_S1) = 0.72.
    assert!((skewed_exact.rlm() - 0.72).abs() < 1e-12);

    let h_lower = skewed_exact
        .sub_eye(0)
        .unwrap()
        .height
        .unwrap()
        .in_unit(volt);
    let h_mid = skewed_exact
        .sub_eye(1)
        .unwrap()
        .height
        .unwrap()
        .in_unit(volt);
    let h_upper = skewed_exact
        .sub_eye(2)
        .unwrap()
        .height
        .unwrap()
        .in_unit(volt);
    assert!(h_mid < h_lower && h_mid < h_upper);
    assert_eq!(
        skewed_exact.worst_eye_height().unwrap().in_unit(volt),
        h_mid
    );

    // --- Part 3: Flat DC trace has closed sub-eyes and invalid options fail cleanly ---
    let dc = Trace::new(
        vec![0.0 * picosecond, 200.0 * picosecond],
        vec![0.0 * volt, 0.0 * volt],
    )
    .unwrap();
    let dc_pam4 = Pam4EyeGrid::from_trace(&dc, auto_opts).unwrap();
    assert!(dc_pam4.worst_eye_height().is_none());
    assert!(dc_pam4.worst_eye_width().is_none());

    let mut bad_levels = auto_opts;
    bad_levels.nominal_levels = Some([-0.5 * volt, 0.0 * volt, 0.0 * volt, 0.5 * volt]);
    assert!(matches!(
        Pam4EyeGrid::from_trace(&trace, bad_levels),
        Err(TraceError::Outside)
    ));

    let mut nan_levels = auto_opts;
    nan_levels.nominal_levels = Some([-0.75 * volt, f64::NAN * volt, 0.25 * volt, 0.75 * volt]);
    assert!(matches!(
        Pam4EyeGrid::from_trace(&trace, nan_levels),
        Err(TraceError::NonFinite)
    ));

    let mut bad_thresh = explicit_opts;
    bad_thresh.slice_thresholds = Some([-0.50 * volt, 0.30 * volt, 0.50 * volt]);
    assert!(matches!(
        Pam4EyeGrid::from_trace(&trace, bad_thresh),
        Err(TraceError::Outside)
    ));

    let mut nan_thresh = explicit_opts;
    nan_thresh.slice_thresholds = Some([-0.50 * volt, f64::INFINITY * volt, 0.50 * volt]);
    assert!(matches!(
        Pam4EyeGrid::from_trace(&trace, nan_thresh),
        Err(TraceError::NonFinite)
    ));
}

/// Direct unoptimized reference EyeGrid rasterizer mirroring the pre-optimization
/// `rem_euclid` + division algorithm for strict parity verification.
fn reference_eye_counts(
    xs: &[f64],
    ys: &[f64],
    opts: EyeGridOptions<Time, Voltage>,
    (y_lo, y_hi): (f64, f64),
) -> (Vec<u64>, u64) {
    let ui = opts.unit_interval.in_unit(second);
    let offset = opts.offset.in_unit(second);
    let span_uis = opts.span_uis;
    let time_bins = opts.time_bins;
    let value_bins = opts.value_bins;
    let subsamples_per_segment = opts.subsamples_per_segment;
    let span_x = ui * span_uis;
    let y_span = y_hi - y_lo;
    let mut counts = vec![0u64; time_bins * value_bins];
    let mut total_hits = 0u64;

    let n = xs.len();
    let time_bins_f = time_bins as f64;
    let value_bins_f = value_bins as f64;
    let max_dx_steps = time_bins.saturating_mul(2);
    let max_dy_steps = value_bins.saturating_mul(2);

    for i in 0..(n - 1) {
        let x0 = xs[i];
        let x1 = xs[i + 1];
        let y0 = ys[i];
        let y1 = ys[i + 1];

        let dx_bins = (((x1 - x0) / span_x) * time_bins_f).ceil() as usize;
        let dy_bins = (((y1 - y0).abs() / y_span) * value_bins_f).ceil() as usize;
        let steps = subsamples_per_segment
            .max(dx_bins.min(max_dx_steps))
            .max(dy_bins.min(max_dy_steps));
        let steps_f = steps as f64;
        let end_k = if i + 2 == n { steps + 1 } else { steps };

        for k in 0..end_k {
            let alpha = (k as f64) / steps_f;
            let x = alpha.mul_add(x1 - x0, x0);
            let y = alpha.mul_add(y1 - y0, y0);

            if y < y_lo || y > y_hi {
                continue;
            }

            let v_norm = (y - y_lo) / y_span;
            let v_bin = ((v_norm * value_bins_f).floor() as usize).min(value_bins - 1);

            let raw_base = (x - offset).rem_euclid(ui);
            let base = if raw_base >= ui { 0.0 } else { raw_base };
            let mut ui_copy = 0usize;

            loop {
                let folded = (ui_copy as f64).mul_add(ui, base);

                if folded >= span_x {
                    break;
                }

                let t_norm = folded / span_x;
                let t_bin = ((t_norm * time_bins_f).floor() as usize).min(time_bins - 1);

                counts[t_bin * value_bins + v_bin] += 1;
                total_hits += 1;
                ui_copy += 1;
            }
        }
    }

    (counts, total_hits)
}

#[test]
fn eye_grid_and_pam4_parity_integer_and_fractional_uis() {
    // Use irrational sample spacing and start time so no sample sits on an exact integer bin
    // boundary, verifying exact cell-by-cell hit-count parity against the naive reference
    // across both tiled integer-UI and non-tiled fractional-UI paths.
    let ui_ps = 100.0_f64;
    let dt_ps = std::f64::consts::SQRT_2 * 1.23;
    let t0_ps = -std::f64::consts::E * 15.0;
    let n = 2_400usize;
    let mut xs_ps = Vec::with_capacity(n);
    let mut ys_v = Vec::with_capacity(n);

    for i in 0..n {
        let t_ps = t0_ps + (i as f64) * dt_ps;
        let sym = (t_ps / ui_ps).floor() as i64;
        let bit = ((sym.wrapping_mul(1_103_515_245).wrapping_add(12_345)) >> 16) & 1;
        let prev_sym = sym - 1;
        let prev_bit = ((prev_sym.wrapping_mul(1_103_515_245).wrapping_add(12_345)) >> 16) & 1;
        let local = t_ps.rem_euclid(ui_ps);

        let v = if local < 14.0 {
            let alpha = local / 14.0;
            (prev_bit as f64) + alpha * ((bit - prev_bit) as f64)
        } else {
            bit as f64
        };

        xs_ps.push(t_ps);
        ys_v.push(v + 0.017 * ((i as f64) * 0.31).sin());
    }

    let xs: Vec<Time> = xs_ps.iter().map(|&t| t * picosecond).collect();
    let ys: Vec<Voltage> = ys_v.iter().map(|&v| v * volt).collect();
    let trace = Trace::new(xs.clone(), ys.clone()).unwrap();
    let xs_si: Vec<f64> = xs.iter().map(|t| t.in_unit(second)).collect();
    let ys_si: Vec<f64> = ys.iter().map(|v| v.in_unit(volt)).collect();

    // Test integer-UI tiled paths (1.0, 2.0, 3.0) and fractional/non-dividing paths (1.5, 2.5, odd bins).
    let configs = [
        (2.0_f64, 200usize, 100usize, 0.0_f64, None),
        (1.0, 100, 80, 12.34, None),
        (3.0, 150, 64, -7.89, None),
        (1.5, 150, 100, 0.0, None),
        (2.5, 125, 90, 5.125, None),
        (2.0, 101, 80, 0.0, None),
        (2.0, 160, 80, 3.5, Some((0.15 * volt, 0.85 * volt))),
    ];

    for (span_uis, time_bins, value_bins, offset_ps, value_bounds) in configs {
        let mut opts = EyeGridOptions::new(ui_ps * picosecond, time_bins, value_bins);
        opts.span_uis = span_uis;
        opts.offset = offset_ps * picosecond;
        opts.value_bounds = value_bounds;

        let grid = EyeGrid::from_trace(&trace, opts).unwrap();
        let (y_lo_q, y_hi_q) = grid.value_bounds();
        let (ref_counts, ref_hits) = reference_eye_counts(
            &xs_si,
            &ys_si,
            opts,
            (y_lo_q.in_unit(volt), y_hi_q.in_unit(volt)),
        );

        assert_eq!(
            grid.total_hits(),
            ref_hits,
            "total_hits mismatch for span_uis={span_uis}, time_bins={time_bins}"
        );
        assert_eq!(grid.counts().iter().sum::<u64>(), grid.total_hits());

        // Every subsample stays clear of exact integer bin edges, so bin counts must match
        // the naive reference cell-for-cell (L1 == 0).
        let total_l1: u64 = grid
            .counts()
            .iter()
            .zip(&ref_counts)
            .map(|(&a, &b)| a.abs_diff(b))
            .sum();

        assert_eq!(
            total_l1, 0,
            "bin drift (L1={total_l1} over {ref_hits} hits) for span_uis={span_uis}, time_bins={time_bins}"
        );

        // Exact periodic tile symmetry for integer span_uis dividing time_bins.
        let is_exact_int =
            span_uis.floor() == span_uis && time_bins.is_multiple_of(span_uis as usize);

        if is_exact_int {
            let m = span_uis as usize;
            let cols_per_ui = time_bins / m;

            for copy in 1..m {
                for t in 0..cols_per_ui {
                    for v in 0..value_bins {
                        assert_eq!(
                            grid.count_at(t, v),
                            grid.count_at(copy * cols_per_ui + t, v),
                            "tile symmetry mismatch at copy={copy}, t={t}, v={v}"
                        );
                    }
                }
            }
        }

        // Cached eye_opening() must agree identically with O(1) physical accessors.
        let opening: Option<EyeOpening> = grid.eye_opening();

        if value_bounds.is_none() {
            let op = opening.expect("clean NRZ waveform must expose cached EyeOpening");
            assert!(op.width_bins > 0);
            assert!(op.height_bins > 0);

            let h = grid.eye_height().unwrap();
            let w = grid.eye_width().unwrap();
            let (tc, vc) = grid.eye_center().unwrap();

            assert_eq!(grid.eye_height(), Some(h));
            assert_eq!(grid.eye_width(), Some(w));
            assert_eq!(grid.eye_center(), Some((tc, vc)));

            let y_span = y_hi_q.in_unit(volt) - y_lo_q.in_unit(volt);
            let expected_h = ((op.height_bins as f64) / (value_bins as f64)) * y_span;
            assert!((h.in_unit(volt) - expected_h).abs() < 1e-15);

            let expected_w =
                (((op.width_bins as f64) / (time_bins as f64)) * ui_ps * span_uis).min(ui_ps);
            assert!((w.in_unit(picosecond) - expected_w).abs() < 1e-12);
        }
    }

    // Sparse segment jumping >> 2*time_bins UIs exercises the dx_step >= ui fallback cleanly.
    let sparse = Trace::new(
        vec![
            0.0 * picosecond,
            100_013.71 * picosecond,
            100_067.42 * picosecond,
        ],
        vec![0.0 * volt, 1.0 * volt, 0.2 * volt],
    )
    .unwrap();
    let sparse_opts = EyeGridOptions::new(ui_ps * picosecond, 40, 20);
    let sparse_grid = EyeGrid::from_trace(&sparse, sparse_opts).unwrap();
    let (s_lo, s_hi) = sparse_grid.value_bounds();
    let (s_ref, s_hits) = reference_eye_counts(
        &[0.0, 100_013.71e-12, 100_067.42e-12],
        &[0.0, 1.0, 0.2],
        sparse_opts,
        (s_lo.in_unit(volt), s_hi.in_unit(volt)),
    );
    assert_eq!(sparse_grid.total_hits(), s_hits);
    assert_eq!(sparse_grid.counts(), s_ref.as_slice());

    // Long 50k-sample waveform (> 1000 UIs) verifies monotonic phase resync prevents drift.
    let long_n = 50_000usize;
    let long_xs: Vec<Time> = (0..long_n).map(|i| (i as f64 * 2.0) * picosecond).collect();
    let long_ys: Vec<Voltage> = (0..long_n)
        .map(|i| {
            let t_ps = (i as f64) * 2.0;
            let sym = (t_ps / ui_ps).floor() as usize;
            let bit = (sym ^ (sym >> 2) ^ (sym >> 5)) & 1;
            let prev_bit = ((sym.saturating_sub(1))
                ^ (sym.saturating_sub(1) >> 2)
                ^ (sym.saturating_sub(1) >> 5))
                & 1;
            let local = t_ps % ui_ps;
            let v = if local < 12.0 {
                (prev_bit as f64) + (local / 12.0) * ((bit as f64) - (prev_bit as f64))
            } else {
                bit as f64
            };
            v * volt
        })
        .collect();

    let long_trace = Trace::new(long_xs, long_ys).unwrap();
    let long_grid = EyeGrid::from_trace(
        &long_trace,
        EyeGridOptions::new(ui_ps * picosecond, 200, 100),
    )
    .unwrap();
    let long_h = long_grid.eye_height().unwrap().in_unit(volt);
    let long_w_ui = long_grid.eye_width().unwrap().in_unit(picosecond) / ui_ps;
    assert!((0.90..=1.05).contains(&long_h), "long eye height {long_h}");
    assert!(
        (0.90..=1.00).contains(&long_w_ui),
        "long eye width {long_w_ui}"
    );

    // PAM-4 parity on both default 2-UI and fractional 1.5-UI, plus explicit bounds with auto levels.
    let pam4_trace = synth_pam4_trace([-0.75, -0.25, 0.25, 0.75], ui_ps);

    let pam4_2ui = Pam4EyeGrid::from_trace(
        &pam4_trace,
        Pam4EyeOptions::new(ui_ps * picosecond, 200, 200),
    )
    .unwrap();

    let mut frac_opts = Pam4EyeOptions::new(ui_ps * picosecond, 150, 200);
    frac_opts.grid.span_uis = 1.5;
    let pam4_frac = Pam4EyeGrid::from_trace(&pam4_trace, frac_opts).unwrap();

    for (a, b) in pam4_2ui
        .nominal_levels()
        .iter()
        .zip(pam4_frac.nominal_levels().iter())
    {
        assert!((a.in_unit(volt) - b.in_unit(volt)).abs() < 0.01);
    }

    assert!((pam4_2ui.rlm() - pam4_frac.rlm()).abs() < 0.02);

    for idx in 0..3 {
        let h2 = pam4_2ui.sub_eye(idx).unwrap().height.unwrap().in_unit(volt);
        let hf = pam4_frac
            .sub_eye(idx)
            .unwrap()
            .height
            .unwrap()
            .in_unit(volt);
        let w2 = pam4_2ui
            .sub_eye(idx)
            .unwrap()
            .width
            .unwrap()
            .in_unit(picosecond)
            / ui_ps;
        let wf = pam4_frac
            .sub_eye(idx)
            .unwrap()
            .width
            .unwrap()
            .in_unit(picosecond)
            / ui_ps;

        assert!(
            (h2 - hf).abs() < 0.03,
            "PAM-4 sub-eye {idx} height mismatch: {h2} vs {hf}"
        );
        assert!(
            (w2 - wf).abs() < 0.05,
            "PAM-4 sub-eye {idx} width mismatch: {w2} vs {wf}"
        );
    }

    // Explicit value_bounds + auto nominal_levels (tests fallback when EyeGrid doesn't scan min_max).
    let mut explicit_bounds_opts = Pam4EyeOptions::new(ui_ps * picosecond, 200, 200);
    explicit_bounds_opts.grid.value_bounds = Some((-0.90 * volt, 0.90 * volt));
    let pam4_explicit_bounds = Pam4EyeGrid::from_trace(&pam4_trace, explicit_bounds_opts).unwrap();
    assert!(pam4_explicit_bounds.rlm() > 0.96);
    assert!(pam4_explicit_bounds.worst_eye_height().is_some());
}

#[test]
fn digital_track_rle_formatting_queries_and_schmitt_trigger() {
    // --- Part 1: LogicValue parsing, integer conversions, and DigitalFormat rendering ---
    let v_hex = LogicValue::parse_str("0x1A").unwrap();
    assert_eq!(v_hex.width(), 8);
    assert!(v_hex.is_fully_known());
    assert!(!v_hex.has_unknown());
    assert!(!v_hex.has_high_z());
    assert_eq!(v_hex.as_u128(), Some(0x1A));
    assert_eq!(v_hex.as_i128_signed(), Some(26));
    assert_eq!(v_hex.format_with(&DigitalFormat::Binary), "0b00011010");
    assert_eq!(v_hex.format_with(&DigitalFormat::Hex), "0x1A");
    assert_eq!(v_hex.format_with(&DigitalFormat::Unsigned), "26");
    assert_eq!(v_hex.format_with(&DigitalFormat::Signed), "26");

    let v_neg = LogicValue::from_i64(-5, 8).unwrap();
    assert_eq!(v_neg.as_u128(), Some(0xFB));
    assert_eq!(v_neg.as_i128_signed(), Some(-5));
    assert_eq!(v_neg.format_with(&DigitalFormat::Hex), "0xFB");
    assert_eq!(v_neg.format_with(&DigitalFormat::Unsigned), "251");
    assert_eq!(v_neg.format_with(&DigitalFormat::Signed), "-5");

    let v_6bit = LogicValue::from_u64(0b10_1010, 6).unwrap();
    assert_eq!(v_6bit.format_with(&DigitalFormat::Hex), "0x2A");

    let v_u128 = LogicValue::from_u128(u128::MAX, 128).unwrap();
    assert_eq!(v_u128.as_u128(), Some(u128::MAX));
    assert_eq!(v_u128.as_i128_signed(), Some(-1));

    let v_bin_x = LogicValue::parse_str("0b101x").unwrap();
    assert_eq!(v_bin_x.width(), 4);
    assert!(v_bin_x.has_unknown());
    assert!(!v_bin_x.has_high_z());
    assert_eq!(v_bin_x.as_u128(), None);
    assert_eq!(v_bin_x.as_i128_signed(), None);
    assert_eq!(v_bin_x.format_with(&DigitalFormat::Binary), "0b101X");
    assert_eq!(v_bin_x.format_with(&DigitalFormat::Hex), "0xX");
    assert_eq!(v_bin_x.format_with(&DigitalFormat::Unsigned), "0xX");
    assert_eq!(v_bin_x.format_with(&DigitalFormat::Signed), "0xX");

    let v_xz = LogicValue::parse_str("10XZ").unwrap();
    assert_eq!(v_xz.width(), 4);
    assert!(v_xz.has_unknown());
    assert!(v_xz.has_high_z());
    assert_eq!(v_xz.bit(0), Some(LogicBit::One));
    assert_eq!(v_xz.bit(2), Some(LogicBit::Unknown));
    assert_eq!(v_xz.bit(3), Some(LogicBit::HighZ));

    let v_hex_z = LogicValue::parse_str("0xZ3").unwrap();
    assert_eq!(v_hex_z.width(), 8);
    assert!(!v_hex_z.has_unknown());
    assert!(v_hex_z.has_high_z());
    assert_eq!(v_hex_z.format_with(&DigitalFormat::Hex), "0xZ3");

    let enum_fmt = DigitalFormat::Enum(vec![
        (0, "IDLE".to_owned()),
        (1, "READ".to_owned()),
        (2, "WRITE".to_owned()),
    ]);
    assert_eq!(
        LogicValue::from_u64(0, 8).unwrap().format_with(&enum_fmt),
        "IDLE"
    );
    assert_eq!(
        LogicValue::from_u64(1, 8).unwrap().format_with(&enum_fmt),
        "READ"
    );
    assert_eq!(v_hex.format_with(&enum_fmt), "0x1A");
    assert_eq!(v_hex_z.format_with(&enum_fmt), "0xZ3");

    // --- Part 2: Compressed DigitalTrack RLE deduplication, O(log N) value_at, zero-alloc segments ---
    let v_idle = LogicValue::from_u64(0, 8).unwrap();
    let v_read = LogicValue::from_u64(1, 8).unwrap();
    let v_write = LogicValue::from_u64(2, 8).unwrap();
    let v_unk = LogicValue::all_unknown(8).unwrap();

    let track = DigitalTrack::new(
        "bus_cmd",
        8,
        vec![
            DigitalTransition::new(0.0 * nanosecond, v_idle.clone()),
            DigitalTransition::new(5.0 * nanosecond, v_idle.clone()), // RLE duplicate!
            DigitalTransition::new(10.0 * nanosecond, v_read.clone()),
            DigitalTransition::new(15.0 * nanosecond, v_read.clone()), // RLE duplicate!
            DigitalTransition::new(25.0 * nanosecond, v_write.clone()),
            DigitalTransition::new(35.0 * nanosecond, v_unk.clone()),
        ],
        50.0 * nanosecond,
    )
    .unwrap();

    assert_eq!(track.name(), "bus_cmd");
    assert_eq!(track.width(), 8);
    assert_eq!(track.len(), 4);
    assert!(!track.is_empty());
    assert_eq!(track.domain(), (0.0 * nanosecond, 50.0 * nanosecond));

    // O(log N) point lookups across boundaries and out-of-domain times.
    assert_eq!(track.value_at(-1.0 * nanosecond), None);
    assert_eq!(track.value_at(0.0 * nanosecond), Some(&v_idle));
    assert_eq!(track.value_at(9.9 * nanosecond), Some(&v_idle));
    assert_eq!(track.value_at(10.0 * nanosecond), Some(&v_read));
    assert_eq!(track.value_at(24.9 * nanosecond), Some(&v_read));
    assert_eq!(track.value_at(25.0 * nanosecond), Some(&v_write));
    assert_eq!(track.value_at(35.0 * nanosecond), Some(&v_unk));
    assert_eq!(track.value_at(50.0 * nanosecond), Some(&v_unk));
    assert_eq!(track.value_at(50.1 * nanosecond), None);
    assert_eq!(track.value_at(f64::NAN * nanosecond), None);

    // Zero-allocation clipped viewport lozenge query.
    let mut scratch = vec![(0.0 * nanosecond, 0.0 * nanosecond, &v_idle); 8];
    let scratch_ptr = scratch.as_ptr();

    let count = track
        .query_segments_into(8.0 * nanosecond, 30.0 * nanosecond, &mut scratch)
        .unwrap();

    assert_eq!(scratch.as_ptr(), scratch_ptr);
    assert_eq!(count, 3);
    assert_eq!(scratch[0], (8.0 * nanosecond, 10.0 * nanosecond, &v_idle));
    assert_eq!(scratch[1], (10.0 * nanosecond, 25.0 * nanosecond, &v_read));
    assert_eq!(scratch[2], (25.0 * nanosecond, 30.0 * nanosecond, &v_write));

    assert_eq!(
        track
            .query_window_indices(8.0 * nanosecond, 30.0 * nanosecond)
            .unwrap(),
        0..3
    );

    let owned_segs = track
        .query_segments(10.0 * nanosecond, 25.0 * nanosecond)
        .unwrap();
    assert_eq!(owned_segs.len(), 1);
    assert_eq!(owned_segs[0].start, 10.0 * nanosecond);
    assert_eq!(owned_segs[0].end, 25.0 * nanosecond);
    assert_eq!(owned_segs[0].value, v_read);

    let all_segs: Vec<_> = track.segments().collect();
    assert_eq!(all_segs.len(), 4);
    assert_eq!(all_segs[3], (35.0 * nanosecond, 50.0 * nanosecond, &v_unk));

    // Insufficient buffer leaves caller scratch untouched.
    let mut small = vec![(99.0 * nanosecond, 99.0 * nanosecond, &v_idle); 1];
    assert!(matches!(
        track.query_segments_into(0.0 * nanosecond, 50.0 * nanosecond, &mut small),
        Err(TraceError::SampleCount {
            expected: 4,
            actual: 1
        })
    ));
    assert_eq!(small[0].0, 99.0 * nanosecond);

    // --- Part 3: Schmitt-trigger analog-to-digital extraction via from_threshold ---
    let analog = Trace::new(
        vec![
            0.0 * nanosecond,
            2.0 * nanosecond,
            4.0 * nanosecond,
            6.0 * nanosecond,
            8.0 * nanosecond,
            10.0 * nanosecond,
            12.0 * nanosecond,
        ],
        vec![
            0.0 * volt,
            0.5 * volt, // rises into hysteresis band -> stays 0
            1.0 * volt, // crosses high=0.7 V at t = 2 + (0.2 / 0.5) * 2 = 2.8 ns -> 1
            0.4 * volt, // dips into hysteresis band -> stays 1 (no bounce!)
            0.9 * volt, // stays 1
            0.2 * volt, // crosses low=0.3 V at t = 8 + (0.6 / 0.7) * 2 = 9.714... ns -> 0
            0.0 * volt,
        ],
    )
    .unwrap();

    let sliced = DigitalTrack::from_threshold("clk", &analog, 0.3 * volt, 0.7 * volt).unwrap();
    assert_eq!(sliced.name(), "clk");
    assert_eq!(sliced.width(), 1);
    assert_eq!(sliced.len(), 3);
    assert_eq!(sliced.domain(), (0.0 * nanosecond, 12.0 * nanosecond));

    let bit0 = LogicValue::from_bit(LogicBit::Zero);
    let bit1 = LogicValue::from_bit(LogicBit::One);
    let bitx = LogicValue::from_bit(LogicBit::Unknown);

    assert_eq!(sliced.transitions()[0].value, bit0);
    assert_eq!(sliced.transitions()[1].value, bit1);
    assert!((sliced.transitions()[1].time.in_unit(nanosecond) - 2.8).abs() < 1e-12);
    assert_eq!(sliced.transitions()[2].value, bit0);
    assert!((sliced.transitions()[2].time.in_unit(nanosecond) - (8.0 + 12.0 / 7.0)).abs() < 1e-12);

    // Starting inside the hysteresis band initializes to LogicBit::Unknown until first crossing.
    let mid_start = Trace::new(
        vec![0.0 * nanosecond, 2.0 * nanosecond, 4.0 * nanosecond],
        vec![0.5 * volt, 1.0 * volt, 0.0 * volt],
    )
    .unwrap();
    let sliced_mid =
        DigitalTrack::from_threshold("mid", &mid_start, 0.3 * volt, 0.7 * volt).unwrap();
    assert_eq!(sliced_mid.len(), 3);
    assert_eq!(sliced_mid.transitions()[0].value, bitx);
    assert_eq!(sliced_mid.transitions()[1].value, bit1);
    assert_eq!(sliced_mid.transitions()[2].value, bit0);

    // Validation errors on DigitalTrack construction & slicing.
    assert!(matches!(
        DigitalTrack::from_threshold("bad", &analog, 0.8 * volt, 0.2 * volt),
        Err(TraceError::Outside)
    ));
    assert!(matches!(
        DigitalTrack::from_threshold("bad", &analog, f64::NAN * volt, 0.7 * volt),
        Err(TraceError::NonFinite)
    ));
    assert!(matches!(
        DigitalTrack::new(
            "empty",
            4,
            Vec::<DigitalTransition<Time>>::new(),
            1.0 * nanosecond
        ),
        Err(TraceError::TooFewKnots { .. })
    ));
    assert!(matches!(
        DigitalTrack::new(
            "bad_width",
            4,
            vec![DigitalTransition::new(0.0 * nanosecond, v_idle.clone())],
            1.0 * nanosecond,
        ),
        Err(TraceError::Shape)
    ));
    assert!(matches!(
        DigitalTrack::new(
            "non_inc",
            8,
            vec![
                DigitalTransition::new(5.0 * nanosecond, v_idle.clone()),
                DigitalTransition::new(5.0 * nanosecond, v_read.clone()),
            ],
            10.0 * nanosecond,
        ),
        Err(TraceError::NonIncreasing { .. })
    ));
    assert!(matches!(
        DigitalTrack::new(
            "bad_end",
            8,
            vec![DigitalTransition::new(10.0 * nanosecond, v_idle)],
            5.0 * nanosecond,
        ),
        Err(TraceError::Outside)
    ));
}

#[cfg(feature = "arrow")]
mod arrow_tests {
    use arrow_array::Float64Array;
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

            assert_eq!(b.num_columns(), 8);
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
                s.field_with_name("y_first")
                    .unwrap()
                    .metadata()
                    .get(META_UNIT)
                    .map(String::as_str),
                Some("V")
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
            assert_eq!(
                s.field_with_name("x_end")
                    .unwrap()
                    .metadata()
                    .get(META_UNIT)
                    .map(String::as_str),
                Some("s")
            );
            assert_eq!(
                s.field_with_name("y_last")
                    .unwrap()
                    .metadata()
                    .get(META_UNIT)
                    .map(String::as_str),
                Some("V")
            );
        }

        // Verify level-1 Arrow 4-tuple entry/exit columns round-trip through typed Traces.
        let l1_first_trace =
            trace_from_record_batch::<Time, Voltage>(&lod_batches[1], "x_start", "y_first")
                .unwrap();
        let l1_last_trace =
            trace_from_record_batch::<Time, Voltage>(&lod_batches[1], "x_end", "y_last").unwrap();
        assert_eq!(l1_first_trace.values()[0], trace.values()[0]);
        assert_eq!(l1_last_trace.values()[0], trace.values()[3]);
        assert_eq!(
            *l1_last_trace.values().last().unwrap(),
            trace.values()[n - 1]
        );

        // Verify the coarse root Arrow batch carries exact 4-tuple y_first / y_last values.
        let root_batch = lod_batches.last().unwrap();
        let root_schema = root_batch.schema();
        let root_y_first_arr = root_batch
            .column_by_name("y_first")
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        let root_y_last_arr = root_batch
            .column_by_name("y_last")
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();

        let y_first_field = root_schema.field_with_name("y_first").unwrap();
        let y_last_field = root_schema.field_with_name("y_last").unwrap();
        let root_first_v = thaum_series::UnitSeries::new(
            y_first_field
                .metadata()
                .get(META_PREFIX)
                .map_or("", String::as_str),
            y_first_field.metadata().get(META_UNIT).unwrap(),
            vec![root_y_first_arr.value(0)],
        )
        .unwrap()
        .to_samples::<Voltage>()
        .unwrap()[0];
        let root_last_v = thaum_series::UnitSeries::new(
            y_last_field
                .metadata()
                .get(META_PREFIX)
                .map_or("", String::as_str),
            y_last_field.metadata().get(META_UNIT).unwrap(),
            vec![root_y_last_arr.value(0)],
        )
        .unwrap()
        .to_samples::<Voltage>()
        .unwrap()[0];

        assert_eq!(root_first_v, trace.values()[0]);
        assert_eq!(root_last_v, trace.values()[n - 1]);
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

        // Verify the embedded root bucket captures the exact 4-tuple (first, min, max, last)
        // in vout's stored scale.
        let vout_stored = ds.column("vout").unwrap().values();
        let expected_min = vout_stored.iter().copied().fold(f64::INFINITY, f64::min);
        let expected_max = vout_stored
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);

        assert_eq!(root.y_first, vout_stored[0]);
        assert_eq!(root.y_min, expected_min);
        assert_eq!(root.y_max, expected_max);
        assert_eq!(root.y_last, vout_stored[n - 1]);

        // Verify level-1 embedded buckets also preserve per-bucket entry and exit values.
        let l1_first = vout_buckets[0];
        assert_eq!(l1_first.level, 1);
        assert_eq!(l1_first.y_first, vout_stored[0]);
        assert_eq!(l1_first.y_last, vout_stored[3]);
    }

    #[test]
    fn parquet_compact_binary_lod_and_legacy_json_fallback() {
        use std::fmt::Write as _;

        use parquet::arrow::ArrowWriter;
        use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
        use parquet::file::metadata::KeyValue;
        use parquet::file::properties::WriterProperties;
        use thaum_series::WaveformPyramid;
        use thaum_series::arrow_io::{
            ArrowSeriesError, LodBucketSummary, META_LOD_PYRAMID_JSON, dataset_to_record_batch,
        };

        let n = 1_536usize;
        let times: Vec<Time> = (0..n).map(|i| (i as f64 * 0.5) * nanosecond).collect();
        let mut vout: Vec<Voltage> = (0..n)
            .map(|i| {
                let s = ((i as f64) * 0.037).sin();
                (s * 1.234_567_890_123_456) * volt
            })
            .collect();

        // Include exact zero, signed zero, tiny sub-microvolt, and large glitch spikes.
        vout[0] = -0.0 * volt;
        vout[511] = 1e-12 * volt;
        vout[1_024] = -42.5 * volt;
        vout[1_400] = 99.75 * volt;

        let special_col = "v\"out\\ch\n1";
        let mut ds = Dataset::new(times.clone()).unwrap();
        ds.insert_samples(special_col, &vout).unwrap();

        let mut binary_buf = Vec::new();
        write_dataset_with_pyramids_parquet(&ds, "time", 4, &mut binary_buf).unwrap();

        // Inspect raw footer metadata to confirm compact versioned binary-LE Base64 encoding.
        let reader_builder =
            ParquetRecordBatchReaderBuilder::try_new(Bytes::from(binary_buf.clone())).unwrap();
        let raw_meta = reader_builder
            .metadata()
            .file_metadata()
            .key_value_metadata()
            .unwrap()
            .iter()
            .find(|kv| kv.key == META_LOD_PYRAMID_JSON)
            .and_then(|kv| kv.value.as_deref())
            .expect("missing embedded LOD metadata");

        assert!(
            raw_meta.starts_with("THLOD1:"),
            "expected THLOD1: compact binary metadata prefix, got {}",
            &raw_meta[..raw_meta.len().min(32)]
        );

        // Verify bit-for-bit bucket parity against WaveformPyramid::from_slices.
        let (ds_back, pyramids) =
            read_dataset_with_pyramids_parquet::<Time>(Bytes::from(binary_buf)).unwrap();
        assert_eq!(ds_back, ds);

        let axis_series = thaum_series::UnitSeries::from_samples(&times).unwrap();
        let expected_pyr = WaveformPyramid::<f64, f64>::from_slices(
            axis_series.values(),
            ds.column(special_col).unwrap().values(),
            4,
        )
        .unwrap();

        let mut expected_buckets = Vec::new();

        for level in 1..expected_pyr.level_count() {
            for b in expected_pyr.level_buckets(level).unwrap() {
                expected_buckets.push(LodBucketSummary {
                    level,
                    x_start: if b.x_start == 0.0 { 0.0 } else { b.x_start },
                    y_first: if b.y_first == 0.0 { 0.0 } else { b.y_first },
                    x_min: if b.x_min == 0.0 { 0.0 } else { b.x_min },
                    y_min: if b.y_min == 0.0 { 0.0 } else { b.y_min },
                    x_max: if b.x_max == 0.0 { 0.0 } else { b.x_max },
                    y_max: if b.y_max == 0.0 { 0.0 } else { b.y_max },
                    x_end: if b.x_end == 0.0 { 0.0 } else { b.x_end },
                    y_last: if b.y_last == 0.0 { 0.0 } else { b.y_last },
                });
            }
        }

        let got_buckets = &pyramids[special_col];
        assert_eq!(got_buckets.len(), expected_buckets.len());

        for (got, exp) in got_buckets.iter().zip(&expected_buckets) {
            assert_eq!(got.level, exp.level);
            assert_eq!(got.x_start.to_bits(), exp.x_start.to_bits());
            assert_eq!(got.y_first.to_bits(), exp.y_first.to_bits());
            assert_eq!(got.x_min.to_bits(), exp.x_min.to_bits());
            assert_eq!(got.y_min.to_bits(), exp.y_min.to_bits());
            assert_eq!(got.x_max.to_bits(), exp.x_max.to_bits());
            assert_eq!(got.y_max.to_bits(), exp.y_max.to_bits());
            assert_eq!(got.x_end.to_bits(), exp.x_end.to_bits());
            assert_eq!(got.y_last.to_bits(), exp.y_last.to_bits());
        }

        // Verify compact binary metadata is substantially smaller than equivalent legacy JSON.
        let mut legacy_json = String::from(r#"{"fanout":4,"columns":{"v\"out\\ch\n1":["#);

        for (idx, b) in expected_buckets.iter().enumerate() {
            if idx > 0 {
                legacy_json.push(',');
            }

            let _ = write!(
                legacy_json,
                "[{},{},{},{},{},{},{},{},{}]",
                b.level,
                b.x_start,
                b.y_first,
                b.x_min,
                b.y_min,
                b.x_max,
                b.y_max,
                b.x_end,
                b.y_last
            );
        }

        legacy_json.push_str("]}}");

        assert!(
            raw_meta.len() < legacy_json.len(),
            "expected binary metadata ({} B) to be smaller than JSON ({} B)",
            raw_meta.len(),
            legacy_json.len()
        );

        // Verify legacy JSON backward-compatible decoding on read.
        let batch = dataset_to_record_batch(&ds, "time").unwrap();
        let props = WriterProperties::builder()
            .set_key_value_metadata(Some(vec![KeyValue::new(
                META_LOD_PYRAMID_JSON.to_owned(),
                legacy_json,
            )]))
            .build();
        let mut legacy_buf = Vec::new();
        let mut writer =
            ArrowWriter::try_new(&mut legacy_buf, batch.schema(), Some(props)).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();

        let (legacy_ds, legacy_pyramids) =
            read_dataset_with_pyramids_parquet::<Time>(Bytes::from(legacy_buf)).unwrap();
        assert_eq!(legacy_ds, ds);
        assert_eq!(legacy_pyramids[special_col], expected_buckets);

        // Verify 0-column dataset round-trips cleanly with compact binary metadata.
        let empty_ds = Dataset::new(times).unwrap();
        let mut empty_buf = Vec::new();
        write_dataset_with_pyramids_parquet(&empty_ds, "time", 4, &mut empty_buf).unwrap();
        let (empty_back, empty_pyrs) =
            read_dataset_with_pyramids_parquet::<Time>(Bytes::from(empty_buf)).unwrap();
        assert_eq!(empty_back, empty_ds);
        assert!(empty_pyrs.is_empty());

        // Verify malformed binary metadata fails cleanly with InvalidSchema (no panic / OOM).
        for bad_payload in [
            "THLOD1:!!!",
            "THLOD1:AAAA",
            "THLOD1:AQAAAAAAAAAAAAAA", // fanout = 1 (< 2)
            "THLOD1:BAAAAAAAAAABAAAA", // truncated after col_count = 1
        ] {
            let bad_props = WriterProperties::builder()
                .set_key_value_metadata(Some(vec![KeyValue::new(
                    META_LOD_PYRAMID_JSON.to_owned(),
                    bad_payload.to_owned(),
                )]))
                .build();
            let mut bad_buf = Vec::new();
            let mut w =
                ArrowWriter::try_new(&mut bad_buf, batch.schema(), Some(bad_props)).unwrap();
            w.write(&batch).unwrap();
            w.close().unwrap();

            let err = read_dataset_with_pyramids_parquet::<Time>(Bytes::from(bad_buf)).unwrap_err();
            assert!(
                matches!(err, ArrowSeriesError::InvalidSchema(_)),
                "expected InvalidSchema for {bad_payload:?}, got {err:?}"
            );
        }
    }
}
