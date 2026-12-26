//! Exact parity tests for SIMD-accelerated `Trace::decimate_minmax_lod_into` and
//! `WaveformPyramid` (`f64` and `f32`) against scalar reference envelopes across
//! ties, single-sample glitches, prime lengths, and zoomed-in / zoomed-out viewports.

use std::sync::Arc;
use thaum_series::{Trace, WaveformPyramid};

fn scalar_decimate_f64(axis: &[f64], values: &[f64], buckets: usize) -> (Vec<f64>, Vec<f64>) {
    let n = axis.len();
    if n <= 2 * buckets {
        return (axis.to_vec(), values.to_vec());
    }
    let mut out_x = Vec::with_capacity(2 * buckets);
    let mut out_y = Vec::with_capacity(2 * buckets);
    for b in 0..buckets {
        let start = ((b as u128 * n as u128) / buckets as u128) as usize;
        let end = (((b + 1) as u128 * n as u128) / buckets as u128) as usize;
        let mut min_i = start;
        let mut max_i = start;
        let mut min_v = values[start];
        let mut max_v = min_v;
        for (idx, &v) in values.iter().enumerate().take(end).skip(start + 1) {
            if v < min_v {
                min_v = v;
                min_i = idx;
            }
            if v > max_v {
                max_v = v;
                max_i = idx;
            }
        }
        if min_i == max_i {
            out_x.push(axis[min_i]);
            out_y.push(values[min_i]);
        } else if min_i < max_i {
            out_x.push(axis[min_i]);
            out_y.push(values[min_i]);
            out_x.push(axis[max_i]);
            out_y.push(values[max_i]);
        } else {
            out_x.push(axis[max_i]);
            out_y.push(values[max_i]);
            out_x.push(axis[min_i]);
            out_y.push(values[min_i]);
        }
    }
    (out_x, out_y)
}

#[test]
fn decimate_and_pyramid_exact_parity_f64() {
    use thaum::f64::*;

    let n = 4097usize;
    let raw_x: Vec<f64> = (0..n).map(|i| i as f64 * 1e-6).collect();
    let raw_y: Vec<f64> = (0..n)
        .map(|i| match i {
            77 => 19.5,
            1023 => -18.25,
            2048 | 2051 => -12.0, // exact tie
            3333 => 21.0,
            _ => (i as f64 * 0.031).sin() * 3.0,
        })
        .collect();

    let xs: Vec<Time> = raw_x.iter().map(|&t| t * second).collect();
    let ys: Vec<Voltage> = raw_y.iter().map(|&v| v * volt).collect();
    let trace = Trace::new(xs.clone(), ys.clone()).unwrap();

    for buckets in [1usize, 7, 64, 127, 512, 1024] {
        let mut out_x = vec![Time::ZERO; 2 * buckets];
        let mut out_y = vec![Voltage::ZERO; 2 * buckets];
        let written = trace
            .decimate_minmax_lod_into(buckets, &mut out_x, &mut out_y)
            .unwrap();
        let (ref_x, ref_y) = scalar_decimate_f64(&raw_x, &raw_y, buckets);
        assert_eq!(written, ref_x.len(), "f64 buckets={buckets}");
        for i in 0..written {
            assert_eq!(out_x[i].in_unit(second).to_bits(), ref_x[i].to_bits());
            assert_eq!(out_y[i].in_unit(volt).to_bits(), ref_y[i].to_bits());
        }
    }

    let pyramid = WaveformPyramid::from_shared(Arc::from(xs), Arc::from(ys), 8).unwrap();
    for (x0, x1, buckets) in [
        (0.0, 4096e-6, 128usize),
        (500e-6, 1500e-6, 64usize),
        (1000e-6, 1050e-6, 64usize),
        (2000e-6, 3500e-6, 19usize),
    ] {
        let mut out_x = vec![Time::ZERO; 2 * buckets];
        let mut out_y = vec![Voltage::ZERO; 2 * buckets];
        let written = pyramid
            .query_viewport_into(x0 * second, x1 * second, buckets, &mut out_x, &mut out_y)
            .unwrap();
        let lo = raw_x.partition_point(|&t| t < x0);
        let hi = raw_x.partition_point(|&t| t <= x1);
        let (ref_x, ref_y) = scalar_decimate_f64(&raw_x[lo..hi], &raw_y[lo..hi], buckets);
        assert_eq!(written, ref_x.len(), "pyramid f64 [{x0}, {x1}] b={buckets}");
        for i in 0..written {
            assert_eq!(out_x[i].in_unit(second).to_bits(), ref_x[i].to_bits());
            assert_eq!(out_y[i].in_unit(volt).to_bits(), ref_y[i].to_bits());
        }
    }
}

#[test]
fn decimate_and_pyramid_exact_parity_f32() {
    use thaum::f32::*;

    let n = 4097usize;
    let raw_x: Vec<f32> = (0..n).map(|i| i as f32).collect();
    let raw_y: Vec<f32> = (0..n)
        .map(|i| match i {
            77 => 19.5_f32,
            1023 => -18.25_f32,
            2048 | 2051 => -12.0_f32,
            3333 => 21.0_f32,
            _ => (i as f32 * 0.031).sin() * 3.0,
        })
        .collect();
    let raw_x64: Vec<f64> = raw_x.iter().map(|&v| v as f64).collect();
    let raw_y64: Vec<f64> = raw_y.iter().map(|&v| v as f64).collect();

    let xs: Vec<Time> = raw_x.iter().map(|&t| t * second).collect();
    let ys: Vec<Voltage> = raw_y.iter().map(|&v| v * volt).collect();
    let trace = Trace::new(xs.clone(), ys.clone()).unwrap();

    for buckets in [1usize, 7, 64, 127, 512, 1024] {
        let mut out_x = vec![Time::ZERO; 2 * buckets];
        let mut out_y = vec![Voltage::ZERO; 2 * buckets];
        let written = trace
            .decimate_minmax_lod_into(buckets, &mut out_x, &mut out_y)
            .unwrap();
        let (ref_x, ref_y) = scalar_decimate_f64(&raw_x64, &raw_y64, buckets);
        assert_eq!(written, ref_x.len(), "f32 buckets={buckets}");
        for i in 0..written {
            assert_eq!(
                out_x[i].in_unit(second).to_bits(),
                (ref_x[i] as f32).to_bits()
            );
            assert_eq!(
                out_y[i].in_unit(volt).to_bits(),
                (ref_y[i] as f32).to_bits()
            );
        }
    }

    let pyramid = WaveformPyramid::from_trace(&trace, 8).unwrap();
    for (x0, x1, buckets) in [
        (0.0_f32, 4096.0_f32, 128usize),
        (500.0_f32, 1500.0_f32, 64usize),
        (1000.0_f32, 1050.0_f32, 64usize),
        (2000.0_f32, 3500.0_f32, 19usize),
    ] {
        let mut out_x = vec![Time::ZERO; 2 * buckets];
        let mut out_y = vec![Voltage::ZERO; 2 * buckets];
        let written = pyramid
            .query_viewport_into(x0 * second, x1 * second, buckets, &mut out_x, &mut out_y)
            .unwrap();
        let lo = raw_x.partition_point(|&t| t < x0);
        let hi = raw_x.partition_point(|&t| t <= x1);
        let (ref_x, ref_y) = scalar_decimate_f64(&raw_x64[lo..hi], &raw_y64[lo..hi], buckets);
        assert_eq!(written, ref_x.len(), "pyramid f32 [{x0}, {x1}] b={buckets}");
        for i in 0..written {
            assert_eq!(
                out_x[i].in_unit(second).to_bits(),
                (ref_x[i] as f32).to_bits()
            );
            assert_eq!(
                out_y[i].in_unit(volt).to_bits(),
                (ref_y[i] as f32).to_bits()
            );
        }
    }
}
