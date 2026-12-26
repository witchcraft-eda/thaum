//! Bit-level, signed-zero, NaN, infinity, and tail-length parity tests verifying
//! `thaum-simd` SIMD kernels (`AVX-512F` / `AVX2` / portable) against exact scalar references.

use thaum_simd::{
    __argmin_argmax_chunks_f32, __argmin_argmax_chunks_f64, __argmin_argmax_f32,
    __argmin_argmax_f64, __argmin_argmax_ranges_f32, __argmin_argmax_ranges_f64, abs_slice,
    add_slice, axpy_into, axpy_slice, clamp_into, max_abs, min_max, norm_l2, sub_slice, sum_abs,
};

fn ref_min_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        b
    } else if b.is_nan() {
        a
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_negative() || b.is_sign_negative() {
            -0.0
        } else {
            0.0
        }
    } else if a < b {
        a
    } else {
        b
    }
}

fn ref_max_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        b
    } else if b.is_nan() {
        a
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_positive() || b.is_sign_positive() {
            0.0
        } else {
            -0.0
        }
    } else if a > b {
        a
    } else {
        b
    }
}

fn ref_min_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        b
    } else if b.is_nan() {
        a
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_negative() || b.is_sign_negative() {
            -0.0
        } else {
            0.0
        }
    } else if a < b {
        a
    } else {
        b
    }
}

fn ref_max_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        b
    } else if b.is_nan() {
        a
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_positive() || b.is_sign_positive() {
            0.0
        } else {
            -0.0
        }
    } else if a > b {
        a
    } else {
        b
    }
}

fn ref_argmin_argmax_f64(s: &[f64]) -> Option<(usize, usize)> {
    let &first = s.first()?;
    let mut min_i = 0usize;
    let mut max_i = 0usize;
    let mut min_v = first;
    let mut max_v = first;
    for (idx, &v) in s.iter().enumerate().skip(1) {
        if v < min_v {
            min_v = v;
            min_i = idx;
        }
        if v > max_v {
            max_v = v;
            max_i = idx;
        }
    }
    Some((min_i, max_i))
}

fn ref_argmin_argmax_f32(s: &[f32]) -> Option<(usize, usize)> {
    let &first = s.first()?;
    let mut min_i = 0usize;
    let mut max_i = 0usize;
    let mut min_v = first;
    let mut max_v = first;
    for (idx, &v) in s.iter().enumerate().skip(1) {
        if v < min_v {
            min_v = v;
            min_i = idx;
        }
        if v > max_v {
            max_v = v;
            max_i = idx;
        }
    }
    Some((min_i, max_i))
}

#[test]
fn elementwise_and_reduction_tail_lengths_f64() {
    use thaum::f64::*;

    // Sweep every length 0..=135 across AVX-512F (8/32), AVX2 (4/16), and scalar tails.
    for n in 0..=135 {
        let raw_a: Vec<f64> = (0..n)
            .map(|i| {
                let k = i as f64;
                ((k * 1.37).sin() * 100.0) + if i % 11 == 0 { -0.0 } else { 0.0 }
            })
            .collect();
        let raw_b: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.73).cos() * 50.0).collect();

        let qa: Vec<Voltage> = raw_a.iter().map(|&v| v * volt).collect();
        let qb: Vec<Voltage> = raw_b.iter().map(|&v| v * volt).collect();

        let mut out_add = vec![Voltage::ZERO; n];
        let mut out_sub = vec![Voltage::ZERO; n];
        let mut out_abs = vec![Voltage::ZERO; n];
        let mut out_clamp = vec![Voltage::ZERO; n];
        let mut out_axpy_in = qb.clone();
        let mut out_axpy_into = vec![Current::ZERO; n];
        let currents_y: Vec<Current> = raw_b.iter().map(|&v| v * ampere).collect();

        add_slice(&qa, &qb, &mut out_add).unwrap();
        sub_slice(&qa, &qb, &mut out_sub).unwrap();
        abs_slice(&qa, &mut out_abs).unwrap();
        clamp_into(&qa, -25.0 * volt, 25.0 * volt, &mut out_clamp).unwrap();
        axpy_slice(2.25, &qa, &mut out_axpy_in).unwrap();
        axpy_into(0.5 * siemens, &qa, &currents_y, &mut out_axpy_into).unwrap();

        for i in 0..n {
            assert_eq!(
                out_add[i].in_unit(volt).to_bits(),
                (raw_a[i] + raw_b[i]).to_bits(),
                "add n={n} i={i}"
            );
            assert_eq!(
                out_sub[i].in_unit(volt).to_bits(),
                (raw_a[i] - raw_b[i]).to_bits(),
                "sub n={n} i={i}"
            );
            assert_eq!(
                out_abs[i].in_unit(volt).to_bits(),
                raw_a[i].abs().to_bits(),
                "abs n={n} i={i}"
            );
            let exp_clamp = ref_min_f64(ref_max_f64(raw_a[i], -25.0), 25.0);
            assert_eq!(
                out_clamp[i].in_unit(volt).to_bits(),
                exp_clamp.to_bits(),
                "clamp n={n} i={i}"
            );
            assert_eq!(
                out_axpy_in[i].in_unit(volt).to_bits(),
                (2.25 * raw_a[i] + raw_b[i]).to_bits(),
                "axpy_slice n={n} i={i}"
            );
            assert_eq!(
                out_axpy_into[i].in_unit(ampere).to_bits(),
                (0.5 * raw_a[i] + raw_b[i]).to_bits(),
                "axpy_into n={n} i={i}"
            );
        }

        let got_mm = min_max(&qa);
        let got_ma = max_abs(&qa);
        let got_sa = sum_abs(&qa);
        let got_l2 = norm_l2(&qa);

        if n == 0 {
            assert_eq!(got_mm, None);
            assert_eq!(got_ma, None);
            assert_eq!(got_sa, Voltage::ZERO);
            assert_eq!(got_l2, Voltage::ZERO);
        } else {
            let mut ref_lo = raw_a[0];
            let mut ref_hi = raw_a[0];
            let mut ref_ma = raw_a[0].abs();
            let mut ref_sa = 0.0_f64;
            let mut ref_sq = 0.0_f64;
            for &v in &raw_a {
                ref_lo = ref_min_f64(ref_lo, v);
                ref_hi = ref_max_f64(ref_hi, v);
                ref_ma = ref_max_f64(ref_ma, v.abs());
                ref_sa += v.abs();
                ref_sq += v * v;
            }
            let (lo, hi) = got_mm.unwrap();
            assert_eq!(lo.in_unit(volt).to_bits(), ref_lo.to_bits(), "min n={n}");
            assert_eq!(hi.in_unit(volt).to_bits(), ref_hi.to_bits(), "max n={n}");
            assert_eq!(
                got_ma.unwrap().in_unit(volt).to_bits(),
                ref_ma.to_bits(),
                "max_abs n={n}"
            );
            let sa_err = (got_sa.in_unit(volt) - ref_sa).abs();
            assert!(
                sa_err <= 1e-11 * ref_sa.max(1.0),
                "sum_abs n={n}: err={sa_err}"
            );
            let ref_l2 = ref_sq.sqrt();
            let l2_err = (got_l2.in_unit(volt) - ref_l2).abs();
            assert!(
                l2_err <= 1e-12 * ref_l2.max(1.0),
                "norm_l2 n={n}: err={l2_err}"
            );
        }
    }
}

#[test]
fn elementwise_and_reduction_tail_lengths_f32() {
    use thaum::f32::*;

    for n in 0..=135 {
        let raw_a: Vec<f32> = (0..n).map(|i| ((i as f32) * 1.37).sin() * 100.0).collect();
        let raw_b: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.73).cos() * 50.0).collect();

        let qa: Vec<Voltage> = raw_a.iter().map(|&v| v * volt).collect();
        let qb: Vec<Voltage> = raw_b.iter().map(|&v| v * volt).collect();

        let mut out_add = vec![Voltage::ZERO; n];
        let mut out_sub = vec![Voltage::ZERO; n];
        let mut out_abs = vec![Voltage::ZERO; n];
        let mut out_clamp = vec![Voltage::ZERO; n];
        let mut out_axpy_in = qb.clone();
        let mut out_axpy_into = vec![Current::ZERO; n];
        let currents_y: Vec<Current> = raw_b.iter().map(|&v| v * ampere).collect();

        add_slice(&qa, &qb, &mut out_add).unwrap();
        sub_slice(&qa, &qb, &mut out_sub).unwrap();
        abs_slice(&qa, &mut out_abs).unwrap();
        clamp_into(&qa, -25.0_f32 * volt, 25.0_f32 * volt, &mut out_clamp).unwrap();
        axpy_slice(2.25, &qa, &mut out_axpy_in).unwrap();
        axpy_into(0.5_f32 * siemens, &qa, &currents_y, &mut out_axpy_into).unwrap();

        for i in 0..n {
            assert_eq!(
                out_add[i].in_unit(volt).to_bits(),
                (raw_a[i] + raw_b[i]).to_bits(),
                "add32 n={n} i={i}"
            );
            assert_eq!(
                out_sub[i].in_unit(volt).to_bits(),
                (raw_a[i] - raw_b[i]).to_bits(),
                "sub32 n={n} i={i}"
            );
            assert_eq!(
                out_abs[i].in_unit(volt).to_bits(),
                raw_a[i].abs().to_bits(),
                "abs32 n={n} i={i}"
            );
            let exp_clamp = ref_min_f32(ref_max_f32(raw_a[i], -25.0), 25.0);
            assert_eq!(
                out_clamp[i].in_unit(volt).to_bits(),
                exp_clamp.to_bits(),
                "clamp32 n={n} i={i}"
            );
            assert_eq!(
                out_axpy_in[i].in_unit(volt).to_bits(),
                (2.25_f32 * raw_a[i] + raw_b[i]).to_bits(),
                "axpy_slice32 n={n} i={i}"
            );
            assert_eq!(
                out_axpy_into[i].in_unit(ampere).to_bits(),
                (0.5_f32 * raw_a[i] + raw_b[i]).to_bits(),
                "axpy_into32 n={n} i={i}"
            );
        }

        let got_mm = min_max(&qa);
        let got_ma = max_abs(&qa);
        let got_sa = sum_abs(&qa);
        let got_l2 = norm_l2(&qa);

        if n == 0 {
            assert_eq!(got_mm, None);
            assert_eq!(got_ma, None);
            assert_eq!(got_sa, Voltage::ZERO);
            assert_eq!(got_l2, Voltage::ZERO);
        } else {
            let mut ref_lo = raw_a[0];
            let mut ref_hi = raw_a[0];
            let mut ref_ma = raw_a[0].abs();
            let mut ref_sa = 0.0_f64;
            let mut ref_sq = 0.0_f64;
            for &v in &raw_a {
                ref_lo = ref_min_f32(ref_lo, v);
                ref_hi = ref_max_f32(ref_hi, v);
                ref_ma = ref_max_f32(ref_ma, v.abs());
                ref_sa += (v as f64).abs();
                ref_sq += (v as f64) * (v as f64);
            }
            let (lo, hi) = got_mm.unwrap();
            assert_eq!(lo.in_unit(volt).to_bits(), ref_lo.to_bits(), "min32 n={n}");
            assert_eq!(hi.in_unit(volt).to_bits(), ref_hi.to_bits(), "max32 n={n}");
            assert_eq!(
                got_ma.unwrap().in_unit(volt).to_bits(),
                ref_ma.to_bits(),
                "max_abs32 n={n}"
            );
            let sa_err = (got_sa.in_unit(volt) as f64 - ref_sa).abs();
            assert!(
                sa_err <= 1e-4 * ref_sa.max(1.0),
                "sum_abs32 n={n}: err={sa_err}"
            );
            let ref_l2 = ref_sq.sqrt() as f32;
            let ulps = got_l2.in_unit(volt).to_bits().abs_diff(ref_l2.to_bits());
            assert!(ulps <= 2, "norm_l2 f32 n={n}: ulps={ulps}");
        }
    }
}

#[test]
fn signed_zero_nan_inf_and_extreme_norm_parity() {
    use thaum::f64::*;

    // Signed-zero placement at every index in a 71-element slice (crosses AVX-512F + tail).
    for neg_pos in 0..71 {
        let mut raw = vec![0.0_f64; 71];
        raw[neg_pos] = -0.0;
        let q: Vec<Length> = raw.iter().map(|&v| v * meter).collect();
        let (lo, hi) = min_max(&q).unwrap();
        assert_eq!(
            lo.in_unit(meter).to_bits(),
            (-0.0_f64).to_bits(),
            "neg_pos={neg_pos}"
        );
        assert_eq!(
            hi.in_unit(meter).to_bits(),
            (0.0_f64).to_bits(),
            "neg_pos={neg_pos}"
        );
    }

    // All -0.0 => both min and max are -0.0.
    let all_neg_zero = vec![-0.0_f64 * meter; 71];
    let (lo, hi) = min_max(&all_neg_zero).unwrap();
    assert_eq!(lo.in_unit(meter).to_bits(), (-0.0_f64).to_bits());
    assert_eq!(hi.in_unit(meter).to_bits(), (-0.0_f64).to_bits());

    // Single NaN at every position is ignored by min_max and max_abs, propagates in sum_abs and norm_l2.
    for nan_pos in 0..71 {
        let mut raw: Vec<f64> = (0..71).map(|i| (i as f64) - 35.0).collect();
        raw[nan_pos] = f64::NAN;
        let q: Vec<Length> = raw.iter().map(|&v| v * meter).collect();
        let (lo, hi) = min_max(&q).unwrap();
        let expected_lo = raw.iter().copied().fold(f64::NAN, ref_min_f64);
        let expected_hi = raw.iter().copied().fold(f64::NAN, ref_max_f64);
        let expected_ma = raw
            .iter()
            .copied()
            .map(f64::abs)
            .fold(f64::NAN, ref_max_f64);
        assert_eq!(
            lo.in_unit(meter).to_bits(),
            expected_lo.to_bits(),
            "nan_pos={nan_pos}"
        );
        assert_eq!(
            hi.in_unit(meter).to_bits(),
            expected_hi.to_bits(),
            "nan_pos={nan_pos}"
        );
        assert_eq!(
            max_abs(&q).unwrap().in_unit(meter).to_bits(),
            expected_ma.to_bits(),
            "max_abs nan_pos={nan_pos}"
        );
        assert!(sum_abs(&q).in_unit(meter).is_nan());
        assert!(norm_l2(&q).in_unit(meter).is_nan());
    }

    // All-NaN slice.
    let all_nan = vec![f64::NAN * meter; 71];
    let (lo, hi) = min_max(&all_nan).unwrap();
    assert!(lo.in_unit(meter).is_nan());
    assert!(hi.in_unit(meter).is_nan());
    assert!(max_abs(&all_nan).unwrap().in_unit(meter).is_nan());

    // Extreme magnitudes that would overflow/underflow naive squaring in norm_l2.
    let huge = vec![3.0e250 * meter, 4.0e250 * meter];
    let mut huge_wide = vec![0.0 * meter; 70];
    huge_wide[17] = 3.0e250 * meter;
    huge_wide[65] = 4.0e250 * meter;
    assert!(((norm_l2(&huge).in_unit(meter) - 5.0e250) / 5.0e250).abs() < 1e-14);
    assert!(((norm_l2(&huge_wide).in_unit(meter) - 5.0e250) / 5.0e250).abs() < 1e-14);

    let tiny = vec![3.0e-250 * meter, 4.0e-250 * meter];
    let mut tiny_wide = vec![0.0 * meter; 70];
    tiny_wide[17] = 3.0e-250 * meter;
    tiny_wide[65] = 4.0e-250 * meter;
    assert!(((norm_l2(&tiny).in_unit(meter) - 5.0e-250) / 5.0e-250).abs() < 1e-14);
    assert!(((norm_l2(&tiny_wide).in_unit(meter) - 5.0e-250) / 5.0e-250).abs() < 1e-14);

    // Infinity + NaN in norm_l2: IEEE-754 max-abs / hypot contract (Inf dominates or finite check).
    let mut with_inf = vec![1.0 * meter; 70];
    with_inf[40] = f64::NEG_INFINITY * meter;
    assert_eq!(norm_l2(&with_inf).in_unit(meter), f64::INFINITY);
    assert_eq!(sum_abs(&with_inf).in_unit(meter), f64::INFINITY);
    assert_eq!(max_abs(&with_inf).unwrap().in_unit(meter), f64::INFINITY);
}

#[test]
fn argmin_argmax_tie_breaking_and_batch_parity() {
    // Sweep lengths 0..=135 with repeated ties so first-occurrence tie-breaking is strictly verified.
    for n in 0..=135 {
        let data64: Vec<f64> = (0..n)
            .map(|i| match i % 13 {
                2 | 9 => -50.0,
                5 | 11 => 75.0,
                _ => ((i as f64) * 0.41).sin() * 20.0,
            })
            .collect();
        assert_eq!(
            __argmin_argmax_f64(&data64),
            ref_argmin_argmax_f64(&data64),
            "argmin_argmax_f64 n={n}"
        );

        let data32: Vec<f32> = data64.iter().map(|&v| v as f32).collect();
        assert_eq!(
            __argmin_argmax_f32(&data32),
            ref_argmin_argmax_f32(&data32),
            "argmin_argmax_f32 n={n}"
        );
    }

    // Batched range dispatch parity.
    let big64: Vec<f64> = (0..4097)
        .map(|i| ((i as f64) * 0.037).sin() + if i % 97 == 0 { -5.0 } else { 0.0 })
        .collect();
    let big32: Vec<f32> = big64.iter().map(|&v| v as f32).collect();
    let ranges: Vec<(usize, usize)> = vec![
        (0, 1),
        (1, 5),
        (5, 13),
        (13, 29),
        (29, 64),
        (64, 131),
        (131, 500),
        (500, 1777),
        (1777, 4097),
    ];
    let mut got64 = vec![(0, 0); ranges.len()];
    let mut got32 = vec![(0, 0); ranges.len()];
    __argmin_argmax_ranges_f64(&big64, &ranges, &mut got64);
    __argmin_argmax_ranges_f32(&big32, &ranges, &mut got32);

    for (idx, &(start, end)) in ranges.iter().enumerate() {
        let (mi64, ma64) = ref_argmin_argmax_f64(&big64[start..end]).unwrap();
        assert_eq!(
            got64[idx],
            (start + mi64, start + ma64),
            "ranges64 idx={idx}"
        );
        let (mi32, ma32) = ref_argmin_argmax_f32(&big32[start..end]).unwrap();
        assert_eq!(
            got32[idx],
            (start + mi32, start + ma32),
            "ranges32 idx={idx}"
        );
    }

    // Fixed-fanout chunk dispatch parity across multiple fanouts.
    for fanout in [2usize, 4, 7, 8, 16, 33] {
        let count = big64.len().div_ceil(fanout);
        let mut out64 = vec![(0, 0); count];
        let mut out32 = vec![(0, 0); count];
        __argmin_argmax_chunks_f64(&big64, fanout, 100, &mut out64);
        __argmin_argmax_chunks_f32(&big32, fanout, 100, &mut out32);
        for c in 0..count {
            let s = c * fanout;
            let e = (s + fanout).min(big64.len());
            let (mi64, ma64) = ref_argmin_argmax_f64(&big64[s..e]).unwrap();
            assert_eq!(
                out64[c],
                (100 + s + mi64, 100 + s + ma64),
                "chunks64 f={fanout} c={c}"
            );
            let (mi32, ma32) = ref_argmin_argmax_f32(&big32[s..e]).unwrap();
            assert_eq!(
                out32[c],
                (100 + s + mi32, 100 + s + ma32),
                "chunks32 f={fanout} c={c}"
            );
        }
    }
}
