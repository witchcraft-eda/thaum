//! Bit-level, signed-zero, NaN, infinity, and tail-length parity tests verifying
//! `thaum-simd` SIMD kernels (`AVX-512F` / `AVX2` / portable) against exact scalar references.

use thaum_simd::{
    __argmin_argmax_chunks_f32, __argmin_argmax_chunks_f32_checked, __argmin_argmax_chunks_f64,
    __argmin_argmax_chunks_f64_checked, __argmin_argmax_f32, __argmin_argmax_f64,
    __argmin_argmax_ranges_f32, __argmin_argmax_ranges_f64, __is_strictly_increasing_finite_f32,
    __is_strictly_increasing_finite_f64, abs_slice, add_slice, all_finite, axpy_into, axpy_slice,
    clamp_into, lex, max_abs, min_max, norm_l2, sub_slice, sum_abs, temperatures_to_kelvin_slice,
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

#[test]
fn all_finite_tail_and_lane_parity_f64_f32() {
    use thaum::f32 as t32;
    use thaum::f64::*;

    for n in 0..=135 {
        let base64: Vec<Voltage> = (0..n)
            .map(|i| {
                let v = match i % 5 {
                    0 => -0.0,
                    1 => f64::MIN_POSITIVE * 0.5, // subnormal
                    2 => -f64::MAX,
                    3 => f64::MAX,
                    _ => (i as f64) * 1.25 - 50.0,
                };
                v * volt
            })
            .collect();
        assert!(all_finite(&base64), "all_finite f64 n={n}");

        let base32: Vec<t32::Voltage> = (0..n)
            .map(|i| {
                let v = match i % 5 {
                    0 => -0.0_f32,
                    1 => f32::MIN_POSITIVE * 0.5, // subnormal
                    2 => -f32::MAX,
                    3 => f32::MAX,
                    _ => (i as f32) * 1.25 - 50.0,
                };
                v * t32::volt
            })
            .collect();
        assert!(all_finite(&base32), "all_finite f32 n={n}");
    }

    // Place every non-finite flavor at every lane index across a 71-element slice.
    for pos in 0..71 {
        for bad in [f64::NAN, -f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut v = vec![1.0 * volt; 71];
            v[pos] = bad * volt;
            assert!(!all_finite(&v), "f64 non-finite at pos={pos}");
        }
        for bad in [f32::NAN, -f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut v = vec![1.0_f32 * t32::volt; 71];
            v[pos] = bad * t32::volt;
            assert!(!all_finite(&v), "f32 non-finite at pos={pos}");
        }
    }
}

#[test]
fn non_temporal_streaming_stores_and_misaligned_head_tail_parity() {
    use thaum::f32 as t32;
    use thaum::f64::*;

    // Exceeds the 48 MiB non-temporal streaming store threshold (> 6,291,456 f64 / > 12,582,912 f32)
    // with odd lengths and misaligned sub-slice offsets exercising masked head + 64B-aligned
    // vmovntpd/vmovntps + masked tail + sfence.
    {
        let total = 6_291_485usize; // > 48 MiB
        let a: Vec<Voltage> = (0..total)
            .map(|i| (((i & 255) as f64) - 127.5) * volt)
            .collect();
        let b: Vec<Voltage> = (0..total)
            .map(|i| (((i & 127) as f64) * 0.5 - 30.0) * volt)
            .collect();
        let cur_y: Vec<Current> = (0..total)
            .map(|i| (((i & 63) as f64) * 0.25) * ampere)
            .collect();
        let mut out_v = vec![Voltage::ZERO; total];
        let mut out_c = vec![Current::ZERO; total];

        // Misaligned starting offset 3 and odd length > 6_291_456.
        let off = 3usize;
        let len = total - off - 2; // 6_291_480 (still > 48 MiB, misaligned head & odd tail)
        let sa = &a[off..off + len];
        let sb = &b[off..off + len];
        let sy = &cur_y[off..off + len];
        let so_v = &mut out_v[off..off + len];
        let so_c = &mut out_c[off..off + len];

        let check_indices = |n: usize| -> Vec<usize> {
            let mut idxs: Vec<usize> = (0..64).collect();
            idxs.extend((n - 64)..n);
            for k in (64..n - 64).step_by(65_537) {
                idxs.push(k);
            }
            idxs
        };
        let probes = check_indices(len);

        add_slice(sa, sb, so_v).unwrap();
        for &i in &probes {
            let exp = sa[i].in_unit(volt) + sb[i].in_unit(volt);
            assert_eq!(
                so_v[i].in_unit(volt).to_bits(),
                exp.to_bits(),
                "nt add64 i={i}"
            );
        }

        sub_slice(sa, sb, so_v).unwrap();
        for &i in &probes {
            let exp = sa[i].in_unit(volt) - sb[i].in_unit(volt);
            assert_eq!(
                so_v[i].in_unit(volt).to_bits(),
                exp.to_bits(),
                "nt sub64 i={i}"
            );
        }

        axpy_into(0.5 * siemens, sa, sy, so_c).unwrap();
        for &i in &probes {
            let exp = 0.5 * sa[i].in_unit(volt) + sy[i].in_unit(ampere);
            assert_eq!(
                so_c[i].in_unit(ampere).to_bits(),
                exp.to_bits(),
                "nt axpy_into64 i={i}"
            );
        }

        abs_slice(sa, so_v).unwrap();
        for &i in &probes {
            let exp = sa[i].in_unit(volt).abs();
            assert_eq!(
                so_v[i].in_unit(volt).to_bits(),
                exp.to_bits(),
                "nt abs64 i={i}"
            );
        }

        clamp_into(sa, -40.0 * volt, 40.0 * volt, so_v).unwrap();
        for &i in &probes {
            let exp = ref_min_f64(ref_max_f64(sa[i].in_unit(volt), -40.0), 40.0);
            assert_eq!(
                so_v[i].in_unit(volt).to_bits(),
                exp.to_bits(),
                "nt clamp64 i={i}"
            );
        }

        // Verify adjacent sentinel elements outside the sub-slice were never clobbered.
        for s in [0, 1, 2, off + len, off + len + 1] {
            assert_eq!(out_v[s], Voltage::ZERO, "sentinel clobbered at {s}");
            assert_eq!(out_c[s], Current::ZERO, "sentinel clobbered at {s}");
        }

        // Large copy path (> 48 MiB) via temperatures_to_kelvin_slice.
        let temps: Vec<Temperature> = (0..total)
            .map(|i| kelvin.at(200.0 + (i & 255) as f64))
            .collect();
        let mut kelvin_out = vec![-1.0_f64; total];
        temperatures_to_kelvin_slice(&temps[off..off + len], &mut kelvin_out[off..off + len])
            .unwrap();
        for &i in &probes {
            assert_eq!(
                kelvin_out[off + i].to_bits(),
                temps[off + i].as_kelvin().to_bits(),
                "nt copy64 i={i}"
            );
        }
        assert_eq!(kelvin_out[off - 1], -1.0);
        assert_eq!(kelvin_out[off + len], -1.0);
    }

    // f32 > 48 MiB non-temporal streaming stores with misaligned offset and odd tail.
    {
        let total = 12_582_945usize;
        let a: Vec<t32::Voltage> = (0..total)
            .map(|i| (((i & 255) as f32) - 127.5) * t32::volt)
            .collect();
        let b: Vec<t32::Voltage> = (0..total)
            .map(|i| (((i & 127) as f32) * 0.5 - 30.0) * t32::volt)
            .collect();
        let cur_y: Vec<t32::Current> = (0..total)
            .map(|i| (((i & 63) as f32) * 0.25) * t32::ampere)
            .collect();
        let mut out_v = vec![t32::Voltage::ZERO; total];
        let mut out_c = vec![t32::Current::ZERO; total];

        let off = 5usize;
        let len = total - off - 3; // 12_582_937 (> 48 MiB, misaligned head & odd tail)
        let sa = &a[off..off + len];
        let sb = &b[off..off + len];
        let sy = &cur_y[off..off + len];
        let so_v = &mut out_v[off..off + len];
        let so_c = &mut out_c[off..off + len];

        let mut probes: Vec<usize> = (0..64).collect();
        probes.extend((len - 64)..len);
        for k in (64..len - 64).step_by(131_071) {
            probes.push(k);
        }

        add_slice(sa, sb, so_v).unwrap();
        for &i in &probes {
            let exp = sa[i].in_unit(t32::volt) + sb[i].in_unit(t32::volt);
            assert_eq!(
                so_v[i].in_unit(t32::volt).to_bits(),
                exp.to_bits(),
                "nt add32 i={i}"
            );
        }

        sub_slice(sa, sb, so_v).unwrap();
        for &i in &probes {
            let exp = sa[i].in_unit(t32::volt) - sb[i].in_unit(t32::volt);
            assert_eq!(
                so_v[i].in_unit(t32::volt).to_bits(),
                exp.to_bits(),
                "nt sub32 i={i}"
            );
        }

        axpy_into(0.5_f32 * t32::siemens, sa, sy, so_c).unwrap();
        for &i in &probes {
            let exp = 0.5_f32 * sa[i].in_unit(t32::volt) + sy[i].in_unit(t32::ampere);
            assert_eq!(
                so_c[i].in_unit(t32::ampere).to_bits(),
                exp.to_bits(),
                "nt axpy_into32 i={i}"
            );
        }

        abs_slice(sa, so_v).unwrap();
        for &i in &probes {
            let exp = sa[i].in_unit(t32::volt).abs();
            assert_eq!(
                so_v[i].in_unit(t32::volt).to_bits(),
                exp.to_bits(),
                "nt abs32 i={i}"
            );
        }

        clamp_into(sa, -40.0_f32 * t32::volt, 40.0_f32 * t32::volt, so_v).unwrap();
        for &i in &probes {
            let exp = ref_min_f32(ref_max_f32(sa[i].in_unit(t32::volt), -40.0), 40.0);
            assert_eq!(
                so_v[i].in_unit(t32::volt).to_bits(),
                exp.to_bits(),
                "nt clamp32 i={i}"
            );
        }

        for s in [0, 4, off + len, off + len + 2] {
            assert_eq!(out_v[s], t32::Voltage::ZERO, "sentinel32 clobbered at {s}");
            assert_eq!(out_c[s], t32::Current::ZERO, "sentinel32 clobbered at {s}");
        }
    }
}

#[test]
fn norm_l2_f32_blocked_neumaier_precision_and_extremes() {
    use thaum::f32::*;

    // High dynamic range where naive f32 accumulation loses all small terms.
    let mut mixed = vec![1e-4_f32 * meter; 4097];
    mixed[0] = 1.0_f32 * meter;
    let ref_sq: f64 = mixed
        .iter()
        .map(|q| {
            let v = q.in_unit(meter) as f64;
            v * v
        })
        .sum();
    let expected = ref_sq.sqrt() as f32;
    let got = norm_l2(&mixed).in_unit(meter);
    assert!(
        got.to_bits().abs_diff(expected.to_bits()) <= 1,
        "got={got}, expected={expected}"
    );

    // Extreme f32 magnitudes (overflow/underflow guarded).
    let mut huge = vec![0.0_f32 * meter; 133];
    huge[19] = 3.0e35_f32 * meter;
    huge[127] = 4.0e35_f32 * meter;
    let got_huge = norm_l2(&huge).in_unit(meter);
    assert!(((got_huge - 5.0e35_f32) / 5.0e35_f32).abs() < 1e-6);

    let mut tiny = vec![0.0_f32 * meter; 133];
    tiny[19] = 3.0e-35_f32 * meter;
    tiny[127] = 4.0e-35_f32 * meter;
    let got_tiny = norm_l2(&tiny).in_unit(meter);
    assert!(((got_tiny - 5.0e-35_f32) / 5.0e-35_f32).abs() < 1e-6);

    let mut with_inf = vec![1.0_f32 * meter; 133];
    with_inf[67] = f32::NEG_INFINITY * meter;
    assert_eq!(norm_l2(&with_inf).in_unit(meter), f32::INFINITY);

    let mut with_nan = vec![1.0_f32 * meter; 133];
    with_nan[67] = f32::NAN * meter;
    assert!(norm_l2(&with_nan).in_unit(meter).is_nan());
}

#[test]
fn waveform_checked_chunks_and_monotonic_axis_parity() {
    for n in 0..=135 {
        let xs64: Vec<f64> = (0..n).map(|i| i as f64 * 0.5).collect();
        let xs32: Vec<f32> = (0..n).map(|i| i as f32 * 0.5).collect();
        assert_eq!(
            __is_strictly_increasing_finite_f64(&xs64),
            n >= 2,
            "inc64 n={n}"
        );
        assert_eq!(
            __is_strictly_increasing_finite_f32(&xs32),
            n >= 2,
            "inc32 n={n}"
        );

        if n >= 2 {
            // Equal adjacent elements must fail.
            let mut eq64 = xs64.clone();
            eq64[n - 1] = eq64[n - 2];
            assert!(!__is_strictly_increasing_finite_f64(&eq64), "eq64 n={n}");

            let mut eq32 = xs32.clone();
            eq32[n - 1] = eq32[n - 2];
            assert!(!__is_strictly_increasing_finite_f32(&eq32), "eq32 n={n}");
        }

        if n >= 1 {
            // NaN or Inf at end must fail.
            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let mut b64 = xs64.clone();
                b64[n - 1] = bad;
                assert!(!__is_strictly_increasing_finite_f64(&b64), "bad64 n={n}");
            }
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut b32 = xs32.clone();
                b32[n - 1] = bad;
                assert!(!__is_strictly_increasing_finite_f32(&b32), "bad32 n={n}");
            }
        }
    }

    // Fused finite + chunk argmin/argmax parity across fanouts & non-finite injection.
    let ys64: Vec<f64> = (0..137).map(|i| ((i as f64) * 0.31).sin() * 10.0).collect();
    let ys32: Vec<f32> = ys64.iter().map(|&v| v as f32).collect();
    for fanout in [4usize, 8, 16, 17] {
        let count = ys64.len().div_ceil(fanout);
        let mut out64 = vec![(0, 0); count];
        let mut out32 = vec![(0, 0); count];
        assert!(__argmin_argmax_chunks_f64_checked(
            &ys64, fanout, 7, &mut out64
        ));
        assert!(__argmin_argmax_chunks_f32_checked(
            &ys32, fanout, 7, &mut out32
        ));

        let mut ref64 = vec![(0, 0); count];
        let mut ref32 = vec![(0, 0); count];
        __argmin_argmax_chunks_f64(&ys64, fanout, 7, &mut ref64);
        __argmin_argmax_chunks_f32(&ys32, fanout, 7, &mut ref32);
        assert_eq!(out64, ref64, "checked chunks64 f={fanout}");
        assert_eq!(out32, ref32, "checked chunks32 f={fanout}");

        // Inject non-finite at start, middle, and tail.
        for bad_pos in [0, 63, 64, 136] {
            let mut b64 = ys64.clone();
            b64[bad_pos] = f64::NAN;
            assert!(!__argmin_argmax_chunks_f64_checked(
                &b64, fanout, 0, &mut out64
            ));
            b64[bad_pos] = f64::INFINITY;
            assert!(!__argmin_argmax_chunks_f64_checked(
                &b64, fanout, 0, &mut out64
            ));

            let mut b32 = ys32.clone();
            b32[bad_pos] = f32::NAN;
            assert!(!__argmin_argmax_chunks_f32_checked(
                &b32, fanout, 0, &mut out32
            ));
            b32[bad_pos] = f32::NEG_INFINITY;
            assert!(!__argmin_argmax_chunks_f32_checked(
                &b32, fanout, 0, &mut out32
            ));
        }
    }
}

#[test]
fn avx512bw_lex_parity_all_lengths_and_boundaries() {
    // 1. Verify every single byte 0x00..=0xFF is classified identically to scalar reference
    //    for `is_ascii`, `skip_ascii_whitespace`, `scan_ascii_digits`, `find_byte`, `find_any_byte4`.
    for byte in 0u8..=255 {
        let single = [byte];
        assert_eq!(
            lex::is_ascii(&single),
            byte < 128,
            "is_ascii byte={byte:#x}"
        );
        let is_ws = matches!(byte, b' ' | b'\t' | b'\r' | b'\n');
        assert_eq!(
            lex::skip_ascii_whitespace(&single),
            usize::from(is_ws),
            "skip_ws byte={byte:#x}"
        );
        assert_eq!(
            lex::scan_ascii_digits(&single),
            usize::from(byte.is_ascii_digit()),
            "scan_digits byte={byte:#x}"
        );
        assert_eq!(
            lex::find_byte(&single, b'<'),
            (byte == b'<').then_some(0),
            "find_byte byte={byte:#x}"
        );
        let in4 = matches!(byte, b'<' | b'>' | b'&' | b'\\');
        assert_eq!(
            lex::find_any_byte4(&single, *b"<>&\\"),
            in4.then_some(0),
            "find_any_byte4 byte={byte:#x}"
        );
    }

    // 2. Sweep all lengths 0..=265 (covering 1..4 ZMM vectors + every masked tail length).
    for len in 0..=265 {
        let ascii = vec![b'x'; len];
        assert!(lex::is_ascii(&ascii), "is_ascii len={len}");
        assert_eq!(lex::find_byte(&ascii, b'<'), None);
        assert_eq!(lex::find_any_byte4(&ascii, *b"<>&\\"), None);

        let ws: Vec<u8> = (0..len).map(|i| b" \t\r\n"[i & 3]).collect();
        assert_eq!(lex::skip_ascii_whitespace(&ws), len, "all_ws len={len}");

        let digits: Vec<u8> = (0..len).map(|i| b'0' + (i % 10) as u8).collect();
        assert_eq!(lex::scan_ascii_digits(&digits), len, "all_digits len={len}");

        if len > 0 {
            for pos in [0, len / 2, len - 1] {
                let mut non_ascii = ascii.clone();
                non_ascii[pos] = 0x80;
                assert!(!lex::is_ascii(&non_ascii), "non_ascii len={len} pos={pos}");

                let mut hit = ascii.clone();
                hit[pos] = b'<';
                assert_eq!(lex::find_byte(&hit, b'<'), Some(pos));

                let mut hit4 = ascii.clone();
                hit4[pos] = b'\\';
                assert_eq!(lex::find_any_byte4(&hit4, *b"<>&\\"), Some(pos));

                let mut stop_ws = ws.clone();
                stop_ws[pos] = b'\x0c'; // form-feed is NOT in {space, \t, \r, \n}
                assert_eq!(lex::skip_ascii_whitespace(&stop_ws), pos);

                let mut stop_d = digits.clone();
                stop_d[pos] = b'.';
                assert_eq!(lex::scan_ascii_digits(&stop_d), pos);
            }
        }
    }

    // 3. `split_whitespace_ranges` parity on tokens crossing 32/64/128/256-byte boundaries
    //    and capacity truncation.
    let ref_split = |bytes: &[u8]| -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut i = 0;
        while i < bytes.len() {
            while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\r' | b'\n') {
                i += 1;
            }
            if i >= bytes.len() {
                break;
            }
            let s = i;
            while i < bytes.len() && !matches!(bytes[i], b' ' | b'\t' | b'\r' | b'\n') {
                i += 1;
            }
            out.push((s, i));
        }
        out
    };

    let sample = b"  R1\tvdd_core\tnet_0000000000000000000000000000000000000000000000000000001 10.5kOhm\r\nC2 net_1 gnd 4.7pF  V1 in gnd dc 3.3V ac 100uV\n\tX3 a b c d e f g h i j k l m n o p q r s t u v w x y z 0 1 2 3 4 5 6 7 8 9  tail_tok";
    for prefix_len in 0..=sample.len() {
        let slice = &sample[..prefix_len];
        let expected = ref_split(slice);
        let mut got = vec![(0usize, 0usize); expected.len() + 4];
        let count = lex::split_whitespace_ranges(slice, &mut got);
        assert_eq!(
            &got[..count],
            expected.as_slice(),
            "split prefix_len={prefix_len}"
        );

        // Capacity truncation check.
        if expected.len() >= 3 {
            let mut small = [(0usize, 0usize); 3];
            let c2 = lex::split_whitespace_ranges(slice, &mut small);
            assert_eq!(c2, 3);
            assert_eq!(&small[..3], &expected[..3]);
        }
    }
}
