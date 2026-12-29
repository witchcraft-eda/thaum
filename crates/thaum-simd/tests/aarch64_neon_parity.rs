//! Parity tests for cross-architecture & ARM64 NEON SIMD kernels (`add_assign_f64`,
//! `sub_assign_f64`, `scale_f64`, `axpy_f64`, `dot_f64`, `norm_sq_f64`,
//! `decimate_minmax_lod_f64`, and bulk arithmetic slice kernels).

use thaum::ShapeError;
use thaum::f64::*;
use thaum_simd::{
    add_assign_f64, add_assign_slice, axpy_f64, decimate_minmax_lod_f64, div_into, dot_f64,
    fma_into, max_slice, min_slice, mul_into, neg_slice, norm_sq_f64, scale_f64, scale_in_place,
    sqrt_slice_f64, sub_assign_f64, sub_assign_slice,
};

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let scale = expected.abs().max(1.0);
    let err = (actual - expected).abs();

    assert!(
        err <= tol * scale,
        "{label}: actual={actual:.17e}, expected={expected:.17e}, err={err:.3e}"
    );
}

#[test]
fn neon_and_portable_f64_kernels_match_scalar_across_all_lengths() {
    for len in (0..=35).chain([63, 64, 65, 255, 512, 1025]) {
        let a: Vec<f64> = (0..len)
            .map(|i| ((i as f64) * 0.37).sin() * 12.5 - 1.25)
            .collect();
        let b: Vec<f64> = (0..len)
            .map(|i| ((i as f64) * 0.53).cos() * 7.25 + 2.5)
            .collect();
        let c: Vec<f64> = (0..len).map(|i| (i as f64) * 0.1 - 3.0).collect();

        // add_assign_f64
        let mut dst = a.clone();
        add_assign_f64(&mut dst, &b).unwrap();
        for i in 0..len {
            assert_eq!(dst[i], a[i] + b[i], "add_assign len={len} i={i}");
        }

        // sub_assign_f64
        let mut dst = a.clone();
        sub_assign_f64(&mut dst, &b).unwrap();
        for i in 0..len {
            assert_eq!(dst[i], a[i] - b[i], "sub_assign len={len} i={i}");
        }

        // scale_f64
        let factor = -2.375;
        let mut dst = a.clone();
        scale_f64(&mut dst, factor);
        for i in 0..len {
            assert_eq!(dst[i], a[i] * factor, "scale len={len} i={i}");
        }

        // axpy_f64
        let alpha = 1.625;
        let mut dst = b.clone();
        axpy_f64(alpha, &a, &mut dst).unwrap();
        for i in 0..len {
            assert_eq!(dst[i], b[i] + alpha * a[i], "axpy len={len} i={i}");
        }

        // dot_f64
        let expected_dot: f64 = a.iter().zip(&b).map(|(&x, &y)| x * y).sum();
        let actual_dot = dot_f64(&a, &b).unwrap();
        assert_close(actual_dot, expected_dot, 1e-13, &format!("dot len={len}"));

        // norm_sq_f64
        let expected_nsq: f64 = a.iter().map(|&x| x * x).sum();
        let actual_nsq = norm_sq_f64(&a);
        assert_close(
            actual_nsq,
            expected_nsq,
            1e-13,
            &format!("norm_sq len={len}"),
        );

        // mul_into, div_into, fma_into, neg_slice, min_slice, max_slice, sqrt_slice_f64
        let mut out = vec![0.0_f64; len];

        mul_into(&a, &b, &mut out).unwrap();
        for i in 0..len {
            assert_eq!(out[i], a[i] * b[i]);
        }

        let pos_b: Vec<f64> = b.iter().map(|&x| x.abs() + 0.5).collect();
        div_into(&a, &pos_b, &mut out).unwrap();
        for i in 0..len {
            assert_eq!(out[i], a[i] / pos_b[i]);
        }

        fma_into(&a, &b, &c, &mut out).unwrap();
        for i in 0..len {
            assert_close(
                out[i],
                a[i].mul_add(b[i], c[i]),
                1e-15,
                &format!("fma len={len} i={i}"),
            );
        }

        neg_slice(&a, &mut out).unwrap();
        for i in 0..len {
            assert_eq!(out[i], -a[i]);
        }

        min_slice(&a, &b, &mut out).unwrap();
        for i in 0..len {
            assert_eq!(out[i], a[i].min(b[i]));
        }

        max_slice(&a, &b, &mut out).unwrap();
        for i in 0..len {
            assert_eq!(out[i], a[i].max(b[i]));
        }

        sqrt_slice_f64(&pos_b, &mut out).unwrap();
        for i in 0..len {
            assert_eq!(out[i], pos_b[i].sqrt());
        }
    }
}

#[test]
fn decimate_minmax_lod_f64_matches_scalar_reference_including_ties_and_nans() {
    fn scalar_lod(xs: &[f64], ys: &[f64], buckets: usize) -> (Vec<f64>, Vec<f64>) {
        let n = xs.len();
        if n <= buckets * 2 {
            return (xs.to_vec(), ys.to_vec());
        }

        let mut ox = Vec::new();
        let mut oy = Vec::new();

        for b in 0..buckets {
            let start = ((b as u128 * n as u128) / buckets as u128) as usize;
            let end = (((b + 1) as u128 * n as u128) / buckets as u128) as usize;
            let mut mi = start;
            let mut ma = start;
            let mut mv = ys[start];
            let mut xv = ys[start];

            for (offset, &v) in ys[start + 1..end].iter().enumerate() {
                let idx = start + 1 + offset;
                if v < mv {
                    mv = v;
                    mi = idx;
                }
                if v > xv {
                    xv = v;
                    ma = idx;
                }
            }

            if mi == ma {
                ox.push(xs[mi]);
                oy.push(ys[mi]);
            } else {
                let (f, s) = if mi < ma { (mi, ma) } else { (ma, mi) };
                ox.push(xs[f]);
                oy.push(ys[f]);
                ox.push(xs[s]);
                oy.push(ys[s]);
            }
        }

        (ox, oy)
    }

    for &(n, buckets) in &[(10, 8), (37, 5), (257, 17), (1024, 64), (4099, 128)] {
        let xs: Vec<f64> = (0..n).map(|i| i as f64 * 1e-6).collect();
        let mut ys: Vec<f64> = (0..n)
            .map(|i| {
                if i % 29 == 0 {
                    -5.0 // repeated exact ties
                } else if i % 31 == 0 {
                    5.0
                } else {
                    ((i as f64) * 0.13).sin() * 3.0
                }
            })
            .collect();

        // Test finite signal
        let (exp_x, exp_y) = scalar_lod(&xs, &ys, buckets);
        let mut out_x = vec![0.0; n.min(buckets * 2)];
        let mut out_y = vec![0.0; n.min(buckets * 2)];
        let written = decimate_minmax_lod_f64(&xs, &ys, buckets, &mut out_x, &mut out_y).unwrap();
        assert_eq!(&out_x[..written], exp_x.as_slice());
        assert_eq!(&out_y[..written], exp_y.as_slice());

        // Inject NaNs and verify bit-exact fallback parity
        if n > 20 {
            ys[7] = f64::NAN;
            ys[n / 2] = f64::NAN;
            let (exp_x, exp_y) = scalar_lod(&xs, &ys, buckets);
            let written =
                decimate_minmax_lod_f64(&xs, &ys, buckets, &mut out_x, &mut out_y).unwrap();
            assert_eq!(written, exp_x.len());

            for i in 0..written {
                assert_eq!(out_x[i].to_bits(), exp_x[i].to_bits());
                if exp_y[i].is_nan() {
                    assert!(out_y[i].is_nan());
                } else {
                    assert_eq!(out_y[i].to_bits(), exp_y[i].to_bits());
                }
            }
        }
    }

    // Typed slice in-place helpers + length mismatch atomicity.
    let mut v = [1.0 * volt, 2.0 * volt, 3.0 * volt, 4.0 * volt];
    let rhs = [0.5 * volt, -1.0 * volt, 2.5 * volt, -0.5 * volt];
    add_assign_slice(&mut v, &rhs).unwrap();
    assert_eq!(v, [1.5 * volt, 1.0 * volt, 5.5 * volt, 3.5 * volt]);

    sub_assign_slice(&mut v, &rhs).unwrap();
    assert_eq!(v, [1.0 * volt, 2.0 * volt, 3.0 * volt, 4.0 * volt]);

    scale_in_place(&mut v, 2.0);
    assert_eq!(v, [2.0 * volt, 4.0 * volt, 6.0 * volt, 8.0 * volt]);

    assert_eq!(
        add_assign_f64(&mut [1.0, 2.0], &[1.0]),
        Err(ShapeError::LengthMismatch {
            expected: 2,
            actual: 1
        })
    );
    assert_eq!(
        decimate_minmax_lod_f64(&[0.0; 10], &[0.0; 10], 0, &mut [0.0; 2], &mut [0.0; 2]),
        Err(ShapeError::LengthMismatch {
            expected: 1,
            actual: 0
        })
    );
}
