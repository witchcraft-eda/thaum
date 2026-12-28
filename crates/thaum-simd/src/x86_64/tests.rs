//! Direct unit tests for `x86_64` AVX-512F, AVX2, NT streaming, and scalar fallback paths.

use thaum::Magnitude;

use super::argmin_argmax::{
    argmin_argmax_chunks_f32_avx2, argmin_argmax_chunks_f32_checked, argmin_argmax_chunks_f64_avx2,
    argmin_argmax_chunks_f64_checked, argmin_argmax_f32_avx2, argmin_argmax_f32_scalar,
    argmin_argmax_f64_avx2, argmin_argmax_f64_scalar, argmin_argmax_ranges_f32_avx2,
    argmin_argmax_ranges_f64_avx2,
};
use super::classify::{
    all_finite_f32_avx2, all_finite_f32_avx512f, all_finite_f64_avx2, all_finite_f64_avx512f,
    is_strictly_increasing_f32_avx2, is_strictly_increasing_f32_avx512,
    is_strictly_increasing_f64_avx2, is_strictly_increasing_f64_avx512,
};
use super::elementwise_avx2::{
    abs_f32_avx2, abs_f64_avx2, add_f32_avx2, add_f64_avx2, axpy_inplace_f32_avx2,
    axpy_inplace_f64_avx2, axpy_out_f32_avx2, axpy_out_f64_avx2, clamp_f32_avx2, clamp_f64_avx2,
    sub_f32_avx2, sub_f64_avx2,
};
use super::extrema::{
    max_abs_f32_avx2, max_abs_f32_avx512, max_abs_f64_avx2, max_abs_f64_avx512, min_max_f32_avx2,
    min_max_f32_avx512, min_max_f64_avx2, min_max_f64_avx512,
};
use super::lex::{
    lex_find_any_byte4_avx2, lex_find_byte_avx2, lex_is_ascii_avx2, lex_scan_ascii_digits_avx2,
    lex_skip_ascii_whitespace_avx2, lex_split_whitespace_ranges_avx2,
    lex_split_whitespace_ranges_scalar,
};
use super::norms::{
    norm_l2_f32, norm_l2_f32_avx512, norm_l2_f64_avx512, norm_l2_f64_scaled_fallback,
    sum_abs_f32_avx512, sum_abs_f32_scalar, sum_abs_f64_avx512, sum_abs_f64_scalar,
};
use super::nt_copy::{copy_f32_nt_avx512, copy_f64_nt_avx512};
use super::{
    has_avx2, has_avx512f, scalar_max_f32, scalar_max_f64, scalar_min_f32, scalar_min_f64,
};

#[test]
fn all_finite_avx512f_and_avx2_fallbacks_match_scalar() {
    for &len in &[
        0usize, 1, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 97,
    ] {
        let base64: Vec<f64> = (0..len)
            .map(|i| {
                if i % 5 == 0 {
                    -0.0
                } else if i % 7 == 0 {
                    f64::MIN_POSITIVE * 0.5
                } else {
                    (i as f64) * 1.25 - 17.5
                }
            })
            .collect();
        let base32: Vec<f32> = base64.iter().map(|&v| v as f32).collect();

        if has_avx512f() {
            // SAFETY: `has_avx512f()` verified AVX-512F support.
            unsafe {
                assert!(all_finite_f64_avx512f(&base64));
                assert!(all_finite_f32_avx512f(&base32));
            }
        }
        if has_avx2() {
            // SAFETY: `has_avx2()` verified AVX2 support.
            unsafe {
                assert!(all_finite_f64_avx2(&base64));
                assert!(all_finite_f32_avx2(&base32));
            }
        }

        if len > 0 {
            for &pos in &[0, len / 2, len - 1] {
                for &bad64 in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                    let mut v64 = base64.clone();
                    v64[pos] = bad64;
                    if has_avx512f() {
                        // SAFETY: `has_avx512f()` verified AVX-512F support.
                        assert!(!unsafe { all_finite_f64_avx512f(&v64) });
                    }
                    if has_avx2() {
                        // SAFETY: `has_avx2()` verified AVX2 support.
                        assert!(!unsafe { all_finite_f64_avx2(&v64) });
                    }
                }
                for &bad32 in &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                    let mut v32 = base32.clone();
                    v32[pos] = bad32;
                    if has_avx512f() {
                        // SAFETY: `has_avx512f()` verified AVX-512F support.
                        assert!(!unsafe { all_finite_f32_avx512f(&v32) });
                    }
                    if has_avx2() {
                        // SAFETY: `has_avx2()` verified AVX2 support.
                        assert!(!unsafe { all_finite_f32_avx2(&v32) });
                    }
                }
            }
        }
    }
}

#[test]
fn strictly_increasing_avx512_and_avx2_fallbacks_match_scalar() {
    for &len in &[2usize, 3, 4, 5, 8, 9, 15, 16, 17, 32, 33, 64, 65, 71] {
        let mono64: Vec<f64> = (0..len).map(|i| (i as f64) * 0.5 - 10.0).collect();
        let mono32: Vec<f32> = mono64.iter().map(|&v| v as f32).collect();

        if has_avx512f() {
            // SAFETY: `has_avx512f()` verified AVX-512F support and `len >= 2`.
            unsafe {
                assert!(is_strictly_increasing_f64_avx512(&mono64));
                assert!(is_strictly_increasing_f32_avx512(&mono32));
            }
        }
        if has_avx2() {
            // SAFETY: `has_avx2()` verified AVX2 support and `len >= 2`.
            unsafe {
                assert!(is_strictly_increasing_f64_avx2(&mono64));
                assert!(is_strictly_increasing_f32_avx2(&mono32));
            }
        }

        // Equal adjacent, decreasing, and NaN violations at start, middle, end.
        for &pos in &[0, (len - 2) / 2, len - 2] {
            let mut eq64 = mono64.clone();
            eq64[pos + 1] = eq64[pos];
            let mut nan64 = mono64.clone();
            nan64[pos + 1] = f64::NAN;

            let mut eq32 = mono32.clone();
            eq32[pos + 1] = eq32[pos];
            let mut nan32 = mono32.clone();
            nan32[pos + 1] = f32::NAN;

            if has_avx512f() {
                // SAFETY: `has_avx512f()` verified AVX-512F support.
                unsafe {
                    assert!(!is_strictly_increasing_f64_avx512(&eq64));
                    assert!(!is_strictly_increasing_f64_avx512(&nan64));
                    assert!(!is_strictly_increasing_f32_avx512(&eq32));
                    assert!(!is_strictly_increasing_f32_avx512(&nan32));
                }
            }
            if has_avx2() {
                // SAFETY: `has_avx2()` verified AVX2 support.
                unsafe {
                    assert!(!is_strictly_increasing_f64_avx2(&eq64));
                    assert!(!is_strictly_increasing_f64_avx2(&nan64));
                    assert!(!is_strictly_increasing_f32_avx2(&eq32));
                    assert!(!is_strictly_increasing_f32_avx2(&nan32));
                }
            }
        }
    }
}

#[test]
fn elementwise_avx2_and_nt_copy_fallbacks_match_scalar() {
    for &len in &[0usize, 1, 3, 4, 7, 8, 15, 16, 33, 67] {
        let a64: Vec<f64> = (0..len)
            .map(|i| if i % 9 == 0 { -0.0 } else { (i as f64) - 12.5 })
            .collect();
        let b64: Vec<f64> = (0..len).map(|i| (i as f64) * 0.25 + 1.5).collect();
        let a32: Vec<f32> = a64.iter().map(|&v| v as f32).collect();
        let b32: Vec<f32> = b64.iter().map(|&v| v as f32).collect();

        if has_avx2() {
            let mut out64 = vec![0.0f64; len];
            let mut out32 = vec![0.0f32; len];
            // SAFETY: `has_avx2()` verified AVX2 support and slices have equal length.
            unsafe {
                add_f64_avx2(&a64, &b64, &mut out64);
                add_f32_avx2(&a32, &b32, &mut out32);
            }
            for i in 0..len {
                assert_eq!(out64[i].to_bits(), (a64[i] + b64[i]).to_bits());
                assert_eq!(out32[i].to_bits(), (a32[i] + b32[i]).to_bits());
            }

            // SAFETY: `has_avx2()` verified AVX2 support.
            unsafe {
                sub_f64_avx2(&a64, &b64, &mut out64);
                sub_f32_avx2(&a32, &b32, &mut out32);
            }
            for i in 0..len {
                assert_eq!(out64[i].to_bits(), (a64[i] - b64[i]).to_bits());
                assert_eq!(out32[i].to_bits(), (a32[i] - b32[i]).to_bits());
            }

            let mut y64 = b64.clone();
            let mut y32 = b32.clone();
            // SAFETY: `has_avx2()` verified AVX2 support.
            unsafe {
                axpy_inplace_f64_avx2(2.5, &a64, &mut y64);
                axpy_inplace_f32_avx2(2.5, &a32, &mut y32);
                axpy_out_f64_avx2(2.5, &a64, &b64, &mut out64);
                axpy_out_f32_avx2(2.5, &a32, &b32, &mut out32);
            }
            for i in 0..len {
                assert_eq!(y64[i].to_bits(), out64[i].to_bits());
                assert_eq!(y32[i].to_bits(), out32[i].to_bits());
                assert!((out64[i] - (2.5 * a64[i] + b64[i])).abs() <= 1e-12);
                assert!((out32[i] - (2.5 * a32[i] + b32[i])).abs() <= 1e-5);
            }

            // SAFETY: `has_avx2()` verified AVX2 support.
            unsafe {
                abs_f64_avx2(&a64, &mut out64);
                abs_f32_avx2(&a32, &mut out32);
            }
            for i in 0..len {
                assert_eq!(out64[i].to_bits(), Magnitude::abs(a64[i]).to_bits());
                assert_eq!(out32[i].to_bits(), Magnitude::abs(a32[i]).to_bits());
            }

            // SAFETY: `has_avx2()` verified AVX2 support.
            unsafe {
                clamp_f64_avx2(&a64, -3.0, 5.0, &mut out64);
                clamp_f32_avx2(&a32, -3.0, 5.0, &mut out32);
            }
            for i in 0..len {
                assert_eq!(out64[i].to_bits(), a64[i].clamp(-3.0, 5.0).to_bits());
                assert_eq!(out32[i].to_bits(), a32[i].clamp(-3.0, 5.0).to_bits());
            }
        }
    }

    // Direct NT streaming copy tests across every 64-byte misalignment offset.
    if has_avx512f() {
        for &len in &[8usize, 13, 39, 71] {
            let src64: Vec<f64> = (0..len).map(|i| (i as f64) * 1.5 - 4.0).collect();
            for off in 0..8 {
                let mut buf64 = vec![f64::NAN; len + 16];
                // SAFETY: `has_avx512f()` verified AVX-512F support and `len >= 8`.
                unsafe { copy_f64_nt_avx512(&src64, &mut buf64[off..off + len]) };
                for i in 0..len {
                    assert_eq!(buf64[off + i].to_bits(), src64[i].to_bits());
                }
                assert!(buf64[off + len].is_nan());
            }
        }
        for &len in &[16usize, 29, 79, 143] {
            let src32: Vec<f32> = (0..len).map(|i| (i as f32) * 1.5 - 4.0).collect();
            for off in 0..16 {
                let mut buf32 = vec![f32::NAN; len + 32];
                // SAFETY: `has_avx512f()` verified AVX-512F support and `len >= 16`.
                unsafe { copy_f32_nt_avx512(&src32, &mut buf32[off..off + len]) };
                for i in 0..len {
                    assert_eq!(buf32[off + i].to_bits(), src32[i].to_bits());
                }
                assert!(buf32[off + len].is_nan());
            }
        }
    }
}

#[test]
fn reduction_avx512f_avx2_and_scalar_fallbacks_match_reference() {
    let cases64: Vec<Vec<f64>> = vec![
        vec![-0.0, 0.0],
        vec![0.0, -0.0],
        vec![f64::NAN, -0.0, 0.0, f64::NAN],
        vec![f64::NAN; 19],
        (0..69)
            .map(|i| {
                if i == 3 {
                    f64::NAN
                } else if i == 17 {
                    -0.0
                } else {
                    ((i as f64) - 34.0) * 1.375
                }
            })
            .collect(),
        vec![
            1e250, -2e250, 3e250, 4e250, -5e250, 6e250, 7e250, 8e250, 9e250,
        ],
        vec![
            1e-250, -2e-250, 3e-250, 4e-250, -5e-250, 6e-250, 7e-250, 8e-250, 9e-250,
        ],
    ];

    for v64 in &cases64 {
        let v32: Vec<f32> = v64.iter().map(|&x| x as f32).collect();

        let ref_mm64 = v64
            .iter()
            .copied()
            .fold((f64::NAN, f64::NAN), |(lo, hi), x| {
                (scalar_min_f64(lo, x), scalar_max_f64(hi, x))
            });
        let ref_mm32 = v32
            .iter()
            .copied()
            .fold((f32::NAN, f32::NAN), |(lo, hi), x| {
                (scalar_min_f32(lo, x), scalar_max_f32(hi, x))
            });
        let ref_ma64 = v64
            .iter()
            .copied()
            .fold(f64::NAN, |acc, x| scalar_max_f64(acc, Magnitude::abs(x)));
        let ref_ma32 = v32
            .iter()
            .copied()
            .fold(f32::NAN, |acc, x| scalar_max_f32(acc, Magnitude::abs(x)));

        let check_f64 = |got: f64, exp: f64| {
            if exp.is_nan() {
                assert!(got.is_nan());
            } else {
                assert_eq!(got.to_bits(), exp.to_bits());
            }
        };
        let check_f32 = |got: f32, exp: f32| {
            if exp.is_nan() {
                assert!(got.is_nan());
            } else {
                assert_eq!(got.to_bits(), exp.to_bits());
            }
        };

        if has_avx512f() {
            // SAFETY: `has_avx512f()` verified AVX-512F support and slices are non-empty.
            unsafe {
                let (lo, hi) = min_max_f64_avx512(v64);
                check_f64(lo, ref_mm64.0);
                check_f64(hi, ref_mm64.1);
                let (lo32, hi32) = min_max_f32_avx512(&v32);
                check_f32(lo32, ref_mm32.0);
                check_f32(hi32, ref_mm32.1);

                check_f64(max_abs_f64_avx512(v64), ref_ma64);
                check_f32(max_abs_f32_avx512(&v32), ref_ma32);

                let sa64 = sum_abs_f64_avx512(v64);
                let sa64_ref = sum_abs_f64_scalar(v64);
                if sa64_ref.is_nan() {
                    assert!(sa64.is_nan());
                } else {
                    assert!((sa64 - sa64_ref).abs() <= sa64_ref.abs() * 1e-14 + 1e-300);
                }

                let sa32 = sum_abs_f32_avx512(&v32);
                let sa32_ref = sum_abs_f32_scalar(&v32);
                if sa32_ref.is_nan() {
                    assert!(sa32.is_nan());
                } else if sa32_ref.is_infinite() {
                    assert!(sa32.is_infinite());
                } else {
                    assert!((sa32 - sa32_ref).abs() <= sa32_ref.abs() * 1e-5 + 1e-30);
                }

                let nl64 = norm_l2_f64_avx512(v64);
                let nl64_ref = norm_l2_f64_scaled_fallback(v64);
                if nl64_ref.is_nan() {
                    assert!(nl64.is_nan());
                } else if nl64_ref.is_infinite() {
                    assert!(nl64.is_infinite());
                } else {
                    assert!((nl64 - nl64_ref).abs() <= nl64_ref.abs() * 1e-13 + 1e-300);
                }

                let nl32 = norm_l2_f32_avx512(&v32);
                let nl32_dq = norm_l2_f32(v32.as_slice());
                if nl32_dq.is_nan() {
                    assert!(nl32.is_nan());
                } else if nl32_dq.is_infinite() {
                    assert!(nl32.is_infinite());
                } else {
                    assert!((nl32 - nl32_dq).abs() <= nl32_dq.abs() * 1e-5 + 1e-30);
                }
            }
        }

        if has_avx2() {
            // SAFETY: `has_avx2()` verified AVX2 support and slices are non-empty.
            unsafe {
                let (lo, hi) = min_max_f64_avx2(v64);
                check_f64(lo, ref_mm64.0);
                check_f64(hi, ref_mm64.1);
                let (lo32, hi32) = min_max_f32_avx2(&v32);
                check_f32(lo32, ref_mm32.0);
                check_f32(hi32, ref_mm32.1);

                check_f64(max_abs_f64_avx2(v64), ref_ma64);
                check_f32(max_abs_f32_avx2(&v32), ref_ma32);
            }
        }
    }
}

#[test]
fn argmin_argmax_avx2_and_checked_fallbacks_match_scalar() {
    let data64: Vec<f64> = (0..131)
        .map(|i| ((i * 37 % 101) as f64) - 50.0 + if i == 42 { -100.0 } else { 0.0 })
        .collect();
    let data32: Vec<f32> = data64.iter().map(|&v| v as f32).collect();

    if has_avx2() {
        for &len in &[1usize, 3, 4, 7, 8, 15, 16, 33, 131] {
            let s64 = &data64[..len];
            let s32 = &data32[..len];
            // SAFETY: `has_avx2()` verified AVX2 support and slices are non-empty.
            unsafe {
                assert_eq!(argmin_argmax_f64_avx2(s64), argmin_argmax_f64_scalar(s64));
                assert_eq!(argmin_argmax_f32_avx2(s32), argmin_argmax_f32_scalar(s32));
            }
        }

        let ranges = [(0, 1), (1, 5), (5, 29), (29, 97), (97, 131)];
        let mut r64 = [(0usize, 0usize); 5];
        let mut r32 = [(0usize, 0usize); 5];
        // SAFETY: `has_avx2()` verified AVX2 support.
        unsafe {
            argmin_argmax_ranges_f64_avx2(&data64, &ranges, &mut r64);
            argmin_argmax_ranges_f32_avx2(&data32, &ranges, &mut r32);
        }
        for (i, &(s, e)) in ranges.iter().enumerate() {
            let (mi64, ma64) = argmin_argmax_f64_scalar(&data64[s..e]);
            let (mi32, ma32) = argmin_argmax_f32_scalar(&data32[s..e]);
            assert_eq!(r64[i], (s + mi64, s + ma64));
            assert_eq!(r32[i], (s + mi32, s + ma32));
        }

        for &chunk_size in &[4usize, 7, 8, 16, 17] {
            let count = data64.len().div_ceil(chunk_size);
            let mut c64 = vec![(0usize, 0usize); count];
            let mut c32 = vec![(0usize, 0usize); count];
            // SAFETY: `has_avx2()` verified AVX2 support.
            unsafe {
                argmin_argmax_chunks_f64_avx2(&data64, chunk_size, 10, &mut c64);
                argmin_argmax_chunks_f32_avx2(&data32, chunk_size, 10, &mut c32);
            }
            for c in 0..count {
                let s = c * chunk_size;
                let e = (s + chunk_size).min(data64.len());
                let (mi64, ma64) = argmin_argmax_f64_scalar(&data64[s..e]);
                let (mi32, ma32) = argmin_argmax_f32_scalar(&data32[s..e]);
                assert_eq!(c64[c], (10 + s + mi64, 10 + s + ma64));
                assert_eq!(c32[c], (10 + s + mi32, 10 + s + ma32));
            }
        }
    }

    // Checked fused chunk path across valid and non-finite inputs (including tail chunks).
    for &chunk_size in &[4usize, 8, 16] {
        let count = data64.len().div_ceil(chunk_size);
        let mut out64 = vec![(0usize, 0usize); count];
        let mut out32 = vec![(0usize, 0usize); count];
        assert!(argmin_argmax_chunks_f64_checked(
            &data64, chunk_size, 0, &mut out64
        ));
        assert!(argmin_argmax_chunks_f32_checked(
            &data32, chunk_size, 0, &mut out32
        ));

        for &bad_pos in &[0, 7, 31, 64, 130] {
            let mut bad64 = data64.clone();
            bad64[bad_pos] = f64::NAN;
            assert!(!argmin_argmax_chunks_f64_checked(
                &bad64, chunk_size, 0, &mut out64
            ));
            bad64[bad_pos] = f64::INFINITY;
            assert!(!argmin_argmax_chunks_f64_checked(
                &bad64, chunk_size, 0, &mut out64
            ));

            let mut bad32 = data32.clone();
            bad32[bad_pos] = f32::NEG_INFINITY;
            assert!(!argmin_argmax_chunks_f32_checked(
                &bad32, chunk_size, 0, &mut out32
            ));
        }
    }
}

#[test]
fn lex_avx2_and_scalar_fallbacks_match_reference() {
    // Verify all 256 byte values individually and across AVX2 32-byte boundaries.
    for b in 0u8..=255 {
        let single = [b];
        let padded = {
            let mut v = vec![b'a'; 37];
            v[33] = b;
            v
        };
        let ws_padded = {
            let mut v = vec![b' '; 37];
            v[33] = b;
            v
        };
        let dig_padded = {
            let mut v = vec![b'5'; 37];
            v[33] = b;
            v
        };

        let exp_ws = matches!(b, b' ' | b'\t' | b'\r' | b'\n');
        if has_avx2() {
            // SAFETY: `has_avx2()` verified AVX2 support.
            unsafe {
                assert_eq!(lex_is_ascii_avx2(&single), b < 0x80);
                assert_eq!(lex_is_ascii_avx2(&padded), b < 0x80);
                assert_eq!(
                    lex_skip_ascii_whitespace_avx2(&ws_padded),
                    if exp_ws { 37 } else { 33 }
                );
                assert_eq!(
                    lex_scan_ascii_digits_avx2(&dig_padded),
                    if b.is_ascii_digit() { 37 } else { 33 }
                );
            }
        }
    }

    let corpus = b"   \t\r\n 10k  4.7pF\t15.5MHz\n  24Mohm   0.001uH  \r\n  3300mV   ac 1  extra_token_crossing_32_and_64_byte_boundaries_here  end";
    let mut ref_ranges = [(0usize, 0usize); 32];
    let ref_count = lex_split_whitespace_ranges_scalar(corpus, &mut ref_ranges);
    assert!(ref_count > 8);

    if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support.
        unsafe {
            assert!(lex_is_ascii_avx2(corpus));
            assert_eq!(lex_skip_ascii_whitespace_avx2(corpus), 7);
            assert_eq!(
                lex_find_byte_avx2(corpus, b'M'),
                corpus.iter().position(|&c| c == b'M')
            );
            assert_eq!(lex_find_byte_avx2(corpus, b'@'), None);
            assert_eq!(
                lex_find_any_byte4_avx2(corpus, *b"ZMQW"),
                corpus
                    .iter()
                    .position(|&c| matches!(c, b'Z' | b'M' | b'Q' | b'W'))
            );
            assert_eq!(lex_find_any_byte4_avx2(corpus, *b"@#$%"), None);
            assert_eq!(
                lex_scan_ascii_digits_avx2(b"01234567890123456789012345678901234x"),
                35
            );

            let mut avx2_ranges = [(0usize, 0usize); 32];
            let avx2_count = lex_split_whitespace_ranges_avx2(corpus, &mut avx2_ranges);
            assert_eq!(avx2_count, ref_count);
            assert_eq!(&avx2_ranges[..avx2_count], &ref_ranges[..ref_count]);

            // Verify truncated output capacity stops cleanly without OOB writes.
            let mut small_ref = [(0usize, 0usize); 3];
            let mut small_avx2 = [(0usize, 0usize); 3];
            assert_eq!(
                lex_split_whitespace_ranges_scalar(corpus, &mut small_ref),
                3
            );
            assert_eq!(lex_split_whitespace_ranges_avx2(corpus, &mut small_avx2), 3);
            assert_eq!(small_avx2, small_ref);
        }
    }
}
