//! Integration tests for edge cases and views.

use thaum::ShapeError;
use thaum::f32 as q32;
use thaum::f64 as q64;
use thaum_simd as simd;

#[test]
fn unit_conversions_match_scalar_bit_for_bit_across_all_tail_lengths() {
    for len in 0..=65 {
        let raw_f64: Vec<f64> = (0..len)
            .map(|i| (i as f64 - 17.5) * 1.375 + if i % 7 == 0 { -0.0 } else { 0.0 })
            .collect();

        let mm_vec = simd::from_unit_vec(&raw_f64, q64::millimeter);
        let back_mm = simd::to_unit_vec(&mm_vec, q64::millimeter);

        for i in 0..len {
            let expected_q = raw_f64[i] * q64::millimeter;
            assert_eq!(
                mm_vec[i].to_bits(),
                expected_q.to_bits(),
                "f64 from_unit len={len} i={i}"
            );
            assert_eq!(
                back_mm[i].to_bits(),
                expected_q.in_unit(q64::millimeter).to_bits(),
                "f64 to_unit len={len} i={i}"
            );
        }

        // Non-power-of-10 unit (inch) in f32
        let raw_f32: Vec<f32> = (0..len).map(|i| (i as f32 - 11.25) * 0.625).collect();
        let in_vec = simd::from_unit_vec(&raw_f32, q32::imperial::inch);
        let back_in = simd::to_unit_vec(&in_vec, q32::imperial::inch);

        for i in 0..len {
            let expected_q = raw_f32[i] * q32::imperial::inch;
            assert_eq!(
                in_vec[i].to_bits(),
                expected_q.to_bits(),
                "f32 inch from_unit len={len} i={i}"
            );
            assert_eq!(
                back_in[i].to_bits(),
                expected_q.in_unit(q32::imperial::inch).to_bits(),
                "f32 inch to_unit len={len} i={i}"
            );
        }
    }
}

#[test]
fn slice_arithmetic_norm2_rms_and_error_atomicity() {
    let a = [
        1.0 * q64::volt,
        -2.0 * q64::volt,
        3.0 * q64::volt,
        -4.0 * q64::volt,
        5.0 * q64::volt,
    ];
    let b = [
        10.0 * q64::volt,
        20.0 * q64::volt,
        -30.0 * q64::volt,
        40.0 * q64::volt,
        -50.0 * q64::volt,
    ];
    let mut out = [q64::Voltage::ZERO; 5];

    simd::add_slice(&a, &b, &mut out).unwrap();
    for i in 0..5 {
        assert_eq!(out[i], a[i] + b[i]);
    }

    simd::sub_slice(&a, &b, &mut out).unwrap();
    for i in 0..5 {
        assert_eq!(out[i], a[i] - b[i]);
    }

    simd::scale_slice(&a, -2.5, &mut out).unwrap();
    for i in 0..5 {
        assert_eq!(out[i], a[i] * -2.5);
    }

    simd::abs_slice(&a, &mut out).unwrap();
    for i in 0..5 {
        assert_eq!(out[i], a[i].abs());
    }

    let mut y = b;
    simd::axpy_slice(3.0, &a, &mut y).unwrap();
    for i in 0..5 {
        assert_eq!(y[i], 3.0 * a[i] + b[i]);
    }

    // Mismatched lengths return ShapeError without touching output.
    let sentinel = [99.0 * q64::volt; 3];
    let mut untouched = sentinel;
    assert_eq!(
        simd::add_slice(&a, &b, &mut untouched),
        Err(ShapeError::LengthMismatch {
            expected: 5,
            actual: 3
        })
    );
    assert_eq!(untouched, sentinel);

    // Overflow-safe norm2 & rms at extreme magnitudes.
    let huge = [3e200 * q64::volt, 4e200 * q64::volt];
    assert!((simd::norm2(&huge).in_unit(q64::volt) / 5e200 - 1.0).abs() < 1e-14);
    assert!(
        (simd::rms(&huge).unwrap().in_unit(q64::volt) / (5e200 / 2.0_f64.sqrt()) - 1.0).abs()
            < 1e-14
    );

    let empty: [q64::Voltage; 0] = [];
    assert_eq!(simd::norm2(&empty), q64::Voltage::ZERO);
    assert_eq!(simd::rms(&empty), None);
}

#[test]
fn finiteness_minmax_and_temperature_unit_edge_cases() {
    let empty: [q64::Length; 0] = [];
    assert!(simd::all_finite(&empty));
    assert_eq!(simd::min_max(&empty), None);

    let with_nan = [
        f64::NAN * q64::meter,
        -0.0 * q64::meter,
        0.0 * q64::meter,
        2.0 * q64::meter,
    ];
    assert!(!simd::all_finite(&with_nan));

    let (lo, hi) = simd::min_max(&with_nan).unwrap();
    assert_eq!(lo.to_bits(), (-0.0_f64).to_bits());
    assert_eq!(hi, 2.0 * q64::meter);

    let all_nan = [f64::NAN * q64::meter; 5];
    let (n_lo, n_hi) = simd::min_max(&all_nan).unwrap();
    assert!(n_lo.is_nan() && n_hi.is_nan());

    let with_inf = [
        1.0 * q32::meter,
        f32::INFINITY * q32::meter,
        -3.0 * q32::meter,
    ];
    assert!(!simd::all_finite(&with_inf));
    assert_eq!(
        simd::min_max(&with_inf),
        Some((-3.0 * q32::meter, f32::INFINITY * q32::meter))
    );

    // Arbitrary temperature units (Fahrenheit & Celsius) match scalar conversions bit-for-bit.
    let f_vals = [-40.0_f64, 32.0, 68.0, 212.0, 98.6, 0.0, 100.0];
    let mut temps = [q64::Temperature::ABSOLUTE_ZERO; 7];
    let mut f_back = [0.0_f64; 7];

    simd::temperatures_from_unit_slice(&f_vals, q64::imperial::fahrenheit, &mut temps).unwrap();
    simd::temperatures_to_unit_slice(&temps, q64::imperial::fahrenheit, &mut f_back).unwrap();

    for i in 0..7 {
        let expected = q64::imperial::fahrenheit.at(f_vals[i]);
        assert_eq!(
            temps[i].as_kelvin().to_bits(),
            expected.as_kelvin().to_bits()
        );
        assert_eq!(
            f_back[i].to_bits(),
            expected.in_unit(q64::imperial::fahrenheit).to_bits()
        );
    }
}

#[cfg(feature = "views")]
#[test]
fn strided_view_conversions_and_finiteness() {
    use thaum_arrays::DynamicMatrix;

    let mat = DynamicMatrix::from_row_major_vec(
        3,
        3,
        vec![
            1.0 * q64::millimeter,
            2.0 * q64::millimeter,
            3.0 * q64::millimeter,
            4.0 * q64::millimeter,
            5.0 * q64::millimeter,
            6.0 * q64::millimeter,
            7.0 * q64::millimeter,
            8.0 * q64::millimeter,
            9.0 * q64::millimeter,
        ],
    )
    .unwrap();

    // Column 1 of a row-major matrix is non-contiguous (stride = 3).
    let col = mat.view().column(1).unwrap();
    assert!(col.as_slice().is_none());
    assert!(simd::all_finite_view(col));

    let mut raw_buf = [0.0_f64; 6];
    let mut raw_mat = thaum_arrays::MatrixViewMut::from_row_major(&mut raw_buf, 3, 2).unwrap();
    let dst_col = raw_mat.column_mut(1).unwrap();

    simd::to_unit_view(col, q64::millimeter, dst_col).unwrap();
    assert_eq!([raw_buf[1], raw_buf[3], raw_buf[5]], [2.0, 5.0, 8.0]);

    let mut q_buf = [q64::Length::ZERO; 6];
    let raw_ro = thaum_arrays::MatrixView::from_row_major(&raw_buf, 3, 2).unwrap();
    let mut q_mat = thaum_arrays::MatrixViewMut::from_row_major(&mut q_buf, 3, 2).unwrap();

    simd::from_unit_view(
        raw_ro.column(1).unwrap(),
        q64::millimeter,
        q_mat.column_mut(0).unwrap(),
    )
    .unwrap();
    assert_eq!(
        [q_buf[0], q_buf[2], q_buf[4]],
        [
            2.0 * q64::millimeter,
            5.0 * q64::millimeter,
            8.0 * q64::millimeter
        ]
    );
}
