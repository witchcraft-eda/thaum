//! Integration tests for complex and ops.

use thaum::assert_close;
use thaum::f64::*;
use thaum_arrays::f64::{
    ComplexMatrixViewExt, ComplexVectorViewExt, DynamicMatrix, DynamicMatrixConstructor,
    DynamicVector, DynamicVectorConstructor, QuantityMatrixViewExt, QuantityVectorViewExt,
};
use thaum_arrays::{MatrixLayout, ShapeError};

#[test]
fn owned_vector_and_matrix_arithmetic_and_slicing() {
    let mut v = DynamicVector::from_vec(vec![1.0 * meter, 2.0 * meter, 3.0 * meter]);
    let w = DynamicVector::from_vec(vec![4.0 * meter, -1.0 * meter, 0.5 * meter]);
    let sum = v.try_add(&w).unwrap();
    assert_eq!(sum.as_slice(), &[5.0 * meter, 1.0 * meter, 3.5 * meter]);
    let diff = v.try_sub(&w).unwrap();
    assert_eq!(diff.as_slice(), &[-3.0 * meter, 3.0 * meter, 2.5 * meter]);

    assert_eq!(
        (2.0 * &v).as_slice(),
        &[2.0 * meter, 4.0 * meter, 6.0 * meter]
    );
    assert_eq!(
        (&v * 2.0).as_slice(),
        &[2.0 * meter, 4.0 * meter, 6.0 * meter]
    );
    assert_eq!(
        (-&v).as_slice(),
        &[-1.0 * meter, -2.0 * meter, -3.0 * meter]
    );

    v.axpy(2.0, &w).unwrap();
    assert_eq!(v.as_slice(), &[9.0 * meter, 0.0 * meter, 4.0 * meter]);
    v *= 0.5;
    assert_eq!(v.as_slice(), &[4.5 * meter, 0.0 * meter, 2.0 * meter]);
    v /= 2.0;
    assert_eq!(v.as_slice(), &[2.25 * meter, 0.0 * meter, 1.0 * meter]);

    assert_eq!(v.slice(1..3).unwrap().len(), 2);
    v.slice_mut(0..2).unwrap()[1] = 7.0 * meter;
    assert_eq!(v[1], 7.0 * meter);

    let short = DynamicVector::from_vec(vec![1.0 * meter]);
    assert!(matches!(
        v.try_add(&short),
        Err(ShapeError::LengthMismatch { .. })
    ));
    assert!(matches!(
        v.axpy(1.0, &short),
        Err(ShapeError::LengthMismatch { .. })
    ));

    let mut m = DynamicMatrix::from_rows(vec![
        vec![1.0 * newton / meter, 2.0 * newton / meter],
        vec![3.0 * newton / meter, 4.0 * newton / meter],
    ])
    .unwrap();
    let n = DynamicMatrix::from_rows(vec![
        vec![0.5 * newton / meter, -1.0 * newton / meter],
        vec![2.0 * newton / meter, 1.0 * newton / meter],
    ])
    .unwrap();
    let added = m.try_add(&n).unwrap();
    assert_eq!(added[(0, 0)], 1.5 * newton / meter);
    assert_eq!(added[(1, 0)], 5.0 * newton / meter);
    assert_eq!((2.0 * &m)[(1, 1)], 8.0 * newton / meter);
    assert_eq!((-&m)[(0, 1)], -2.0 * newton / meter);
    m.axpy(2.0, &n).unwrap();
    assert_eq!(m[(0, 1)], 0.0 * newton / meter);
    m *= 3.0;
    assert_eq!(m[(0, 0)], 6.0 * newton / meter);
    m /= 2.0;
    assert_eq!(m[(0, 0)], 3.0 * newton / meter);
    assert_eq!(m.slice(0..2, 1..2).unwrap().shape(), (2, 1));
    m.slice_mut(1..2, 0..2).unwrap()[(0, 1)] = 9.0 * newton / meter;
    assert_eq!(m[(1, 1)], 9.0 * newton / meter);
}

#[test]
fn dynamic_matrix_map_preserves_packed_col_major_and_row_major() {
    let col = DynamicMatrix::from_rows(vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]).unwrap();
    assert!(col.as_col_major_slice().is_some());
    let mapped_col = col.map(|x| x * meter);
    assert!(mapped_col.as_col_major_slice().is_some());
    assert_eq!(mapped_col[(0, 2)], 3.0 * meter);
    assert_eq!(mapped_col[(1, 0)], 4.0 * meter);

    let row = DynamicMatrix::from_row_major_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    assert!(row.as_row_major_slice().is_some());
    let mapped_row = row.map(|x| x * volt);
    assert!(mapped_row.as_row_major_slice().is_some());
    assert_eq!(mapped_row[(1, 2)], 6.0 * volt);
}

#[test]
fn dot_accurate_survives_extreme_magnitude_cancellation() {
    let a = DynamicVector::from_vec(vec![1e200 * meter, 1e200 * meter, 3.0 * meter]);
    let b = DynamicVector::from_vec(vec![1e200 * newton, -1e200 * newton, 2.0 * newton]);
    let energy: Energy = a.view().dot_accurate(b.view()).unwrap();
    assert_eq!(energy, 6.0 * joule);

    let tiny_a = DynamicVector::from_vec(vec![1e-200 * meter, 2.0 * meter]);
    let tiny_b = DynamicVector::from_vec(vec![1e-200 * newton, 3.0 * newton]);
    assert_eq!(
        tiny_a.view().dot_accurate(tiny_b.view()).unwrap(),
        6.0 * joule
    );
}

#[test]
fn complex_vectors_matrices_norms_gemv_and_gemm() {
    let y_mat = DynamicMatrix::from_rows(vec![
        vec![
            Complex::new(2.0 * siemens, 1.0 * siemens),
            Complex::new(-1.0 * siemens, 0.5 * siemens),
        ],
        vec![
            Complex::new(0.0 * siemens, -2.0 * siemens),
            Complex::new(3.0 * siemens, 1.0 * siemens),
        ],
    ])
    .unwrap();
    let v = DynamicVector::from_vec(vec![
        Complex::new(1.0 * volt, -1.0 * volt),
        Complex::new(2.0 * volt, 0.5 * volt),
    ]);

    let i_out: DynamicVector<Complex<Current>> = y_mat.view().apply(v.view()).unwrap();
    // Row 0: (2+j)(1-j) + (-1+0.5j)(2+0.5j) = (3-j) + (-2.25+0.5j) = 0.75 - 0.5j
    // Row 1: (-2j)(1-j) + (3+j)(2+0.5j) = (-2-2j) + (5.5+3.5j) = 3.5 + 1.5j
    let tol = Tolerance::from_absolute(1e-12 * ampere).unwrap();
    assert_close!(i_out[0], Complex::new(0.75 * ampere, -0.5 * ampere), tol);
    assert_close!(i_out[1], Complex::new(3.5 * ampere, 1.5 * ampere), tol);

    // Larger complex GEMM (10x10 * 10x10) exercises blocked / native complex kernel path.
    let big_y = DynamicMatrix::try_from_fn(10, 10, |r, c| {
        Complex::new(
            ((r + c) as f64 * 0.25) * siemens,
            ((r as f64 - c as f64) * 0.1) * siemens,
        )
    })
    .unwrap();
    let big_v = DynamicMatrix::try_from_fn(10, 10, |r, c| {
        Complex::new(((r * 2 + 1) as f64 * 0.1) * volt, (c as f64 * -0.2) * volt)
    })
    .unwrap();
    let big_i: DynamicMatrix<Complex<Current>> = big_y.view().matmul(big_v.view()).unwrap();
    for r in 0..10 {
        for c in 0..10 {
            let mut expected = Complex::new(Current::ZERO, Current::ZERO);
            for k in 0..10 {
                expected += big_y[(r, k)] * big_v[(k, c)];
            }
            assert_close!(
                big_i[(r, c)],
                expected,
                Tolerance::from_absolute(1e-11 * ampere).unwrap()
            );
        }
    }

    // Mixed real * complex and complex * real GEMM
    let real_v = DynamicMatrix::from_rows(vec![vec![2.0 * volt], vec![-1.0 * volt]]).unwrap();
    let mixed_i: DynamicMatrix<Complex<Current>> = y_mat.view().matmul(real_v.view()).unwrap();
    assert_close!(
        mixed_i[(0, 0)],
        Complex::new(5.0 * ampere, 1.5 * ampere),
        tol
    );

    // Complex norms, Hermitian dot, and unit extraction
    let cv = DynamicVector::from_vec(vec![
        Complex::new(3.0 * volt, 4.0 * volt),
        Complex::new(0.0 * volt, 0.0 * volt),
    ]);
    assert_close!(
        cv.view().complex_norm(),
        5.0 * volt,
        Tolerance::from_absolute(1e-12 * volt).unwrap()
    );
    let ci = DynamicVector::from_vec(vec![
        Complex::new(1.0 * ampere, 2.0 * ampere),
        Complex::new(0.0 * ampere, 0.0 * ampere),
    ]);
    // conj(3 + 4j) * (1 + 2j) = (3 - 4j)(1 + 2j) = 11 + 2j W
    let s_power: Complex<Power> = cv.view().hermitian_dot(ci.view()).unwrap();
    assert_close!(
        s_power,
        Complex::new(11.0 * watt, 2.0 * watt),
        Tolerance::from_absolute(1e-12 * watt).unwrap()
    );

    let in_mv = cv.view().in_unit_complex(millivolt);
    assert_eq!(in_mv[0], Complex::new(3000.0, 4000.0));
    let fnorm = y_mat.view().complex_frobenius_norm();
    assert!(
        (fnorm.in_unit(siemens) - (4.0 + 1.0 + 1.0 + 0.25 + 4.0 + 9.0 + 1.0_f64).sqrt()).abs()
            < 1e-12
    );

    // Strided GEMV via panel::gemv
    let padded_layout = MatrixLayout::row_major(4, 6, 9).unwrap();
    let padded_a =
        DynamicMatrix::from_fn_with_layout(padded_layout, f64::NAN * newton / meter, |r, c| {
            ((r + 1) * (c + 2)) as f64 * newton / meter
        })
        .unwrap();
    let x = DynamicVector::from_vec((1..=6).map(|i| i as f64 * meter).collect());
    let f_out: DynamicVector<Force> = padded_a.view().apply(x.view()).unwrap();
    for r in 0..4 {
        let expected: f64 = (0..6).map(|c| ((r + 1) * (c + 2) * (c + 1)) as f64).sum();
        assert_close!(
            f_out[r],
            expected * newton,
            Tolerance::from_absolute(1e-12 * newton).unwrap()
        );
    }
}
