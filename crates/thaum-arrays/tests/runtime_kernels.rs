//! Numerical checks for dense kernels, odd column counts, and strided products.
macro_rules! precision {
    ($precision:ident, $large:expr) => {
        mod $precision {
            use thaum_arrays::$precision::*;

            fn assert_same(actual: $precision, expected: $precision) {
                if expected.is_nan() {
                    assert!(actual.is_nan());
                } else {
                    assert_eq!(actual.to_bits(), expected.to_bits());
                }
            }

            #[test]
            fn dense_and_strided_products_agree_and_overwrite_outputs() {
                let rows = 5;
                let inner = 37;
                let coefficients = [$large, 1.0, -$large, -0.0, 3.0, -2.0, 0.25];
                let a = DynamicMatrix::from_row_major_vec(
                    rows,
                    inner,
                    (0..rows * inner)
                        .map(|i| coefficients[i % coefficients.len()] * newton / meter)
                        .collect(),
                )
                .unwrap();
                let columns = a.view().to_owned();
                let strided_a = columns.view();
                assert!(strided_a.as_row_major_slice().is_none());
                let x = DynamicVector::from_vec(
                    (0..inner)
                        .map(|k| ((k % 5) as $precision - 2.0) * meter)
                        .collect(),
                );
                let expected = strided_a.apply(x.view()).unwrap();
                let mut dense = DynamicVector::from_vec(vec![99.0 * newton; rows]);
                a.view().apply_into(x.view(), dense.view_mut()).unwrap();
                for r in 0..rows {
                    assert_same(dense[r].in_unit(newton), expected[r].in_unit(newton));
                }

                for cols in [1, 7, 8, 15, 16, 17, 31, 32, 33, 65] {
                    let b = DynamicMatrix::from_row_major_vec(
                        inner,
                        cols,
                        (0..inner * cols)
                            .map(|i| ((i % 9) as $precision - 4.0) * meter)
                            .collect(),
                    )
                    .unwrap();
                    let expected = strided_a.matmul(b.view()).unwrap();
                    let mut dense = DynamicMatrix::from_row_major_vec(
                        rows,
                        cols,
                        vec![99.0 * newton; rows * cols],
                    )
                    .unwrap();
                    a.view().matmul_into(b.view(), dense.view_mut()).unwrap();
                    for r in 0..rows {
                        for c in 0..cols {
                            let magnitude: $precision = (0..inner)
                                .map(|k| (a[(r, k)] * b[(k, c)]).in_unit(newton).abs())
                                .sum();
                            let error = (dense[(r, c)] - expected[(r, c)]).in_unit(newton).abs();
                            assert!(
                                error
                                    <= 8.0
                                        * <$precision>::EPSILON
                                        * inner as $precision
                                        * magnitude
                            );
                        }
                    }
                }

                // Matrix-vector application does not select compensation.
                let cancellation =
                    DynamicMatrix::from_rows(vec![vec![$large, 1.0, -$large]]).unwrap();
                let ones = DynamicVector::from_vec(vec![1.0; 3]);
                assert_same(cancellation.view().apply(ones.view()).unwrap()[0], 0.0);
            }

            #[test]
            fn ieee_values_match_indexed_reference_in_wide_outputs() {
                for values in [
                    [0.0, -0.0, 0.0],
                    [$large, 1.0, -$large],
                    [<$precision>::INFINITY, 1.0, <$precision>::NEG_INFINITY],
                    [1.0, <$precision>::NAN, 2.0],
                    [<$precision>::MIN_POSITIVE, 0.0, -<$precision>::MIN_POSITIVE],
                ] {
                    let a = DynamicMatrix::from_row_major_vec(1, 3, values.to_vec()).unwrap();
                    let b = DynamicMatrix::from_row_major_vec(3, 33, vec![1.0; 99]).unwrap();
                    let expected = values.into_iter().fold(0.0, |sum, x| sum + x);
                    let actual = a.view().matmul(b.view()).unwrap();
                    for &value in actual.as_buffer() {
                        assert_same(value, expected);
                    }

                    let x = DynamicVector::from_vec(vec![1.0; 3]);
                    assert_same(a.view().apply(x.view()).unwrap()[0], expected);
                }
            }

            #[test]
            fn zero_inner_dimension_overwrites_dense_and_strided_sentinels() {
                let a = DynamicMatrix::<Stiffness>::try_zeros(3, 0).unwrap();
                let b = DynamicMatrix::<Length>::try_zeros(0, 17).unwrap();
                let mut c =
                    DynamicMatrix::from_row_major_vec(3, 17, vec![99.0 * newton; 51]).unwrap();
                a.view().matmul_into(b.view(), c.view_mut()).unwrap();
                assert!(
                    c.as_buffer()
                        .iter()
                        .all(|q| q.in_unit(newton).to_bits() == 0)
                );
                let mut backing =
                    DynamicMatrix::from_row_major_vec(17, 3, vec![99.0 * newton; 51]).unwrap();
                a.view()
                    .matmul_into(b.view(), backing.view_mut().into_transpose())
                    .unwrap();
                assert!(
                    backing
                        .as_buffer()
                        .iter()
                        .all(|q| q.in_unit(newton).to_bits() == 0)
                );
                let x = DynamicVector::<Length>::zeros(0);
                let mut y = DynamicVector::from_vec(vec![99.0 * newton; 6]);
                a.view()
                    .apply_into(
                        x.view(),
                        y.view_mut().into_slice_with_step(0..6, 2).unwrap(),
                    )
                    .unwrap();
                assert_eq!(
                    y.view().in_unit(newton).as_slice(),
                    &[0.0, 99.0, 0.0, 99.0, 0.0, 99.0]
                );
            }
        }
    };
}
precision!(f32, 1e8);
precision!(f64, 1e16);
