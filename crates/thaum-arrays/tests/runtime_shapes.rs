//! Integration tests for runtime shapes.

use thaum::LayoutError;
use thaum::ShapeError;
use thaum_arrays::{
    DynamicMatrix, DynamicVector, MatrixView, MatrixViewMut, QuantityMatrixViewExt,
    QuantityVectorViewExt, VectorView, VectorViewMut,
};

macro_rules! precision_tests {
    ($module:ident, $scalar:ty) => {
        mod $module {
            use thaum_arrays::$module::*;

            #[test]
            fn fixed_products_follow_component_arithmetic_even_with_acceleration() {
                // A fused multiply-add can retain the residual of the second product.
                let epsilon = <$scalar>::EPSILON;
                let lhs = Matrix::from_array([[-1.0, 1.0 + epsilon]]);
                let rhs = Matrix::from_array([[1.0], [1.0 - epsilon]]);
                let vector = Vector::from_array([1.0, 1.0 - epsilon]);
                let expected = -1.0 + (1.0 + epsilon) * (1.0 - epsilon);
                assert_eq!((lhs * rhs)[(0, 0)], expected);
                assert_eq!((lhs * vector)[0], expected);
            }

            #[test]
            fn rectangular_quantity_changing_products_and_conversions() {
                let a = DynamicMatrix::from_rows(vec![
                    vec![
                        1.0 * newton / meter,
                        2.0 * newton / meter,
                        3.0 * newton / meter,
                    ],
                    vec![
                        4.0 * newton / meter,
                        5.0 * newton / meter,
                        6.0 * newton / meter,
                    ],
                ])
                .unwrap();
                let x = DynamicVector::from_vec(vec![1.0 * meter, 2.0 * meter, 3.0 * meter]);
                let mut y = DynamicVector::<Force>::zeros(2);
                a.view().apply_into(x.view(), y.view_mut()).unwrap();
                assert_eq!(y.view().in_unit(newton).as_slice(), &[14.0, 32.0]);
                assert_eq!(a.view().apply(x.view()).unwrap(), y);

                let b = DynamicMatrix::from_rows(vec![
                    vec![1.0 * meter, 2.0 * meter],
                    vec![3.0 * meter, 4.0 * meter],
                    vec![5.0 * meter, 6.0 * meter],
                ])
                .unwrap();
                let mut c = DynamicMatrix::<Force>::try_zeros(2, 2).unwrap();
                a.view().matmul_into(b.view(), c.view_mut()).unwrap();
                assert_eq!(
                    c.view().in_unit(newton).into_iter().collect::<Vec<_>>(),
                    &[22.0, 28.0, 49.0, 64.0]
                );
                assert_eq!(a.view().matmul(b.view()).unwrap(), c);
                let fixed_a: Matrix<Stiffness, 2, 3> = a.view().try_to_fixed().unwrap();
                let fixed_b: Matrix<Length, 3, 2> = b.try_to_fixed().unwrap();
                assert_eq!(fixed_a * fixed_b, c.try_to_fixed().unwrap());
                assert_eq!(DynamicMatrix::from(fixed_a), a);
                let fixed_x: Vector<Length, 3> = x.try_to_fixed().unwrap();
                assert_eq!(DynamicVector::from(fixed_x), x);
                assert_eq!(fixed_a.view().to_owned(), a);
                assert_eq!(fixed_x.view().to_owned(), x);
            }

            #[test]
            fn precision_import_selects_bare_constructor_literals() {
                let x = DynamicVector::from_vec(vec![1.0, 2.0]);
                let a = DynamicMatrix::from_rows(vec![vec![1.0, 2.0]]).unwrap();
                assert_eq!(std::any::type_name_of_val(&x[0]), stringify!($scalar));
                assert_eq!(std::any::type_name_of_val(&a[(0, 0)]), stringify!($scalar));
                let y = a.view().apply(x.view()).unwrap();
                assert_eq!(y.as_slice(), &[5.0]);
            }

            #[test]
            fn slices_and_transposes_match_materialized_products() {
                let a = DynamicMatrix::from_rows(
                    (0..5)
                        .map(|r| {
                            (0..6)
                                .map(|c| (r * 6 + c) as $scalar * newton / meter)
                                .collect()
                        })
                        .collect(),
                )
                .unwrap();
                let selected = a
                    .view()
                    .slice_with_step(1..5, 1..6, (2, 2))
                    .unwrap()
                    .transpose();
                assert_eq!(selected.shape(), (3, 2));
                assert_eq!(selected.strides(), (10, 2));
                assert!(selected.as_row_major_slice().is_none());
                let copy = selected.to_owned();
                let x = DynamicVector::from_vec(vec![1.0 * meter, 2.0 * meter]);
                assert_eq!(
                    selected.apply(x.view()).unwrap(),
                    copy.view().apply(x.view()).unwrap()
                );
                let rhs = DynamicMatrix::from_rows(vec![vec![1.0 * meter; 4]; 2]).unwrap();
                let expected = selected.matmul(rhs.view()).unwrap();
                let mut backing = DynamicMatrix::<Force>::try_zeros(8, 6).unwrap();
                let output = backing
                    .view_mut()
                    .into_slice_with_step(0..8, 0..6, (2, 2))
                    .unwrap()
                    .into_transpose();
                selected.matmul_into(rhs.view(), output).unwrap();
                let actual = backing
                    .view()
                    .slice_with_step(0..8, 0..6, (2, 2))
                    .unwrap()
                    .transpose();
                assert_eq!(actual.to_owned(), expected);
                assert_eq!(backing[(1, 1)], 0.0 * newton);
                let mut backing = vec![100.0 * newton; 6];
                selected
                    .apply_into(
                        x.view(),
                        VectorViewMut::from_strided(&mut backing, 3, 2).unwrap(),
                    )
                    .unwrap();
                assert_eq!(backing[1], 100.0 * newton);
                assert_eq!(backing[4], selected.apply(x.view()).unwrap()[2]);
            }
        }
    };
}
precision_tests!(f32, f32);
precision_tests!(f64, f64);

#[test]
fn shape_errors_precede_output_mutation() {
    let a = DynamicMatrix::from_row_major_vec(2, 3, vec![1.0_f64; 6]).unwrap();
    let short = [1.0; 2];
    let x = [1.0; 3];
    let mut output = [17.0; 2];
    assert_eq!(
        a.view().apply_into(
            VectorView::from_slice(&short),
            VectorViewMut::from_slice(&mut output)
        ),
        Err(ShapeError::LengthMismatch {
            expected: 3,
            actual: 2
        })
    );
    assert_eq!(output, [17.0; 2]);
    assert!(
        a.view()
            .apply_into(
                VectorView::from_slice(&x),
                VectorViewMut::from_slice(&mut output[..1])
            )
            .is_err()
    );
    assert_eq!(output, [17.0; 2]);
    let b = DynamicMatrix::from_row_major_vec(2, 2, vec![1.0; 4]).unwrap();
    let mut c = DynamicMatrix::from_row_major_vec(2, 2, vec![19.0; 4]).unwrap();
    assert_eq!(
        a.view().matmul_into(b.view(), c.view_mut()),
        Err(ShapeError::ShapeMismatch {
            expected: (3, 2),
            actual: (2, 2)
        })
    );
    assert_eq!(c.as_buffer(), &[19.0; 4]);
    let b = DynamicMatrix::from_row_major_vec(3, 2, vec![1.0; 6]).unwrap();
    assert!(
        a.view()
            .matmul_into(b.view(), c.view_mut().into_slice(0..1, 0..2).unwrap())
            .is_err()
    );
    assert_eq!(c.as_buffer(), &[19.0; 4]);
    assert!(a.try_to_fixed::<3, 2>().is_err());
    assert!(DynamicVector::from(vec![1, 2]).try_to_fixed::<3>().is_err());
}

#[test]
fn constructors_empty_shapes_and_overflow() {
    assert_eq!(
        DynamicMatrix::<i32>::from_row_major_vec(usize::MAX, 2, vec![]),
        Err(ShapeError::DimensionOverflow {
            rows: usize::MAX,
            cols: 2
        })
    );
    assert_eq!(
        DynamicMatrix::<i32>::try_from(vec![vec![1, 2], vec![3]]),
        Err(thaum_arrays::RowsError::RaggedRow {
            row: 1,
            expected: 2,
            actual: 1
        })
    );
    assert_eq!(
        DynamicMatrix::<i32>::from_row_major_vec(2, 2, vec![1]),
        Err(ShapeError::LengthMismatch {
            expected: 4,
            actual: 1
        })
    );
    assert_eq!(
        DynamicMatrix::<i32>::try_from(vec![]).unwrap().shape(),
        (0, 0)
    );
    assert_eq!(
        DynamicMatrix::<i32>::try_from(vec![vec![], vec![]])
            .unwrap()
            .shape(),
        (2, 0)
    );
    for (r, c) in [(0, 0), (0, 5), (5, 0), (0, usize::MAX), (usize::MAX, 0)] {
        let mut empty = DynamicMatrix::<f64>::try_zeros(r, c).unwrap();
        assert!(empty.is_empty());
        assert_eq!(empty.view().transpose().shape(), (c, r));
        assert_eq!(empty.view().slice(r..r, c..c).unwrap().shape(), (0, 0));
        assert!(
            empty
                .view_mut()
                .into_transpose()
                .as_row_major_slice_mut()
                .unwrap()
                .is_empty()
        );
        assert_eq!(empty.view().to_owned().shape(), (r, c));
    }

    let a = DynamicMatrix::<f64>::try_zeros(3, 0).unwrap();
    assert_eq!(
        a.view()
            .apply(VectorView::<f64>::from_slice(&[]))
            .unwrap()
            .as_slice(),
        &[0.0; 3]
    );
    let b = DynamicMatrix::<f64>::try_zeros(0, 4).unwrap();
    assert_eq!(a.view().matmul(b.view()).unwrap().as_buffer(), &[0.0; 12]);
    let a = DynamicMatrix::<f64>::try_zeros(0, 3).unwrap();
    assert!(
        a.view()
            .apply(VectorView::from_slice(&[1.0; 3]))
            .unwrap()
            .is_empty()
    );
    assert!(MatrixView::<i32>::from_strided(&[], 0, usize::MAX, isize::MAX, isize::MAX).is_ok());
    let empty = DynamicMatrix::<f64>::try_zeros(usize::MAX, 0).unwrap();
    let rhs = DynamicMatrix::<f64>::try_zeros(0, 0).unwrap();
    let mut output = DynamicMatrix::<f64>::try_zeros(usize::MAX, 0).unwrap();
    empty
        .view()
        .matmul_into(rhs.view(), output.view_mut())
        .unwrap();
    assert!(
        MatrixViewMut::<i32>::from_strided(&mut [], usize::MAX, 0, isize::MAX, isize::MAX).is_ok()
    );
    assert_eq!(
        MatrixView::<i32>::from_strided(&[], 3, 1, isize::MAX, 0).unwrap_err(),
        ShapeError::Layout(LayoutError::StrideOverflow)
    );
}

#[test]
fn checked_bounds_steps_and_mutable_layouts() {
    let mut data = [0; 24];
    assert!(matches!(
        MatrixView::from_row_major(&data, 5, 5),
        Err(ShapeError::Layout(LayoutError::ViewOutOfBounds {
            required: 25,
            actual: 24
        }))
    ));
    let view = MatrixView::from_row_major(&data, 4, 6).unwrap();
    assert!(view.get(4, 0).is_none());
    assert!(view.slice(2..5, 0..6).is_err());
    let reversed = std::ops::Range { start: 3, end: 2 };
    assert!(view.slice(0..4, reversed).is_err());
    assert_eq!(
        view.slice_with_step(0..4, 0..6, (0, 1)).unwrap_err(),
        ShapeError::InvalidStep
    );
    assert_eq!(
        MatrixViewMut::from_strided(&mut data, 2, 2, 1, 1).unwrap_err(),
        ShapeError::Layout(LayoutError::OverlappingElements)
    );
    assert_eq!(
        MatrixViewMut::from_strided(&mut data, 2, 2, 0, 1).unwrap_err(),
        ShapeError::Layout(LayoutError::OverlappingElements)
    );
    assert_eq!(
        VectorViewMut::from_strided(&mut data, 2, 0).unwrap_err(),
        ShapeError::Layout(LayoutError::OverlappingElements)
    );

    // Interleaved layouts can be valid even when neither stride exceeds the
    // other axis's span. The gcd criterion must accept these.
    let mut view = MatrixViewMut::from_strided(&mut data, 3, 2, 2, 3).unwrap();
    view[(2, 1)] = 7;
    assert_eq!(view.as_view()[(2, 1)], 7);
    view.transpose_mut().into_slice(0..1, 0..3).unwrap()[(0, 1)] = 8;
    assert_eq!(data[2], 8);
    let mut vector = VectorViewMut::from_strided(&mut data, 12, 2)
        .unwrap()
        .into_slice_with_step(1..12, 3)
        .unwrap();
    vector[2] = 9;
    assert_eq!(vector.as_view().to_owned().as_slice(), &[8, 0, 9, 0]);
    assert!(vector.get_mut(4).is_none());
}

#[test]
fn overlap_validation_matches_exhaustive_small_layouts() {
    for rows in 0..6 {
        for cols in 0..6 {
            for rs in 0..8isize {
                for cs in 0..8isize {
                    let mut offsets = std::collections::HashSet::new();
                    let unique = (0..rows).all(|r| {
                        (0..cols).all(|c| offsets.insert((r as isize) * rs + (c as isize) * cs))
                    });
                    let mut data = [(); 128];
                    assert_eq!(
                        MatrixViewMut::from_strided(&mut data, rows, cols, rs, cs).is_ok(),
                        unique,
                        "{rows}x{cols}, strides {rs},{cs}"
                    );
                }
            }
        }
    }
}

#[test]
fn storage_accepts_affine_complex_and_non_copy_components() {
    use thaum_arrays::f64::*;
    let mut temperatures =
        DynamicMatrix::from_rows(vec![vec![celsius.at(20.0), celsius.at(30.0)]]).unwrap();
    temperatures.view_mut().into_transpose()[(1, 0)] = celsius.at(40.0);
    assert_eq!(temperatures[(0, 1)].in_unit(celsius), 40.0);
    let complex =
        DynamicMatrix::try_from(vec![vec![Complex::new(1.0 * volt, 2.0 * volt)]]).unwrap();
    assert_eq!(complex.view().transpose().to_owned(), complex);
    let strings = DynamicVector::from(vec![String::from("one"), String::from("two")]);
    assert_eq!(
        strings.view().slice(1..2).unwrap().to_owned().as_slice(),
        &["two"]
    );
}

#[test]
fn fixed_mutable_views_update_the_original() {
    let mut matrix = thaum::Matrix::from_array([[1, 2], [3, 4]]);
    matrix.view_mut().into_transpose()[(1, 0)] = 9;
    assert_eq!(matrix[(0, 1)], 9);
    let mut vector = thaum::Vector::from_array([1, 2]);
    vector.view_mut()[0] = 7;
    assert_eq!(vector[0], 7);
}
