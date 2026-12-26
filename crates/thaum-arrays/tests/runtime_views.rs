//! Integration tests for runtime views.

use thaum::ShapeError;
use thaum_arrays::{
    DynamicMatrix, DynamicVector, MatrixView, MatrixViewMut, QuantityMatrixViewExt,
    QuantityVectorViewExt, VectorView, VectorViewMut,
};

#[test]
fn borrowed_methods_keep_the_parent_available_and_into_methods_retain_its_lifetime() {
    fn take_row(view: MatrixViewMut<'_, i32>) -> VectorViewMut<'_, i32> {
        view.into_row(1).unwrap()
    }

    let mut data = [0; 12];
    let mut view = MatrixViewMut::from_row_major(&mut data, 3, 4).unwrap();
    let first: VectorView<'_, i32> = view.row(0).unwrap();
    let column: VectorView<'_, i32> = view.column(1).unwrap();
    assert_eq!(first[1], column[0]);
    view.row_mut(0).unwrap()[1] = 10;
    view.column_mut(1).unwrap()[2] = 20;
    view.slice_mut(0..2, 2..4).unwrap()[(1, 1)] = 30;
    view.slice_with_step_mut(0..3, 0..4, (2, 2)).unwrap()[(1, 1)] = 40;
    view.transpose_mut()[(0, 1)] = 50;
    assert_eq!(view.row(2).unwrap().to_owned().as_slice(), &[0, 20, 40, 0]);
    assert_eq!(
        view.slice(1..2, 0..4).unwrap().to_owned().as_buffer(),
        &[50, 0, 0, 30]
    );
    let mut row = take_row(view);
    row.slice_mut(0..2).unwrap()[0] = 60;
    row.slice_with_step_mut(0..4, 2).unwrap()[1] = 70;
    assert_eq!(row.slice(0..3).unwrap().to_owned().as_slice(), &[60, 0, 70]);
    let mut last = row.into_slice(3..4).unwrap();
    last[0] = 80;
    assert_eq!(data, [0, 10, 0, 0, 60, 0, 70, 80, 0, 20, 40, 0]);
}

#[test]
fn standard_conversions_support_generic_and_application_values() {
    fn vector<Q>(values: Vec<Q>) -> DynamicVector<Q> {
        values.into()
    }

    fn matrix<Q>(values: Vec<Vec<Q>>) -> Result<DynamicMatrix<Q>, thaum_arrays::RowsError> {
        values.try_into()
    }

    let mut names = matrix(vec![
        vec![String::from("a"), String::from("b")],
        vec![String::from("c"), String::from("d")],
    ])
    .unwrap();
    assert_eq!(
        names.view().column(0).unwrap().as_slice().unwrap(),
        &["a", "c"]
    );
    assert_eq!(names.view().column(1).unwrap()[1], "d");
    names.view_mut().into_row(0).unwrap()[1].push('1');
    names.view_mut().into_column(0).unwrap()[1].push('2');
    assert_eq!(names[(0, 1)], "b1");
    assert_eq!(names[(1, 0)], "c2");
    assert_eq!(vector(vec![String::from("x")])[0], "x");
    assert_eq!(
        names.view().row(2).unwrap_err(),
        ShapeError::IndexOutOfBounds {
            axis: 0,
            index: 2,
            len: 2
        }
    );
    assert_eq!(
        names.view().column(usize::MAX).unwrap_err(),
        ShapeError::IndexOutOfBounds {
            axis: 1,
            index: usize::MAX,
            len: 2
        }
    );
}

#[test]
fn row_column_and_nested_splits_preserve_stepped_transposed_layouts() {
    let mut a = DynamicMatrix::from_row_major_vec(6, 8, (0..48).collect::<Vec<_>>()).unwrap();
    let selected = a
        .view()
        .slice_with_step(0..6, 1..8, (2, 2))
        .unwrap()
        .transpose();
    assert_eq!(selected.row(1).unwrap().to_owned().as_slice(), &[3, 19, 35]);
    assert_eq!(
        selected.column(1).unwrap().to_owned().as_slice(),
        &[17, 19, 21, 23]
    );
    let (left, right) = selected.split_at_columns(1).unwrap();
    assert_eq!(left.shape(), (4, 1));
    assert_eq!(right.shape(), (4, 2));
    assert_eq!(right[(3, 1)], 39);
    let selected = a
        .view_mut()
        .into_slice_with_step(0..6, 1..8, (2, 2))
        .unwrap()
        .into_transpose();
    let (mut top, bottom) = selected.split_at_rows(2).unwrap();
    let (mut bottom_left, mut bottom_right) = bottom.split_at_columns(1).unwrap();
    let a_ref = top.get_mut(1, 2).unwrap();
    let b_ref = bottom_left.get_mut(0, 0).unwrap();
    let c_ref = bottom_right.get_mut(1, 1).unwrap();
    *a_ref = 101;
    *b_ref = 102;
    *c_ref = 103;
    assert_eq!((*a_ref, *b_ref, *c_ref), (101, 102, 103));
    top.row_mut(0).unwrap()[1] = 104;
    bottom_right.column_mut(0).unwrap()[0] = 105;
    assert_eq!(a[(4, 3)], 101);
    assert_eq!(a[(0, 5)], 102);
    assert_eq!(a[(4, 7)], 103);
    assert_eq!(a[(2, 1)], 104);
    assert_eq!(a[(2, 5)], 105);
    assert_eq!(a[(1, 1)], 9);
}

#[test]
fn simultaneous_contiguous_slices_of_split_siblings_are_disjoint() {
    let mut values = [0; 12];
    let (mut left, mut right) = MatrixViewMut::from_row_major(&mut values, 3, 4)
        .unwrap()
        .split_at_columns(2)
        .unwrap();
    let mut left_row = left.row_mut(1).unwrap();
    let mut right_row = right.row_mut(1).unwrap();
    let l = left_row.as_mut_slice().unwrap();
    let r = right_row.as_mut_slice().unwrap();
    l.copy_from_slice(&[1, 2]);
    r.copy_from_slice(&[3, 4]);
    assert_eq!((l[1], r[0]), (2, 3));
    assert_eq!(left.as_view().row(1).unwrap().as_slice(), Some(&[1, 2][..]));
    assert_eq!(
        right.as_view().row(1).unwrap().as_slice(),
        Some(&[3, 4][..])
    );
}

#[test]
fn split_every_small_injective_layout_at_every_boundary() {
    // This exercises disjoint logical coordinates whose bounding spans overlap.
    // It is also suitable for Miri to validate the raw-pointer borrow core.
    for rows in 0..4 {
        for cols in 0..4 {
            for rs in 0..5 {
                for cs in 0..5 {
                    let mut values = [0; 32];
                    if MatrixViewMut::from_strided(&mut values, rows, cols, rs, cs).is_err() {
                        continue;
                    }
                    for axis in 0..2 {
                        let len = if axis == 0 { rows } else { cols };
                        for at in 0..=len {
                            values.fill(0);
                            let parent =
                                MatrixViewMut::from_strided(&mut values, rows, cols, rs, cs)
                                    .unwrap();
                            let (mut a, mut b) = if axis == 0 {
                                parent.split_at_rows(at)
                            } else {
                                parent.split_at_columns(at)
                            }
                            .unwrap();
                            for r in 0..a.nrows() {
                                for c in 0..a.ncols() {
                                    a[(r, c)] = 1;
                                }
                            }
                            for r in 0..b.nrows() {
                                for c in 0..b.ncols() {
                                    b[(r, c)] = 2;
                                }
                            }
                            for r in 0..a.nrows() {
                                for c in 0..a.ncols() {
                                    assert_eq!(a[(r, c)], 1);
                                }
                            }
                            for r in 0..b.nrows() {
                                for c in 0..b.ncols() {
                                    assert_eq!(b[(r, c)], 2);
                                }
                            }
                            for r in 0..rows {
                                for c in 0..cols {
                                    let coordinate = if axis == 0 { r } else { c };
                                    assert_eq!(
                                        values[r * (rs as usize) + c * (cs as usize)],
                                        if coordinate < at { 1 } else { 2 }
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn vector_splits_errors_and_degenerate_shapes() {
    let mut values = [0; 20];
    let view = VectorViewMut::from_strided(&mut values, 10, 2).unwrap();
    let (mut a, mut b) = view.split_at(4).unwrap();
    let a_ref = a.get_mut(3).unwrap();
    let b_ref = b.get_mut(0).unwrap();
    *a_ref = 3;
    *b_ref = 4;
    assert_eq!((*a_ref, *b_ref), (3, 4));
    assert_eq!(
        VectorView::from_slice(&values)
            .split_at(20)
            .unwrap()
            .1
            .len(),
        0
    );
    assert!(VectorView::from_slice(&values).split_at(21).is_err());
    assert!(
        VectorViewMut::from_slice(&mut values)
            .split_at(usize::MAX)
            .is_err()
    );
    let view = MatrixView::from_row_major(&values, 4, 5).unwrap();
    assert!(view.split_at_rows(5).is_err());
    assert!(view.split_at_columns(6).is_err());
    for (rows, cols) in [(0, 0), (0, 3), (3, 0), (usize::MAX, 0), (0, usize::MAX)] {
        let view = MatrixViewMut::<()>::from_row_major(&mut [], rows, cols).unwrap();
        let (a, b) = view.split_at_rows(rows / 2).unwrap();
        assert_eq!(a.shape(), (rows / 2, cols));
        assert_eq!(b.shape(), (rows - rows / 2, cols));
        let view = MatrixViewMut::<()>::from_row_major(&mut [], rows, cols).unwrap();
        let (a, b) = view.split_at_columns(cols / 2).unwrap();
        assert_eq!(a.shape(), (rows, cols / 2));
        assert_eq!(b.shape(), (rows, cols - cols / 2));
        if rows > 0 {
            assert_eq!(a.as_view().row(rows - 1).unwrap().len(), cols / 2);
        }
    }

    let mut zst = [(); 12];
    let (mut a, mut b) = MatrixViewMut::from_row_major(&mut zst, 3, 4)
        .unwrap()
        .split_at_columns(2)
        .unwrap();
    let ar = a.get_mut(1, 1).unwrap();
    let br = b.get_mut(1, 0).unwrap();
    *ar = ();
    *br = ();
}

#[test]
fn views_preserve_slice_send_and_sync_bounds() {
    fn send<T: Send>() {}

    fn sync<T: Sync>() {}
    send::<MatrixView<'_, i32>>();
    sync::<MatrixView<'_, i32>>();
    send::<MatrixViewMut<'_, std::cell::Cell<i32>>>();
    sync::<MatrixViewMut<'_, i32>>();
    let mut values = [0; 8];
    let (mut a, mut b) = MatrixViewMut::from_row_major(&mut values, 2, 4)
        .unwrap()
        .split_at_columns(2)
        .unwrap();
    std::thread::scope(|scope| {
        scope.spawn(move || {
            a[(1, 1)] = 1;
        });
        scope.spawn(move || {
            b[(1, 0)] = 2;
        });
    });
    assert_eq!(values, [0, 0, 0, 0, 0, 1, 2, 0]);
}
