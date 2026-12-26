//! Integration tests for runtime collections.

use std::iter::{ExactSizeIterator, FusedIterator};
use thaum::ShapeError;
use thaum_arrays::{
    DynamicMatrix, DynamicVector, MatrixView, MatrixViewMut, VectorView, VectorViewMut,
};

fn iterator_contract<I: DoubleEndedIterator + ExactSizeIterator + FusedIterator>(_: &I) {}

#[test]
fn construction_calls_once_in_column_order_and_checks_shapes_first() {
    let mut calls = Vec::new();
    let matrix = DynamicMatrix::try_from_fn(2, 3, |r, c| {
        calls.push((r, c));
        format!("{r}:{c}")
    })
    .unwrap();
    assert_eq!(calls, [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2)]);
    assert_eq!(matrix[(1, 2)], "1:2");
    let vector = DynamicVector::from_fn(4, |i| i * i);
    assert_eq!(vector.as_slice(), &[0, 1, 4, 9]);
    let collected: DynamicVector<_> = vector.into_iter().map(|i| i + 1).collect();
    assert_eq!(collected.as_slice(), &[1, 2, 5, 10]);
    assert_eq!(
        DynamicMatrix::<i32>::try_from_fn(usize::MAX, 2, |_, _| panic!(
            "must check before callback"
        )),
        Err(ShapeError::DimensionOverflow {
            rows: usize::MAX,
            cols: 2
        })
    );
    for (r, c) in [(0, 0), (0, usize::MAX), (usize::MAX, 0)] {
        let empty =
            DynamicMatrix::<i32>::try_from_fn(r, c, |_, _| panic!("empty callback")).unwrap();
        assert_eq!(empty.shape(), (r, c));
    }

    assert!(DynamicVector::<String>::from_fn(0, |_| panic!("empty callback")).is_empty());
}

#[test]
fn iteration_is_row_major_after_transpose_and_steps_and_obeys_iterator_contracts() {
    struct NotClone;

    let matrix = DynamicMatrix::try_from_fn(5, 6, |r, c| (r * 6 + c) as i32).unwrap();
    let selected = matrix
        .view()
        .slice_with_step(0..5, 1..6, (2, 2))
        .unwrap()
        .transpose();
    assert_eq!(
        selected.iter().copied().collect::<Vec<_>>(),
        [1, 13, 25, 3, 15, 27, 5, 17, 29]
    );
    let mut iter = selected.iter();
    iterator_contract(&iter);
    assert_eq!(iter.len(), 9);
    assert_eq!(iter.size_hint(), (9, Some(9)));
    assert_eq!(iter.next(), Some(&1));
    assert_eq!(iter.next_back(), Some(&29));
    assert_eq!(iter.nth(1), Some(&25));
    assert_eq!(iter.nth_back(1), Some(&5));
    assert_eq!(iter.clone().copied().collect::<Vec<_>>(), [3, 15, 27]);
    assert_eq!(iter.len(), 3);
    assert_eq!(iter.nth(usize::MAX), None);
    assert_eq!(iter.next(), None);
    assert_eq!(iter.next_back(), None);
    assert_eq!(iter.len(), 0);
    assert_eq!(
        matrix
            .view()
            .rows()
            .map(|r| r.iter().copied().sum::<i32>())
            .collect::<Vec<_>>(),
        [15, 51, 87, 123, 159]
    );
    let mut columns = selected.columns();
    iterator_contract(&columns);
    assert_eq!(
        columns
            .next_back()
            .unwrap()
            .iter()
            .copied()
            .collect::<Vec<_>>(),
        [25, 27, 29]
    );
    assert_eq!(
        columns.nth(1).unwrap().iter().copied().collect::<Vec<_>>(),
        [13, 15, 17]
    );
    assert!(columns.next().is_none());
    let repeated = MatrixView::from_strided(&[7], 2, 3, 0, 0).unwrap();
    assert_eq!(repeated.iter().copied().collect::<Vec<_>>(), [7; 6]);

    let opaque = DynamicVector::from_fn(2, |_| NotClone);
    assert_eq!(opaque.view().iter().clone().count(), 2);
    let opaque_matrix = DynamicMatrix::try_from_fn(2, 3, |_, _| NotClone).unwrap();
    assert_eq!(opaque_matrix.view().rows().clone().count(), 2);
}

#[test]
fn stepped_transpose_supports_held_mutable_iterator_items() {
    use thaum_arrays::f64::*;
    let mut native = DynamicMatrix::try_from_fn(6, 8, |_, _| -1.0 * meter).unwrap();
    let view = native
        .view_mut()
        .into_slice_with_step(0..6, 1..8, (2, 2))
        .unwrap()
        .into_transpose();
    let held: Vec<_> = view.into_iter().collect();
    for (i, q) in held.into_iter().enumerate() {
        *q = i as f64 * meter;
    }
    for r in 0..3 {
        for c in 0..4 {
            assert_eq!(native[(r * 2, c * 2 + 1)], (c * 3 + r) as f64 * meter);
        }
    }

    assert_eq!(native[(1, 1)], -1.0 * meter);
}

#[test]
fn mutable_iteration_keeps_references_disjoint_when_directions_are_mixed() {
    let mut matrix = DynamicMatrix::try_from_fn(5, 6, |_, _| -1).unwrap();
    let selected = matrix
        .view_mut()
        .into_slice_with_step(0..5, 1..6, (2, 2))
        .unwrap()
        .into_transpose();
    let mut iter = selected.into_iter();
    iterator_contract(&iter);
    let first = iter.next().unwrap();
    let last = iter.next_back().unwrap();
    let third = iter.nth(1).unwrap();
    let seventh = iter.nth_back(1).unwrap();
    let middle: Vec<_> = iter.collect();
    *first = 1;
    *last = 9;
    *third = 3;
    *seventh = 7;
    for (i, q) in middle.into_iter().enumerate() {
        *q = 4 + i as i32;
    }

    assert_eq!((*first, *last, *third, *seventh), (1, 9, 3, 7));
    assert_eq!(
        matrix
            .view()
            .slice_with_step(0..5, 1..6, (2, 2))
            .unwrap()
            .transpose()
            .iter()
            .copied()
            .collect::<Vec<_>>(),
        [1, -1, 3, 4, 5, 6, 7, -1, 9]
    );
    assert_eq!(matrix[(1, 1)], -1);

    // Contiguous slice fast path permits the same reference retention.
    let mut vector = DynamicVector::from_fn(4, |i| i);
    let mut iter = vector.view_mut().into_iter();
    let first = iter.next().unwrap();
    let last = iter.next_back().unwrap();
    assert_eq!(iter.count(), 2);
    *first = 10;
    *last = 20;
    assert_eq!(vector.as_slice(), &[10, 1, 2, 20]);
}

#[test]
fn mutable_axis_views_can_coexist_after_the_iterator_is_dropped() {
    let mut matrix = DynamicMatrix::try_from_fn(3, 4, |_, _| 0).unwrap();
    let mut columns = matrix.view_mut().into_columns();
    iterator_contract(&columns);
    let mut first = columns.next().unwrap();
    let mut last = columns.next_back().unwrap();
    let mut second = columns.next().unwrap();
    assert_eq!(columns.count(), 1);
    let a = first.iter_mut().nth(1).unwrap();
    let b = second.iter_mut().nth(1).unwrap();
    let c = last.iter_mut().nth(1).unwrap();
    *a = 1;
    *b = 2;
    *c = 4;
    assert_eq!((*a, *b, *c), (1, 2, 4));
    assert_eq!(
        matrix
            .view()
            .row(1)
            .unwrap()
            .iter()
            .copied()
            .collect::<Vec<_>>(),
        [1, 2, 0, 4]
    );
    let view = matrix.view_mut().into_transpose();
    let mut rows = view.into_rows();
    let mut last = rows.next_back().unwrap();
    let mut second = rows.nth(1).unwrap();
    assert_eq!(rows.len(), 1);
    drop(rows);
    last.fill(8);
    second.fill(6);
    assert_eq!(matrix[(2, 3)], 8);
    assert_eq!(matrix[(2, 1)], 6);
}

#[test]
fn bulk_updates_follow_logical_order_and_shape_errors_leave_every_element_untouched() {
    let mut destination = DynamicMatrix::try_from_fn(3, 4, |_, _| -1).unwrap();
    let source = DynamicMatrix::try_from_fn(2, 3, |r, c| (r * 3 + c) as i32).unwrap();
    let mut selected = destination
        .view_mut()
        .into_slice(0..3, 1..3)
        .unwrap()
        .into_transpose();
    selected.copy_from(source.view()).unwrap();
    let mut counter = 0;
    selected.map_in_place(|q| {
        assert_eq!(*q, counter);
        *q = counter + 10;
        counter += 1;
    });
    assert_eq!(
        selected.iter().copied().collect::<Vec<_>>(),
        [10, 11, 12, 13, 14, 15]
    );
    let wrong = DynamicMatrix::try_from_fn(3, 2, |_, _| 0).unwrap();
    assert_eq!(
        selected.copy_from(wrong.view()),
        Err(ShapeError::ShapeMismatch {
            expected: (2, 3),
            actual: (3, 2)
        })
    );
    assert_eq!(
        selected.iter().copied().collect::<Vec<_>>(),
        [10, 11, 12, 13, 14, 15]
    );
    selected.fill(5);
    assert_eq!(
        destination.view().iter().copied().collect::<Vec<_>>(),
        &[-1, 5, 5, -1, -1, 5, 5, -1, -1, 5, 5, -1]
    );
    let mut strings = DynamicMatrix::try_from_fn(2, 3, |r, c| format!("{r}:{c}")).unwrap();
    strings
        .view_mut()
        .into_column(1)
        .unwrap()
        .fill(String::from("x"));
    strings.view_mut().map_in_place(|s| s.push('!'));
    assert_eq!(strings[(1, 1)], "x!");
    assert_eq!(strings[(1, 2)], "1:2!");
    let mut vector = DynamicVector::from_fn(6, |_| 99);
    let source = DynamicVector::from_fn(3, |i| i as i32);
    let mut selected = vector.view_mut().into_slice_with_step(0..6, 2).unwrap();
    selected.copy_from(source.view()).unwrap();
    assert_eq!(
        selected.copy_from(VectorView::from_slice(&[1, 2])),
        Err(ShapeError::LengthMismatch {
            expected: 3,
            actual: 2
        })
    );
    assert_eq!(selected.iter().copied().collect::<Vec<_>>(), [0, 1, 2]);
    selected.map_in_place(|q| *q += 10);
    assert_eq!(vector.as_slice(), &[10, 99, 11, 99, 12, 99]);
}

#[test]
fn every_small_injective_layout_supports_held_mutable_elements_and_axes() {
    for rows in 0..4 {
        for cols in 0..4 {
            for rs in 0..5 {
                for cs in 0..5 {
                    let mut data = [-1; 32];
                    if MatrixViewMut::from_strided(&mut data, rows, cols, rs, cs).is_err() {
                        continue;
                    }

                    let view = MatrixViewMut::from_strided(&mut data, rows, cols, rs, cs).unwrap();
                    let elements: Vec<_> = view.into_iter().collect();
                    for (i, q) in elements.into_iter().enumerate() {
                        *q = i as i32;
                    }
                    for r in 0..rows {
                        for c in 0..cols {
                            assert_eq!(
                                data[r * (rs as usize) + c * (cs as usize)],
                                (r * cols + c) as i32
                            );
                        }
                    }
                    for axis in 0..2 {
                        data.fill(-1);
                        let view =
                            MatrixViewMut::from_strided(&mut data, rows, cols, rs, cs).unwrap();
                        let mut parts: Vec<_> = if axis == 0 {
                            view.into_rows().collect()
                        } else {
                            view.into_columns().collect()
                        };
                        for (i, part) in parts.iter_mut().enumerate() {
                            part.fill(i as i32);
                        }

                        let held: Vec<_> = parts
                            .iter_mut()
                            .filter_map(|p| p.iter_mut().next())
                            .collect();
                        for (i, q) in held.into_iter().enumerate() {
                            assert_eq!(*q, i as i32);
                        }
                        drop(parts);
                        for r in 0..rows {
                            for c in 0..cols {
                                assert_eq!(
                                    data[r * (rs as usize) + c * (cs as usize)],
                                    if axis == 0 { r as i32 } else { c as i32 }
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn empty_and_zero_sized_storage_has_exact_lengths_without_unused_arithmetic() {
    for (r, c) in [(0, 0), (0, 7), (7, 0), (usize::MAX, 0), (0, usize::MAX)] {
        let mut matrix = DynamicMatrix::<i32>::try_from_fn(r, c, |_, _| unreachable!()).unwrap();
        assert_eq!(matrix.view().iter().len(), 0);
        assert_eq!(matrix.view_mut().into_iter().nth(usize::MAX), None);
        assert_eq!(matrix.view().rows().len(), r);
        assert_eq!(matrix.view().columns().len(), c);
        assert_eq!(matrix.view_mut().into_rows().len(), r);
        assert_eq!(matrix.view_mut().into_columns().len(), c);
        if r > 0 {
            assert_eq!(
                matrix
                    .view_mut()
                    .into_rows()
                    .nth(r - 1)
                    .unwrap()
                    .iter_mut()
                    .len(),
                0
            );
        }
        if c > 0 {
            assert_eq!(
                matrix
                    .view_mut()
                    .into_columns()
                    .nth_back(c - 1)
                    .unwrap()
                    .iter_mut()
                    .len(),
                0
            );
        }
        matrix.view_mut().fill(1);
        matrix.view_mut().map_in_place(|_| unreachable!());
    }

    let mut data = [(); 8];
    let view = MatrixViewMut::from_strided(&mut data, 2, 3, 4, 1).unwrap();
    let held: Vec<_> = view.into_iter().collect();
    assert_eq!(held.len(), 6);
    for q in held {
        *q = ();
    }

    let mut data = [0; 4];
    let mut vector = VectorViewMut::from_strided(&mut data, 2, 2).unwrap();
    let mut iter = vector.iter_mut();
    assert_eq!(iter.nth_back(usize::MAX), None);
    assert_eq!(iter.next(), None);
}

macro_rules! precision {
    ($precision:ident, $large:expr) => {
        mod $precision {
            use thaum_arrays::$precision::*;
            #[test]
            fn traversal_preserves_quantity_kinds_and_compensated_sums() {
                let forces = DynamicVector::from_fn(3, |i| [$large, 1.0, -$large][i] * newton);
                assert_eq!(forces.view().iter().sum::<Force>(), 1.0 * newton);
                let mut result = DynamicVector::<Force>::zeros(3);
                result.view_mut().copy_from(forces.view()).unwrap();
                result.view_mut().map_in_place(|q| *q *= 2.0);
                assert_eq!(result.view().iter().sum::<Force>(), 2.0 * newton);
                for q in &mut result {
                    *q = 3.0 * newton;
                }

                assert_eq!(result.into_iter().sum::<Force>(), 9.0 * newton);
                let a =
                    DynamicMatrix::try_from_fn(2, 3, |r, c| (r + c) as $precision * newton / meter)
                        .unwrap();
                assert_eq!(
                    a.view()
                        .rows()
                        .next_back()
                        .unwrap()
                        .iter()
                        .sum::<Stiffness>(),
                    6.0 * newton / meter
                );
                let mut b = DynamicMatrix::<Stiffness>::try_zeros(2, 3).unwrap();
                b.view_mut().copy_from(a.view()).unwrap();
                assert_eq!(b, a);
            }
        }
    };
}
precision!(f32, 1e8);
precision!(f64, 1e16);
