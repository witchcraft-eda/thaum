//! Buffer identity and LAPACK-style leading-dimension/submatrix contracts.
use std::{cell::Cell, sync::Arc};
use thaum::LayoutError;
use thaum::ShapeError;
use thaum_arrays::{
    DynamicMatrix, DynamicVector, MatrixLayout, MatrixViewMut, QuantityMatrixViewExt,
};

#[derive(Debug, PartialEq)]
struct NonClone(i32);

#[test]
fn share_submatrix_and_unique_recovery_keep_the_element_allocation() {
    let layout = MatrixLayout::col_major(4, 3, 7).unwrap();
    let buffer: Box<[_]> = (0..layout.buffer_len())
        .map(|i| NonClone(i as i32))
        .collect();
    let pointer = buffer.as_ptr();
    let matrix = DynamicMatrix::from_parts(layout, buffer).unwrap();
    let shared = matrix.into_shared();
    assert_eq!(shared.as_buffer().as_ptr(), pointer);
    let handle = shared.clone();
    let shared = shared.try_into_owned().unwrap_err();
    assert_eq!(shared.as_buffer().as_ptr(), pointer);
    let block = shared.submatrix(1..4, 1..3).unwrap();
    assert_eq!(block.layout().offset(), 8);
    assert_eq!(block.strides(), (1, 7));
    assert_eq!(block.view().col_major_leading_dimension(), Some(7));
    assert_eq!(block.view().as_ptr(), pointer.wrapping_add(8));
    assert_eq!(block[(0, 0)], NonClone(8));
    drop(shared);
    drop(handle);

    let arc = block.clone().into_arc();
    let weak = Arc::downgrade(&arc);
    drop(arc);
    let boxed = block.try_into_owned().unwrap();
    assert!(weak.upgrade().is_none());
    assert_eq!(boxed.as_buffer().as_ptr(), pointer);
    assert_eq!(boxed.layout().offset(), 8);
    assert_eq!(boxed.strides(), (1, 7));
    assert!(boxed.as_row_major_slice().is_none());
    assert_eq!(boxed.len(), 6);
    assert_eq!(boxed.as_buffer().len(), 21);
    let (descriptor, buffer) = boxed.into_parts();
    assert_eq!(buffer.as_ptr(), pointer);
    let restored = DynamicMatrix::from_parts(descriptor, buffer).unwrap();
    assert_eq!(restored[(2, 1)], NonClone(17));

    let vector = DynamicVector::from(vec![NonClone(1), NonClone(2)]);
    let pointer = vector.as_slice().as_ptr();
    let shared = vector.into_shared();
    assert_eq!(shared.as_slice().as_ptr(), pointer);
    let other = shared.clone();
    let shared = shared.try_into_owned().unwrap_err();
    drop(other);
    let boxed = shared.try_into_owned().unwrap();
    let buffer = boxed.into_boxed_slice();
    assert_eq!(buffer.as_ptr(), pointer);
}

#[test]
fn weak_only_copy_on_write_keeps_the_element_pointer() {
    let matrix =
        DynamicMatrix::from_row_major_vec(1, 2, vec![String::from("a"), String::from("b")])
            .unwrap();
    let pointer = matrix.as_buffer().as_ptr();
    let arc = matrix.into_shared().into_arc();
    let weak = Arc::downgrade(&arc);
    let mut matrix = thaum_arrays::SharedMatrix::from_row_major_arc(1, 2, arc).unwrap();
    assert!(matrix.try_view_mut().is_none());
    matrix.make_view_mut()[(0, 0)].push('!');
    assert_eq!(matrix.as_buffer().as_ptr(), pointer);
    assert!(weak.upgrade().is_none());
    assert_eq!(matrix[(0, 0)], "a!");
}

#[test]
fn dense_layouts_include_trailing_padding_and_validate_dimensions() {
    let row = MatrixLayout::row_major(2, 3, 5).unwrap();
    assert_eq!(row.strides(), (5, 1));
    assert_eq!(row.len(), 6);
    assert_eq!(row.buffer_len(), 10);
    let col = MatrixLayout::col_major(3, 2, 5).unwrap();
    assert_eq!(col.strides(), (1, 5));
    assert_eq!(col.buffer_len(), 10);
    assert_eq!(col.col_major_leading_dimension(), Some(5));
    assert_eq!(row.row_major_leading_dimension(), Some(5));
    assert_eq!(
        MatrixLayout::col_major(3, 2, 2),
        Err(ShapeError::Layout(LayoutError::InvalidLeadingDimension {
            minimum: 3,
            actual: 2
        }))
    );
    assert!(MatrixLayout::row_major(2, 3, 2).is_err());
    assert!(matches!(
        MatrixLayout::row_major(2, 1, usize::MAX),
        Err(ShapeError::Layout(LayoutError::StrideOverflow))
    ));
    assert!(matches!(
        MatrixLayout::col_major(usize::MAX, 2, usize::MAX),
        Err(ShapeError::DimensionOverflow { .. })
    ));
    assert!(DynamicMatrix::from_parts(col, vec![0; 9].into_boxed_slice()).is_err());
    assert!(matches!(
        MatrixLayout::strided(2, 2, 1, 1),
        Err(ShapeError::Layout(LayoutError::OverlappingElements))
    ));
    assert!(matches!(
        MatrixLayout::strided(2, 2, usize::MAX, 1),
        Err(ShapeError::Layout(LayoutError::StrideOverflow))
    ));
}

#[test]
fn traversal_copying_mapping_and_equality_ignore_padding() {
    for layout in [
        MatrixLayout::row_major(2, 3, 5).unwrap(),
        MatrixLayout::col_major(2, 3, 4).unwrap(),
        MatrixLayout::strided(2, 3, 2, 5).unwrap(),
    ] {
        let calls = Cell::new(0);
        let mut a = DynamicMatrix::from_fn_with_layout(layout, -99, |r, c| {
            calls.set(calls.get() + 1);
            (r * 3 + c) as i32
        })
        .unwrap();
        assert_eq!(calls.get(), 6);
        assert_eq!(a.len(), 6);
        assert!(a.as_row_major_slice().is_none());
        assert!(a.as_row_major_slice_mut().is_none());
        assert_eq!(
            a.view().iter().copied().collect::<Vec<_>>(),
            [0, 1, 2, 3, 4, 5]
        );
        let packed = a.view().to_owned();
        assert_eq!(a, packed);
        assert_eq!(
            a.clone().into_iter().collect::<Vec<_>>(),
            [0, 1, 2, 3, 4, 5]
        );
        let mapped = a.clone().map(|x| x + 10);
        assert_eq!(mapped.as_buffer().len(), 6);
        assert_eq!(
            mapped.view().iter().copied().collect::<Vec<_>>(),
            [10, 11, 12, 13, 14, 15]
        );
        if a.view().row_major_leading_dimension().is_some()
            && a.view().col_major_leading_dimension().is_none()
        {
            assert_eq!(
                mapped.as_row_major_slice(),
                Some(&[10, 11, 12, 13, 14, 15][..])
            );
        } else {
            assert_eq!(
                mapped.as_col_major_slice(),
                Some(&[10, 13, 11, 14, 12, 15][..])
            );
        }
        assert_eq!(
            a.view().try_to_fixed::<2, 3>().unwrap().as_array(),
            &[[0, 1, 2], [3, 4, 5]]
        );
        a.view_mut().map_in_place(|x| *x += 10);
        assert_eq!(a, mapped);
        let mut active = vec![false; a.as_buffer().len()];
        for r in 0..2 {
            for c in 0..3 {
                active[r * layout.strides().0 + c * layout.strides().1] = true;
            }
        }
        for (&value, active) in a.as_buffer().iter().zip(active) {
            if !active {
                assert_eq!(value, -99);
            }
        }
    }
}

#[test]
fn consuming_nonclone_components_excludes_padding_and_parent_entries() {
    let layout = MatrixLayout::col_major(2, 2, 3).unwrap();
    let matrix = DynamicMatrix::from_parts(
        layout,
        vec![
            NonClone(0),
            NonClone(2),
            NonClone(-1),
            NonClone(1),
            NonClone(3),
            NonClone(-1),
        ]
        .into_boxed_slice(),
    )
    .unwrap();
    let selected = matrix
        .into_shared()
        .into_submatrix(0..2, 1..2)
        .unwrap()
        .try_into_owned()
        .unwrap();
    let mapped = selected.map(|NonClone(x)| x.to_string());
    assert_eq!(mapped.as_row_major_slice().unwrap(), ["1", "3"]);
}

#[test]
fn submatrices_preserve_lda_even_with_one_or_zero_rows_and_columns() {
    let layout = MatrixLayout::col_major(4, 5, 8).unwrap();
    let parent = DynamicMatrix::from_fn_with_layout(layout, -1, |r, c| (r + c * 10) as i32)
        .unwrap()
        .into_shared();
    for (rows, cols) in [
        (1..2, 2..5),
        (1..4, 2..3),
        (1..2, 2..3),
        (2..2, 1..4),
        (1..4, 2..2),
    ] {
        let block = parent.submatrix(rows.clone(), cols.clone()).unwrap();
        assert_eq!(block.strides(), (1, 8));
        assert_eq!(block.view().col_major_leading_dimension(), Some(8));
        assert_eq!(
            block.view().transpose().row_major_leading_dimension(),
            Some(8)
        );
        assert_eq!(block.shape(), (rows.len(), cols.len()));
        let mut unique = block.view().to_owned().into_shared();
        unique.try_view_mut().unwrap().fill(0);
    }
    let nested = parent
        .submatrix(1..4, 1..5)
        .unwrap()
        .into_submatrix(1..2, 2..3)
        .unwrap();
    assert_eq!(nested[(0, 0)], 32);
    assert_eq!(nested.layout().offset(), 26);
    assert!(parent.submatrix(0..5, 0..1).is_err());
}

#[test]
fn padded_empty_layouts_never_call_element_initializers() {
    for layout in [
        MatrixLayout::col_major(0, 7, 3).unwrap(),
        MatrixLayout::row_major(usize::MAX, 0, 1).unwrap(),
    ] {
        let matrix =
            DynamicMatrix::<i32>::from_fn_with_layout(layout, -1, |_, _| panic!("empty")).unwrap();
        assert!(matrix.is_empty());
        assert!(matrix.as_buffer().is_empty());
        assert_eq!(matrix.view().rows().count(), matrix.nrows());
        assert_eq!(
            matrix.into_shared().try_into_owned().unwrap().layout(),
            layout
        );
    }
}

fn factor_panel(mut a: MatrixViewMut<'_, f64>) {
    for k in 0..a.nrows() {
        let pivot = a[(k, k)];
        assert!(pivot.abs() > 1e-12);
        for r in k + 1..a.nrows() {
            a[(r, k)] /= pivot;
            for c in k + 1..a.ncols() {
                let correction = a[(r, k)] * a[(k, c)];
                a[(r, c)] -= correction;
            }
        }
    }
}

#[test]
fn blocked_lu_operates_on_padded_column_major_panels_without_packing() {
    let layout = MatrixLayout::col_major(4, 4, 7).unwrap();
    let original = |r, c| {
        if r == c {
            10.0 + r as f64
        } else {
            (r + c + 1) as f64 / 10.0
        }
    };
    let mut a = DynamicMatrix::from_fn_with_layout(layout, f64::NAN, original).unwrap();
    let pointer = a.as_buffer().as_ptr();
    {
        let (top, bottom) = a.view_mut().split_at_rows(2).unwrap();
        let (mut a11, mut a12) = top.split_at_columns(2).unwrap();
        let (mut a21, mut a22) = bottom.split_at_columns(2).unwrap();
        assert_eq!(a22.as_ptr(), pointer.wrapping_add(16));
        for block in [a11.as_view(), a12.as_view(), a21.as_view(), a22.as_view()] {
            assert_eq!(block.col_major_leading_dimension(), Some(7));
            assert!(block.as_row_major_slice().is_none());
        }
        factor_panel(a11.reborrow());
        // Unit-lower triangular solve for the top-right panel.
        for c in 0..2 {
            for r in 0..2 {
                for k in 0..r {
                    let correction = a11[(r, k)] * a12[(k, c)];
                    a12[(r, c)] -= correction;
                }
            }
        }
        // Right upper-triangular solve for the bottom-left panel.
        for r in 0..2 {
            for c in 0..2 {
                for k in 0..c {
                    let correction = a21[(r, k)] * a11[(k, c)];
                    a21[(r, c)] -= correction;
                }
                a21[(r, c)] /= a11[(c, c)];
            }
        }
        // Schur complement update through simultaneously held disjoint panels.
        for r in 0..2 {
            for c in 0..2 {
                for k in 0..2 {
                    a22[(r, c)] -= a21[(r, k)] * a12[(k, c)];
                }
            }
        }
        factor_panel(a22);
    }
    assert_eq!(a.as_buffer().as_ptr(), pointer);
    for r in 0..4 {
        for c in 0..4 {
            let reconstructed: f64 = (0..4)
                .map(|k| {
                    let l = if r == k {
                        1.0
                    } else if r > k {
                        a[(r, k)]
                    } else {
                        0.0
                    };
                    let u = if k <= c { a[(k, c)] } else { 0.0 };
                    l * u
                })
                .sum();
            assert!((reconstructed - original(r, c)).abs() < 1e-12);
        }
    }
    for c in 0..4 {
        for r in 4..7 {
            assert!(a.as_buffer()[c * 7 + r].is_nan());
        }
    }
}

#[test]
fn pointer_and_lda_panel_access_leaves_siblings_and_padding_untouched() {
    // The same access pattern as a column-major external numerical kernel.
    fn scale_panel(mut panel: MatrixViewMut<'_, f64>) {
        let (rows, cols) = panel.shape();
        let ld = panel.col_major_leading_dimension().unwrap();
        let pointer = panel.as_mut_ptr();
        for c in 0..cols {
            for r in 0..rows {
                // SAFETY: the view holds exclusive access to these logical
                // entries; row stride is one and column stride is ld. No gap,
                // padding, or sibling element is accessed through this pointer.
                unsafe {
                    *pointer.add(c * ld + r) *= 2.0;
                }
            }
        }
    }

    let layout = MatrixLayout::col_major(5, 4, 8).unwrap();
    let mut matrix =
        DynamicMatrix::from_fn_with_layout(layout, f64::NAN, |r, c| (r + 5 * c + 1) as f64)
            .unwrap();
    {
        let (upper, lower) = matrix.view_mut().split_at_rows(2).unwrap();
        let held = &upper[(1, 2)];
        scale_panel(lower.into_slice(0..3, 1..4).unwrap());
        assert_eq!(*held, 12.0);
    }
    for r in 0..5 {
        for c in 0..4 {
            let factor = if r >= 2 && c >= 1 { 2.0 } else { 1.0 };
            assert_eq!(matrix[(r, c)], (r + 5 * c + 1) as f64 * factor);
        }
    }
    for c in 0..4 {
        for r in 5..8 {
            assert!(matrix.as_buffer()[c * 8 + r].is_nan());
        }
    }
}

#[test]
fn typed_products_accept_padded_column_major_input_and_output() {
    use thaum_arrays::f64::*;
    let a = DynamicMatrix::from_fn_with_layout(
        MatrixLayout::col_major(3, 2, 5).unwrap(),
        f64::NAN * newton / meter,
        |r, c| (r + c + 1) as f64 * newton / meter,
    )
    .unwrap();
    let x = DynamicVector::from_vec(vec![1.0 * meter, 2.0 * meter]);
    assert_eq!(
        a.view().apply(x.view()).unwrap().as_slice(),
        [5.0 * newton, 8.0 * newton, 11.0 * newton]
    );
    let b = DynamicMatrix::from_fn_with_layout(
        MatrixLayout::col_major(2, 2, 4).unwrap(),
        f64::NAN * meter,
        |r, c| (r + 2 * c + 1) as f64 * meter,
    )
    .unwrap();
    let mut output = DynamicMatrix::from_fn_with_layout(
        MatrixLayout::col_major(3, 2, 6).unwrap(),
        f64::NAN * newton,
        |_, _| Force::ZERO,
    )
    .unwrap();
    a.view().matmul_into(b.view(), output.view_mut()).unwrap();
    assert!(output.view().is_finite());
    for r in 0..3 {
        for c in 0..2 {
            let expected = (0..2)
                .map(|k| ((r + k + 1) * (k + 2 * c + 1)) as f64)
                .sum::<f64>()
                * newton;
            assert_eq!(output[(r, c)], expected);
        }
    }
    for c in 0..2 {
        for r in 3..6 {
            assert!(output.as_buffer()[c * 6 + r].in_unit(newton).is_nan());
        }
    }
}

#[cfg(feature = "serde")]
#[test]
fn serde_serializes_logical_entries_without_reading_nan_padding_or_parent_entries() {
    use thaum_arrays::f64::*;
    let a = DynamicMatrix::from_fn_with_layout(
        MatrixLayout::col_major(3, 3, 5).unwrap(),
        f64::NAN * meter,
        |r, c| (r + c * 3) as f64 * meter,
    )
    .unwrap()
    .into_shared();
    let block = a.submatrix(1..3, 1..3).unwrap();
    let encoded = serde_json::to_string(&block).unwrap();
    let decoded: DynamicMatrix<Length> = serde_json::from_str(&encoded).unwrap();
    assert_eq!(decoded, block);
    assert_eq!(
        decoded.as_row_major_slice().unwrap(),
        [4.0 * meter, 7.0 * meter, 5.0 * meter, 8.0 * meter]
    );
}

#[test]
fn offset_submatrices_preserve_padding_when_recovering_ownership() {
    let layout = MatrixLayout::col_major(3, 4, 6).unwrap();
    let parent = DynamicMatrix::from_fn_with_layout(layout, -1, |r, c| (r + c * 3) as i32)
        .unwrap()
        .into_shared();
    let block = parent.submatrix(1..3, 1..4).unwrap();
    let external = block.view();
    assert_eq!(
        external.as_ptr(),
        parent.as_buffer().as_ptr().wrapping_add(7)
    );
    assert_eq!(external.strides(), (1, 6));
    assert_eq!(external[(0, 0)], 4);
    let pointer = block.view().as_ptr();
    drop(parent);
    let unique = block.try_into_owned().unwrap();
    let transferred = unique.view();
    assert_eq!(transferred.as_ptr(), pointer);
    assert_eq!(transferred.strides(), (1, 6));
    assert_eq!(transferred[(1, 2)], 11);

    let layout = MatrixLayout::row_major(4, 5, 8).unwrap();
    let parent = DynamicMatrix::from_fn_with_layout(layout, -1, |r, c| (r * 5 + c) as i32)
        .unwrap()
        .into_shared();
    let block = parent
        .into_submatrix(1..4, 2..5)
        .unwrap()
        .try_into_owned()
        .unwrap();
    let pointer = block.view().as_ptr();
    let transferred = block.view();
    assert_eq!(transferred.as_ptr(), pointer);
    assert_eq!(transferred.strides(), (8, 1));
    assert_eq!(transferred[(2, 2)], 19);
}
