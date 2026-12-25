//! Packing boundaries, arbitrary strides, and typed/custom multiplication.
use thaum_arrays::{DynamicMatrix, MatrixLayout, QuantityMatrixViewExt};

fn layout(rows: usize, cols: usize, kind: usize) -> MatrixLayout {
    match kind % 4 {
        0 => MatrixLayout::row_major(rows, cols, cols.max(1)),
        1 => MatrixLayout::col_major(rows, cols, rows + 3),
        2 => MatrixLayout::row_major(rows, cols, cols + 5),
        _ => MatrixLayout::strided(rows, cols, 2 * (cols * 3 + 7), 3),
    }
    .unwrap()
}

macro_rules! precision {
    ($ty:ident) => {
        mod $ty {
            use super::*;
            use thaum::$ty::{Force, Length, Stiffness, meter, newton};

            #[test]
            fn packing_edges_and_multiple_depth_blocks_with_mixed_layouts() {
                for (m, k, n) in [
                    (0, 31, 65),
                    (3, 0, 65),
                    (7, 8, 9),
                    (5, 127, 63),
                    (9, 129, 67),
                    (11, 257, 130),
                    (35, 257, 67),
                    (64, 257, 64),
                    (17, 33, 33),
                    (145, 17, 35),
                    (145, 17, 17),
                    (259, 257, 129),
                ] {
                    for kind in 0..4 {
                        let a = DynamicMatrix::from_fn_with_layout(
                            layout(m, k, kind),
                            <$ty>::NAN * newton / meter,
                            |r, c| (((r * 7 + c * 13) % 47) as $ty / 17.0 - 1.0) * newton / meter,
                        )
                        .unwrap();
                        let b = DynamicMatrix::from_fn_with_layout(
                            layout(k, n, kind + 1),
                            <$ty>::NAN * meter,
                            |r, c| (((r * 3 + c * 11) % 43) as $ty / 19.0 - 1.0) * meter,
                        )
                        .unwrap();
                        for out_kind in 0..4 {
                            let mut c = DynamicMatrix::from_fn_with_layout(
                                layout(m, n, out_kind),
                                -99.0 * newton,
                                |_, _| <$ty>::NAN * newton,
                            )
                            .unwrap();
                            a.view().matmul_into(b.view(), c.view_mut()).unwrap();
                            let mut used = vec![false; c.as_buffer().len()];
                            let (rs, cs) = c.strides();
                            for r in 0..m {
                                for j in 0..n {
                                    let mut expected = 0.0;
                                    let mut magnitude = 0.0;
                                    for p in 0..k {
                                        let product = a[(r, p)].in_unit(newton / meter) as f64
                                            * b[(p, j)].in_unit(meter) as f64;
                                        expected += product;
                                        magnitude += product.abs();
                                    }
                                    let actual = c[(r, j)].in_unit(newton) as f64;
                                    let bound =
                                        8.0 * <$ty>::EPSILON as f64 * k.max(1) as f64 * magnitude;
                                    assert!(
                                        (actual - expected).abs() <= bound,
                                        "{m}x{k}x{n}, layouts {kind}/{out_kind}, ({r},{j}): {actual} vs {expected}"
                                    );
                                    if k == 0 {
                                        assert_eq!(actual.to_bits(), 0);
                                    }
                                    used[r * rs + j * cs] = true;
                                }
                            }
                            for (i, value) in c.as_buffer().iter().enumerate() {
                                if !used[i] {
                                    assert_eq!(*value, -99.0 * newton);
                                }
                            }
                        }
                    }
                }
            }

            #[test]
            fn broadcast_rhs_and_streamed_depth_blocks_preserve_sparse_padding() {
                let (m,k,n)=(385,257,35);
                let a=DynamicMatrix::from_fn_with_layout(layout(m,k,3),-99.0*newton/meter,
                    |_,_|2.0*newton/meter).unwrap();
                let values:Vec<_>=(0..n).map(|j|(j+3) as $ty*meter).collect();
                let b=thaum_arrays::MatrixView::from_strided(&values,k,n,0,1).unwrap();
                let mut c=DynamicMatrix::from_fn_with_layout(layout(m,n,3),-99.0*newton,
                    |_,_|<$ty>::NAN*newton).unwrap();
                a.view().matmul_into(b,c.view_mut()).unwrap();
                let (rs,cs)=c.strides();
                let mut used=vec![false;c.as_buffer().len()];
                for r in 0..m {for j in 0..n {
                    assert_eq!(c[(r,j)].in_unit(newton),(2*k*(j+3)) as $ty);
                    used[r*rs+j*cs]=true;
                }}
                for (i,&value) in c.as_buffer().iter().enumerate() {
                    if !used[i] {assert_eq!(value,-99.0*newton);}
                }
            }

            #[test]
            fn absolute_temperature_products_keep_kelvin_and_squared_output() {
                use thaum::{Coordinate, $ty::kelvin};
                let a=DynamicMatrix::try_from_fn(33,33,|_,_|kelvin.at(2.0)).unwrap();
                let b=DynamicMatrix::try_from_fn(33,31,|_,_|kelvin.at(3.0)).unwrap();
                let c=a.view().matmul(b.view()).unwrap();
                assert!(c.view().iter().all(|&q|q.into_si()==198.0));
            }

            #[test]
            fn native_products_preserve_subnormal_inputs_and_results() {
                let tiny = <$ty>::from_bits(1);
                let a = DynamicMatrix::try_from_fn(32, 32, |r, _| match r {
                    0 => tiny,
                    1 => <$ty>::MIN_POSITIVE,
                    _ => 1.0,
                }).unwrap();
                let b = DynamicMatrix::try_from_fn(32, 32, |_, c| match c {
                    1 => tiny,
                    2 => 0.5,
                    _ => 1.0,
                }).unwrap();
                let c = a.view().matmul(b.view()).unwrap();
                assert_eq!(c[(0, 0)], tiny * 32.0);
                assert_eq!(c[(2, 1)], tiny * 32.0);
                assert_eq!(c[(1, 2)], <$ty>::MIN_POSITIVE * 16.0);
            }

            #[test]
            fn ieee_values_are_independent_across_register_lanes_and_panels() {
                let mut a = DynamicMatrix::<Stiffness>::try_zeros(35, 257).unwrap();
                a[(0, 128)] = <$ty>::NAN * newton / meter;
                a[(1, 256)] = <$ty>::INFINITY * newton / meter;
                a[(2, 0)] = <$ty>::NEG_INFINITY * newton / meter;
                a[(3, 0)] = <$ty>::INFINITY * newton / meter;
                a[(3, 256)] = <$ty>::NEG_INFINITY * newton / meter;
                let b = DynamicMatrix::from_fn_with_layout(
                    layout(257, 67, 3),
                    <$ty>::NAN * meter,
                    |_, _| 1.0 * meter,
                )
                .unwrap();
                let c: DynamicMatrix<Force> = a.view().matmul(b.view()).unwrap();
                for j in 0..67 {
                    assert!(c[(0, j)].is_nan());
                    assert_eq!(c[(1, j)].in_unit(newton), <$ty>::INFINITY);
                    assert_eq!(c[(2, j)].in_unit(newton), <$ty>::NEG_INFINITY);
                    assert!(c[(3, j)].is_nan());
                    for r in 4..35 {
                        assert_eq!(c[(r, j)].in_unit(newton), 0.0);
                    }
                }
                let empty = DynamicMatrix::<Length>::try_zeros(0, 67).unwrap();
                let wrong = DynamicMatrix::<Stiffness>::try_zeros(9, 1).unwrap();
                let mut c = DynamicMatrix::<Force>::try_zeros(9, 67).unwrap();
                c.view_mut().fill(13.0 * newton);
                assert!(
                    wrong
                        .view()
                        .matmul_into(empty.view(), c.view_mut())
                        .is_err()
                );
                assert!(c.as_buffer().iter().all(|q| *q == 13.0 * newton));
            }
        }
    };
}
precision!(f32);
precision!(f64);

#[test]
fn custom_mul_is_used_without_assuming_bilinear_si_scalars() {
    #[derive(Clone, Copy)]
    struct A(f64);
    #[derive(Clone, Copy)]
    struct B(f64);
    impl std::ops::Mul<B> for A {
        type Output = f64;
        fn mul(self, rhs: B) -> f64 {
            self.0 + 2.0 * rhs.0
        }
    }
    impl thaum_arrays::GemmProduct<B> for A {}
    let a = DynamicMatrix::try_from_fn(9, 129, |r, k| A((r + k) as f64)).unwrap();
    let b = DynamicMatrix::try_from_fn(129, 67, |k, c| B((k + c) as f64)).unwrap();
    let actual = a.view().matmul(b.view()).unwrap();
    #[cfg(feature = "linalg")]
    {
        let exec = thaum_arrays::Executor::Seq;
        let req = a.view().matmul_scratch_req(b.view(), exec).unwrap();
        assert_eq!(req.size_bytes(), 0);
        let mut out = DynamicMatrix::<f64>::try_zeros(9, 67).unwrap();
        a.view()
            .matmul_into_with_scratch(
                b.view(),
                out.view_mut(),
                exec,
                thaum_arrays::MemStack::new(&mut []),
            )
            .unwrap();
        assert_eq!(actual, out);
    }
    for r in 0..9 {
        for c in 0..67 {
            let reference: f64 = (0..129)
                .map(|k| (r + k) as f64 + 2.0 * (k + c) as f64)
                .sum();
            assert_eq!(actual[(r, c)], reference);
        }
    }
}

#[test]
fn broadcast_inputs_and_an_offset_output_keep_unselected_storage_untouched() {
    let a: Vec<f64> = (0..129).map(|i| i as f64).collect();
    let b = vec![0.125; 129];
    let a = thaum_arrays::MatrixView::from_strided(&a, 5, 129, 0, 1).unwrap();
    let b = thaum_arrays::MatrixView::from_strided(&b, 129, 9, 1, 0).unwrap();
    let mut c = DynamicMatrix::from_fn_with_layout(layout(9, 15, 3), -99.0, |_, _| -99.0).unwrap();
    a.matmul_into(b, c.view_mut().into_slice(2..7, 3..12).unwrap())
        .unwrap();
    let (rs, cs) = c.strides();
    let mut used = vec![false; c.as_buffer().len()];
    for r in 2..7 {
        for j in 3..12 {
            assert_eq!(c[(r, j)], 1032.0);
            used[r * rs + j * cs] = true;
        }
    }
    for (i, &v) in c.as_buffer().iter().enumerate() {
        if !used[i] {
            assert_eq!(v, -99.0);
        }
    }
}

#[test]
fn references_numbers_and_rate_wrappers_remain_matrix_components() {
    use thaum::f64::{Number, meter};
    let values = [2.0f64, 3.0];
    let a = DynamicMatrix::from_row_major_vec(1, 2, values.iter().collect()).unwrap();
    let b = DynamicMatrix::from_row_major_vec(2, 1, vec![&values[0], &values[1]]).unwrap();
    assert_eq!(a.view().matmul(b.view()).unwrap()[(0, 0)], 13.0);
    let number = DynamicMatrix::from_row_major_vec(
        1,
        2,
        vec![Number::from_inner(2.0), Number::from_inner(3.0)],
    )
    .unwrap();
    assert_eq!(
        number.view().matmul(number.view().transpose()).unwrap()[(0, 0)].into_inner(),
        13.0
    );
    #[cfg(feature = "model")]
    {
        use thaum::f64::second;
        let rate = thaum_autodiff::PerSecond::over(2.0 * meter, 1.0 * second);
        let rates = DynamicMatrix::from_row_major_vec(1, 2, vec![rate; 2]).unwrap();
        let times = DynamicMatrix::from_row_major_vec(2, 1, vec![3.0 * second; 2]).unwrap();
        assert_eq!(
            rates.view().matmul(times.view()).unwrap()[(0, 0)],
            12.0 * meter
        );
    }
    let unit = DynamicMatrix::from_row_major_vec(1, 2, vec![meter; 2]).unwrap();
    let numbers = DynamicMatrix::from_row_major_vec(2, 1, vec![2.0f64, 3.0]).unwrap();
    assert_eq!(
        unit.view().matmul(numbers.view()).unwrap()[(0, 0)],
        5.0 * meter
    );
    assert_eq!(
        numbers
            .view()
            .transpose()
            .matmul(unit.view().transpose())
            .unwrap()[(0, 0)],
        5.0 * meter
    );
}

#[test]
fn matmul_siblings_can_share_interleaved_bounding_spans() {
    let (m, k, n) = if cfg!(miri) { (5, 9, 7) } else { (64, 64, 64) };
    let mut parent = DynamicMatrix::from_fn_with_layout(
        MatrixLayout::row_major(m, k + n, k + n + 5).unwrap(),
        -99.0f64,
        |r, c| if c < k { (r + c) as f64 / 8.0 } else { -99.0 },
    )
    .unwrap();
    let identity = DynamicMatrix::try_from_fn(k, n, |r, c| if r == c { 1.0 } else { 0.0 }).unwrap();
    {
        let (left, right) = parent.view_mut().split_at_columns(k).unwrap();
        left.as_view().matmul_into(identity.view(), right).unwrap();
    }
    for r in 0..m {
        for c in 0..k {
            assert_eq!(parent[(r, c)], (r + c) as f64 / 8.0);
        }
        for c in 0..n {
            assert_eq!(parent[(r, k + c)], (r + c) as f64 / 8.0);
        }
        let ld = k + n + 5;
        assert!(
            parent.as_buffer()[r * ld + k + n..(r + 1) * ld]
                .iter()
                .all(|&x| x == -99.0)
        );
    }
}

#[test]
fn native_number_products_convert_f64_coefficients_before_f32_arithmetic() {
    use thaum::Number;
    let (m, k, n) = if cfg!(miri) { (5, 9, 7) } else { (33, 33, 31) };
    let a = DynamicMatrix::try_from_fn(m, k, |r, c| {
        Number::from_inner(((r * 3 + c) % 7) as f32 / 8.0)
    })
    .unwrap();
    let b = DynamicMatrix::try_from_fn(k, n, |_, _| 1.0f64 + 1e-10).unwrap();
    let c = a.view().matmul(b.view()).unwrap();
    for r in 0..m {
        let expected: f32 = (0..k).map(|k| a[(r, k)].into_inner()).sum();
        for j in 0..n {
            assert_eq!(c[(r, j)].into_inner(), expected);
        }
    }
    let a = DynamicMatrix::try_from_fn(m, k, |_, _| 1.0f64 + 1e-10).unwrap();
    let b = DynamicMatrix::try_from_fn(k, n, |r, c| {
        Number::from_inner(((r * 3 + c) % 7) as f32 / 8.0)
    })
    .unwrap();
    let c = a.view().matmul(b.view()).unwrap();
    for j in 0..n {
        let expected: f32 = (0..k).map(|k| b[(k, j)].into_inner()).sum();
        for r in 0..m {
            assert_eq!(c[(r, j)].into_inner(), expected);
        }
    }
}

#[cfg(not(miri))]
#[test]
fn largest_native_scratch_fits_a_two_megabyte_thread_stack() {
    // Exercise a full cache strip, row/column tails, and odd K. Scratch belongs
    // to one dispatched configuration, including in unoptimized builds.
    std::thread::Builder::new()
        .stack_size(2 * 1024 * 1024)
        .spawn(|| {
            let a = DynamicMatrix::from_fn_with_layout(layout(257, 513, 3), -99.0f64, |_, _| 2.0)
                .unwrap();
            let b = DynamicMatrix::from_fn_with_layout(layout(513, 257, 3), -99.0f64, |_, _| 3.0)
                .unwrap();
            let mut c =
                DynamicMatrix::from_fn_with_layout(layout(257, 257, 3), -99.0f64, |_, _| f64::NAN)
                    .unwrap();
            a.view().matmul_into(b.view(), c.view_mut()).unwrap();
            let (rs, cs) = c.strides();
            for (index, &value) in c.as_buffer().iter().enumerate() {
                let row = index / rs;
                let col = index % rs;
                let logical = row < 257 && col < 257 * cs && col.is_multiple_of(cs);
                assert_eq!(value, if logical { 3078.0 } else { -99.0 });
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

#[cfg(not(miri))]
#[test]
fn cached_b_reuse_handles_odd_depths_and_ieee_values() {
    let (m, k, n) = (259, 513, 129);
    let mut a = DynamicMatrix::from_fn_with_layout(layout(m, k, 3), -99.0f64, |r, p| {
        (r as i32 % 5 - 2) as f64 * (p as i32 % 7 - 3) as f64 / 8.0
    })
    .unwrap();
    let b = DynamicMatrix::from_fn_with_layout(layout(k, n, 3), -99.0f64, |p, j| {
        if p == 512 {
            (j % 3) as f64
        } else {
            (p as i32 % 11 - 5) as f64 * (j % 3 + 1) as f64 / 16.0
        }
    })
    .unwrap();
    a[(0, 512)] = f64::INFINITY;
    a[(1, 0)] = f64::INFINITY;
    a[(1, 512)] = f64::NEG_INFINITY;
    let mut c =
        DynamicMatrix::from_fn_with_layout(layout(m, n, 3), -99.0f64, |_, _| f64::NAN).unwrap();
    a.view().matmul_into(b.view(), c.view_mut()).unwrap();
    let base: Vec<f64> = (0..n)
        .map(|j| {
            (0..k)
                .map(|p| (p as i32 % 7 - 3) as f64 / 8.0 * b[(p, j)])
                .sum()
        })
        .collect();
    let (rs, cs) = c.strides();
    for (index, &actual) in c.as_buffer().iter().enumerate() {
        let r = index / rs;
        let offset = index % rs;
        if r < m && offset < n * cs && offset.is_multiple_of(cs) {
            let j = offset / cs;
            let expected = if r < 2 {
                (0..k).map(|p| a[(r, p)] * b[(p, j)]).sum()
            } else {
                (r as i32 % 5 - 2) as f64 * base[j]
            };
            assert!(
                if expected.is_nan() {
                    actual.is_nan()
                } else {
                    actual == expected
                },
                "({r},{j}): {actual} vs {expected}"
            );
        } else {
            assert_eq!(actual, -99.0);
        }
    }
}

#[test]
fn scalar_engine_adapter_preserves_live_quantity_siblings() {
    use thaum::f64::newton;
    let (m, k, n) = (5, 9, 7);
    let mut parent = DynamicMatrix::from_fn_with_layout(
        MatrixLayout::row_major(m, k + n, k + n + 5).unwrap(),
        -99.0 * newton,
        |r, c| {
            if c < k {
                ((r + c) as f64 / 8.0) * newton
            } else {
                -99.0 * newton
            }
        },
    )
    .unwrap();
    let identity = DynamicMatrix::try_from_fn(k, n, |r, c| if r == c { 1.0 } else { 0.0 }).unwrap();
    {
        let (left, right) = parent.view_mut().split_at_columns(k).unwrap();
        let left = left.as_view();
        let row = left.row(0).unwrap();
        let shared = row.as_slice().unwrap();
        left.matmul_into(identity.view(), right).unwrap();
        for (j, &value) in shared.iter().enumerate() {
            assert_eq!(value, (j as f64 / 8.0) * newton);
        }
    }
    for r in 0..m {
        for j in 0..k + n {
            let original = if j < k { j } else { j - k };
            assert_eq!(parent[(r, j)], ((r + original) as f64 / 8.0) * newton);
        }
    }
    let ld = k + n + 5;
    for r in 0..m {
        assert!(
            parent.as_buffer()[r * ld + k + n..(r + 1) * ld]
                .iter()
                .all(|&v| v == -99.0 * newton)
        );
    }
}

#[cfg(feature = "linalg")]
#[test]
fn typed_gemm_workspace_and_local_panels_cover_negative_strides_and_odd_edges() {
    use thaum::f64::{ampere, siemens, volt};
    use thaum_arrays::{Executor::Seq, MemBuffer, MemStack};

    let (m, k, n) = (67, 131, 69);
    let mut a = DynamicMatrix::try_from_fn(m, k, |i, j| ((i + j) % 7) as f64 * siemens).unwrap();
    let b = DynamicMatrix::try_from_fn(k, n, |i, j| ((i * 3 + j) % 5) as f64 * volt).unwrap();
    let mut full = DynamicMatrix::try_from_fn(m, n, |_, _| -1. * ampere).unwrap();
    let mut local = full.clone();
    let req = a.view_mut().matmul_scratch_req(b.view(), Seq).unwrap();
    let mut mem = MemBuffer::new(req);
    let left = a.view_mut().into_reverse_rows();
    left.matmul_into_with_scratch(b.view(), full.view_mut(), Seq, MemStack::new(&mut mem))
        .unwrap();
    left.matmul_into(b.view(), local.view_mut()).unwrap();
    for i in 0..m {
        for j in 0..n {
            let expected: f64 = (0..k)
                .map(|p| (((m - 1 - i + p) % 7) * ((p * 3 + j) % 5)) as f64)
                .sum();
            assert_eq!(local[(i, j)], expected * ampere);
            assert_eq!(full[(i, j)], expected * ampere);
        }
    }
    let wrong = b.view().transpose();
    assert!(left.matmul_scratch_req(wrong, Seq).is_err());
    let saved = full.clone();
    assert!(
        left.matmul_into_with_scratch(wrong, full.view_mut(), Seq, MemStack::new(&mut mem))
            .is_err()
    );
    assert_eq!(full, saved);
}
