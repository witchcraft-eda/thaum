//! Integration tests for dynamic.

#![cfg(feature = "dense")]

use thaum_linalg::{DynamicSolve, Executor, MemBuffer, MemStack, SolveError};

#[test]
fn strided_stiffness_factor_reuses_storage_for_new_loads() {
    use thaum_arrays::f32::*;

    let k = DynamicMatrix::from_rows(vec![
        vec![1.0, 2.0, 1.0],
        vec![2.0, 0.0, 4.0],
        vec![3.0, 1.0, 1.0],
    ])
    .unwrap()
    .map(|x| x * newton_per_meter)
    .into_shared();
    let a = k.submatrix(0..2, 1..3).unwrap();
    let lu = a.view().factor().unwrap();
    let mut buffer = MemBuffer::new(lu.solve_scratch_req(Executor::Seq));

    let b = DynamicVector::from_vec(vec![8.0 * newton, 8.0 * newton]).into_shared();
    let mut x = lu.solve(&b).unwrap();
    assert_eq!(x.as_slice(), &[3.0 * meter, 2.0 * meter]);

    let next = DynamicVector::from_vec(vec![1.0 * newton, 4.0 * newton]);
    assert!(
        lu.solve_into_with_scratch(&next, &mut x, Executor::Seq, MemStack::new(&mut []))
            .is_err()
    );
    assert_eq!(x.as_slice(), &[3.0 * meter, 2.0 * meter]);

    lu.solve_into_with_scratch(&next, &mut x, Executor::Seq, MemStack::new(&mut buffer))
        .unwrap();
    assert_eq!(x.as_slice(), &[0.0 * meter, 1.0 * meter]);
}

#[test]
fn invalid_systems_are_fallible() {
    use thaum_arrays::f64::*;

    let k = 1.0 * newton_per_meter;
    let rectangle = DynamicMatrix::from_rows(vec![vec![k, k]]).unwrap();
    assert!(matches!(
        rectangle.factor(),
        Err(SolveError::NonSquare { rows: 1, cols: 2 })
    ));

    let singular = DynamicMatrix::from_rows(vec![vec![k, k], vec![k, k]]).unwrap();
    assert!(matches!(singular.factor(), Err(SolveError::Backend(_))));

    let factor = DynamicMatrix::from_rows(vec![vec![k]])
        .unwrap()
        .factor()
        .unwrap();
    let b = DynamicVector::from_vec(vec![1.0 * newton, 2.0 * newton]);
    let mut x = DynamicVector::from_vec(vec![10.0 * meter]);
    assert!(matches!(
        factor.solve_into(&b, &mut x),
        Err(SolveError::DimensionMismatch { operand: "rhs", .. })
    ));
    assert_eq!(x[0], 10.0 * meter);
    let load = DynamicVector::from_vec(vec![1.0 * newton]);
    let mut wrong = DynamicVector::<Length>::try_zeros(2).unwrap();
    assert!(matches!(
        factor.solve_into(&load, &mut wrong),
        Err(SolveError::DimensionMismatch {
            operand: "solution",
            ..
        })
    ));
}

#[test]
fn physically_scaled_map_solves_without_manual_scratch() {
    use thaum_linalg::{f64::*, prelude::*};

    let map = LinearMap::<Voltage, Current>::from_si_rows([[2.0]]);
    let scales = MapScales::new(1.0 * volt, 1.0 * ampere).unwrap();
    let factor = map.factor(scales).unwrap();
    assert_eq!(factor.solve(6.0 * ampere).unwrap(), 3.0 * volt);
}

#[test]
fn transfer_retains_offset_padding_and_si_storage() {
    use thaum_arrays::f64::*;
    use thaum_linalg::{IntoQuantityMatrix, IntoSiMatrix};

    let layout = thaum_arrays::MatrixLayout::col_major(4, 3, 7).unwrap();
    let a = DynamicMatrix::from_fn_with_layout(layout, -1.0 * meter, |r, c| {
        (r + 10 * c) as f64 * centimeter
    })
    .unwrap();
    let block = a
        .into_shared()
        .into_submatrix(1..4, 1..3)
        .unwrap()
        .try_into_owned()
        .unwrap();
    let ptr = block.as_buffer().as_ptr();
    let layout = block.layout();

    let mut mat = block.into_si_matrix().unwrap();
    assert_eq!(mat.as_buffer().as_ptr(), ptr.cast());
    assert_eq!(mat[(0, 0)], 0.11);
    assert_eq!(mat.as_buffer()[6], -1.0);
    mat[(2, 1)] = 3.0;

    let a = mat.into_quantity_matrix::<Length>().unwrap();
    assert_eq!(a.as_buffer().as_ptr(), ptr);
    assert_eq!(a.layout(), layout);
    assert_eq!(a[(2, 1)], 3.0 * meter);
}

#[test]
fn matrix_defaults_follow_the_same_order() {
    use thaum_arrays::f64::*;

    let a = DynamicMatrix::try_from_fn(2, 3, |i, j| (10 * i + j) as f64).unwrap();
    let b = gemmstone::Mat::try_from_fn(2, 3, |i, j| (10 * i + j) as f64).unwrap();
    assert_eq!(a.as_buffer(), b.as_buffer());
    assert_eq!(a.as_buffer(), &[0., 10., 1., 11., 2., 12.]);
    let rows = DynamicMatrix::from_rows(vec![vec![0., 1., 2.], vec![10., 11., 12.]]).unwrap();
    assert_eq!(a.as_buffer(), rows.as_buffer());
    assert_eq!(
        a,
        DynamicMatrix::from_row_major_vec(2, 3, vec![0., 1., 2., 10., 11., 12.]).unwrap()
    );
    assert_eq!(
        a,
        DynamicMatrix::from_col_major_vec(2, 3, b.as_buffer().to_vec()).unwrap()
    );
}
