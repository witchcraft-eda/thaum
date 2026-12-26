//! Integration tests for capacity.

#![cfg(all(feature = "linalg", target_pointer_width = "64"))]

use thaum::f64::*;
use thaum_arrays::{MatrixView, VectorView};
use thaum_interval::{Enclosure, EnclosureSolveError, krawczyk_solve};

#[test]
fn a_broadcast_view_can_exceed_dense_storage_capacity() {
    let n = 1usize << 30;
    let a = [Enclosure::point(1.0 * siemens).unwrap()];
    let b = [Enclosure::point(1.0 * ampere).unwrap()];
    let matrix = MatrixView::from_strided(&a, n, n, 0, 0).unwrap();
    let rhs = VectorView::from_strided(&b, n, 0).unwrap();

    assert!(matches!(
        krawczyk_solve(matrix, rhs),
        Err(EnclosureSolveError::Shape(
            thaum::ShapeError::AllocationFailed { .. }
        ))
    ));
}
