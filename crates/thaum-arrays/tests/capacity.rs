//! Integration tests for capacity.

use thaum::{ShapeError, f64::Length};
use thaum_arrays::{DynamicMatrix, DynamicVector};

#[test]
fn impossible_byte_layout_is_rejected_before_initialization() {
    let n = isize::MAX as usize / size_of::<Length>() + 1;
    let err = ShapeError::AllocationFailed { elements: n };

    assert_eq!(DynamicMatrix::<Length>::try_zeros(1, n).unwrap_err(), err);
    assert_eq!(
        DynamicMatrix::<Length>::try_from_fn(n, 1, |_, _| unreachable!()).unwrap_err(),
        err
    );
    assert_eq!(DynamicVector::<Length>::try_zeros(n).unwrap_err(), err);
}
