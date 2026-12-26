//! Integration tests for large derivatives.

use thaum_autodiff::{Dual, finite_difference};

#[test]
fn cancellation_can_follow_intermediate_overflow() {
    use thaum::f64::*;
    let x = Dual::new(1e-310 * meter, 1.0 * meter);
    let y = x;
    assert_eq!((x / y).into_inner().tangent, 0.0);

    let a = Dual::new(1e150 * meter, 1e200 * meter);
    let b = Dual::new(1e150 * meter, -1e200 * meter);
    assert_eq!((a * b).tangent, Area::ZERO);

    let linear = finite_difference(|v| v, Length::ZERO, 1e308 * meter).unwrap();
    assert_eq!(linear.jacobian.apply_accurate(1.0 * meter), 1.0 * meter);
}

#[test]
fn single_precision_quotient_retains_a_finite_nonzero_tangent() {
    use thaum::f32::*;
    let x = Dual::new(0.0 * meter, 1e-40 * meter);
    let y = Dual::new(1e-40 * meter, 1.0 * meter);
    assert_eq!((x / y).into_inner().tangent, 1.0);
    let zero = Dual::new(Length::ZERO, 1.0 * meter);
    assert!(!(x / zero).into_inner().tangent.is_finite());
}
