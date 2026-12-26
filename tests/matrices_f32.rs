//! Integration tests for matrices f32.

#![cfg(feature = "linear")]

use thaum::f32::*;

#[test]
fn f32_uses_the_same_identity_products_and_factorization_api() {
    let identity = Matrix2::identity();
    assert_eq!(
        std::mem::size_of_val(&identity),
        4 * std::mem::size_of::<f32>()
    );
    let stiffness = [[2.0, -1.0], [-1.0, 2.0]] * (20.0 * newton / meter);
    let expected = [2.0, 1.0] * centimeter;
    let actual = stiffness
        .factorize()
        .unwrap()
        .solve(stiffness * expected)
        .unwrap();
    assert!((actual - expected).norm().in_unit(meter) < 1e-7);
    let inertia = Matrix3::diagonal([2.0, 3.0, 4.0]) * (1.0 * kilogram * meter * meter);
    let torque: Torque = ((2.0 * newton) * (10.0 * centimeter)).into();
    let alpha = inertia.solve([0.0, 0.0, 1.0] * torque).unwrap();
    assert!((alpha[2].in_unit(radian / second / second) - 0.05).abs() < 1e-7);
}

#[test]
fn bare_constructor_literals_follow_the_precision_import() {
    let vector2 = Vector2::new(1.0, 2.0);
    let vector3 = Vector3::new(1.0, 2.0, 3.0);
    let diagonal = Matrix2::diagonal([1.0, 2.0]);
    assert_eq!(
        std::mem::size_of_val(&vector2),
        2 * std::mem::size_of::<f32>()
    );
    assert_eq!(
        std::mem::size_of_val(&vector3),
        3 * std::mem::size_of::<f32>()
    );
    assert_eq!(
        std::mem::size_of_val(&diagonal),
        4 * std::mem::size_of::<f32>()
    );
    let typed = Vector3::new(1.0 * meter, 2.0 * centimeter, Length::ZERO);
    assert_eq!(typed.in_unit(meter).into_array(), [1.0_f32, 0.02, 0.0]);
    let typed = Matrix2::diagonal([1.0 * meter, 2.0 * centimeter]);
    assert_eq!(
        typed.in_unit(meter).into_array(),
        [[1.0_f32, 0.0], [0.0, 0.02]]
    );
}
