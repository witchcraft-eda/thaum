//! Integration tests for matrices.

#![cfg(feature = "linear")]

use thaum::SolveError;
use thaum::f64::*;

#[test]
fn constructors_indexing_and_unit_extraction_preserve_rows() {
    let identity = Matrix2::identity();
    assert_eq!(identity.into_array(), [[1.0_f64, 0.0], [0.0, 1.0]]);
    let mut matrix = [[1.0, 2.0], [3.0, 4.0]] * meter;
    matrix[(0, 1)] = 20.0 * centimeter;
    assert_eq!(
        matrix.in_unit(centimeter).into_array(),
        [[100.0, 20.0], [300.0, 400.0]]
    );
    let typed = Matrix2::from_array([[1.0 * meter, 20.0 * centimeter], [3.0 * meter, 4.0 * meter]]);
    assert_eq!(matrix, typed);
    assert_eq!(Matrix2::from_array(matrix.into_array()), matrix);
    assert_eq!(matrix * 2.0, 2.0 * matrix);
    assert_eq!((2.0 * meter) * matrix, matrix * (2.0 * meter));
    assert_eq!((matrix + matrix) / 2.0, matrix);
    assert_eq!(matrix - matrix, Matrix2::<Length>::default());
    assert_eq!(-matrix + matrix, Matrix2::<Length>::default());
    let diagonal = Matrix3::diagonal([1.0, 2.0, 3.0]) * meter;
    assert_eq!(diagonal[(1, 1)], 2.0 * meter);
    assert_eq!(diagonal[(0, 1)], Length::ZERO);
}

#[test]
fn rectangular_products_and_transpose_use_column_vectors() {
    let a = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]] * meter;
    let b = Matrix::from_array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]);
    assert_eq!(
        (a * b).in_unit(meter).into_array(),
        [[4.0, 5.0], [10.0, 11.0]]
    );
    assert_eq!(
        (a * Vector3::new(1.0, 2.0, 3.0))
            .in_unit(meter)
            .into_array(),
        [14.0, 32.0]
    );
    assert_eq!(
        a.transpose().in_unit(meter).into_array(),
        [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]
    );
    assert_eq!(a.transpose().transpose(), a);
    let stiffness = [[2.0, -1.0], [-1.0, 2.0]] * (20.0 * newton / meter);
    let force: Vector2<Force> = stiffness * ([2.0, 0.0] * centimeter);
    assert_eq!(force.in_unit(newton).into_array(), [0.8, -0.4]);
    let columns = [[1.0, 0.0], [0.0, 1.0]] * centimeter;
    let forces: Matrix2<Force> = stiffness * columns;
    assert_eq!(
        forces.in_unit(newton).into_array(),
        [[0.4, -0.2], [-0.2, 0.4]]
    );
}

#[test]
fn direct_solver_handles_pivots_and_reuses_factorization() {
    let matrix = Matrix::from_array([[1.0, 1.0, 1.0], [2.0, 2.0, 5.0], [4.0, 7.0, 9.0]]);
    let factorization = matrix.factorize().unwrap();

    for expected in [Vector3::new(1.0, 2.0, 3.0), Vector3::new(-5.0, 2.0, 0.5)] {
        let rhs = matrix * expected;
        assert!((matrix.solve(rhs).unwrap() - expected).norm() < 1e-12);
        assert!((factorization.solve(rhs).unwrap() - expected).norm() < 1e-12);
    }

    let swap = Matrix2::from_array([[0.0, 2.0], [3.0, 4.0]]);
    assert!((swap.solve(Vector2::new(4.0, 11.0)).unwrap() - Vector2::new(1.0, 2.0)).norm() < 1e-12);
    let scaled = Matrix2::diagonal([1e-200, 1e200]);
    assert_eq!(
        scaled.solve(Vector2::new(2e-200, 3e200)).unwrap(),
        Vector2::new(2.0, 3.0)
    );
    let empty = Matrix::<f64, 0, 0>::from_array([]);
    assert!(
        empty
            .solve(Vector::<f64, 0>::from_array([]))
            .unwrap()
            .into_array()
            .is_empty()
    );
}

#[test]
fn solve_errors_cover_singular_near_singular_and_nonfinite_inputs() {
    for matrix in [
        Matrix2::from_array([[0.0, 0.0], [0.0, 0.0]]),
        Matrix2::from_array([[1.0, 2.0], [2.0, 4.0]]),
        Matrix2::from_array([[1.0, 1.0], [1.0, 1.0 + f64::EPSILON]]),
    ] {
        assert!(matches!(matrix.factorize(), Err(SolveError::Singular)));
    }

    for value in [f64::NAN, f64::INFINITY] {
        let matrix = Matrix2::diagonal([value, 1.0]);
        assert!(matches!(matrix.factorize(), Err(SolveError::NonFinite)));
        let identity = Matrix2::identity().factorize().unwrap();
        assert!(matches!(
            identity.solve(Vector2::new(value, 1.0)),
            Err(SolveError::NonFinite)
        ));
    }
}

#[test]
fn solves_keep_physical_kinds_and_ambiguous_products_require_selection() {
    let stiffness = [[2.0, -1.0], [-1.0, 2.0]] * (20.0 * newton / meter);
    let original = [2.0, 1.0] * centimeter;
    let recovered: Vector2<Length> = stiffness.solve(stiffness * original).unwrap();
    assert!((recovered - original).norm().in_unit(meter) < 1e-14);
    let inertia = Matrix3::diagonal([2.0, 3.0, 4.0]) * (1.0 * kilogram * meter * meter);
    let solver = inertia.factorize().unwrap();
    let torque: Torque = ((2.0 * newton) * (10.0 * centimeter)).into();
    let energy: Energy = ((2.0 * newton) * (10.0 * centimeter)).into();
    assert_eq!(torque, "0.2N*m".parse().unwrap());
    assert_eq!(energy, 0.2 * joule);
    let acceleration: Vector3<AngularAcceleration> =
        solver.solve([0.0, 0.0, 1.0] * torque).unwrap();
    assert_eq!(acceleration[2], 0.05 * radian / second / second);
    let velocity = [0.2, 0.3, 2.0] * radian / second;
    let restored: Vector3<AngularVelocity> = solver.solve(inertia * velocity).unwrap();
    assert!((restored - velocity).norm().in_unit(radian / second) < 1e-14);
    let parsed: MomentOfInertia = "2kg*m^2".parse().unwrap();
    assert_eq!(parsed, 2.0 * kilogram * meter * meter);
    assert_eq!("20N/m".parse::<Stiffness>().unwrap(), 20.0 * newton / meter);
    assert_eq!(
        "0.2N*s/m".parse::<Damping>().unwrap(),
        0.2 * newton * second / meter
    );
}

#[cfg(feature = "serde")]
#[test]
fn serde_matrices_use_rectangular_nested_quantity_arrays() {
    let value: Matrix<Length, 2, 3> =
        serde_json::from_str(r#"[["1m","20cm","0m"],["0m","2m","3m"]]"#).unwrap();
    assert_eq!(value, [[1.0, 0.2, 0.0], [0.0, 2.0, 3.0]] * meter);
    let encoded = serde_json::to_string(&value).unwrap();
    assert_eq!(
        serde_json::from_str::<Matrix<Length, 2, 3>>(&encoded).unwrap(),
        value
    );
    assert_eq!(
        serde_json::to_string(&Matrix2::identity()).unwrap(),
        "[[1.0,0.0],[0.0,1.0]]"
    );

    for invalid in [
        r#"[["1m","2m","3m"]]"#,
        r#"[["1m","2m","3m"],["4m","5m"]]"#,
        r#"[["1m","2m","3m"],["4m","5s","6m"]]"#,
        "[[1,2,3],[4,5,6]]",
    ] {
        assert!(serde_json::from_str::<Matrix<Length, 2, 3>>(invalid).is_err());
    }
}

#[test]
fn solver_recovers_representable_solutions_after_rhs_scaling_underflow() {
    let matrix = Matrix2::from_array([[1e200, 1e-100], [1e200, -1e-100]]);
    let rhs = Vector2::new(1e-200, -1e-200);
    let solver = matrix.factorize().unwrap();

    for solution in [matrix.solve(rhs).unwrap(), solver.solve(rhs).unwrap()] {
        assert_eq!(solution[0], 0.0);
        assert!((solution[1] / 1e-100 - 1.0).abs() < 1e-14);
        let recovered = matrix * solution;
        assert!((recovered[0] / rhs[0] - 1.0).abs() < 1e-14);
        assert!((recovered[1] / rhs[1] - 1.0).abs() < 1e-14);
    }

    let matrix = thaum::f32::Matrix2::from_array([[1e20_f32, 1e-10], [1e20, -1e-10]]);
    let rhs = thaum::Vector::from_array([1e-30_f32, -1e-30]);
    let solution = matrix.solve(rhs).unwrap();
    assert_eq!(solution[0], 0.0);
    assert!((solution[1] / 1e-20 - 1.0).abs() < 1e-6);
}

#[test]
fn solver_reports_unrepresentable_scaling_instead_of_silent_zero() {
    // Row equilibration underflows the tiny second column to zero, which
    // gemmstone-fixed 0.2 reports as Singular rather than producing a silent zero.
    let matrix = Matrix2::from_array([[1e200, 1e-200], [1e200, -1e-200]]);
    assert!(matches!(matrix.factorize(), Err(SolveError::Singular)));
    let matrix = Matrix2::diagonal([1e200, 1.0]);
    assert!(matches!(
        matrix.solve(Vector2::new(1e-200, 1.0)),
        Err(SolveError::OutOfRange)
    ));
    let matrix = Matrix2::diagonal([1e-200, 1.0]);
    assert!(matches!(
        matrix.solve(Vector2::new(1e200, 1.0)),
        Err(SolveError::OutOfRange)
    ));
}

#[test]
fn rhs_normalization_avoids_overflow_for_a_representable_solution() {
    let matrix = Matrix2::from_array([[0.1, 0.1], [0.1, -0.1]]);
    let rhs = Vector2::new(2e307, 0.0);
    let solution = matrix.solve(rhs).unwrap();
    assert!((solution[0] / 1e308 - 1.0).abs() < 1e-14);
    assert!((solution[1] / 1e308 - 1.0).abs() < 1e-14);
    assert!(((matrix * solution)[0] / rhs[0] - 1.0).abs() < 1e-14);
}

#[test]
fn negligible_elimination_and_substitution_products_may_underflow() {
    let a = Matrix2::from_array([[1.0, 1e-200], [1e-200, 1.0]]);
    let factorization = a.factorize().unwrap();

    for rhs in [Vector2::new(1.0, 1.0), Vector2::new(1e-200, 1e-200)] {
        let x = factorization.solve(rhs).unwrap();
        assert!((a * x - rhs).norm() <= rhs.norm() * 1e-14);
    }

    let a = thaum::Matrix::from_array([[1.0_f32, 1e-30], [1e-30, 1.0]]);
    let rhs = thaum::Vector::from_array([1.0_f32, 1.0]);
    assert_eq!(a.solve(rhs).unwrap(), rhs);
}
