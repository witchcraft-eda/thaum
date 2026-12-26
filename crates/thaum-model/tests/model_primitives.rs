//! Integration tests for model primitives.

use std::error::Error;

use thaum_model::evaluation::{EvaluationError, NewtonOptions, StepError, Trial};
use thaum_model::{
    CoordinateCountError, LinearMap, QuantitySpace, RotationError, SpaceValue, StateError,
};

#[derive(Clone, Copy, Debug, PartialEq)]
struct Pair(f64, f64);

impl QuantitySpace for Pair {
    type Scalar = f64;
    type Array<T: Copy> = [T; 2];
    const DIMENSION: usize = 2;

    fn splat<T: Copy>(value: T) -> [T; 2] {
        [value; 2]
    }

    fn into_coordinates(self) -> [f64; 2] {
        [self.0, self.1]
    }

    fn from_coordinates([a, b]: [f64; 2]) -> Self {
        Self(a, b)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Triple(f64, f64, f64);

impl QuantitySpace for Triple {
    type Scalar = f64;
    type Array<T: Copy> = [T; 3];
    const DIMENSION: usize = 3;

    fn splat<T: Copy>(value: T) -> [T; 3] {
        [value; 3]
    }

    fn into_coordinates(self) -> [f64; 3] {
        [self.0, self.1, self.2]
    }

    fn from_coordinates([a, b, c]: [f64; 3]) -> Self {
        Self(a, b, c)
    }
}

#[test]
fn space_value_checked_read_and_write_enforce_exact_lengths() {
    let p = Pair(3.0, -4.5);
    let mut buf = [0.0; 2];

    p.try_write_coordinates(&mut buf).unwrap();
    assert_eq!(buf, [3.0, -4.5]);
    assert_eq!(Pair::try_read_coordinates(&buf), Ok(p));

    let mut wrong = [99.0; 3];
    assert_eq!(
        p.try_write_coordinates(&mut wrong),
        Err(CoordinateCountError {
            expected: 2,
            actual: 3
        })
    );
    assert_eq!(wrong, [99.0; 3]);
    assert_eq!(
        Pair::try_read_coordinates(&[1.0]),
        Err(CoordinateCountError {
            expected: 2,
            actual: 1
        })
    );
}

#[test]
fn linear_map_compose_factorize_solve_and_error_paths() {
    let a = LinearMap::<Pair, Pair>::from_si_rows([[2.0, 1.0], [1.0, 3.0]]);
    let b = LinearMap::<Pair, Pair>::from_si_rows([[1.0, -1.0], [0.0, 2.0]]);
    let x = Pair(4.0, -2.0);

    let ab = a.compose(b);
    assert_eq!(ab * x, a * (b * x));

    let rhs = a * x;
    let solved = a.solve(rhs).unwrap();
    assert!((solved.0 - x.0).abs() < 1e-13);
    assert!((solved.1 - x.1).abs() < 1e-13);

    // Factorized solve handles multiple right-hand sides cleanly.
    let fact = a.factorize().unwrap();
    let rhs2 = a * Pair(-1.0, 5.0);
    let solved2 = fact.solve(rhs2).unwrap();
    assert!((solved2.0 + 1.0).abs() < 1e-13);
    assert!((solved2.1 - 5.0).abs() < 1e-13);

    // Singular and non-square maps return structured errors.
    let singular = LinearMap::<Pair, Pair>::from_si_rows([[1.0, 2.0], [2.0, 4.0]]);
    assert!(singular.factorize().is_err());

    let rect = LinearMap::<Pair, Triple>::from_si_rows([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]);
    assert!(rect.factorize().is_err());
}

#[test]
fn evaluation_trials_options_and_error_displays() {
    let mut state = 10_i32;

    {
        let mut t = Trial::begin(&mut state);
        t.proposed = 20;
        t.reject();
    }
    assert_eq!(state, 10);

    {
        let mut t = Trial::begin(&mut state);
        t.proposed = 30;
        t.accept();
    }
    assert_eq!(state, 30);

    assert!(NewtonOptions::new(Pair(1e-6, 1e-8)).is_valid());
    assert!(!NewtonOptions::new(Pair(0.0, 1e-8)).is_valid());
    assert!(!NewtonOptions::new(Pair(-1e-6, 1e-8)).is_valid());
    assert!(!NewtonOptions::new(Pair(f64::NAN, 1e-8)).is_valid());

    let err: StepError<RotationError, StateError> = StepError::Model {
        time_si: 1.5,
        cause: EvaluationError::Retryable(RotationError::ZeroAxis),
    };
    assert!(err.to_string().contains("domain error at 1.5 s"));
    assert!(err.source().is_some());

    for rot_err in [
        RotationError::ZeroAxis,
        RotationError::ZeroQuaternion,
        RotationError::NonFinite,
        RotationError::InvalidFraction,
    ] {
        assert!(!rot_err.to_string().is_empty());
    }

    for st_err in [
        StateError::AmbiguousHistory,
        StateError::OutsideDomain,
        StateError::NonFinite,
    ] {
        assert!(!st_err.to_string().is_empty());
    }
}
