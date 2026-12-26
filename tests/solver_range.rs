//! Integration tests for solver range.

#![cfg(feature = "linear")]

macro_rules! suite {
    ($p:ident) => {
        mod $p {
            use thaum::$p::*;

            #[test]
            fn nearest_subnormal_solution_is_accepted() {
                let u = $p::from_bits(1);
                let matrix = Matrix2::from_array([[3.0, 0.0], [0.0, 1.0]]);
                let rhs = Vector::from_array([4.0 * u, 1.0]);
                assert_eq!(matrix.solve(rhs).unwrap().into_array(), [u, 1.0]);
            }

            #[test]
            #[cfg(feature = "model")]
            fn independent_large_coordinate_cannot_hide_an_inaccurate_solve() {
                let u = $p::from_bits(1);
                let large = $p::MAX / 4.0;
                let matrix =
                    Matrix::from_array([[1.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.0, 0.5, 0.75]]);
                let rhs = Vector::from_array([large, u, 2.0 * u]);
                // Rational algebra gives an exactly representable solution on
                // the integer subnormal grid. An error is also permissible;
                // accepting inaccurate small coordinates is not.
                for result in [matrix.solve(rhs), matrix.factorize().unwrap().solve(rhs)] {
                    match result {
                        Ok(x) => assert_eq!(x.into_array(), [large, -2.0 * u, 4.0 * u]),
                        Err(error) => assert!(matches!(
                            error,
                            thaum::SolveError::Inaccurate | thaum::SolveError::OutOfRange
                        )),
                    }
                }
                assert_eq!(Matrix3::identity().solve(rhs).unwrap(), rhs);

                {
                    #[derive(Clone, Copy, thaum::QuantitySpace)]
                    struct State {
                        x: Length,
                        y: Length,
                        z: Length,
                    }

                    let map = thaum::linear_map!(|s: State| State {
                        x: s.x,
                        y: 0.5 * s.y + 0.5 * s.z,
                        z: 0.5 * s.y + 0.75 * s.z,
                    });
                    if let Ok(result) = map.factorize().unwrap().solve(State {
                        x: large * meter,
                        y: u * meter,
                        z: (2.0 * u) * meter,
                    }) {
                        assert_eq!(result.x, large * meter);
                        assert_eq!(result.y, (-2.0 * u) * meter);
                        assert_eq!(result.z, (4.0 * u) * meter);
                    }
                }
            }
        }
    };
}
suite!(f32);
suite!(f64);
