//! Integration tests for tolerances.

macro_rules! frame_tolerances {
    ($precision:ident) => {
        mod $precision {
            use thaum::assert_close;
            use thaum_geometry::$precision::*;
            struct World;
            impl Frame for World {}
            #[test]
            fn vectors_and_points_compare_by_euclidean_distance() {
                let actual = World::vector([0.0, 0.0, 0.0] * meter);
                let expected = World::vector([6.0, 8.0, 0.0] * millimeter);
                let loose = Tolerance::from_absolute(11.0 * millimeter).unwrap();
                let tight = Tolerance::from_absolute(9.0 * millimeter).unwrap();
                assert_close!(actual, expected, loose);
                // Each component fits 9 mm, but the Euclidean distance is 10 mm.
                assert!(!tight.is_close(actual, expected));
                assert!((tight.scaled_error(actual, expected) - 10.0 / 9.0).abs() < 1e-5);

                let actual = World::point(actual.into_array());
                let expected = World::point(expected.into_array());
                assert_close!(actual, expected, loose);
                assert!(!tight.is_close(actual, expected));
            }

            #[test]
            fn relative_distance_uses_the_larger_operand_magnitude() {
                let actual = World::vector([3.0, 4.0, 0.0] * meter);
                let expected = World::vector([3.03, 4.04, 0.0] * meter);
                // Distance = .05 m, greater magnitude = 5.05 m.
                let relative = Tolerance::from_relative(0.011).unwrap();
                assert_close!(actual, expected, relative);
                assert_close!(expected, actual, relative);
                let tight = Tolerance::from_relative(0.009).unwrap();
                assert!(!tight.is_close(actual, expected));
                let combined = Tolerance::new(0.01 * meter, 0.01).unwrap();
                assert_close!(actual, expected, combined);
                assert_close!(
                    World::point(actual.into_array()),
                    World::point(expected.into_array()),
                    relative
                );
            }

            #[test]
            fn zero_tolerances_require_exact_finite_coordinates() {
                let exact = Tolerance::from_absolute(Length::ZERO).unwrap();
                let actual = World::vector([1.0, 2.0, 3.0] * meter);
                assert_close!(actual, actual, exact);
                assert!(!exact.is_close(actual, World::vector([1.0, 2.0, 3.001] * meter)));
                for invalid in [
                    <$precision>::NAN,
                    <$precision>::INFINITY,
                    <$precision>::NEG_INFINITY,
                ] {
                    for axis in 0..3 {
                        let mut bad = actual;
                        bad[axis] = invalid * meter;
                        assert!(!exact.is_close(bad, bad));
                        assert!(!exact.is_close(
                            World::point(bad.into_array()),
                            World::point(bad.into_array())
                        ));
                    }
                }
                let empty = thaum::Vector::<Length, 0>::from_array([]);
                assert_close!(empty, empty, exact);
            }
        }
    };
}
frame_tolerances!(f32);
frame_tolerances!(f64);
