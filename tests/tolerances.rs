//! Integration tests for tolerances.

#[cfg(feature = "linear")]
use thaum::assert_close;
#[cfg(feature = "linear")]
use thaum::f64::*;

macro_rules! tolerance_suite {
    ($precision:ident) => {
        mod $precision {
            use thaum::assert_close;
            use thaum::$precision::*;

            #[cfg(feature = "model")]
            #[derive(Clone, Copy, Debug, thaum::QuantitySpace)]
            struct State {
                position: Length,
                angle: Angle,
            }

            #[test]
            fn single_component_constructors_keep_the_other_component_zero() {
                let absolute = Tolerance::from_absolute(1.0 * millimeter).unwrap();
                assert_close!(Length::ZERO, 0.5 * millimeter, absolute);
                assert!(!absolute.is_close(1e6 * meter, (1e6 + 1.0) * meter));
                assert_eq!(absolute.relative(), 0.0);

                let relative = Tolerance::<Length>::from_relative(0.01).unwrap();
                assert_close!(1.0 * meter, 100.5 * centimeter, relative);
                assert!(!relative.is_close(Length::ZERO, 0.5 * millimeter));
                assert_eq!(relative.absolute(), Length::ZERO);

                for invalid in [-1.0, <$precision>::NAN, <$precision>::INFINITY] {
                    assert!(Tolerance::from_absolute(invalid * meter).is_err());
                    assert!(Tolerance::<Length>::from_relative(invalid).is_err());
                }
            }

            #[test]
            #[cfg(feature = "model")]
            fn space_constructors_apply_absolute_or_relative_limits_to_each_field() {
                let absolute = SpaceTolerance::from_absolute(State {
                    position: 1.0 * millimeter,
                    angle: 0.1 * degree,
                })
                .unwrap();
                let zero = State {
                    position: Length::ZERO,
                    angle: Angle::ZERO,
                };
                let small = State {
                    position: 0.5 * millimeter,
                    angle: 0.05 * degree,
                };
                assert_close!(zero, small, absolute);

                let actual = State {
                    position: 1.0 * meter,
                    angle: 10.0 * degree,
                };
                let expected = State {
                    position: 100.5 * centimeter,
                    angle: 10.05 * degree,
                };
                assert!(!absolute.is_close(actual, expected));
                let relative = SpaceTolerance::<State>::from_relative(0.01).unwrap();
                assert_close!(actual, expected, relative);
                assert!(!relative.is_close(zero, small));

                for invalid in [-1.0, <$precision>::NAN, <$precision>::INFINITY] {
                    assert!(SpaceTolerance::<State>::from_relative(invalid).is_err());
                    assert!(
                        SpaceTolerance::from_absolute(State {
                            position: invalid * meter,
                            angle: Angle::ZERO,
                        })
                        .is_err()
                    );
                    assert!(
                        SpaceTolerance::from_absolute(State {
                            position: Length::ZERO,
                            angle: invalid * radian,
                        })
                        .is_err()
                    );
                }
            }
        }
    };
}

tolerance_suite!(f32);
tolerance_suite!(f64);

#[test]
#[cfg(feature = "linear")]
fn extreme_vector_comparisons_preserve_distance_and_relative_scale() {
    let large = [f64::MAX, f64::MAX] * meter;
    let opposite = [-f64::MAX, -f64::MAX] * meter;
    assert_close!(large, opposite, Tolerance::from_relative(2.1).unwrap());
    assert!(
        !Tolerance::from_relative(1.9)
            .unwrap()
            .is_close(large, opposite)
    );

    let tiny = f64::from_bits(1);
    let actual = [f64::MAX, 0.0] * meter;
    let expected = [f64::MAX, tiny] * meter;
    assert_close!(
        actual,
        expected,
        Tolerance::from_absolute(tiny * meter).unwrap()
    );
    assert!(
        !Tolerance::from_absolute(Length::ZERO)
            .unwrap()
            .is_close(actual, expected)
    );

    // A subnormal relative limit times a huge magnitude remains meaningful.
    let relative = Tolerance::from_relative(tiny).unwrap();
    assert_close!(actual, [f64::MAX, 4e-16] * meter, relative);
    assert!(!relative.is_close(actual, [f64::MAX, 1e-15] * meter));
}
