//! Integration tests for numeric conveniences.

macro_rules! numeric_suite {
    ($module:ident, $precision:ident, $scalar:ty) => {
        mod $module {
            use thaum::$precision::*;

            #[test]
            fn scalar_helpers_keep_units_and_follow_float_classification() {
                let negative = -2.0 * meter;
                assert_eq!(negative.abs(), 2.0 * meter);
                assert!(!(-0.0 * meter).abs().in_unit(meter).is_sign_negative());
                let finite = 2.0 * meter;
                assert!(finite.is_finite());
                assert!(!finite.is_nan());
                assert!(!finite.is_infinite());
                assert_eq!(finite.min(300.0 * centimeter), finite);
                assert_eq!(finite.max(100.0 * centimeter), finite);

                for value in [<$scalar>::INFINITY, <$scalar>::NEG_INFINITY] {
                    let infinite = value * meter;
                    assert!(infinite.is_infinite());
                    assert!(!infinite.is_finite());
                    assert!(!infinite.is_nan());
                    assert!(infinite.abs().is_infinite());
                }

                let nan = <$scalar>::NAN * meter;
                assert!(nan.is_nan());
                assert!(!nan.is_finite());
                assert!(!nan.is_infinite());
                assert!(nan.abs().is_nan());
                assert_eq!(nan.min(finite), finite);
                assert_eq!(finite.min(nan), finite);
                assert_eq!(nan.max(finite), finite);
                assert_eq!(finite.max(nan), finite);
                assert!(nan.min(nan).is_nan());
                assert!(nan.max(nan).is_nan());
            }

            #[test]
            fn clamp_changes_values_without_bypassing_nan_validation() {
                let lower = 100.0 * centimeter;
                let upper = 3.0 * meter;
                assert_eq!((0.5 * meter).clamp(lower, upper), lower);
                assert_eq!((4.0 * meter).clamp(lower, upper), upper);
                assert_eq!((2.0 * meter).clamp(lower, upper), 2.0 * meter);
                assert_eq!((2.0 * meter).clamp(lower, lower), lower);
                assert_eq!((<$scalar>::INFINITY * meter).clamp(lower, upper), upper);
                assert_eq!((<$scalar>::NEG_INFINITY * meter).clamp(lower, upper), lower);
                let nan = <$scalar>::NAN * meter;
                assert!(nan.clamp(lower, upper).is_nan());
                assert!(
                    nan.clamp(lower, upper)
                        .ensure_within(lower..=upper)
                        .is_err()
                );

                for (min, max) in [(upper, lower), (nan, upper), (lower, nan)] {
                    assert!(std::panic::catch_unwind(|| lower.clamp(min, max)).is_err());
                }
            }

            #[test]
            fn sums_accept_values_references_and_empty_iterators() {
                let values = [1.0 * joule, 500.0 * millijoule, -0.25 * joule];
                assert_eq!(values.into_iter().sum::<Energy>(), 1.25 * joule);
                assert_eq!(values.iter().sum::<Energy>(), 1.25 * joule);
                assert_eq!(std::iter::empty::<Energy>().sum::<Energy>(), Energy::ZERO);
                assert_eq!(std::iter::empty::<&Energy>().sum::<Energy>(), Energy::ZERO);
                let deltas = [2.0 * delta_kelvin, -1.0 * delta_celsius];
                assert_eq!(
                    deltas.iter().sum::<TemperatureDifference>(),
                    1.0 * delta_kelvin
                );
                assert!(
                    [1.0 * joule, <$scalar>::NAN * joule]
                        .iter()
                        .sum::<Energy>()
                        .is_nan()
                );
            }

            #[test]
            fn scaling_assignment_keeps_the_quantity_kind() {
                let mut velocity = 4.0 * meter / second;
                velocity *= 0.5;
                velocity /= 4.0;
                assert_eq!(velocity, 0.5 * meter / second);
                let mut dt = 2.0 * second;
                dt /= 0.0;
                assert!(dt.is_infinite());
            }

            #[test]
            fn temperature_scaling_and_ratios_use_absolute_zero() {
                let temperature = celsius.at(20.0);
                let doubled = temperature * 2.0;
                assert_eq!(doubled, 2.0 * temperature);
                assert_eq!(doubled, kelvin.at(temperature.in_unit(kelvin) * 2.0));
                assert!(
                    (doubled.in_unit(celsius) - 313.15).abs() < 16.0 * <$scalar>::EPSILON * 313.15
                );
                assert_eq!(doubled / 2.0, temperature);
                let mut assigned = temperature;
                assigned *= 2.0;
                assigned /= 2.0;
                assert_eq!(assigned, temperature);
                assert_eq!(kelvin.at(600.0) / kelvin.at(300.0), 2.0);
                assert_eq!(temperature * 0.0, Temperature::ABSOLUTE_ZERO);
                assert!((temperature / Temperature::ABSOLUTE_ZERO).is_infinite());
                assert!((Temperature::ABSOLUTE_ZERO / Temperature::ABSOLUTE_ZERO).is_nan());
                // Arithmetic follows floats; domain validation remains explicit.
                assert_eq!(kelvin.at(300.0) * -1.0, kelvin.at(-300.0));
                let ambient = celsius.at(10.0);
                assert_eq!(ambient + (temperature - ambient) * 2.0, celsius.at(30.0));
            }

            #[test]
            fn temperature_points_have_ordering_and_inspection_helpers() {
                let cold = celsius.at(10.0);
                let hot = celsius.at(30.0);
                assert_eq!(cold.min(hot), cold);
                assert_eq!(cold.max(hot), hot);
                assert_eq!(celsius.at(40.0).clamp(cold, hot), hot);
                assert!(hot.is_finite());
                let nan = kelvin.at(<$scalar>::NAN);
                assert!(nan.is_nan());
                assert!(!nan.is_finite());
                assert_eq!(nan.min(hot), hot);
                assert!(nan.clamp(cold, hot).is_nan());
                assert!(kelvin.at(<$scalar>::INFINITY).is_infinite());
            }

            #[test]
            #[cfg(feature = "linear")]
            fn shapes_support_componentwise_sums_and_scalar_assignment() {
                let vectors = [[1.0, 2.0] * meter, [3.0, 4.0] * meter];
                let mut total: Vector2<Length> = vectors.iter().sum();
                assert_eq!(total, vectors.into_iter().sum());
                assert_eq!(total, [4.0, 6.0] * meter);
                total *= 2.0;
                total /= 4.0;
                assert_eq!(total, [2.0, 3.0] * meter);
                let empty: Vector2<Length> = std::iter::empty::<Vector2<Length>>().sum();
                assert_eq!(empty, [0.0; 2] * meter);
                let empty_ref: Vector2<Length> = std::iter::empty::<&Vector2<Length>>().sum();
                assert_eq!(empty_ref, empty);

                let matrices = [[[1.0, 2.0, 3.0]] * meter, [[3.0, 4.0, 5.0]] * meter];
                let mut total: Matrix<Length, 1, 3> = matrices.iter().sum();
                assert_eq!(total, matrices.into_iter().sum());
                assert_eq!(total, [[4.0, 6.0, 8.0]] * meter);
                total *= 2.0;
                total /= 4.0;
                assert_eq!(total, [[2.0, 3.0, 4.0]] * meter);
                let empty: Matrix<Length, 1, 3> = std::iter::empty::<Matrix<Length, 1, 3>>().sum();
                assert_eq!(empty, [[0.0; 3]] * meter);
                let empty_ref: Matrix<Length, 1, 3> =
                    std::iter::empty::<&Matrix<Length, 1, 3>>().sum();
                assert_eq!(empty_ref, empty);

                let mut numeric = Vector2::new(1.0, 2.0);
                numeric *= 2.0;
                numeric /= 4.0;
                assert_eq!(numeric.into_array(), [0.5, 1.0]);
                let mut numeric = Matrix2::identity();
                numeric *= 4.0;
                numeric /= 2.0;
                assert_eq!(numeric, [Matrix2::identity(); 2].iter().sum());
            }

            #[test]
            #[cfg(feature = "linear")]
            fn shape_finiteness_includes_points_and_empty_shapes() {
                assert!(([1.0, 2.0] * meter).is_finite());
                assert!(([[1.0, 2.0]] * meter).is_finite());

                for value in [<$scalar>::NAN, <$scalar>::INFINITY, <$scalar>::NEG_INFINITY] {
                    assert!(!([1.0, value] * meter).is_finite());
                    assert!(!([[1.0, value]] * meter).is_finite());
                    assert!(!Vector2::new(1.0, value).is_finite());
                    assert!(!Matrix::<$scalar, 1, 2>::from_array([[1.0, value]]).is_finite());
                    assert!(!Vector2::new(celsius.at(20.0), kelvin.at(value)).is_finite());
                }

                let mut points = Vector2::new(kelvin.at(100.0), kelvin.at(200.0));
                points *= 2.0;
                points /= 4.0;
                assert_eq!(points.into_array(), [kelvin.at(50.0), kelvin.at(100.0)]);
                assert!(points.is_finite());
                let mut points = Matrix::from_array([[kelvin.at(100.0), kelvin.at(200.0)]]);
                points *= 2.0;
                points /= 4.0;
                assert_eq!(points.into_array(), [[kelvin.at(50.0), kelvin.at(100.0)]]);
                assert!(points.is_finite());
                points[(0, 1)] = kelvin.at(<$scalar>::NAN);
                assert!(!points.is_finite());
                assert!(Vector::<Temperature, 0>::from_array([]).is_finite());
                assert!(Matrix::<Temperature, 0, 2>::from_array([]).is_finite());
                assert!(Matrix::<Temperature, 2, 0>::from_array([[], []]).is_finite());
            }
        }
    };
}

numeric_suite!(double, f64, f64);
numeric_suite!(single, f32, f32);
