//! Cross-feature contracts for runtime owners and checked logical views.
macro_rules! precision_suite {
    ($precision:ident, $large:expr, $small_power:expr) => {
        mod $precision {
            use thaum::accumulation::{Kahan, Naive, Neumaier, WideNeumaier};
            use thaum::{NormalizeError, ShapeError, assert_close};
            use thaum_arrays::$precision::*;

            #[test]
            fn dots_preserve_quantity_kinds_and_fixed_arithmetic() {
                let displacement = DynamicVector::from_vec(vec![3.0 * meter, 4.0 * meter]);
                let force = DynamicVector::from_vec(vec![2.0 * newton, -1.0 * newton]);
                let work: Energy = displacement.view().dot(force.view()).unwrap();
                assert_eq!(work, 2.0 * joule);
                assert_eq!(
                    work,
                    displacement
                        .try_to_fixed::<2>()
                        .unwrap()
                        .dot(force.try_to_fixed::<2>().unwrap())
                );
                assert_eq!(displacement.view().dot(force.view()).unwrap(), work);
                assert_eq!(
                    displacement.view().dot_accurate(force.view()).unwrap(),
                    work
                );

                let mut mutable = displacement.clone();
                let exclusive = mutable.view_mut();
                assert_eq!(exclusive.dot(force.view()).unwrap(), work);
                assert_eq!(exclusive.dot_accurate(force.view()).unwrap(), work);
                assert_eq!(
                    exclusive.dot_with::<Neumaier, _>(force.view()).unwrap(),
                    work
                );
                assert_eq!(exclusive.norm(), 5.0 * meter);
                assert!(exclusive.is_finite());
                assert!(
                    (exclusive.try_normalized().unwrap().view().norm() - 1.0).abs()
                        < 4.0 * <$precision>::EPSILON
                );
            }

            #[test]
            fn rounded_product_policies_and_recovered_products_are_distinct() {
                let a = DynamicVector::from_vec(vec![$large, 1.0, -$large]);
                let ones = DynamicVector::from_vec(vec![1.0; 3]);
                assert_eq!(a.view().dot(ones.view()).unwrap(), 0.0);
                assert_eq!(a.view().dot_with::<Naive, _>(ones.view()).unwrap(), 0.0);
                assert_eq!(a.view().dot_with::<Kahan, _>(ones.view()).unwrap(), 0.0);
                assert_eq!(a.view().dot_with::<Neumaier, _>(ones.view()).unwrap(), 1.0);
                assert_eq!(
                    a.view().dot_with::<WideNeumaier, _>(ones.view()).unwrap(),
                    1.0
                );
                assert_eq!(a.view().dot_accurate(ones.view()).unwrap(), 1.0);

                let delta = (2.0 as $precision).powi($small_power);
                let a = DynamicVector::from_vec(vec![1.0 + delta, -1.0]);
                let b = DynamicVector::from_vec(vec![1.0 - delta, 1.0]);
                assert_eq!(a.view().dot(b.view()).unwrap(), 0.0);
                assert_eq!(a.view().dot_with::<Neumaier, _>(b.view()).unwrap(), 0.0);
                assert_eq!(a.view().dot_accurate(b.view()).unwrap(), -delta * delta);
                assert_eq!(
                    a.view().dot_accurate(b.view()).unwrap(),
                    a.try_to_fixed::<2>()
                        .unwrap()
                        .dot_accurate(b.try_to_fixed::<2>().unwrap())
                );
            }

            #[test]
            fn strided_dots_and_norms_ignore_padding() {
                let left = [3.0 * meter, <$precision>::NAN * meter, 4.0 * meter];
                let right = [2.0 * newton, <$precision>::INFINITY * newton, -1.0 * newton];
                let a = VectorView::from_strided(&left, 2, 2).unwrap();
                let b = VectorView::from_strided(&right, 2, 2).unwrap();
                assert_eq!(a.dot(b).unwrap(), 2.0 * joule);
                assert_eq!(a.dot_accurate(b).unwrap(), 2.0 * joule);
                assert_eq!(a.dot_with::<Neumaier, _>(b).unwrap(), 2.0 * joule);
                assert_eq!(a.norm(), 5.0 * meter);
                assert!(a.is_finite());
                let unit = a.try_normalized().unwrap();
                assert_eq!(unit[0], 0.6);
                assert_eq!(unit[1], 0.8);
            }

            #[test]
            fn norms_and_normalization_keep_extreme_range_and_failure_rules() {
                for magnitude in [
                    <$precision>::MAX,
                    <$precision>::MIN_POSITIVE,
                    <$precision>::from_bits(1),
                ] {
                    let v = DynamicVector::from_vec(vec![magnitude * meter; 2]);
                    let fixed = v.try_to_fixed::<2>().unwrap();
                    assert_eq!(v.view().norm(), fixed.norm());
                    let direction = v.view().try_normalized().unwrap();
                    assert_eq!(
                        direction.as_slice(),
                        fixed.try_normalized().unwrap().as_array()
                    );
                    assert!(direction.view().is_finite());
                    assert!((direction.view().norm() - 1.0).abs() < 4.0 * <$precision>::EPSILON);
                }

                let empty = DynamicVector::<Length>::zeros(0);
                assert_eq!(empty.view().norm(), Length::ZERO);
                assert!(empty.view().is_finite());
                assert_eq!(empty.view().try_normalized(), Err(NormalizeError::Zero));
                assert_eq!(
                    DynamicVector::<Length>::zeros(3).view().try_normalized(),
                    Err(NormalizeError::Zero)
                );
                for nonfinite in [
                    <$precision>::NAN,
                    <$precision>::INFINITY,
                    <$precision>::NEG_INFINITY,
                ] {
                    let v = DynamicVector::from_vec(vec![nonfinite * meter, Length::ZERO]);
                    assert!(!v.view().is_finite());
                    assert_eq!(v.view().try_normalized(), Err(NormalizeError::NonFinite));
                }
            }

            #[test]
            fn empty_dots_are_positive_zero_and_mismatches_are_errors() {
                let empty = DynamicVector::<Length>::zeros(0);
                let force = DynamicVector::<Force>::zeros(0);
                for result in [
                    empty.view().dot(force.view()).unwrap(),
                    empty.view().dot_accurate(force.view()).unwrap(),
                    empty.view().dot_with::<Neumaier, _>(force.view()).unwrap(),
                ] {
                    assert_eq!(result, Energy::ZERO);
                    assert!(result.in_unit(joule).is_sign_positive());
                }

                let wrong = DynamicVector::<Force>::zeros(1);
                let error = ShapeError::LengthMismatch {
                    expected: 0,
                    actual: 1,
                };
                assert_eq!(empty.view().dot(wrong.view()), Err(error.clone()));
                assert_eq!(empty.view().dot_accurate(wrong.view()), Err(error.clone()));
                assert_eq!(empty.view().dot_with::<Naive, _>(wrong.view()), Err(error));
            }

            #[test]
            fn borrowed_tolerances_reuse_fixed_vector_distance_rules() {
                let a = DynamicVector::from_vec(vec![Length::ZERO; 2]);
                let b = DynamicVector::from_vec(vec![6.0 * millimeter, 8.0 * millimeter]);
                let loose = Tolerance::from_absolute(11.0 * millimeter).unwrap();
                let tight = Tolerance::from_absolute(9.0 * millimeter).unwrap();
                assert_close!(&a, &b, loose);
                assert_close!(a.view(), b.view(), loose);
                assert!(!tight.is_close(&a, &b));
                assert_eq!(
                    tight.scaled_error(&a, &b),
                    tight.scaled_error(
                        a.try_to_fixed::<2>().unwrap(),
                        b.try_to_fixed::<2>().unwrap()
                    )
                );

                let mut a = a;
                let mut b = b;
                assert!(loose.is_close(&a.view_mut(), &b.view_mut()));
            }

            #[test]
            fn matrix_tolerance_uses_frobenius_distance_and_exact_shape() {
                let zero = DynamicMatrix::<Length>::try_zeros(2, 2).unwrap();
                let data = [
                    6.0 * millimeter,
                    <$precision>::NAN * meter,
                    Length::ZERO,
                    8.0 * millimeter,
                    <$precision>::NAN * meter,
                    Length::ZERO,
                ];
                let strided = MatrixView::from_strided(&data, 2, 2, 3, 2).unwrap();
                let tolerance = Tolerance::from_absolute(11.0 * millimeter).unwrap();
                assert_close!(zero.view(), strided, tolerance);
                assert!(strided.is_finite());
                let norm_tolerance = Tolerance::from_relative(4.0 * <$precision>::EPSILON).unwrap();
                assert_close!(strided.frobenius_norm(), 10.0 * millimeter, norm_tolerance);
                assert_close!(
                    strided.transpose().frobenius_norm(),
                    10.0 * millimeter,
                    norm_tolerance
                );

                let mut owned = strided.to_owned();
                assert_eq!(owned.view().frobenius_norm(), strided.frobenius_norm());
                assert!(tolerance.is_close(&zero, &owned));
                assert!(tolerance.is_close(zero.view(), owned.view()));
                let mut zero = zero;
                let exclusive = owned.view_mut();
                assert_eq!(exclusive.frobenius_norm(), strided.frobenius_norm());
                assert!(exclusive.is_finite());
                assert_close!(&zero.view_mut(), &exclusive, tolerance);

                let different = DynamicMatrix::<Length>::try_zeros(1, 4).unwrap();
                assert!(!tolerance.is_close(&zero, &different));
                assert!(tolerance.scaled_error(&zero, &different).is_infinite());
                let empty_a = DynamicMatrix::<Length>::try_zeros(0, 3).unwrap();
                let empty_b = DynamicMatrix::<Length>::try_zeros(3, 0).unwrap();
                assert!(empty_a.view().is_finite());
                assert_eq!(empty_a.view().frobenius_norm(), Length::ZERO);
                assert!(!tolerance.is_close(&empty_a, &empty_b));
                assert!(tolerance.is_close(&empty_a, &empty_a));
            }

            #[test]
            fn tolerance_handles_nonfinite_extremes_and_empty_vectors() {
                let tolerance = Tolerance::<Length>::from_relative(2.0).unwrap();
                let a = DynamicVector::from_vec(vec![<$precision>::MAX * meter; 2]);
                let b = DynamicVector::from_vec(vec![-<$precision>::MAX * meter; 2]);
                assert!(tolerance.is_close(&a, &b));
                assert_eq!(tolerance.scaled_error(&a, &b), 1.0);

                let exact = Tolerance::from_absolute(Length::ZERO).unwrap();
                assert!(exact.is_close(&a, &a));
                assert!(!exact.is_close(&a, &b));
                assert!(exact.scaled_error(&a, &b).is_infinite());
                let empty = DynamicVector::<Length>::zeros(0);
                assert!(exact.is_close(&empty, &empty));
                assert!(!exact.is_close(&a, &empty));

                for x in [<$precision>::NAN, <$precision>::INFINITY] {
                    let v = DynamicVector::from_vec(vec![x * meter]);
                    assert!(!tolerance.is_close(&v, &v));
                    assert!(tolerance.scaled_error(&v, &v).is_infinite());
                }

                let temperatures = DynamicVector::from_vec(vec![celsius.at(20.0)]);
                assert!(temperatures.view().is_finite());
                let temperatures = DynamicMatrix::from_row_major_vec(
                    1,
                    1,
                    vec![celsius.at(<$precision>::INFINITY)],
                )
                .unwrap();
                assert!(!temperatures.view().is_finite());
            }
        }
    };
}

precision_suite!(f32, 1e8, -13);
precision_suite!(f64, 1e16, -27);

#[test]
fn shape_failure_precedes_any_dot_products() {
    use std::cell::Cell;
    use thaum::DotProduct;
    use thaum_arrays::{DynamicVector, VectorView};

    #[derive(Clone, Copy)]
    struct Probe<'a>(&'a Cell<usize>);

    impl DotProduct<Probe<'_>> for f64 {
        type Output = f64;

        fn dot_component(self, rhs: Probe<'_>) -> f64 {
            rhs.0.set(rhs.0.get() + 1);
            self
        }
    }

    use thaum_arrays::QuantityVectorViewExt;
    let calls = Cell::new(0);
    let left = DynamicVector::from(vec![1.0_f64, 2.0]);
    let right = [Probe(&calls)];
    assert!(left.view().dot(VectorView::from_slice(&right)).is_err());
    assert!(
        left.view()
            .dot_with::<thaum::Neumaier, _>(VectorView::from_slice(&right))
            .is_err()
    );
    assert_eq!(calls.get(), 0);
}

#[test]
fn shape_mismatch_assertions_show_both_matrix_shapes() {
    use thaum_arrays::f64::*;

    let a = DynamicMatrix::<Length>::try_zeros(1, 2).unwrap();
    let b = DynamicMatrix::<Length>::try_zeros(2, 1).unwrap();
    let tolerance = Tolerance::from_absolute(Length::ZERO).unwrap();
    let failure = std::panic::catch_unwind(|| {
        thaum::assert_close!(&a, &b, tolerance, "sensor layout");
    })
    .unwrap_err();
    let message = failure.downcast_ref::<String>().unwrap();

    assert!(message.contains("rows: 1, cols: 2"), "{message}");
    assert!(message.contains("rows: 2, cols: 1"), "{message}");
    assert!(
        message.contains("scaled error (must be <= 1): inf"),
        "{message}"
    );
    assert!(message.contains("sensor layout"), "{message}");
}

#[cfg(feature = "model")]
macro_rules! family_suite {
    ($precision:ident) => {
        mod $precision {
            use thaum::QuantityFamily;
            use thaum::family::OrdinaryFamily;
            use thaum::family::$precision::{Perturbations, Values};
            use thaum_arrays::$precision::*;

            fn ordinary<V: OrdinaryFamily<Family = Values>>(_: &V) {}

            #[test]
            fn family_selection_and_constant_lifting_preserve_runtime_shapes() {
                let mut v = DynamicVector::from_vec(vec![2.0 * meter, 3.0 * meter]);
                ordinary(&v);
                ordinary(&v.view());
                let lifted = Values::constant(v.clone());
                assert_eq!(lifted, v);
                assert_eq!(v.view_mut().lift::<Values>(), v);
                let lifted = v.view().lift::<Perturbations>();
                assert_eq!(lifted.len(), 2);
                assert_eq!(lifted[1].value, v[1]);
                assert_eq!(lifted[1].tangent, Length::ZERO);
                let lifted = Perturbations::constant(v.clone());
                assert_eq!(lifted[0].value, v[0]);
                assert_eq!(lifted[0].tangent, Length::ZERO);

                let mut m = DynamicMatrix::from_rows(vec![
                    vec![1.0 * meter, 2.0 * meter, 3.0 * meter],
                    vec![4.0 * meter, 5.0 * meter, 6.0 * meter],
                ])
                .unwrap();
                ordinary(&m);
                ordinary(&m.view());
                ordinary(&m.view_mut());
                ordinary(&m.view_mut().into_row(0).unwrap());
                assert_eq!(Values::constant(m.clone()), m);
                assert_eq!(m.view_mut().lift::<Values>(), m);
                let lifted = m.view().transpose().lift::<Perturbations>();
                assert_eq!(lifted.shape(), (3, 2));
                assert_eq!(lifted[(2, 1)].value, m[(1, 2)]);
                assert_eq!(lifted[(2, 1)].tangent, Length::ZERO);
                let lifted = Perturbations::constant(m);
                assert_eq!(lifted.shape(), (2, 3));
                assert_eq!(lifted[(1, 2)].value, 6.0 * meter);

                for (rows, cols) in [(0, 7), (9, 0)] {
                    let m = DynamicMatrix::<Length>::try_zeros(rows, cols).unwrap();
                    assert_eq!(m.view().lift::<Values>().shape(), (rows, cols));
                    assert_eq!(Values::constant(m).shape(), (rows, cols));
                }
                let v = DynamicVector::<Length>::zeros(0);
                assert!(v.view().lift::<Values>().is_empty());
                assert!(Values::constant(v).is_empty());
            }
        }
    };
}

#[cfg(feature = "model")]
mod families {
    family_suite!(f32);
    family_suite!(f64);
}

#[cfg(feature = "model")]
#[test]
fn family_lifting_can_change_precision_and_consume_noncopy_components() {
    use thaum::QuantityFamily;
    use thaum::family::{FamilyConstant, f64::Values};
    use thaum_arrays::{DynamicMatrix, DynamicVector};

    let vector = DynamicVector::from(vec![1.5_f32 * thaum::f32::meter]);
    let widened: DynamicVector<thaum::f64::Length> = Values::constant(vector);
    assert_eq!(widened[0], 1.5 * thaum::f64::meter);

    struct Token(String);

    impl FamilyConstant<Values> for Token {
        type Output = String;

        fn lift(self) -> String {
            self.0
        }
    }

    let matrix =
        DynamicMatrix::from_row_major_vec(1, 2, vec![Token("left".into()), Token("right".into())])
            .unwrap();
    let lifted = Values::constant(matrix);
    assert_eq!(lifted.shape(), (1, 2));
    assert_eq!(lifted.into_vec(), ["left", "right"]);
}

#[cfg(feature = "serde")]
mod serialization {
    macro_rules! suite {
        ($precision:ident) => {
            mod $precision {
                use thaum_arrays::$precision::*;

                #[test]
                fn quantities_roundtrip_in_configuration_records() {
                    #[derive(Debug, PartialEq, serde::Serialize, serde::Deserialize)]
                    struct Config {
                        offsets: DynamicVector<Length>,
                        stiffness: DynamicMatrix<Stiffness>,
                    }

                    let config: Config = serde_json::from_str(
                        r#"{
                        "offsets": ["20cm", "3m"],
                        "stiffness": {"rows": 1, "cols": 2, "data": ["2N/m", "4N/m"]}
                    }"#,
                    )
                    .unwrap();
                    assert_eq!(config.offsets[0], 20.0 * centimeter);
                    assert_eq!(config.stiffness[(0, 1)], 4.0 * newton / meter);
                    let encoded = serde_json::to_string(&config).unwrap();
                    assert_eq!(serde_json::from_str::<Config>(&encoded).unwrap(), config);
                    let value = serde_json::to_value(&config).unwrap();
                    assert_eq!(value["offsets"][1], "3 m");
                    assert_eq!(value["stiffness"]["rows"], 1);
                    assert_eq!(value["stiffness"]["cols"], 2);
                }

                #[test]
                fn empty_shapes_roundtrip_and_component_validation_is_retained() {
                    for (rows, cols) in [(0, 0), (0, 9), (7, 0), (usize::MAX, 0)] {
                        let matrix = DynamicMatrix::<Length>::try_zeros(rows, cols).unwrap();
                        let encoded = serde_json::to_string(&matrix).unwrap();
                        let decoded: DynamicMatrix<Length> =
                            serde_json::from_str(&encoded).unwrap();
                        assert_eq!(matrix, decoded);
                        assert_eq!(decoded.shape(), (rows, cols));
                    }

                    let empty = DynamicVector::<Length>::zeros(0);
                    assert_eq!(serde_json::to_string(&empty).unwrap(), "[]");
                    assert_eq!(
                        serde_json::from_str::<DynamicVector<Length>>("[]").unwrap(),
                        empty
                    );
                    assert!(serde_json::from_str::<DynamicVector<Length>>(r#"["1s"]"#).is_err());
                    assert!(
                        serde_json::from_str::<DynamicMatrix<Length>>(
                            r#"{"rows":1,"cols":1,"data":[2]}"#
                        )
                        .is_err()
                    );

                    for invalid in [<$precision>::NAN, <$precision>::INFINITY] {
                        let vector = DynamicVector::from_vec(vec![invalid * meter]);
                        let matrix =
                            DynamicMatrix::from_row_major_vec(1, 1, vec![invalid * meter]).unwrap();
                        assert!(serde_json::to_string(&vector).is_err());
                        assert!(serde_json::to_string(&matrix).is_err());
                    }
                }
            }
        };
    }

    suite!(f32);
    suite!(f64);

    #[test]
    fn numeric_and_borrowed_noncopy_components_use_their_own_formats() {
        use thaum_arrays::{DynamicMatrix, DynamicVector};

        let matrix = DynamicMatrix::from_row_major_vec(2, 3, vec![1, 2, 3, 4, 5, 6]).unwrap();
        let json = serde_json::to_string(&matrix).unwrap();
        assert_eq!(json, r#"{"rows":2,"cols":3,"data":[1,2,3,4,5,6]}"#);
        assert_eq!(
            serde_json::from_str::<DynamicMatrix<i32>>(&json).unwrap(),
            matrix
        );
        let vector = DynamicVector::from(vec!["one".to_owned(), "two".to_owned()]);
        let json = serde_json::to_string(&vector).unwrap();
        assert_eq!(
            serde_json::from_str::<DynamicVector<String>>(&json).unwrap(),
            vector
        );

        let json = String::from(r#"{"rows":1,"cols":2,"data":["borrowed","words"]}"#);
        let matrix: DynamicMatrix<&str> = serde_json::from_str(&json).unwrap();
        assert_eq!(matrix.as_buffer(), ["borrowed", "words"]);
    }

    #[test]
    fn malformed_matrix_metadata_and_lengths_are_rejected() {
        use thaum_arrays::DynamicMatrix;

        for json in [
            r#"{"rows":2,"cols":2,"data":[1,2,3]}"#,
            r#"{"rows":0,"cols":2,"data":[1]}"#,
            r#"{"rows":1,"cols":1,"data":[1,2]}"#,
            r#"{"rows":-1,"cols":1,"data":[]}"#,
            r#"{"rows":1.5,"cols":1,"data":[]}"#,
            r#"{"rows":1,"data":[1]}"#,
            r#"{"rows":1,"rows":1,"cols":1,"data":[1]}"#,
            r#"{"rows":1,"cols":1,"data":[1],"extra":0}"#,
            r#"{"rows":1,"cols":1,"data":[[1]]}"#,
        ] {
            assert!(
                serde_json::from_str::<DynamicMatrix<i32>>(json).is_err(),
                "{json}"
            );
        }

        let json = format!(r#"{{"rows":{},"cols":2,"data":[]}}"#, usize::MAX);
        let error = serde_json::from_str::<DynamicMatrix<i32>>(&json)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("dimension product") && error.contains("overflows"),
            "{error}"
        );
    }
}
