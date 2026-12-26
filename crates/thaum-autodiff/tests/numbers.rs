//! Integration tests for numbers.

use thaum::f64 as types;
use thaum::{DifferentiationError, QuantityFamily, quantity_space};
use thaum_autodiff::{CheckedBranch, Dual, RealFunctions, Trig, linearize};

quantity_space! { struct Input => InputRate { stretch: types::Number } }
quantity_space! { struct Position => Motion { x: types::Length } }
quantity_space! { struct AngleState => AngularRate { angle: types::Angle } }

fn polynomial<Q: QuantityFamily>(s: Input<Q>) -> Input<Q> {
    Input {
        stretch: 1.0 + s.stretch * s.stretch,
    }
}

fn rational<Q: QuantityFamily>(s: Input<Q>) -> Input<Q> {
    Input {
        stretch: (1.0 + s.stretch * s.stretch) / (2.0 - s.stretch),
    }
}

fn coefficient_arithmetic<Q: QuantityFamily>(s: Input<Q>, coefficient: f64) -> Input<Q> {
    Input {
        stretch: coefficient + s.stretch * 2.0 - 4.0 / s.stretch,
    }
}

fn scaled<Q: QuantityFamily>(s: Input<Q>) -> Position<Q> {
    Position {
        x: s.stretch * Q::constant(2.0 * thaum::f64::meter),
    }
}

fn ratio<Q: QuantityFamily>(s: Position<Q>) -> Input<Q> {
    let stretch = s.x / Q::constant(10.0 * thaum::f64::centimeter);
    Input {
        stretch: 1.0 + stretch * stretch,
    }
}

fn sine<Q: QuantityFamily>(s: AngleState<Q>) -> Input<Q> {
    Input {
        stretch: 1.0 + s.angle.sin(),
    }
}

fn checked<Q: QuantityFamily>(s: Input<Q>) -> Result<Input<Q>, DifferentiationError> {
    Ok(Input {
        stretch: s.stretch.try_abs()?.try_ln()?.try_exp()?,
    })
}

macro_rules! suite {
    ($precision:ident, $scalar:ty, $tolerance:expr) => {
        mod $precision {
            use super::*;
            use thaum::family::$precision::Values;
            use thaum::$precision::*;

            fn close(actual: impl Into<$scalar>, expected: $scalar) {
                let actual = actual.into();
                assert!(
                    (actual - expected).abs() <= $tolerance,
                    "{actual} != {expected}"
                );
            }

            #[test]
            fn ordinary_ratios_and_trigonometry_return_numbers() {
                let stretch: Number = (15.0 * centimeter) / (10.0 * centimeter);
                close(1.0 + stretch * stretch, 3.25);
                close((1.0 + stretch).abs(), 2.5);
                close((stretch - 0.1).abs(), 1.4);
                let count: Number = (2.0 * hertz) * (3.0 * second);
                assert_eq!(count, 6.0);
                close((30.0 * degree).sin(), 0.5);
                assert_eq!((count * (2.0 * meter)).in_unit(meter), 12.0);
                assert_eq!((count / (2.0 * second)).in_unit(hertz), 3.0);
            }

            #[test]
            fn generic_literals_work_for_values_and_derivatives() {
                let state: Input<Values> = Input {
                    stretch: 1.5.into(),
                };
                assert_eq!(polynomial(state).stretch, 3.25);
                let local = linearize(polynomial, state).unwrap();
                assert_eq!(local.value.stretch, 3.25);
                assert_eq!(
                    (local.jacobian
                        * Input {
                            stretch: 1.0.into()
                        })
                    .stretch,
                    3.0
                );
                let local = linearize(rational, state).unwrap();
                assert_eq!(local.value.stretch, 6.5);
                assert_eq!(
                    (local.jacobian
                        * Input {
                            stretch: 1.0.into()
                        })
                    .stretch,
                    19.0
                );
                let local = linearize(|s| coefficient_arithmetic(s, 0.75), state).unwrap();
                close(local.value.stretch, 0.75 + 3.0 - 4.0 / 1.5);
                close(
                    (local.jacobian
                        * Input {
                            stretch: 1.0.into(),
                        })
                    .stretch,
                    2.0 + 4.0 / 2.25,
                );
            }

            #[test]
            fn numbers_preserve_derivatives_when_crossing_quantity_boundaries() {
                let state: Position<Values> = Position {
                    x: 15.0 * centimeter,
                };
                let local = linearize(ratio, state).unwrap();
                close(local.value.stretch, 3.25);
                close(
                    (local.jacobian
                        * Position {
                            x: 1.0 * centimeter,
                        })
                    .stretch,
                    0.3,
                );
                let local = linearize(
                    scaled,
                    Input::<Values> {
                        stretch: 1.5.into(),
                    },
                )
                .unwrap();
                assert_eq!(local.value.x, 3.0 * meter);
                assert_eq!(
                    (local.jacobian
                        * Input {
                            stretch: 1.0.into()
                        })
                    .x,
                    2.0 * meter
                );
                let local = linearize(
                    sine,
                    AngleState::<Values> {
                        angle: 0.0 * radian,
                    },
                )
                .unwrap();
                assert_eq!(local.value.stretch, 1.0);
                assert_eq!(
                    (local.jacobian
                        * AngleState {
                            angle: 1.0 * radian
                        })
                    .stretch,
                    1.0
                );
                let local = thaum_autodiff::try_linearize(
                    checked,
                    Input::<Values> {
                        stretch: (-2.0).into(),
                    },
                )
                .unwrap();
                close(local.value.stretch, 2.0);
                close(
                    (local.jacobian
                        * Input {
                            stretch: 1.0.into(),
                        })
                    .stretch,
                    -1.0,
                );
            }

            #[test]
            fn extracting_a_differentiated_number_keeps_the_tangent() {
                let numerator = Dual::new(6.0 * meter, 2.0 * meter / second);
                let denominator = Dual::new(3.0 * meter, 0.5 * meter / second);
                let result = (1.0 + numerator / denominator).into_inner();
                close(result.value, 3.0);
                close(result.tangent.in_unit(hertz), 1.0 / 3.0);
            }

            #[test]
            fn manual_maps_accept_numeric_coefficients_for_number_fields() {
                type State = Input<Values>;
                let named = thaum::linear_map! {
                    State => State { stretch: { stretch: 2.0 } }
                };
                let equations = thaum::linear_map!(|s: State| State {
                    stretch: 2.0 * s.stretch
                });
                let input: State = Input {
                    stretch: 1.5.into(),
                };
                assert_eq!((named * input).stretch, 3.0);
                assert_eq!((equations * input).stretch, 3.0);
                assert_eq!(named.solve(named * input).unwrap().stretch, input.stretch);
            }

            #[test]
            fn explicit_number_constants_remain_fixed() {
                use thaum::family::$precision::Perturbations;
                let ordinary = Number::from(2.5 as $scalar);
                let differentiated = Perturbations::constant(ordinary).into_inner();
                assert_eq!(differentiated.value, 2.5 as $scalar);
                assert_eq!(differentiated.tangent, 0.0 as $scalar);
                let source: f32 = 0.25;
                assert_eq!(Values::constant(source).into_inner(), 0.25 as $scalar);
            }

            #[test]
            fn transparent_numbers_keep_the_backing_storage() {
                assert_eq!(
                    std::mem::size_of::<Number>(),
                    std::mem::size_of::<$scalar>()
                );
                assert_eq!(
                    std::mem::align_of::<Number>(),
                    std::mem::align_of::<$scalar>()
                );
            }
        }
    };
}
suite!(f32, f32, 2e-5);
suite!(f64, f64, 1e-12);

#[test]
fn coefficients_round_before_arithmetic_in_the_selected_precision() {
    let coefficient = 16_777_217.0_f64;
    let single = thaum::Number::from(-16_777_216.0_f32);
    let double = thaum::Number::from(-16_777_216.0_f64);
    assert_eq!((coefficient + single).into_inner(), 0.0_f32);
    assert_eq!((coefficient + double).into_inner(), 1.0_f64);

    let local = linearize(
        |s| coefficient_arithmetic(s, coefficient),
        Input::<thaum::family::f32::Values> {
            stretch: 2.0.into(),
        },
    )
    .unwrap();
    assert_eq!(
        (local.jacobian
            * Input {
                stretch: 1.0.into()
            })
        .stretch,
        3.0
    );
}

#[test]
fn overflowing_coefficients_are_rejected_at_checked_model_boundaries() {
    let result = linearize(
        |s| coefficient_arithmetic(s, f64::MAX),
        Input::<thaum::family::f32::Values> {
            stretch: 2.0.into(),
        },
    );
    assert!(matches!(result, Err(DifferentiationError::NonFinite)));
}
