//! Integration tests for differentiation.

use thaum::f64 as types;
use thaum::family::QuantityFamily;
use thaum::{DifferentiationError as Error, quantity_space};
use thaum_autodiff::{Trig, linearize, time_derivative};

quantity_space! {
    struct Joints => JointRates {
        radius: types::Length,
        angle: types::Angle,
    }
}

quantity_space! {
    struct Tip => TipRates {
        x: types::Length,
        y: types::Length,
    }
}

quantity_space! {
    struct Reactants => ReactantRates {
        a: types::MolarConcentration,
        b: types::MolarConcentration,
    }
}

quantity_space! {
    struct WithParameter => WithParameterRates {
        k: types::SecondOrderRateConstant,
        a: types::MolarConcentration,
        b: types::MolarConcentration,
    }
}

quantity_space! {
    struct ReactionOutput => ReactionAcceleration {
        rate: types::MolarConcentrationRate,
    }
}

fn robot<Q: QuantityFamily>(joint: Joints<Q>) -> Tip<Q> {
    let (sin, cos) = joint.angle.sin_cos();

    Tip {
        x: joint.radius * cos,
        y: joint.radius * sin,
    }
}

// A value captured by a model remains a typed physical parameter. The family
// decides how to represent that constant, including zero tangent for AD.
fn fixed_reaction<Q: QuantityFamily>(state: Reactants<Q>) -> ReactionOutput<Q> {
    use thaum::f64::*;
    let k = Q::constant(0.1 * liter / mole / second);

    ReactionOutput {
        rate: k * state.a * state.b,
    }
}

fn variable_reaction<Q: QuantityFamily>(state: WithParameter<Q>) -> ReactionOutput<Q> {
    ReactionOutput {
        rate: state.k * state.a * state.b,
    }
}

macro_rules! suite {
    ($precision:ident, $scalar:ty, $tolerance:expr) => {
        mod $precision {
            use super::*;
            use std::cell::Cell;
            use thaum::family::$precision::Values;
            use thaum::$precision::*;

            fn close(actual: $scalar, expected: $scalar) {
                assert!(
                    (actual - expected).abs() <= $tolerance,
                    "{actual} != {expected}"
                );
            }

            #[test]
            fn inferred_family_jacobian_and_direction_agree_with_analytic_derivative() {
                for radius in [0.0, 2.0, 10.0] {
                    for angle in [-170.0, 0.0, 30.0, 90.0] {
                        let state: Joints<Values> = Joints {
                            radius: radius * meter,
                            angle: angle * degree,
                        };
                        let motion = JointRates {
                            radius: 0.1 * meter / second,
                            angle: 20.0 * degree / second,
                        };
                        let calls = Cell::new(0);
                        let local = linearize(
                            |s| {
                                calls.set(calls.get() + 1);
                                robot(s)
                            },
                            state,
                        )
                        .unwrap();
                        assert_eq!(calls.get(), 2);
                        assert_eq!(local.evaluations, 2);
                        calls.set(0);
                        let direct = time_derivative(
                            |s| {
                                calls.set(calls.get() + 1);
                                robot(s)
                            },
                            state,
                            motion,
                        )
                        .unwrap();
                        assert_eq!(calls.get(), 1);
                        let mapped = local.jacobian.apply_rate(motion);

                        let expected_x = motion.radius * state.angle.cos()
                            - (state.radius * state.angle.sin() / radian) * motion.angle;
                        let expected_y = motion.radius * state.angle.sin()
                            + (state.radius * state.angle.cos() / radian) * motion.angle;
                        close(
                            direct.x.in_unit(meter / second),
                            expected_x.in_unit(meter / second),
                        );
                        close(
                            direct.y.in_unit(meter / second),
                            expected_y.in_unit(meter / second),
                        );
                        close(
                            mapped.x.in_unit(meter / second),
                            direct.x.in_unit(meter / second),
                        );
                        close(
                            mapped.y.in_unit(meter / second),
                            direct.y.in_unit(meter / second),
                        );

                        let change = local.jacobian
                            * Joints {
                                radius: motion.radius * (2.0 * second),
                                angle: motion.angle * (2.0 * second),
                            };
                        close(
                            change.x.in_unit(meter),
                            (direct.x * (2.0 * second)).in_unit(meter),
                        );
                        close(
                            change.y.in_unit(meter),
                            (direct.y * (2.0 * second)).in_unit(meter),
                        );
                    }
                }
            }

            #[test]
            fn physical_units_do_not_change_the_derivative() {
                let a: Joints<Values> = Joints {
                    radius: 2.0 * meter,
                    angle: 30.0 * degree,
                };
                let b: Joints<Values> = Joints {
                    radius: 200.0 * centimeter,
                    angle: a.angle.in_unit(radian) * radian,
                };
                let motion = JointRates {
                    radius: 10.0 * centimeter / second,
                    angle: 1200.0 * degree / minute,
                };
                let da = linearize(robot, a).unwrap().jacobian.apply_rate(motion);
                let db = time_derivative(robot, b, motion).unwrap();

                close(da.x.in_unit(meter / second), db.x.in_unit(meter / second));
                close(da.y.in_unit(meter / second), db.y.in_unit(meter / second));
                close(
                    da.x.in_unit(centimeter / second) / 100.0,
                    db.x.in_unit(meter / second),
                );
            }

            #[test]
            fn chemistry_has_one_family_and_typed_output_rates() {
                let state: Reactants<Values> = Reactants {
                    a: 0.1 * mole / liter,
                    b: 0.2 * mole / liter,
                };
                let local = linearize(fixed_reaction, state).unwrap();
                let motion = ReactantRates {
                    a: 0.01 * mole / liter / second,
                    b: -0.005 * mole / liter / second,
                };
                let direct = time_derivative(fixed_reaction, state, motion).unwrap();
                let mapped = local.jacobian.apply_rate(motion);

                close(local.value.rate.in_unit(mole / liter / second), 0.002);
                // This is a concentration rate per second, not a concentration
                // rate accidentally reused for a second derivative.
                close(
                    direct
                        .rate
                        .integrated(2.0 * second)
                        .in_unit(mole / liter / second),
                    0.0003,
                );
                close(
                    mapped
                        .rate
                        .integrated(2.0 * second)
                        .in_unit(mole / liter / second),
                    0.0003,
                );
            }

            #[test]
            fn adding_a_parameter_to_the_input_differentiates_it() {
                let state: WithParameter<Values> = WithParameter {
                    k: 0.1 * liter / mole / second,
                    a: 0.1 * mole / liter,
                    b: 0.2 * mole / liter,
                };
                let local = linearize(variable_reaction, state).unwrap();
                assert_eq!(local.evaluations, 3);
                let result = local.jacobian
                    * WithParameter {
                        k: 0.01 * liter / mole / second,
                        a: MolarConcentration::ZERO,
                        b: MolarConcentration::ZERO,
                    };

                close(result.rate.in_unit(mole / liter / second), 0.0002);
            }

            #[test]
            fn invalid_values_and_impure_models_are_rejected() {
                let state: Joints<Values> = Joints {
                    radius: 2.0 * meter,
                    angle: 0.0 * radian,
                };
                assert!(matches!(
                    linearize(
                        robot,
                        Joints::<Values> {
                            radius: <$scalar>::INFINITY * meter,
                            ..state
                        }
                    ),
                    Err(Error::NonFinite)
                ));
                assert!(matches!(
                    time_derivative(
                        robot,
                        state,
                        JointRates {
                            radius: <$scalar>::NAN * meter / second,
                            angle: 0.0 * radian / second,
                        }
                    ),
                    Err(Error::NonFinite)
                ));

                let calls = Cell::new(0);
                assert!(matches!(
                    linearize(
                        |s| {
                            let mut result = robot(s);
                            calls.set(calls.get() + 1);
                            result.x.value += (calls.get() as $scalar) * meter;
                            result
                        },
                        state
                    ),
                    Err(Error::InconsistentModel)
                ));

                assert!(matches!(
                    linearize(
                        |s| {
                            let mut result = robot(s);
                            result.x.tangent = <$scalar>::INFINITY * meter;
                            result
                        },
                        state
                    ),
                    Err(Error::NonFinite)
                ));
            }
        }
    };
}

suite!(f64, f64, 1e-12);
suite!(f32, f32, 3e-6);
