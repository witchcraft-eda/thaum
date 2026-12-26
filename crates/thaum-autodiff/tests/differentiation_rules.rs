//! Integration tests for differentiation rules.

use thaum::f64 as types;
use thaum::{DifferentiationError as Error, QuantityFamily, quantity_space};
use thaum_autodiff::{AbsoluteTemperature, CheckedBranch, Dual, RealFunctions, SquareRoot, Trig};

quantity_space! {
    struct Input => InputRate { x: types::Number }
}
quantity_space! {
    struct Point => Motion { radius: types::Length, angle: types::Angle }
}
quantity_space! {
    struct Tip => TipRate { x: types::Length, y: types::Length }
}
quantity_space! {
    struct Heat => HeatRate { rise: types::TemperatureDifference }
}
quantity_space! {
    struct HeatLoss => HeatLossRate { power: types::Power }
}
quantity_space! {
    struct Circuit => CircuitRate { current: types::Current, resistance: types::Resistance }
}
quantity_space! {
    struct CircuitOutput => CircuitOutputRate { voltage: types::Voltage, power: types::Power }
}

fn robot<Q: QuantityFamily>(s: Point<Q>) -> Tip<Q> {
    let (sin, cos) = s.angle.sin_cos();
    Tip {
        x: s.radius * cos,
        y: s.radius * sin,
    }
}
fn circuit<Q: QuantityFamily>(s: Circuit<Q>) -> CircuitOutput<Q> {
    let voltage = s.current * s.resistance;
    CircuitOutput {
        voltage,
        power: voltage * s.current,
    }
}
fn thermal<Q: QuantityFamily>(s: Heat<Q>) -> HeatLoss<Q> {
    use thaum::f64::*;
    let ambient = Q::constant(celsius.at(20.0));
    let hot = ambient + s.rise;
    let conductance = Q::constant(4.0 * watt / delta_kelvin);
    HeatLoss {
        power: conductance * (hot - ambient),
    }
}
fn elementary<Q: QuantityFamily>(s: Input<Q>) -> Result<Input<Q>, Error> {
    Ok(Input {
        x: s.x.try_ln()?.try_exp()?.try_sqrt()?,
    })
}

macro_rules! suite {
    ($precision:ident, $scalar:ty, $epsilon:expr, $step:expr) => {
        mod $precision {
            use super::*;
            use thaum::family::$precision::Values;
            use thaum::$precision::*;
            use thaum::{Coordinate, SpaceTolerance, linear_map};
            use thaum_autodiff::{
                finite_difference, linearize, time_derivative, try_linearize, try_time_derivative,
            };
            type Joint = Point<Values>;
            type End = Tip<Values>;

            fn near(a: $scalar, b: $scalar) {
                assert!((a - b).abs() <= $epsilon * (1.0 + b.abs()), "{a} != {b}");
            }

            #[test]
            fn maps_solve_factorize_compose_and_integrate() {
                let s: Joint = Point {
                    radius: 2.0 * meter,
                    angle: 30.0 * degree,
                };
                let j = linearize(robot, s).unwrap().jacobian;
                // Independent handwritten physical map remains the oracle.
                let manual = linear_map! { Joint => End {
                    x: { radius: s.angle.cos(), angle: -s.radius * s.angle.sin() / radian },
                    y: { radius: s.angle.sin(), angle: s.radius * s.angle.cos() / radian },
                }};
                let d = Point {
                    radius: 0.03 * meter,
                    angle: 0.02 * radian,
                };
                let tolerance = SpaceTolerance::new(
                    Tip {
                        x: $epsilon * meter,
                        y: $epsilon * meter,
                    },
                    $epsilon,
                )
                .unwrap();
                assert!(tolerance.is_close(j * d, manual * d));
                assert!(tolerance.is_close(j.apply_accurate(d), manual * d));
                let inverse = j.factorize().unwrap();
                let recovered = inverse.solve(j * d).unwrap();
                near(recovered.radius.in_unit(meter), d.radius.in_unit(meter));
                near(recovered.angle.in_unit(radian), d.angle.in_unit(radian));
                let rates = Motion {
                    radius: 0.1 * meter / second,
                    angle: 0.2 * radian / second,
                };
                let map = j.rate_map();
                let solved = map.factorize().unwrap().solve(j.apply_rate(rates)).unwrap();
                near(
                    solved.angle.in_unit(radian / second),
                    rates.angle.in_unit(radian / second),
                );
                let next = s + solved * (0.5 * second);
                near(next.radius.in_unit(meter), 2.05);
                let identity = linear_map! { End => End { x: {x:1.0}, y: {y:1.0} } };
                assert!(tolerance.is_close(identity.compose(j) * d, manual * d));
                assert!(matches!(
                    linearize(
                        robot,
                        Point::<Values> {
                            radius: 0.0 * meter,
                            angle: 0.0 * radian
                        }
                    )
                    .unwrap()
                    .jacobian
                    .factorize(),
                    Err(thaum::SolveError::Singular)
                ));
            }

            #[test]
            fn finite_differences_converge_and_agree_in_a_typed_budget() {
                let state: Joint = Point {
                    radius: 2.0 * meter,
                    angle: 30.0 * degree,
                };
                let d = Point {
                    radius: 0.1 * meter,
                    angle: 0.2 * radian,
                };
                let exact = linearize(robot, state).unwrap().jacobian * d;
                let coarse = finite_difference(
                    robot,
                    state,
                    Point {
                        radius: 0.1 * meter,
                        angle: 0.2 * radian,
                    },
                )
                .unwrap();
                let calls = std::cell::Cell::new(0);
                let fine = finite_difference(
                    |s| {
                        calls.set(calls.get() + 1);
                        robot(s)
                    },
                    state,
                    Point {
                        radius: $step * meter,
                        angle: $step * radian,
                    },
                )
                .unwrap();
                assert_eq!(calls.get(), 5);
                assert_eq!(fine.evaluations, calls.get());
                let error = |result: End| {
                    (result.x - exact.x).in_unit(meter).abs()
                        + (result.y - exact.y).in_unit(meter).abs()
                };
                assert!(error(fine.jacobian * d) < error(coarse.jacobian * d));
                let budget = SpaceTolerance::new(
                    Tip {
                        x: $epsilon * 10.0 * meter,
                        y: $epsilon * 10.0 * meter,
                    },
                    $epsilon * 10.0,
                )
                .unwrap();
                assert!(budget.is_close(fine.jacobian * d, exact));
                let rate = Motion {
                    radius: 0.1 * meter / second,
                    angle: 0.2 * radian / second,
                };
                let direct = time_derivative(robot, state, rate).unwrap();
                let mapped = linearize(robot, state).unwrap().jacobian.apply_rate(rate);
                let rate_budget = SpaceTolerance::new(
                    TipRate {
                        x: $epsilon * meter / second,
                        y: $epsilon * meter / second,
                    },
                    $epsilon,
                )
                .unwrap();
                assert!(rate_budget.is_close(mapped, direct));
            }

            #[test]
            fn duals_preserve_distinct_value_and_time_rate_kinds() {
                let radius = Dual::new(2.0 * meter, 0.1 * meter / second);
                let angle = Dual::new(30.0 * degree, 20.0 * degree / second);
                let (sin, cos) = angle.sin_cos();
                let x = radius * cos;
                let y = radius * sin;

                let expected_x = radius.tangent * angle.value.cos()
                    - (radius.value * angle.value.sin() / radian) * angle.tangent;
                let expected_y = radius.tangent * angle.value.sin()
                    + (radius.value * angle.value.cos() / radian) * angle.tangent;

                let _: Length = x.value;
                let _: Velocity = x.tangent;
                near(
                    x.value.in_unit(meter),
                    (2.0 * angle.value.cos()).into_inner(),
                );
                near(
                    y.value.in_unit(meter),
                    (2.0 * angle.value.sin()).into_inner(),
                );
                near(
                    x.tangent.in_unit(meter / second),
                    expected_x.in_unit(meter / second),
                );
                near(
                    y.tangent.in_unit(meter / second),
                    expected_y.in_unit(meter / second),
                );
            }

            #[test]
            fn finite_differences_do_not_certify_smoothness_at_a_kink() {
                let local = finite_difference(
                    |s: Joint| Tip::<Values> {
                        x: s.radius.abs(),
                        y: Length::ZERO,
                    },
                    Point {
                        radius: Length::ZERO,
                        angle: Angle::ZERO,
                    },
                    Point {
                        radius: $step * meter,
                        angle: $step * radian,
                    },
                )
                .unwrap();

                // A finite symmetric quotient at a kink does not prove that
                // a derivative exists. Checked AD's abs rule rejects zero.
                let response = local.jacobian
                    * Point {
                        radius: 1.0 * meter,
                        angle: Angle::ZERO,
                    };
                assert_eq!(response.x, Length::ZERO);
                assert_eq!(
                    Dual::new(Length::ZERO, 1.0 * meter).try_abs(),
                    Err(Error::Nondifferentiable),
                );
            }

            #[test]
            fn thermal_tangents_are_independent_of_the_chosen_origin() {
                for origin in [
                    Temperature::ABSOLUTE_ZERO,
                    celsius.at(0.0),
                    celsius.at(25.0),
                ] {
                    let temperature = Dual::constant(origin)
                        + Dual::new(celsius.at(30.0) - origin, 2.0 * delta_kelvin);
                    let ambient = Dual::constant(celsius.at(20.0));
                    let conductance = Dual::constant(10.0 * watt / delta_kelvin);
                    let loss = conductance * (temperature - ambient);

                    near(loss.value.in_unit(watt), 100.0);
                    near(loss.tangent.in_unit(watt), 20.0);
                }
            }

            #[test]
            fn expanded_family_and_affine_origin_are_physical() {
                let state: Circuit<Values> = Circuit {
                    current: 2.0 * ampere,
                    resistance: 3.0 * ohm,
                };
                let output = linearize(circuit, state).unwrap();
                let d = output.jacobian
                    * Circuit {
                        current: 0.1 * ampere,
                        resistance: 0.2 * ohm,
                    };
                near(d.voltage.in_unit(volt), 0.7);
                near(d.power.in_unit(watt), 2.0);
                let thermal_state: Heat<Values> = Heat {
                    rise: 30.0 * delta_kelvin,
                };
                let local = linearize(thermal, thermal_state).unwrap();
                near(local.value.power.in_unit(watt), 120.0);
                near(
                    (local.jacobian
                        * Heat {
                            rise: 2.0 * delta_celsius,
                        })
                    .power
                    .in_unit(watt),
                    8.0,
                );
                let t = Dual::new(celsius.at(20.0), 2.0 * delta_kelvin);
                let k = Dual::new(
                    kelvin.at(celsius.at(20.0).in_unit(kelvin)),
                    2.0 * delta_kelvin,
                );
                near(
                    t.fourth_power().tangent.into_si(),
                    k.fourth_power().tangent.into_si(),
                );
                let scaled = t * Dual::new(2.0, 3.0);
                let _: TemperatureDifference = scaled.tangent;
                near(
                    scaled.tangent.into_si(),
                    4.0 + 3.0 * t.value.in_unit(kelvin),
                );
                let capacity = Dual::new(5.0 * joule / delta_kelvin, 0.2 * joule / delta_kelvin);
                near(
                    (capacity * t).tangent.in_unit(joule),
                    10.0 + 0.2 * t.value.in_unit(kelvin),
                );
            }

            #[test]
            fn elementary_rules_and_domains_use_selected_precision() {
                let local = try_linearize(elementary, Input::<Values> { x: 4.0.into() }).unwrap();
                near(local.value.x.into_inner(), 2.0);
                near(
                    (local.jacobian * Input { x: 1.0.into() }).x.into_inner(),
                    0.25,
                );
                let direct = try_time_derivative(
                    elementary,
                    Input::<Values> { x: 4.0.into() },
                    InputRate { x: 2.0 / second },
                )
                .unwrap();
                near(direct.x.in_unit(hertz), 0.5);
                assert!(matches!(
                    try_linearize(elementary, Input::<Values> { x: 0.0.into() }),
                    Err(thaum_autodiff::LinearizationError::Model(
                        Error::OutsideDomain
                    ))
                ));
                let zero = Dual::<$scalar, $scalar>::new(0.0 as $scalar, 0.0);
                assert_eq!(zero.try_abs(), Err(Error::Nondifferentiable));
                assert_eq!(zero.try_sqrt(), Err(Error::Nondifferentiable));
                assert_eq!(
                    Dual::<$scalar, $scalar>::new(-1.0 as $scalar, 1.0).try_sqrt(),
                    Err(Error::OutsideDomain)
                );
                assert_eq!(
                    Dual::<$scalar, $scalar>::new(1.0 as $scalar, 1.0).try_min(Dual::new(1.0, 2.0)),
                    Err(Error::Nondifferentiable)
                );
                let x = Dual::<$scalar, $scalar>::new(0.5 as $scalar, 2.0);
                let lo = Dual::new(1.0, 3.0);
                let hi = Dual::new(2.0, 4.0);
                assert_eq!(x.try_clamp(lo, hi).unwrap().tangent, 3.0);
                assert_eq!(lo.try_clamp(lo, hi), Err(Error::Nondifferentiable));
                assert_eq!(x.try_clamp(hi, lo), Err(Error::OutsideDomain));
                assert_eq!(
                    Dual::<$scalar, $scalar>::new(<$scalar>::NAN, 0.0).try_abs(),
                    Err(Error::NonFinite)
                );
                near(
                    Dual::<$scalar, $scalar>::new(-3.0 as $scalar, 2.0)
                        .try_abs()
                        .unwrap()
                        .tangent,
                    -2.0,
                );
                let area = Dual::new(4.0 * meter * meter, 8.0 * meter * meter)
                    .try_sqrt()
                    .unwrap();
                near(area.tangent.in_unit(meter), 2.0);
                let quotient =
                    Dual::new(6.0 * meter, 2.0 * meter) / Dual::new(3.0 * second, 0.5 * second);
                near(quotient.tangent.in_unit(meter / second), 1.0 / 3.0);
                let fused = Dual::new(2.0 * meter, 3.0 * meter)
                    .mul_add(Dual::new(4.0, 5.0), Dual::new(6.0 * meter, 7.0 * meter));
                near(fused.value.in_unit(meter), 14.0);
                near(fused.tangent.in_unit(meter), 29.0);
            }

            #[test]
            fn square_root_retains_representable_extreme_derivatives() {
                for tangent in [<$scalar>::MAX, -<$scalar>::MAX, <$scalar>::from_bits(1)] {
                    let result = Dual::new(0.25 as $scalar, tangent).try_sqrt().unwrap();
                    assert_eq!(result.value, 0.5);
                    assert_eq!(result.tangent, tangent);
                }
                let area = Dual::new(0.25 * meter * meter, <$scalar>::MAX * meter * meter);
                assert_eq!(
                    area.try_sqrt().unwrap().tangent.in_unit(meter),
                    <$scalar>::MAX
                );
            }

            #[test]
            fn invalid_steps_callbacks_and_nonfinite_derivatives_fail() {
                use std::cell::Cell;
                let calls = Cell::new(0);
                let identity = |s: Input<Values>| {
                    calls.set(calls.get() + 1);
                    s
                };
                for h in [0.0, -1.0, <$scalar>::NAN, <$scalar>::INFINITY] {
                    assert!(matches!(
                        finite_difference(identity, Input { x: 1.0.into() }, Input { x: h.into() }),
                        Err(Error::InvalidStep)
                    ));
                }
                assert!(matches!(
                    finite_difference(
                        identity,
                        Input { x: 1.0.into() },
                        Input {
                            x: <$scalar>::MIN_POSITIVE.into()
                        }
                    ),
                    Err(Error::UnresolvedStep)
                ));
                assert_eq!(calls.get(), 0);
                let result = thaum_autodiff::try_finite_difference(
                    |_: Input<Values>| Err::<Input<Values>, _>(Error::OutsideDomain),
                    Input { x: 1.0.into() },
                    Input { x: 0.1.into() },
                );
                assert!(matches!(
                    result,
                    Err(thaum_autodiff::LinearizationError::Model(
                        Error::OutsideDomain
                    ))
                ));
                let result = thaum_autodiff::try_time_derivative(
                    |_: Input<thaum::family::$precision::Perturbations>| {
                        Err::<Input<thaum::family::$precision::Perturbations>, _>(
                            Error::OutsideDomain,
                        )
                    },
                    Input::<Values> { x: 1.0.into() },
                    InputRate { x: 1.0 / second },
                );
                assert!(matches!(
                    result,
                    Err(thaum_autodiff::LinearizationError::Model(
                        Error::OutsideDomain
                    ))
                ));
                let result = linearize(
                    |s: Input<thaum::family::$precision::Perturbations>| Input::<
                        thaum::family::$precision::Perturbations,
                    > {
                        x: s.x / s.x,
                    },
                    Input::<Values> { x: 0.0.into() },
                );
                assert!(matches!(result, Err(Error::NonFinite)));
            }
        }
    };
}
suite!(f64, f64, 1e-9, 1e-5);
suite!(f32, f32, 2e-5, 1e-3);

fn rounding_probe<Q: QuantityFamily>(s: Input<Q>) -> Input<Q> {
    let offset = 16_777_216.0;
    Input {
        x: (s.x + offset) - offset,
    }
}

#[test]
fn working_precision_is_selected_without_hidden_promotion() {
    let single = thaum_autodiff::linearize(
        rounding_probe,
        Input::<thaum::family::f32::Values> { x: 1.0.into() },
    )
    .unwrap();
    let double = thaum_autodiff::linearize(
        rounding_probe,
        Input::<thaum::family::f64::Values> { x: 1.0.into() },
    )
    .unwrap();
    assert_eq!(single.value.x, 0.0);
    assert_eq!(double.value.x, 1.0);
    assert_eq!((single.jacobian * Input { x: 1.0.into() }).x, 1.0);
    assert_eq!((double.jacobian * Input { x: 1.0.into() }).x, 1.0);
}

#[test]
fn missing_named_rate_retains_its_quantity_and_duration() {
    use thaum::f64::*;
    use thaum_autodiff::PerSecond;
    let change = 6.0 * watt;
    let rate = PerSecond::over(change, 2.0 * second);
    assert_eq!(rate.integrated(0.5 * second), 1.5 * watt);
}

macro_rules! thermal_quotient {
    ($precision:ident, $tolerance:expr) => {{
        use thaum::$precision::*;
        use thaum::{QuantityFamily, quantity_space};
        use thaum_autodiff::{Dual, directional_derivative};

        quantity_space! { struct ThermalInput { energy: Energy, change: TemperatureDifference } }
        fn capacity<Q: QuantityFamily>(state: ThermalInput<Q>) -> Q::HeatCapacity {
            state.energy / (Q::constant(kelvin.at(300.0)) + state.change)
        }
        let state: ThermalInput = ThermalInput {
            energy: 600.0 * joule,
            change: TemperatureDifference::ZERO,
        };
        let direction = ThermalInput {
            energy: 9.0 * joule,
            change: 3.0 * delta_kelvin,
        };
        assert!((capacity(state).in_unit(joule / delta_kelvin) - 2.0).abs() < $tolerance);
        let derivative = directional_derivative(capacity, state, direction).unwrap();
        assert!((derivative.in_unit(joule / delta_kelvin) - 0.01).abs() < $tolerance);

        let numerator = Dual::new(600.0 * joule, 9.0 * joule);
        let kelvin_result = numerator / Dual::new(kelvin.at(300.0), 3.0 * delta_kelvin);
        let celsius_result = numerator / Dual::new(celsius.at(26.85), 3.0 * delta_celsius);
        assert!(
            (kelvin_result.value - celsius_result.value)
                .in_unit(joule / delta_kelvin)
                .abs()
                < $tolerance
        );
        assert!(
            (kelvin_result.tangent - celsius_result.tangent)
                .in_unit(joule / delta_kelvin)
                .abs()
                < $tolerance
        );
    }};
}

#[test]
fn thermodynamic_quotients_preserve_family_and_temperature_tangents() {
    thermal_quotient!(f32, 1e-6);
    thermal_quotient!(f64, 1e-12);
}
