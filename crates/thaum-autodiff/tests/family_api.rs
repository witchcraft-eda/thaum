//! Integration tests for family api.

use thaum_autodiff::{
    DifferentiationError, Dual, LinearizationError, PerSecond, SeededSpace, directional_derivative,
    finite_difference, linearize, time_derivative, try_linearize,
};

macro_rules! suite {
    ($precision:ident, $epsilon:expr, $step:expr) => {
        mod $precision {
            use super::*;
            use thaum::family::$precision::Perturbations;
            use thaum::prelude::*;
            use thaum::$precision::*;

            type Distance = Length;

            quantity_space! {
                struct Position => Motion { r: Vector2<Distance> }
            }

            quantity_space! {
                struct Parameters {
                    origin: Position,
                    frequency: Frequency,
                    gain: Number,
                }
            }

            quantity_space! {
                struct State => Rate {
                    position: Position,
                    velocity: Vector2<Velocity>,
                }
            }

            quantity_space! {
                struct Heating => HeatingRate { power: Power, duration: Time }
            }

            fn heating_rate<Q: QuantityFamily>(state: Heating<Q>) -> PerSecond<Q::Power> {
                PerSecond::over(state.power, state.duration)
            }

            fn near(actual: $precision, expected: $precision) {
                assert!(
                    (actual - expected).abs() <= $epsilon * (1.0 + expected.abs()),
                    "{actual} != {expected}"
                );
            }

            fn shifted<Q: QuantityFamily>(p: Parameters, s: Position<Q>) -> Vector2<Q::Length> {
                let p = Q::constant(p);
                s.r * p.gain + p.origin.r
            }

            fn dynamics<Q: QuantityFamily>(state: State<Q>) -> Rate<Q> {
                let frequency: Q::Frequency = Q::constant(2.0 * hertz);
                let acceleration = -state.position.r * (frequency * frequency);

                Rate {
                    position: Motion { r: state.velocity },
                    velocity: acceleration,
                }
            }

            #[test]
            fn imported_precision_aliases_nested_parameters_and_vector_outputs() {
                let state: Position = Position {
                    r: [2.0, 3.0] * meter,
                };
                let parameters = Parameters {
                    origin: Position {
                        r: [1.0, -1.0] * meter,
                    },
                    frequency: 2.0 * hertz,
                    gain: 3.0.into(),
                };
                let seeded: Parameters<Perturbations> = Perturbations::constant(parameters);
                let (values, tangents) = seeded.split();
                assert_eq!(values.into_coordinates(), parameters.into_coordinates());
                assert_eq!(tangents.into_coordinates(), [0.0; 4]);
                assert_eq!(parameters.frequency, 2.0 * hertz);

                let local = linearize(|s| shifted(parameters, s), state).unwrap();
                assert_eq!(local.value, [7.0, 8.0] * meter);
                assert_eq!(local.evaluations, 2);
                let direction = Position {
                    r: [0.2, -0.1] * meter,
                };
                let direct =
                    directional_derivative(|s| shifted(parameters, s), state, direction).unwrap();
                assert_eq!(direct, local.jacobian * direction);
                assert_eq!(direct, direction.r * 3.0);
                let finite = finite_difference(
                    |s| shifted(parameters, s),
                    state,
                    Position {
                        r: [$step, $step] * meter,
                    },
                )
                .unwrap();
                for (a, b) in (finite.jacobian * direction)
                    .into_array()
                    .into_iter()
                    .zip(direct.into_array())
                {
                    near(a.in_unit(meter), b.in_unit(meter));
                }

                let rate = Motion {
                    r: [1.0, -2.0] * meter / second,
                };
                let direct = time_derivative(|s| shifted(parameters, s), state, rate).unwrap();
                assert_eq!(direct, [3.0, -6.0] * meter / second);
                assert_eq!(direct, local.jacobian.apply_rate(rate));

                let manual = linear_map!(|s: Position| Position { r: s.r * 3.0 });
                assert_eq!((manual * direction).r, local.jacobian * direction);
                let _: thaum::SpaceField<Position, Vector2<Length>> = <Position>::r;
            }

            #[test]
            fn generic_rate_outputs_preserve_dynamics_and_higher_rates() {
                let state: State = State {
                    position: Position {
                        r: [2.0, -1.0] * meter,
                    },
                    velocity: [3.0, 4.0] * meter / second,
                };
                let rates = dynamics(state);
                let next = state + (rates * 0.5 + rates / 2.0) * (0.1 * second);
                near(next.position.r[0].in_unit(meter), 2.3);
                near(next.velocity[0].in_unit(meter / second), 2.2);

                let local = linearize(dynamics, state).unwrap();
                assert_eq!(local.evaluations, 4);
                assert_eq!(local.value.into_coordinates(), rates.into_coordinates());
                let second_rate = time_derivative(dynamics, state, rates).unwrap();
                let change = second_rate * (0.5 * second);
                near(change.position.r[0].in_unit(meter / second), -4.0);
                near(change.velocity[0].in_unit(meter / second / second), -6.0);
                let mapped = local.jacobian.apply_rate(rates) * (0.5 * second);
                assert_eq!(mapped.into_coordinates(), change.into_coordinates());
            }

            #[test]
            fn scalar_boundaries_need_no_wrapper_records() {
                let stiffness = 2.0 * newton / meter;
                let local = linearize(|x| x * Dual::constant(stiffness), 3.0 * meter).unwrap();
                assert_eq!(local.value, 6.0 * newton);
                assert_eq!(local.jacobian * (0.25 * meter), 0.5 * newton);
                assert_eq!(local.jacobian.solve(1.0 * newton).unwrap(), 0.5 * meter);
                let change = directional_derivative(|x| x * x, 3.0 * meter, 0.5 * meter).unwrap();
                assert_eq!(change, 3.0 * meter * meter);
                let rate = time_derivative(|x| x * x, 3.0 * meter, 0.5 * meter / second).unwrap();
                assert_eq!(rate * (2.0 * second), 6.0 * meter * meter);
                let finite =
                    finite_difference(|x| x * stiffness, 3.0 * meter, $step * meter).unwrap();
                near((finite.jacobian * (1.0 * meter)).in_unit(newton), 2.0);

                let local = linearize(|x| 1.0 + x * x, Number::from_inner(2.0)).unwrap();
                assert_eq!(local.value, 5.0);
                assert_eq!(local.jacobian * Number::from_inner(0.5), 2.0);
                let raw = linearize(|x| x * x, 2.0 as $precision).unwrap();
                assert_eq!(raw.value, 4.0);
                assert_eq!(raw.jacobian * 0.5, 2.0);
            }

            #[test]
            fn fallback_rates_support_arithmetic_and_whole_records() {
                // The derive uses the same rate registry and scalar storage as the macro.
                #[derive(Clone, Copy, QuantitySpace)]
                #[quantity_space(rate = HeatRate)]
                struct Heat {
                    power: Power,
                    gain: Number,
                }

                let a = PerSecond::over(6.0 * watt, 2.0 * second);
                let b = PerSecond::over(2.0 * watt, 2.0 * second);
                let mut rate = a + b;
                rate -= b;
                rate += a;
                assert_eq!((2.0 * second) * (-rate / 2.0), -6.0 * watt);
                assert_eq!((2.0 * rate) * (0.5 * second), 6.0 * watt);
                let parameters: Parameters = Parameters {
                    origin: Position {
                        r: [2.0, 4.0] * meter,
                    },
                    frequency: 8.0 * hertz,
                    gain: 6.0.into(),
                };
                let rate = PerSecond::over(parameters, 2.0 * second);
                assert_eq!(
                    (rate * (2.0 * second)).into_coordinates(),
                    parameters.into_coordinates()
                );
                let local = linearize(|s: Parameters<Perturbations>| s, parameters).unwrap();
                assert_eq!(
                    (local.jacobian.apply_rate(rate) * (2.0 * second)).into_coordinates(),
                    parameters.into_coordinates()
                );

                let state = Heat {
                    power: 6.0 * watt,
                    gain: 3.0.into(),
                };
                let rate = HeatRate {
                    power: a,
                    gain: 2.0 * hertz,
                };
                let next = state * 2.0 + rate * (1.0 * second);
                assert_eq!(next.power, 15.0 * watt);
                assert_eq!(next.gain, 8.0);
            }

            #[test]
            fn fallback_rates_differentiate_the_duration_in_generic_models() {
                let state: Heating = Heating {
                    power: 6.0 * watt,
                    duration: 2.0 * second,
                };
                let local = linearize(heating_rate, state).unwrap();
                assert_eq!(local.value * (2.0 * second), 6.0 * watt);
                let rates: HeatingRate = HeatingRate {
                    power: local.value,
                    duration: Number::from_inner(1.0),
                };
                assert_eq!((rates * 2.0 * (1.0 * second)).duration, 2.0 * second);
                let direction = Heating {
                    power: 2.0 * watt,
                    duration: 0.5 * second,
                };
                assert_eq!((local.jacobian * direction) * (4.0 * second), 1.0 * watt);
                let recovered = linearize(
                    |s: Heating<Perturbations>| heating_rate(s).integrated(s.duration),
                    state,
                )
                .unwrap();
                assert_eq!(recovered.value, state.power);
                assert_eq!(recovered.jacobian * direction, direction.power);
            }

            #[test]
            fn ordinary_boundary_values_succeed_but_ad_checks_derivatives() {
                let zero = Number::from_inner(0.0);
                let unity = Number::from_inner(1.0);
                assert_eq!(zero.try_abs().unwrap(), zero);
                assert_eq!(zero.try_sqrt().unwrap(), zero);
                assert_eq!(unity.try_min(unity).unwrap(), unity);
                assert_eq!(unity.try_max(unity).unwrap(), unity);
                assert_eq!(unity.try_clamp(zero, unity).unwrap(), unity);
                assert_eq!(zero.try_clamp(unity, unity).unwrap(), unity);
                assert_eq!((0.0 * meter * meter).try_sqrt().unwrap(), Length::ZERO);
                assert!(matches!(
                    try_linearize(|x| x.try_sqrt(), zero),
                    Err(LinearizationError::Model(
                        DifferentiationError::Nondifferentiable
                    ))
                ));
                assert!(matches!(
                    try_linearize(|x| x.try_abs(), zero),
                    Err(LinearizationError::Model(
                        DifferentiationError::Nondifferentiable
                    ))
                ));
            }

            #[test]
            fn constants_collections_lift_into_the_selected_family() {
                let constants = constants::si2019::for_family::<Perturbations>();
                assert_eq!(
                    constants.speed_of_light.value,
                    constants::si2019::speed_of_light
                );
                assert_eq!(constants.speed_of_light.tangent, Velocity::ZERO);
                assert_eq!(constants.planck_constant.tangent, Action::ZERO);
            }
        }
    };
}

suite!(f32, 2e-4, 0.01);
suite!(f64, 1e-10, 1e-4);

#[test]
fn collection_views_use_source_values_without_prior_f32_rounding() {
    let constants = thaum::f32::constants::si2019::for_family::<thaum::family::f64::Values>();
    assert_eq!(
        constants.speed_of_light,
        thaum::f64::constants::si2019::speed_of_light
    );
    assert_ne!(
        constants
            .speed_of_light
            .in_unit(thaum::f64::meter / thaum::f64::second),
        thaum::f32::constants::si2019::speed_of_light
            .in_unit(thaum::f32::meter / thaum::f32::second) as f64
    );
}

#[derive(Debug, PartialEq)]
struct SensorError {
    id: u32,
}

impl std::fmt::Display for SensorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "sensor {} is unavailable", self.id)
    }
}
impl std::error::Error for SensorError {}

#[test]
fn fallible_callbacks_preserve_payloads_and_distinguish_numeric_errors() {
    use std::cell::Cell;
    use std::error::Error;
    use thaum::f64::*;
    use thaum_autodiff::{try_directional_derivative, try_finite_difference, try_time_derivative};

    let calls = Cell::new(0);
    let fail = |_: Dual<Length, Length>| {
        calls.set(calls.get() + 1);
        Err::<Dual<Length, Length>, _>(SensorError { id: 7 })
    };
    let error = match try_linearize(fail, 1.0 * meter) {
        Err(e) => e,
        Ok(_) => panic!("model should fail"),
    };
    assert_eq!(calls.get(), 1);
    assert_eq!(
        error.source().unwrap().downcast_ref::<SensorError>(),
        Some(&SensorError { id: 7 })
    );
    assert_eq!(error, LinearizationError::Model(SensorError { id: 7 }));
    assert_eq!(
        try_directional_derivative(fail, 1.0 * meter, 0.1 * meter).unwrap_err(),
        error
    );
    assert_eq!(
        try_time_derivative(fail, 1.0 * meter, 0.1 * meter / second).unwrap_err(),
        error
    );
    assert!(matches!(
        try_finite_difference(
            |_: Length| Err::<Length, _>(SensorError { id: 9 }),
            1.0 * meter,
            0.1 * meter
        ),
        Err(LinearizationError::Model(SensorError { id: 9 }))
    ));
    let before = calls.get();
    assert!(matches!(
        try_linearize(fail, f64::NAN * meter),
        Err(LinearizationError::Differentiation(
            DifferentiationError::NonFinite
        ))
    ));
    assert_eq!(calls.get(), before);
    assert!(matches!(
        try_finite_difference(Ok::<_, SensorError>, 1.0 * meter, 0.0 * meter),
        Err(LinearizationError::Differentiation(
            DifferentiationError::InvalidStep
        ))
    ));
}
