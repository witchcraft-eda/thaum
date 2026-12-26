//! Integration tests for linear maps.

#![cfg(feature = "model")]

use thaum::f64::*;
use thaum::{LinearMap, QuantitySpace, SolveError, linear_map};

#[derive(Clone, Copy, Debug, PartialEq, QuantitySpace)]
#[quantity_space(rate = CircuitRate)]
struct CircuitState {
    charge: Charge,
    current: Current,
}

fn circuit() -> LinearMap<CircuitState, CircuitRate> {
    let resistance = 2.0 * ohm;
    let inductance = 10.0 * millihenry;
    let capacitance = 100.0 * microfarad;
    linear_map!(|state: CircuitState| CircuitRate {
        charge: state.current,
        current: -(state.charge / capacitance + resistance * state.current) / inductance,
    })
}

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-11 * expected.abs().max(1.0),
        "{actual} != {expected}"
    );
}

#[test]
fn equations_named_coefficients_and_builder_produce_the_same_map() {
    let resistance = 2.0 * ohm;
    let inductance = 10.0 * millihenry;
    let capacitance = 100.0 * microfarad;
    let named = linear_map! {
        CircuitState => CircuitRate {
            charge: { current: 1.0 },
            current: {
                charge: -1.0 / (inductance * capacitance),
                current: -resistance / inductance,
            },
        }
    };

    let builder = LinearMap::<CircuitState, CircuitRate>::builder()
        .coefficient(CircuitRate::charge, CircuitState::current, 1.0)
        .coefficient(
            CircuitRate::current,
            CircuitState::charge,
            -1.0 / (inductance * capacitance),
        )
        .coefficient(
            CircuitRate::current,
            CircuitState::current,
            -resistance / inductance,
        )
        .build();
    let state = CircuitState {
        charge: 0.0002 * coulomb,
        current: 0.3 * ampere,
    };

    let expected = circuit() * state;

    for map in [named, builder] {
        let actual = map * state;
        close(
            actual.charge.in_unit(ampere),
            expected.charge.in_unit(ampere),
        );
        close(
            actual.current.in_unit(ampere / second),
            expected.current.in_unit(ampere / second),
        );
    }

    let rate = expected * 0.5 + expected / 2.0;
    let mut advanced = state;
    advanced += rate * (1.0 * millisecond);
    close(advanced.charge.in_unit(coulomb), 0.0005);
    close(advanced.current.in_unit(ampere), 0.04);
    let restored = advanced - rate * (1.0 * millisecond);
    close(
        restored.charge.in_unit(coulomb),
        state.charge.in_unit(coulomb),
    );
    close(
        restored.current.in_unit(ampere),
        state.current.in_unit(ampere),
    );
}

#[test]
fn omitted_coefficients_are_zero() {
    let map = linear_map! { CircuitState => CircuitRate { charge: { current: 1.0 } } };
    let output = map
        * CircuitState {
            charge: 1.0 * coulomb,
            current: 2.0 * ampere,
        };
    assert_eq!(output.charge, 2.0 * ampere);
    assert_eq!(output.current, CurrentRate::ZERO);
}

fn simulate_circuit(
    dt: Time,
    source_voltage: Voltage,
    mut state: CircuitState,
    duration: Time,
) -> CircuitState {
    let dynamics = circuit();
    let input = CircuitRate {
        charge: Current::ZERO,
        current: source_voltage / (10.0 * millihenry),
    };

    for dt in (Time::ZERO..=duration).steps(dt) {
        let initial_rate = dynamics * state + input;
        let midpoint = state + initial_rate * (dt / 2.0);
        state += (dynamics * midpoint + input) * dt;
    }
    state
}

#[test]
fn driven_circuit_converges_to_analytic_step_response() {
    let zero = CircuitState {
        charge: Charge::ZERO,
        current: Current::ZERO,
    };

    let duration = 2.0 * millisecond;
    let coarse = simulate_circuit(10.0 * microsecond, 3.0 * volt, zero, duration);
    let fine = simulate_circuit(1.0 * microsecond, 3.0 * volt, zero, duration);
    let t = duration.in_unit(second);
    let alpha = 100.0;
    let omega = (1_000_000.0_f64 - alpha * alpha).sqrt();
    let voltage =
        3.0 * (1.0 - (-alpha * t).exp() * ((omega * t).cos() + alpha / omega * (omega * t).sin()));
    let current = 3.0 / (0.01 * omega) * (-alpha * t).exp() * (omega * t).sin();
    let capacitance = 100.0 * microfarad;
    let coarse_error = ((coarse.charge / capacitance).in_unit(volt) - voltage).abs();
    let fine_error = ((fine.charge / capacitance).in_unit(volt) - voltage).abs();
    assert!(coarse_error < 0.001);
    assert!(fine_error < coarse_error / 20.0);
    assert!((fine.current.in_unit(ampere) - current).abs() < 1e-6);
}

#[test]
fn unforced_resistive_circuit_dissipates_stored_energy() {
    let state = CircuitState {
        charge: 0.0003 * coulomb,
        current: Current::ZERO,
    };

    let energy = |s: CircuitState| {
        let capacitance = 100.0 * microfarad;
        let inductance = 10.0 * millihenry;
        let voltage = s.charge / capacitance;
        0.5 * capacitance * voltage * voltage + 0.5 * inductance * s.current * s.current
    };

    let final_state =
        simulate_circuit(10.0 * microsecond, Voltage::ZERO, state, 50.0 * millisecond);
    assert!(energy(final_state) < energy(state) * 0.001);
}

#[derive(Clone, Copy, QuantitySpace)]
#[quantity_space(rate = JointRates)]
struct JointState {
    radius: Length,
    angle: Angle,
}

#[derive(QuantitySpace)]
struct TipVelocity {
    x: Velocity,
    y: Velocity,
}

fn jacobian(state: JointState) -> LinearMap<JointRates, TipVelocity> {
    linear_map! {
        JointRates => TipVelocity {
            x: { radius: state.angle.cos(), angle: -state.radius * state.angle.sin() / radian },
            y: { radius: state.angle.sin(), angle: state.radius * state.angle.cos() / radian },
        }
    }
}

#[test]
fn mixed_quantity_jacobian_solve_reproduces_requested_velocity() {
    let mut state = JointState {
        radius: 1.0 * meter,
        angle: 30.0 * degree,
    };

    let map = jacobian(state);
    let rates = map
        .solve(TipVelocity {
            x: 2.0 * centimeter / second,
            y: Velocity::ZERO,
        })
        .unwrap();
    close(
        rates.radius.in_unit(meter / second),
        0.02 * (std::f64::consts::PI / 6.0).cos(),
    );
    close(rates.angle.in_unit(radian / second), -0.01);
    let actual = map * rates;
    close(actual.x.in_unit(meter / second), 0.02);
    close(actual.y.in_unit(meter / second), 0.0);
    state.radius = 2.0 * meter;
    // The existing map owns its captured coefficients; rebuilding uses the new radius.
    close((map * rates).x.in_unit(meter / second), 0.02);
    assert!(
        ((jacobian(state) * rates).x - actual.x)
            .in_unit(meter / second)
            .abs()
            > 0.001
    );
}

#[test]
fn robot_follows_a_horizontal_cartesian_path() {
    let mut state = JointState {
        radius: 1.0 * meter,
        angle: 30.0 * degree,
    };

    let initial_x = state.radius * state.angle.cos();
    let initial_y = state.radius * state.angle.sin();

    for dt in (Time::ZERO..=2.0 * second).steps(1.0 * millisecond) {
        state.radius.ensure_within((0.1..=2.0) * meter).unwrap();
        let desired = TipVelocity {
            x: 2.0 * centimeter / second,
            y: Velocity::ZERO,
        };
        state += jacobian(state).solve(desired).unwrap() * dt;
    }
    assert!(
        (state.radius * state.angle.cos() - initial_x - 0.04 * meter)
            .in_unit(meter)
            .abs()
            < 1e-6
    );
    assert!(
        (state.radius * state.angle.sin() - initial_y)
            .in_unit(meter)
            .abs()
            < 1e-6
    );
}

#[test]
fn jacobian_detects_zero_radius_and_handles_small_nonzero_radius() {
    let velocity = || TipVelocity {
        x: 2.0 * centimeter / second,
        y: Velocity::ZERO,
    };

    let singular = jacobian(JointState {
        radius: Length::ZERO,
        angle: 30.0 * degree,
    });
    assert!(matches!(
        singular.solve(velocity()),
        Err(SolveError::Singular)
    ));
    let small = jacobian(JointState {
        radius: 1e-20 * meter,
        angle: 30.0 * degree,
    });
    let rates = small.solve(velocity()).unwrap();
    close((small * rates).x.in_unit(meter / second), 0.02);
    close((small * rates).y.in_unit(meter / second), 0.0);
}

#[derive(Clone, Copy, QuantitySpace)]
struct Triple {
    x: f64,
    y: f64,
    z: f64,
}

#[derive(QuantitySpace)]
struct Single {
    x: f64,
}

#[test]
fn square_solver_pivots_and_maps_compose() {
    let map = linear_map! { Triple => Triple {
        x: { y: 2.0, z: 1.0 }, y: { x: 1.0, y: 1.0 }, z: { x: 2.0, z: 1.0 }
    } };
    let solved = map
        .solve(Triple {
            x: 7.0,
            y: 3.0,
            z: 5.0,
        })
        .unwrap();
    close(solved.x, 1.0);
    close(solved.y, 2.0);
    close(solved.z, 3.0);
    let a = linear_map! { Triple => Single { x: { x: 2.0, y: 1.0 } } };
    let b = linear_map! { Single => Triple { x: { x: 3.0 }, y: { x: 4.0 }, z: { x: 5.0 } } };
    close(
        (a.compose(b) * Single { x: 2.0 }).x,
        (a * (b * Single { x: 2.0 })).x,
    );
    assert!(matches!(
        a.solve(Single { x: 1.0 }),
        Err(SolveError::NonSquare)
    ));
    let singular = linear_map! { Triple => Triple { x: { x: 1.0 }, y: { x: 2.0 }, z: { z: 1.0 } } };
    assert!(matches!(singular.solve(solved), Err(SolveError::Singular)));

    for value in [f64::NAN, f64::INFINITY] {
        let nonfinite = linear_map! { Single => Single { x: { x: value } } };
        assert!(matches!(
            nonfinite.solve(Single { x: 1.0 }),
            Err(SolveError::NonFinite)
        ));
        let finite = linear_map! { Single => Single { x: { x: 1.0 } } };
        assert!(matches!(
            finite.solve(Single { x: value }),
            Err(SolveError::NonFinite)
        ));
    }
}

#[test]
fn equation_extraction_distributes_terms_and_captures_each_parameter_once() {
    let calls = std::cell::Cell::new(0);
    let coefficient = || {
        calls.set(calls.get() + 1);
        2.0
    };

    let map = linear_map!(|state: Triple| Triple {
        x: coefficient() * (state.x + state.y) - state.x,
        y: state.y,
        z: state.z / 4.0,
    });
    assert_eq!(calls.get(), 1);
    let result = map
        * Triple {
            x: 3.0,
            y: 5.0,
            z: 8.0,
        };
    close(result.x, 13.0);
    close(result.y, 5.0);
    close(result.z, 2.0);
    assert_eq!(calls.get(), 1);
}

#[test]
fn electrical_and_angle_parsing_match_unit_constants() {
    assert_eq!("10mH".parse::<Inductance>().unwrap(), 10.0 * millihenry);
    assert_eq!("100µF".parse::<Capacitance>().unwrap(), 100.0 * microfarad);
    assert_eq!("2Ω".parse::<Resistance>().unwrap(), 2.0 * ohm);
    close(
        "30deg".parse::<Angle>().unwrap().in_unit(radian),
        std::f64::consts::PI / 6.0,
    );
    close((90.0 * degree).sin().into_inner(), 1.0);
    assert!("1rad".parse::<InverseTime>().is_err());
    assert!("1s^-1".parse::<AngularVelocity>().is_err());
    let length: Length = "4cm".parse().unwrap();
    close(length.in_unit(centimeter), 4.0);
}

#[test]
fn f32_generated_rates_equations_and_solves_share_the_api() {
    use thaum::f32::*;
    #[derive(Clone, Copy, QuantitySpace)]
    #[quantity_space(rate = Rate)]
    struct State {
        radius: Length,
        angle: Angle,
    }

    let state = State {
        radius: 1.0 * meter,
        angle: 30.0 * degree,
    };

    let map = linear_map!(|s: Rate| Rate {
        radius: 2.0 * s.radius,
        angle: -s.angle
    });
    let desired = Rate {
        radius: 0.02 * meter / second,
        angle: 0.01 * radian / second,
    };

    let rate = map.solve(desired).unwrap();
    let advanced = state + (rate * 0.5 + rate / 2.0) * (1.0 * second);
    assert!((advanced.radius.in_unit(meter) - 1.01).abs() < 1e-6);
    assert!((advanced.angle.in_unit(radian) - (std::f32::consts::PI / 6.0 - 0.01)).abs() < 1e-6);
}

#[test]
fn linear_maps_share_checked_rhs_rescaling() {
    #[derive(QuantitySpace)]
    struct Pair {
        x: f64,
        y: f64,
    }

    let map = linear_map! { Pair => Pair {
        x: { x: 1e200, y: 1e-100 }, y: { x: 1e200, y: -1e-100 }
    } };
    let solved = map
        .solve(Pair {
            x: 1e-200,
            y: -1e-200,
        })
        .unwrap();
    assert_eq!(solved.x, 0.0);
    assert!((solved.y / 1e-100 - 1.0).abs() < 1e-14);
}

#[derive(Clone, Copy, QuantitySpace)]
struct Displacements {
    x: Length,
    y: Length,
}

#[derive(Clone, Copy, QuantitySpace)]
struct Forces {
    x: Force,
    y: Force,
}

#[test]
fn map_factorizations_reuse_coefficients_and_keep_input_output_types() {
    let k = 20.0 * newton / meter;
    let map =
        linear_map! { Displacements => Forces { x: { x: 2.0*k, y: -k }, y: { x: -k, y: 2.0*k } } };
    let factorization = map.factorize().unwrap();

    for value in [1.0, 2.0, -3.0] {
        let x = Displacements {
            x: value * centimeter,
            y: 2.0 * value * centimeter,
        };

        let result = factorization.solve(map * x).unwrap();
        assert!((result.x - x.x).abs() < 1e-14 * meter);
        assert!((result.y - x.y).abs() < 1e-14 * meter);
    }
}
