//! Integration tests for pendulum.

#![cfg(feature = "model")]

use thaum::QuantitySpace;
use thaum::f64::imperial::inch;
use thaum::f64::*;

#[derive(Clone, Copy, QuantitySpace)]
#[quantity_space(rate = Rate)]
struct State {
    angle: Angle,
    angular_velocity: AngularVelocity,
}

fn simulate(width: Time, drive_amplitude: AngularAcceleration) -> State {
    let length: Length = "30in".parse().unwrap();
    let gravity = 9.81 * meter / second / second;
    let damping = 0.15 / second;
    let drive_frequency: AngularFrequency = "1.5rad/s".parse().unwrap();
    let rates = |state: State, time: Time| Rate {
        angle: state.angular_velocity,
        angular_velocity: -(gravity / length) * state.angle.sin() * radian
            - damping * state.angular_velocity
            + drive_amplitude * (drive_frequency * time).sin(),
    };

    let mut state = State {
        angle: 20.0 * degree,
        angular_velocity: AngularVelocity::ZERO,
    };

    for interval in (Time::ZERO..=10.0 * second).intervals(width) {
        let half_dt = interval.width / 2.0;
        let midpoint = state + rates(state, interval.start) * half_dt;
        state += rates(midpoint, interval.start + half_dt) * interval.width;
    }
    state
}

#[test]
fn imperial_input_and_ranges_use_si_internally() {
    for text in ["30in", "30 inch", "30 inches"] {
        let length: Length = text.parse().unwrap();
        assert!((length.in_unit(meter) - 0.762).abs() < 1e-15);
        assert!((length.in_unit(inch) - 30.0).abs() < 1e-13);
        length.ensure_within((4.0..=80.0) * inch).unwrap();
    }
    assert!((3.0 * inch).ensure_within((4.0..=80.0) * inch).is_err());
    let acceleration: Acceleration = "9.81m/s^2".parse().unwrap();
    assert_eq!(acceleration, 9.81 * meter / second / second);
    let angular: AngularAcceleration = "0.4rad/s^2".parse().unwrap();
    assert_eq!(angular, 0.4 * radian / second / second);
    assert!("0.4s^-2".parse::<AngularAcceleration>().is_err());
    assert_eq!(0.15 / second, 0.15 / (1.0 * second));
}

#[test]
fn disabled_drive_allows_damping_to_reduce_mechanical_energy() {
    let initial = State {
        angle: 20.0 * degree,
        angular_velocity: AngularVelocity::ZERO,
    };

    let final_state = simulate(1.0 * millisecond, AngularAcceleration::ZERO);
    // Mechanical energy per unit mass in SI, with the pendulum's lowest point as zero.
    let energy = |state: State| {
        let length: f64 = 0.762;
        let omega = state.angular_velocity.in_unit(radian / second);
        0.5 * length.powi(2) * omega.powi(2) + 9.81 * length * (1.0 - state.angle.cos())
    };
    assert!(energy(final_state) < energy(initial) * 0.3);
}

#[test]
fn driven_midpoint_solution_converges_as_the_step_shrinks() {
    let amplitude = 0.4 * radian / second / second;
    let reference = simulate(0.25 * millisecond, amplitude);
    let error = |state: State| {
        (state.angle - reference.angle)
            .in_unit(radian)
            .hypot((state.angular_velocity - reference.angular_velocity).in_unit(radian / second))
    };

    let coarse = error(simulate(10.0 * millisecond, amplitude));
    let fine = error(simulate(5.0 * millisecond, amplitude));
    assert!(coarse < 0.01);
    assert!(fine < coarse / 3.0);
    let example = simulate(1.0 * millisecond, amplitude);
    assert!((example.angle.in_unit(degree) - (-2.034)).abs() < 0.001);
    assert!((example.angular_velocity.in_unit(degree / second) - 29.318).abs() < 0.001);
}

#[test]
fn f32_supports_the_pendulum_rate_family_and_midpoint_update() {
    use thaum::f32::imperial::inch;
    use thaum::f32::*;
    #[derive(Clone, Copy, QuantitySpace)]
    #[quantity_space(rate = SingleRate)]
    struct SingleState {
        angle: Angle,
        angular_velocity: AngularVelocity,
    }

    let length: Length = "30in".parse().unwrap();
    length.ensure_within((4.0..=80.0) * inch).unwrap();
    let gravity = 9.81 * meter / second / second;
    let damping = 0.15 / second;
    let amplitude = 0.4 * radian / second / second;
    let frequency: AngularFrequency = "1.5rad/s".parse().unwrap();
    let rates = |s: SingleState, time: Time| SingleRate {
        angle: s.angular_velocity,
        angular_velocity: -(gravity / length) * s.angle.sin() * radian
            - damping * s.angular_velocity
            + amplitude * (frequency * time).sin(),
    };

    let mut state = SingleState {
        angle: 20.0 * degree,
        angular_velocity: AngularVelocity::ZERO,
    };

    for interval in (Time::ZERO..=10.0 * second).intervals(1.0 * millisecond) {
        let half_dt = interval.width / 2.0;
        let midpoint = state + rates(state, interval.start) * half_dt;
        state += rates(midpoint, interval.start + half_dt) * interval.width;
    }
    assert!((state.angle.in_unit(degree) - (-2.034)).abs() < 0.01);
    assert!((state.angular_velocity.in_unit(degree / second) - 29.318).abs() < 0.01);
}
