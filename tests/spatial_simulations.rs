//! Integration tests for spatial simulations.

#![cfg(feature = "linear")]

use thaum::f64::imperial::foot;
use thaum::f64::*;

fn drag(relative: Vector3<Velocity>, density: MassDensity) -> Vector3<Force> {
    let area: Area = "80cm^2".parse().unwrap();
    -relative * relative.norm() * (0.5 * 0.47 * density * area)
}

#[test]
fn drag_opposes_relative_motion_and_vanishes_when_air_or_relative_speed_is_zero() {
    let density: MassDensity = "1.225kg/m^3".parse().unwrap();

    for components in [[3.0, 4.0, 0.0], [-20.0, 5.0, -3.0], [0.0, -15.0, 0.0]] {
        let relative = components * meter / second;
        let force = drag(relative, density);
        assert!((force / force.norm() + relative / relative.norm()).norm() < 1e-14);
        assert!(force.in_unit(newton).dot(relative.in_unit(meter / second)) < 0.0);
        assert_eq!(drag(relative, MassDensity::ZERO), [0.0; 3] * newton);
    }
    assert_eq!(drag([0.0; 3] * meter / second, density), [0.0; 3] * newton);
}

fn projectile(
    density: MassDensity,
    wind: Vector3<Velocity>,
) -> (Vector3<Length>, Vector3<Velocity>) {
    let mass = 0.15 * kilogram;
    let launch_speed: Velocity = "120ft/s".parse().unwrap();
    let elevation = 45.0 * degree;
    let gravity = [0.0, -9.81, 0.0] * meter / second / second;
    let mut position = [0.0, 1.5, 0.0] * meter;
    let mut velocity = [elevation.cos(), elevation.sin(), Number::ZERO] * launch_speed;

    for dt in (Time::ZERO..=20.0 * second).steps(1.0 * millisecond) {
        let relative = velocity - wind;
        velocity += (gravity + drag(relative, density) / mass) * dt;
        let previous_height = position[1];
        position += velocity * dt;
        velocity
            .norm()
            .ensure_between_zero_and(300.0 * meter / second)
            .unwrap();

        if position[1] <= Length::ZERO {
            assert!(previous_height > Length::ZERO);
            // The example stops at the first ground crossing, without interpolation.
            assert!(position[1] >= velocity[1] * dt);
            return (position, velocity);
        }
    }
    panic!("projectile did not land within the simulated duration");
}

#[test]
fn projectile_without_drag_agrees_with_ballistic_range_within_one_step() {
    let (position, _) = projectile(MassDensity::ZERO, [0.0; 3] * meter / second);
    let launch_speed = (120.0 * foot / second).in_unit(meter / second);
    let vx = launch_speed / 2.0_f64.sqrt();
    let vy = vx;
    let flight_time = (vy + (vy * vy + 2.0 * 9.81 * 1.5).sqrt()) / 9.81;
    assert!((position[0].in_unit(meter) - vx * flight_time).abs() < vx * 0.001);
    assert_eq!(position[2], Length::ZERO);
}

#[test]
fn the_windy_projectile_lands_and_drag_reduces_range() {
    let density: MassDensity = "1.225kg/m^3".parse().unwrap();
    let (with_drag, _) = projectile(density, [5.0, 0.0, 0.0] * meter / second);
    let (no_drag, _) = projectile(MassDensity::ZERO, [0.0; 3] * meter / second);
    assert!(with_drag[0] > Length::ZERO && with_drag[0] < no_drag[0]);
    assert_eq!(with_drag[2], Length::ZERO);
}

struct Orbit {
    position: Vector3<Length>,
    max_radius_error: f64,
    max_energy_error: f64,
    max_momentum_error: f64,
}

fn orbit(width: Time) -> Orbit {
    let mu: GravitationalParameter = "3.986e14m^3/s^2".parse().unwrap();
    let initial_radius = 7000.0 * kilometer;
    let circular_speed = (mu / initial_radius).sqrt();
    let mut position = [1.0, 0.0, 0.0] * initial_radius;
    let mut velocity = [0.0, 1.0, 0.0] * circular_speed;
    let acceleration_at = |position: Vector3<Length>| {
        let radius = position.norm();
        -(position / radius) * (mu / (radius * radius))
    };

    let energy = |position: Vector3<Length>, velocity: Vector3<Velocity>| {
        (velocity.dot(velocity) / 2.0 - mu / position.norm())
            .in_unit((meter / second) * (meter / second))
    };

    let momentum = |position: Vector3<Length>, velocity: Vector3<Velocity>| {
        let p = position.in_unit(meter);
        let v = velocity.in_unit(meter / second);
        p[0] * v[1] - p[1] * v[0]
    };

    let initial_energy = energy(position, velocity);
    let initial_momentum = momentum(position, velocity);
    let mut result = Orbit {
        position,
        max_radius_error: 0.0,
        max_energy_error: 0.0,
        max_momentum_error: 0.0,
    };

    for dt in (Time::ZERO..=6000.0 * second).steps(width) {
        let initial_acceleration = acceleration_at(position);
        position += velocity * dt + initial_acceleration * (dt * dt) / 2.0;
        velocity += (initial_acceleration + acceleration_at(position)) * (dt / 2.0);
        result.max_radius_error = result
            .max_radius_error
            .max((position.norm() / initial_radius - 1.0).abs().into_inner());
        result.max_energy_error = result
            .max_energy_error
            .max(((energy(position, velocity) - initial_energy) / initial_energy).abs());
        result.max_momentum_error = result
            .max_momentum_error
            .max((momentum(position, velocity) / initial_momentum - 1.0).abs());
        assert_eq!(position[2], Length::ZERO);
    }
    result.position = position;
    result
}

#[test]
fn satellite_preserves_circular_radius_energy_and_angular_momentum() {
    let result = orbit(1.0 * second);
    assert!(
        result.max_radius_error < 1e-6,
        "radius error: {}",
        result.max_radius_error
    );
    assert!(
        result.max_energy_error < 1e-9,
        "energy error: {}",
        result.max_energy_error
    );
    assert!(
        result.max_momentum_error < 1e-12,
        "momentum error: {}",
        result.max_momentum_error
    );
}

#[test]
fn satellite_verlet_solution_converges_as_the_step_shrinks() {
    let reference = orbit(0.25 * second).position;
    let coarse = (orbit(10.0 * second).position - reference)
        .norm()
        .in_unit(meter);
    let fine = (orbit(5.0 * second).position - reference)
        .norm()
        .in_unit(meter);
    assert!(
        fine < coarse / 3.0,
        "coarse error: {coarse}, fine error: {fine}"
    );
}

#[test]
fn conversions_and_typed_square_root_preserve_units() {
    let density: MassDensity = "1.225kg/m^3".parse().unwrap();
    assert_eq!(density.in_unit(kilogram / cubic_meter), 1.225);
    let line_density = density * (2.0 * meter * meter);
    assert_eq!(line_density.in_unit(kilogram / meter), 2.45);
    let mu: GravitationalParameter = "3.986e14m^3/s^2".parse().unwrap();
    assert_eq!(mu.in_unit(cubic_meter / (second * second)), 3.986e14);

    for text in ["120ft/s", "120 foot/s", "120 feet/s"] {
        let speed: Velocity = text.parse().unwrap();
        assert!((speed.in_unit(meter / second) - 36.576).abs() < 1e-12);
        assert!((speed.in_unit(foot / second) - 120.0).abs() < 1e-12);
    }

    let squared = (3.0 * meter / second) * (3.0 * meter / second);
    assert_eq!(squared.sqrt(), 3.0 * meter / second);
    assert_eq!(VelocitySquared::ZERO.sqrt(), Velocity::ZERO);
    assert!((-squared).sqrt().in_unit(meter / second).is_nan());
    assert!("1kg/m^2".parse::<MassDensity>().is_err());
    assert!("1m^2/s^2".parse::<GravitationalParameter>().is_err());
}

#[test]
fn f32_supports_drag_and_a_complete_orbit() {
    use thaum::f32::imperial::foot;
    use thaum::f32::*;
    let density: MassDensity = "1.225kg/m^3".parse().unwrap();
    let area: Area = "80cm^2".parse().unwrap();
    let speed: Velocity = "120ft/s".parse().unwrap();
    assert!((speed.in_unit(foot / second) - 120.0).abs() < 1e-4);
    let relative = [1.0, 0.0, 0.0] * speed;
    let force = -relative * relative.norm() * (0.5 * 0.47 * density * area);
    assert!(force[0] < Force::ZERO);
    let mu: GravitationalParameter = "3.986e14m^3/s^2".parse().unwrap();
    let initial_radius = 7000.0 * kilometer;
    let mut position = [1.0, 0.0, 0.0] * initial_radius;
    let mut velocity = [0.0, 1.0, 0.0] * (mu / initial_radius).sqrt();
    let acceleration_at = |position: Vector3<Length>| {
        let radius = position.norm();
        -(position / radius) * (mu / (radius * radius))
    };

    for dt in (Time::ZERO..=6000.0 * second).steps(1.0 * second) {
        let initial_acceleration = acceleration_at(position);
        position += velocity * dt + initial_acceleration * (dt * dt) / 2.0;
        velocity += (initial_acceleration + acceleration_at(position)) * (dt / 2.0);
        assert!((position.norm() / initial_radius - 1.0).abs() < 1e-4);
    }
}

#[cfg(feature = "serde")]
#[test]
fn simulation_configuration_roundtrips_quantity_and_vector_strings() {
    #[derive(Debug, PartialEq, serde::Serialize, serde::Deserialize)]
    struct Config {
        density: MassDensity,
        mu: GravitationalParameter,
        wind: Vector3<Velocity>,
    }

    let value: Config = serde_json::from_str(
        r#"{
        "density": "1.225kg/m^3", "mu": "3.986e14m^3/s^2", "wind": ["10ft/s", "0m/s", "0m/s"]
    }"#,
    )
    .unwrap();
    let encoded = serde_json::to_string(&value).unwrap();
    assert_eq!(serde_json::from_str::<Config>(&encoded).unwrap(), value);
}
