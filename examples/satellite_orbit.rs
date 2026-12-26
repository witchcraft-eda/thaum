//! Example demonstrating `satellite_orbit`.

use std::error::Error;
use thaum::f64::*;

fn main() -> Result<(), Box<dyn Error>> {
    let mu = constants::wgs84::gravitational_parameter;
    let initial_radius = 7000.0 * kilometer;
    let circular_speed = (mu / initial_radius).sqrt();

    let mut position = [1.0, 0.0, 0.0] * initial_radius;
    let mut velocity = [0.0, 1.0, 0.0] * circular_speed;

    let acceleration_at = |position: Vector3<Length>| {
        let radius = position.norm();

        -(position / radius) * (mu / (radius * radius))
    };

    for dt in (0.0 * second..=6000.0 * second).steps(1.0 * second) {
        let initial_acceleration = acceleration_at(position);

        position += velocity * dt + initial_acceleration * (dt * dt) / 2.0;
        velocity += (initial_acceleration + acceleration_at(position)) * (dt / 2.0);
    }

    println!(
        "Final radius = {:.3} km, speed = {:.3} km/s",
        position.norm().in_unit(kilometer),
        velocity.norm().in_unit(kilometer / second),
    );

    Ok(())
}
