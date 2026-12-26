//! Example demonstrating `projectile_in_wind`.

use std::error::Error;
use thaum::f64::imperial::foot;
use thaum::f64::*;

fn main() -> Result<(), Box<dyn Error>> {
    let mass = 0.15 * kilogram;
    let air_density: MassDensity = "1.225kg/m^3".parse()?;
    let area: Area = "80cm^2".parse()?;
    let drag_coefficient = 0.47;
    let launch_speed: Velocity = "120ft/s".parse()?;
    let elevation = 45.0 * degree;
    let gravity = [0.0, -9.81, 0.0] * meter / second / second;
    let wind_velocity = [5.0, 0.0, 0.0] * meter / second;

    let mut position = [0.0, 1.5, 0.0] * meter;
    let mut velocity = [elevation.cos(), elevation.sin(), Number::ZERO] * launch_speed;

    for dt in (0.0 * second..=20.0 * second).steps(1.0 * millisecond) {
        let relative_velocity = velocity - wind_velocity;

        let drag = -relative_velocity
            * relative_velocity.norm()
            * (0.5 * drag_coefficient * air_density * area);

        velocity += (gravity + drag / mass) * dt;
        position += velocity * dt;

        velocity
            .norm()
            .ensure_between_zero_and(300.0 * meter / second)?;

        if position[1] <= 0.0 * meter {
            break;
        }
    }

    println!(
        "Final position = [{:.2}, {:.2}, {:.2}] m; x = {:.2} ft",
        position[0].in_unit(meter),
        position[1].in_unit(meter),
        position[2].in_unit(meter),
        position[0].in_unit(foot),
    );

    Ok(())
}
