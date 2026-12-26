//! Example demonstrating `radar_tracking`.

use std::error::Error;
use thaum::f64::*;
use thaum::prelude::*;
use thaum_autodiff::{DifferentiationError, try_time_derivative};

quantity_space! {
    struct Position => Motion {
        position: Vector2<Length>,
    }
}

fn observe<Q: QuantityFamily>(target: Position<Q>) -> Result<Q::Length, DifferentiationError> {
    let [x, y] = target.position.into_array();

    (x * x + y * y).try_sqrt()
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut position: Position = Position {
        position: [3.0, 4.0] * kilometer,
    };

    let motion = Motion {
        position: [50.0, -20.0] * meter / second,
    };

    for dt in (0.0 * second..=30.0 * second).steps(0.1 * second) {
        position += motion * dt;
    }

    let reading = observe(position)?;
    let rate = try_time_derivative(observe, position, motion)?;

    println!(
        "Final radar range = {:.3} km, range rate = {:.3} m/s",
        reading.in_unit(kilometer),
        rate.in_unit(meter / second),
    );

    Ok(())
}
