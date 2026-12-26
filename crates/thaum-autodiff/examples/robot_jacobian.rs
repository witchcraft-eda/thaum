//! Example demonstrating `robot_jacobian`.

use std::error::Error;
use thaum::f64::*;
use thaum::{QuantityFamily, quantity_space};
use thaum_autodiff::{Trig, linearize};

quantity_space! {
    struct JointState => JointRates {
        radius: Length,
        angle: Angle,
    }
}

quantity_space! {
    struct TipPosition => TipVelocity {
        x: Length,
        y: Length,
    }
}

fn robot<Q: QuantityFamily>(state: JointState<Q>) -> TipPosition<Q> {
    let (sin, cos) = state.angle.sin_cos();

    TipPosition {
        x: state.radius * cos,
        y: state.radius * sin,
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut state: JointState = JointState {
        radius: 1.0 * meter,
        angle: 30.0 * degree,
    };

    for dt in (0.0 * second..=2.0 * second).steps(1.0 * millisecond) {
        state.radius.ensure_within((0.1..=2.0) * meter)?;

        let local = linearize(robot, state)?;
        let desired_velocity = TipVelocity {
            x: 2.0 * centimeter / second,
            y: 0.0 * meter / second,
        };

        state += local.jacobian.rate_map().solve(desired_velocity)? * dt;
    }

    let tip = robot(state);

    println!(
        "Final tip = [{:.4}, {:.4}] m, angle = {:.3} deg",
        tip.x.in_unit(meter),
        tip.y.in_unit(meter),
        state.angle.in_unit(degree),
    );

    Ok(())
}
