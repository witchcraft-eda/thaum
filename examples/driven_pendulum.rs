//! Example demonstrating `driven_pendulum`.

use std::error::Error;
use thaum::f64::imperial::inch;
use thaum::f64::*;
use thaum::prelude::*;

quantity_space! {
    struct State => Rate {
        angle: Angle,
        angular_velocity: AngularVelocity,
    }
}

quantity_space! {
    struct Pendulum {
        length: Length,
        gravity: Acceleration,
        damping: InverseTime,
        drive_amplitude: AngularAcceleration,
        drive_frequency: AngularFrequency,
    }
}

impl<Q: QuantityFamily> Pendulum<Q> {
    fn rates(&self, state: State<Q>, time: Q::Time) -> Rate<Q> {
        let phase = self.drive_frequency * time;

        Rate {
            angle: state.angular_velocity,
            angular_velocity: -(self.gravity / self.length) * state.angle.sin() * radian.erase()
                - self.damping * state.angular_velocity
                + self.drive_amplitude * phase.sin(),
        }
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let length: Length = "30in".parse()?;

    length.ensure_within((4.0..=80.0) * inch)?;

    let pendulum = Pendulum {
        length,
        gravity: 9.81 * meter / second / second,
        damping: 0.15 / second,
        drive_amplitude: 0.4 * radian / second / second,
        drive_frequency: "1.5rad/s".parse()?,
    };

    let mut state = State {
        angle: 20.0 * degree,
        angular_velocity: 0.0 * radian / second,
    };

    for interval in (0.0 * second..=10.0 * second).intervals(1.0 * millisecond) {
        let dt = interval.width;
        let half_dt = dt / 2.0;
        let initial_rate = pendulum.rates(state, interval.start);
        let midpoint = state + initial_rate * half_dt;

        state += pendulum.rates(midpoint, interval.start + half_dt) * dt;
    }

    println!(
        "Final angle = {:.3} deg, angular velocity = {:.3} deg/s",
        state.angle.in_unit(degree),
        state.angular_velocity.in_unit(degree / second),
    );

    Ok(())
}
