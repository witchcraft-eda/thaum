//! Example demonstrating `spring_equilibrium`.

use std::error::Error;
use thaum::f32::*;
use thaum::family::f32::Perturbations;
use thaum::{QuantityFamily, assert_close, quantity_space};
use thaum_autodiff::linearize;

quantity_space! {
    struct Deflection {
        extension: Length,
    }
}

quantity_space! {
    struct Spring {
        stiffness: Stiffness,
        stiffening_length: Length,
    }
}

impl<Q: QuantityFamily> Spring<Q> {
    fn evaluate(&self, state: Deflection<Q>) -> Q::Force {
        let stretch = state.extension / self.stiffening_length;

        self.stiffness * state.extension * (1.0 + stretch * stretch)
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let spring: Spring = Spring {
        stiffness: 100.0 * newton / meter,
        stiffening_length: 10.0 * centimeter,
    };
    let applied_force = 48.75 * newton;
    let tolerance = Tolerance::new(0.1 * millinewton, 1e-6)?;
    let mut state: Deflection = Deflection {
        extension: Length::ZERO,
    };

    let model = Perturbations::constant(spring);

    for _ in 0..16 {
        let local = linearize(|s| model.evaluate(s), state)?;

        if tolerance.is_close(local.value, applied_force) {
            break;
        }

        let imbalance = applied_force - local.value;

        state += local.jacobian.solve(imbalance)?;
    }

    let force = spring.evaluate(state);

    assert_close!(force, applied_force, tolerance);
    assert_close!(
        state.extension,
        15.0 * centimeter,
        Tolerance::from_absolute(1.0 * micrometer)?,
    );

    println!(
        "Equilibrium extension = {:.3} cm, spring force = {:.4} N (f32)",
        state.extension.in_unit(centimeter),
        force.in_unit(newton),
    );

    Ok(())
}
