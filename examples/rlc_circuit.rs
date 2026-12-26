//! Example demonstrating `rlc_circuit`.

use std::error::Error;
use thaum::f64::*;
use thaum::{linear_map, quantity_space};

quantity_space! {
    struct CircuitState => CircuitRate {
        charge: Charge,
        current: Current,
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let resistance = 2.0 * ohm;
    let inductance = 10.0 * millihenry;
    let capacitance = 100.0 * microfarad;
    let source_voltage = 3.0 * volt;

    let dynamics = linear_map!(|state: CircuitState| CircuitRate {
        charge: state.current,
        current: -(state.charge / capacitance + resistance * state.current) / inductance,
    });

    let input = CircuitRate {
        charge: 0.0 * ampere,
        current: source_voltage / inductance,
    };

    let mut state = CircuitState {
        charge: 0.0 * coulomb,
        current: 0.0 * ampere,
    };

    for dt in (0.0 * second..=100.0 * millisecond).steps(10.0 * microsecond) {
        let initial_rate = dynamics * state + input;
        let midpoint = state + initial_rate * (dt / 2.0);

        state += (dynamics * midpoint + input) * dt;
    }

    println!(
        "Final capacitor voltage = {:.4}, current = {:.2}",
        (state.charge / capacitance).display_si(),
        state.current.display_si(),
    );

    Ok(())
}
