//! Example demonstrating `ac_rlc_circuit`.

use std::f64::consts::TAU;
use thaum::f64::*;

fn main() {
    let rate = 50.0 * TAU * hertz;
    let reactance = 100.0 * rate * millihenry - 1.0 / (100.0 * rate * microfarad);
    let voltage = Complex::from_real(230.0 * volt);
    let current = voltage / Complex::new(10.0 * ohm, reactance);
    let power = voltage * current.conj();

    println!(
        "Current = {:.3} A RMS, phase = {:.3} deg; real power = {:.3} W, reactive power = {:.3} var",
        current.magnitude().in_unit(ampere),
        current.phase().in_unit(degree),
        power.re.in_unit(watt),
        power.im.in_unit(watt)
    );
}
