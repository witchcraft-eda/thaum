//! Example demonstrating `coupled_springs`.

use thaum::f64::*;

fn main() {
    let mass = 0.5 * kilogram;
    let spring_constant = 20.0 * newton / meter;
    let stiffness = [[2.0, -1.0], [-1.0, 2.0]] * spring_constant;
    let damping = Matrix2::identity() * (0.2 * newton * second / meter);

    let mut displacement = [2.0, 0.0] * centimeter;
    let mut velocity = [0.0, 0.0] * meter / second;

    for dt in (0.0 * second..=10.0 * second).steps(1.0 * millisecond) {
        velocity -= (stiffness * displacement + damping * velocity) / mass * dt;
        displacement += velocity * dt;
    }

    let potential = 0.5 * displacement.dot(stiffness * displacement);
    let kinetic = 0.5 * mass * velocity.dot(velocity);

    println!(
        "Final displacement = [{:.3}, {:.3}] cm, energy = {:.6} J",
        displacement[0].in_unit(centimeter),
        displacement[1].in_unit(centimeter),
        (potential + kinetic).in_unit(joule),
    );
}
