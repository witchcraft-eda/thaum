//! Integration tests for matrix simulations.

#![cfg(feature = "linear")]

use thaum::f64::*;

fn springs(dt: Time) -> (Vector2<Length>, Energy) {
    let mass = 0.5 * kilogram;
    let stiffness = [[2.0, -1.0], [-1.0, 2.0]] * (20.0 * newton / meter);
    let damping = Matrix2::identity() * (0.2 * newton * second / meter);
    let mut displacement = [2.0, 0.0] * centimeter;
    let mut velocity = [0.0, 0.0] * meter / second;

    for dt in (Time::ZERO..=10.0 * second).steps(dt) {
        velocity -= (stiffness * displacement + damping * velocity) / mass * dt;
        displacement += velocity * dt;
    }

    let energy =
        0.5 * displacement.dot(stiffness * displacement) + 0.5 * mass * velocity.dot(velocity);
    (displacement, energy)
}

#[test]
fn damped_springs_converge_to_the_analytic_normal_mode_solution() {
    let t = 10.0;
    let alpha: f64 = 0.2; // damping / (2 * mass), in s^-1
    let mode = |omega_squared: f64| {
        let omega = (omega_squared - alpha * alpha).sqrt();
        0.01 * (-alpha * t).exp() * ((omega * t).cos() + alpha / omega * (omega * t).sin())
    };

    let symmetric = mode(40.0);
    let antisymmetric = mode(120.0);
    let exact = [symmetric + antisymmetric, symmetric - antisymmetric] * meter;
    let (coarse, energy) = springs(1.0 * millisecond);
    let (fine, _) = springs(0.5 * millisecond);
    let coarse_error = (coarse - exact).norm().in_unit(meter);
    let fine_error = (fine - exact).norm().in_unit(meter);
    assert!(coarse_error < 3e-5, "coarse error: {coarse_error}");
    assert!(
        fine_error < coarse_error / 1.7,
        "coarse error: {coarse_error}, fine error: {fine_error}"
    );
    let initial_energy = 0.008 * joule;
    assert!(energy > Energy::ZERO && energy < initial_energy * 0.03);
}

fn rotate(
    initial: Vector3<AngularVelocity>,
    applied: Vector3<Torque>,
    width: Time,
    duration: Time,
) -> (Vector3<AngularVelocity>, f64, f64) {
    let inertia = Matrix3::diagonal([2.0, 3.0, 4.0]) * (1.0 * kilogram * meter * meter);
    let solver = inertia.factorize().unwrap();
    let energy =
        |omega: Vector3<AngularVelocity>| (0.5 * omega.dot(inertia * omega)).in_unit(joule);
    let initial_energy = energy(initial);
    let initial_momentum = (inertia * initial).norm();
    let mut omega = initial;
    let mut max_energy_error = 0.0_f64;
    let mut max_momentum_error = 0.0_f64;

    for dt in (Time::ZERO..=duration).steps(width) {
        let gyroscopic = omega.cross(inertia * omega);
        omega += solver.solve(applied - gyroscopic).unwrap() * dt;
        max_energy_error = max_energy_error.max((energy(omega) / initial_energy - 1.0).abs());
        max_momentum_error = max_momentum_error.max(
            ((inertia * omega).norm() / initial_momentum - 1.0)
                .abs()
                .into_inner(),
        );
    }
    (omega, max_energy_error, max_momentum_error)
}

#[test]
fn principal_axis_rotation_has_zero_gyroscopic_torque_and_known_acceleration() {
    let inertia = Matrix3::diagonal([2.0, 3.0, 4.0]) * (1.0 * kilogram * meter * meter);
    let initial = [0.0, 0.0, 2.0] * radian / second;
    assert_eq!(
        initial.cross(inertia * initial),
        [0.0, 0.0, 0.0] * Torque::ZERO
    );
    let (unchanged, _, _) = rotate(
        initial,
        [0.0; 3] * Torque::ZERO,
        1.0 * millisecond,
        10.0 * second,
    );
    assert_eq!(unchanged, initial);
    let torque: Torque = ((2.0 * newton) * (10.0 * centimeter)).into();
    let (accelerated, _, _) = rotate(
        initial,
        [0.0, 0.0, 1.0] * torque,
        1.0 * millisecond,
        10.0 * second,
    );
    assert_eq!(accelerated[0], AngularVelocity::ZERO);
    assert_eq!(accelerated[1], AngularVelocity::ZERO);
    assert!((accelerated[2].in_unit(radian / second) - 2.5).abs() < 1e-9);
}

#[test]
fn torque_free_rotation_approximately_preserves_energy_and_momentum_and_converges() {
    let initial = [0.2, 0.3, 2.0] * radian / second;
    let applied = [0.0; 3] * Torque::ZERO;
    let (_, coarse_energy, coarse_momentum) =
        rotate(initial, applied, 0.1 * millisecond, 2.0 * second);
    let (_, fine_energy, fine_momentum) =
        rotate(initial, applied, 0.05 * millisecond, 2.0 * second);
    assert!(coarse_energy < 1e-3 && coarse_momentum < 1e-3);
    assert!(fine_energy < coarse_energy / 1.7);
    assert!(fine_momentum < coarse_momentum / 1.7);
}
