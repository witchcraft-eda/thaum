//! Example demonstrating `rigid_body_rotation`.

use std::error::Error;
use thaum_geometry::f64::*;

struct Body;
impl Frame for Body {}
struct World;
impl Frame for World {}

fn main() -> Result<(), Box<dyn Error>> {
    let inertia = Matrix3::diagonal([2.0, 3.0, 4.0]) * (1.0 * kilogram * meter * meter);
    let inertia_solver = inertia.factorize()?;

    let motor_force = 2.0 * newton;
    let lever_arm = 10.0 * centimeter;
    let motor_torque: Torque = (motor_force * lever_arm).into();
    let applied_torque = Body::vector([0.0, 0.0, 1.0] * motor_torque);

    let mut angular_velocity = Body::vector([0.2, 0.3, 2.0] * radian / second);

    let mut orientation = FrameRotation::<Body, World>::new(Rotation3::identity());

    for dt in (0.0 * second..=10.0 * second).steps(0.1 * millisecond) {
        let gyroscopic_torque =
            angular_velocity.cross(Body::vector(inertia * angular_velocity.into_unframed()));

        orientation = orientation.integrate_body(angular_velocity, dt)?;
        angular_velocity += Body::vector(
            inertia_solver.solve((applied_torque - gyroscopic_torque).into_unframed())?,
        ) * dt;
    }

    let energy =
        0.5 * angular_velocity.dot(Body::vector(inertia * angular_velocity.into_unframed()));

    let world_axis = orientation * Body::vector(Vector3::new(0.0, 0.0, 1.0));

    println!(
        "Final omega = [{:.3}, {:.3}, {:.3}] rad/s, energy = {:.4} J; body z in world = [{:.3}, {:.3}, {:.3}]",
        angular_velocity[0].in_unit(radian / second),
        angular_velocity[1].in_unit(radian / second),
        angular_velocity[2].in_unit(radian / second),
        energy.in_unit(joule),
        world_axis[0],
        world_axis[1],
        world_axis[2],
    );

    Ok(())
}
