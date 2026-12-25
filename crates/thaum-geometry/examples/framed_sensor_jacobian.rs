//! AD maps mount rates to the world velocity of a point fixed in the body.
//! The point uses ordinary constants.
use thaum::{QuantityFamily, StateSpace, assert_close, quantity_space};
use thaum_autodiff::try_linearize_state;
use thaum_geometry::f64::*;

struct Body;
impl Frame for Body {}

struct World;
impl Frame for World {}

quantity_space! {
    struct Mount => MountRate {
        translation: Vector3<Length, World>,
        yaw: Angle,
    }
}

fn sensor_return<Q: QuantityFamily>(
    mount: Mount<Q>,
) -> Result<Point3<World, Q>, thaum::RotationError> {
    let rotation = FrameRotation::<Body, World, Q>::from_rotation_z(mount.yaw)?;
    let body_to_world = RigidTransform3::from_parts(rotation, mount.translation);
    let measured_return = Body::point([2.0, 0.0, 0.0] * meter);

    body_to_world.try_transform_point(measured_return)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mount: Mount = Mount {
        translation: World::vector([1.0, 2.0, 3.0] * meter),
        yaw: 90.0 * degree,
    };

    let rates = MountRate {
        translation: World::vector([0.3, -0.2, 0.1] * meter / second),
        yaw: 0.4 * radian / second,
    };

    let local = try_linearize_state(sensor_return, mount)?;
    let velocity: Vector3<Velocity, World> = local.jacobian.apply_rate(rates);
    let expected = World::vector([-0.5, -0.2, 0.1] * meter / second);

    assert_close!(
        velocity,
        expected,
        Tolerance::from_absolute(1e-9 * meter / second)?
    );

    let dt = 0.01 * second;
    let next: Point3<World> = local.value.retract(velocity * dt)?;
    let displacement: Vector3<Length, World> = next.difference(local.value)?;

    assert_close!(
        displacement,
        velocity * dt,
        Tolerance::from_absolute(1e-12 * meter)?,
    );

    println!(
        "World return {:?} m; AD world velocity {:?} m/s.",
        local.value.coordinates().in_unit(meter).into_array(),
        velocity.in_unit(meter / second).into_array()
    );
    Ok(())
}
