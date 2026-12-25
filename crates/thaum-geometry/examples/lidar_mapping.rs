//! Map a Cartesian LiDAR return through its mounting calibration and robot pose.
//! The mounting and robot pose are fixed for this measurement; no scan deskewing.
use thaum::assert_close;
use thaum_geometry::f64::*;

struct Lidar;
struct Robot;
struct World;
impl Frame for Lidar {}
impl Frame for Robot {}
impl Frame for World {}

fn locate_return(
    hit: Point3<Lidar>,
    lidar_to_robot: RigidTransform3<Lidar, Robot>,
    robot_to_world: RigidTransform3<Robot, World>,
) -> Point3<World> {
    lidar_to_robot.then(robot_to_world) * hit
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Mounted 20 cm forward and 50 cm above the robot origin, facing robot +y.
    let lidar_to_robot = RigidTransform3::from_parts(
        FrameRotation::<Lidar, Robot>::from_rotation_z(90.0 * degree)?,
        Robot::vector([20.0 * centimeter, 0.0 * meter, 50.0 * centimeter]),
    );
    let robot_to_world = RigidTransform3::from_parts(
        FrameRotation::<Robot, World>::from_rotation_z(-90.0 * degree)?,
        World::vector([3.0, 4.0, 0.0] * meter),
    );

    let measured_hit = Lidar::point([200.0 * centimeter, 0.0 * meter, 0.0 * meter]);
    let world_hit = locate_return(measured_hit, lidar_to_robot, robot_to_world);

    // Range is measured from the sensor origin, not from the world origin.
    let lidar_to_world = lidar_to_robot.then(robot_to_world);
    let lidar_origin = Point3::<Lidar>::origin();
    let world_lidar_origin = lidar_to_world * lidar_origin;
    let range_in_world = (world_hit - world_lidar_origin).norm();
    let recovered_hit = lidar_to_world.inverse() * world_hit;

    // Hand calculation: lidar (2, 0, 0) -> robot (0.2, 2, 0.5)
    // -> world (5, 3.8, 0.5). Both transforms preserve the 2 m range.
    let tolerance = Tolerance::from_absolute(1e-12 * meter)?;
    let expected = World::point([5.0, 3.8, 0.5] * meter);

    assert_close!(world_hit, expected, tolerance);
    assert_close!(range_in_world, 2.0 * meter, tolerance);
    assert_close!(recovered_hit, measured_hit, tolerance);
    assert_close!(
        world_hit,
        robot_to_world * (lidar_to_robot * measured_hit),
        tolerance,
    );

    println!(
        "Mapped return: {:?} m in World",
        world_hit.coordinates().in_unit(meter).into_array(),
    );
    println!(
        "Range from LiDAR origin: {:.3} m",
        range_in_world.in_unit(meter)
    );
    println!("Composition, range preservation, and inverse checked within 1e-12 m.");

    Ok(())
}
