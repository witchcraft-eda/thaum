# thaum-geometry

Use `Rotation3` to rotate a vector within a single frame. For coordinates
that cross frame boundaries, give each frame its own type. Points in a common frame can be
subtracted to get a displacement. To combine different frames, transform
one point first with a `RigidTransform3`.

```rust
use thaum_geometry::f64::*;

struct World;
impl Frame for World {}

struct Body;
impl Frame for Body {}

fn main() -> Result<(), thaum::RotationError> {
    let a = World::point([1.0, 2.0, 0.0] * meter);
    let b = World::point([4.0, 6.0, 0.0] * meter);
    assert_eq!((b - a).norm(), 5.0 * meter);

    // An active quarter turn maps body +X to world +Y.
    let rotation = FrameRotation::<Body, World>::from_rotation_z(90.0 * degree)?;
    let forward = Body::vector([1.0, 0.0, 0.0] * meter);
    let world = rotation.try_transform_vector(forward)?;
    assert!((world - World::vector([0.0, 1.0, 0.0] * meter)).norm() < 1e-12 * meter);
    let back = rotation.inverse().try_transform_vector(world)?;
    assert!((back - forward).norm() < 1e-12 * meter);
    Ok(())
}
```

The `f64` and `f32` modules include the matching `thaum` quantities and
`FramePoints`. Enable `autodiff` for dual-valued transforms and Jacobians.
Enable `euclid` or `nalgebra` for conversions and `serde`
for serialization of rotations and the underlying quantities. The `nalgebra`
feature also enables `thaum/num-traits` so that `DMatrix::<Length>::zeros`
and `DMatrix::<Ratio>::identity` work with typed quantities.

Run `cargo run -p thaum-geometry --example lidar_mapping` to compose two
transforms and recover a sensor reading with the inverse.

## Rotating states

For `FrameRotation<Body, World>`, use `#[state_space(body)]` for a body-mounted
gyro or `#[state_space(world)]` for angular velocity in world axes. The
generated rate carries the selected frame.

```rust
use thaum_geometry::f64::*;

struct Body;
struct World;
impl Frame for Body {}
impl Frame for World {}

#[derive(Clone, Copy, thaum::StateSpace)]
struct Vehicle {
    position: Point3<World>,
    #[state_space(body)]
    attitude: FrameRotation<Body, World>,
}

fn main() -> Result<(), thaum::StateError> {
    use thaum::StateSpace;

    let start = Vehicle {
        position: World::point([0.; 3] * meter),
        attitude: FrameRotation::from_quaternion([1., 0., 0., 0.])?,
    };
    let motion = VehicleRate {
        position: World::vector([10., 0., 0.] * meter / second),
        attitude: Body::vector([0., 0., 0.2] * radian / second),
    };
    let end = start.retract(motion * (1.0 * second))?;
    assert_eq!(end.position.coordinates()[0], 10.0 * meter);
    Ok(())
}
```
