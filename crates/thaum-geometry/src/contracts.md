Compile-time contracts exercised by `cargo test --doc`. Every case uses the selected API.

Positive control, with frame labels that have no Copy/Clone derives:

```rust
use thaum_geometry::f64::*;
struct Body; impl Frame for Body {}
struct World; impl Frame for World {}
struct Camera; impl Frame for Camera {}
let force: Vector3<Force, Body> = Body::vector([1., 0., 0.] * newton);
let p: Point3<Body> = Body::point([1., 0., 0.] * meter);
let pose = RigidTransform3::<Body, World>::new(Rotation3::identity(), World::vector([2., 0., 0.] * meter));
let q = pose * p;
let delta = q - q;
let _ = q + delta;
let _ = pose.transform_vector(force);
let _ = pose.inverse() * q;
let camera = RigidTransform3::<World, Camera>::new(Rotation3::identity(), Camera::vector([0., 1., 0.] * meter));
let _ = pose.then(camera) * p;
let _ = RigidTransform3::from_parts(pose.rotation(), pose.translation());
```

Wrong-frame addition:

```compile_fail
use thaum_geometry::f64::*;
struct Body; impl Frame for Body {}
struct World; impl Frame for World {}
struct Camera; impl Frame for Camera {}
let a = Body::vector([1., 0., 0.] * newton);
let b = World::vector([1., 0., 0.] * newton);
let _ = a + b;
```

Point subtraction requires the same origin/frame:

```compile_fail
use thaum_geometry::f64::*;
struct Body; impl Frame for Body {}
struct World; impl Frame for World {}
struct Camera; impl Frame for Camera {}
let a = Body::point([1., 0., 0.] * meter);
let b = World::point([1., 0., 0.] * meter);
let _ = a - b;
```

Point-plus-point has no affine meaning:

```compile_fail
use thaum_geometry::f64::*;
struct Body; impl Frame for Body {}
struct World; impl Frame for World {}
struct Camera; impl Frame for Camera {}
let p = Body::point([1., 0., 0.] * meter);
let _ = p + p;
```

The frame-scoped point constructor requires length coordinates:

```compile_fail
use thaum_geometry::f64::*;
struct Body; impl Frame for Body {}
struct World; impl Frame for World {}
struct Camera; impl Frame for Camera {}
let _ = Body::point([1., 0., 0.] * second);
```

Reversed rotation application:

```compile_fail
use thaum_geometry::f64::*;
struct Body; impl Frame for Body {}
struct World; impl Frame for World {}
struct Camera; impl Frame for Camera {}
let r = FrameRotation::<Body, World>::new(Rotation3::identity());
let _ = r * World::vector([1., 0., 0.] * newton);
```

Reversed point application:

```compile_fail
use thaum_geometry::f64::*;
struct Body; impl Frame for Body {}
struct World; impl Frame for World {}
struct Camera; impl Frame for Camera {}
let pose = RigidTransform3::<Body, World>::new(Rotation3::identity(), World::vector([1., 0., 0.] * meter));
let _ = pose * World::point([1., 0., 0.] * meter);
```

Rotation composition requires adjoining frames:

```compile_fail
use thaum_geometry::f64::*;
struct Body; impl Frame for Body {}
struct World; impl Frame for World {}
struct Camera; impl Frame for Camera {}
let a = FrameRotation::<Body, World>::new(Rotation3::identity());
let b = FrameRotation::<World, Camera>::new(Rotation3::identity());
let _ = a * b; // Valid order is b * a.
```

Pose multiplication has the same contract:

```compile_fail
use thaum_geometry::f64::*;
struct Body; impl Frame for Body {}
struct World; impl Frame for World {}
struct Camera; impl Frame for Camera {}
let a = RigidTransform3::<Body, World>::new(Rotation3::identity(), World::vector([1., 0., 0.] * meter));
let b = RigidTransform3::<World, Camera>::new(Rotation3::identity(), Camera::vector([1., 0., 0.] * meter));
let _ = a * b;
```

Reading-order composition checks its intermediate frame:

```compile_fail
use thaum_geometry::f64::*;
struct Body; impl Frame for Body {}
struct World; impl Frame for World {}
struct Camera; impl Frame for Camera {}
let a = RigidTransform3::<Body, World>::new(Rotation3::identity(), World::vector([1., 0., 0.] * meter));
let b = RigidTransform3::<World, Camera>::new(Rotation3::identity(), Camera::vector([1., 0., 0.] * meter));
let _ = b.then(a); // Valid reading order is a.then(b).
```

The simplified pose constructor requires destination-frame translation:

```compile_fail
use thaum_geometry::f64::*;
struct Body; impl Frame for Body {}
struct World; impl Frame for World {}
struct Camera; impl Frame for Camera {}
let _ = RigidTransform3::<Body, World>::new(Rotation3::identity(), Body::vector([1., 0., 0.] * meter));
```

Already framed pose parts cannot silently change their source frame:

```compile_fail
use thaum_geometry::f64::*;
struct Body; impl Frame for Body {}
struct World; impl Frame for World {}
struct Camera; impl Frame for Camera {}
let rotation = FrameRotation::<Body, World>::new(Rotation3::identity());
let _ = RigidTransform3::<Camera, World>::from_parts(rotation, World::vector([1., 0., 0.] * meter));
```

Unit extraction retains frames:

```compile_fail
use thaum_geometry::f64::*;
struct Body; impl Frame for Body {}
struct World; impl Frame for World {}
struct Camera; impl Frame for Camera {}
let body = Body::vector([1., 0., 0.] * meter).in_unit(meter);
let world = World::vector([1., 0., 0.] * meter).in_unit(meter);
let _ = body + world;
```

Normalization retains frames:

```compile_fail
use thaum_geometry::f64::*;
struct Body; impl Frame for Body {}
struct World; impl Frame for World {}
struct Camera; impl Frame for Camera {}
let body = Body::vector([1., 0., 0.] * newton).try_normalized().unwrap();
let world = World::vector([1., 0., 0.] * newton).try_normalized().unwrap();
let _ = body.dot(world);
```

Cross products require matching frames:

```compile_fail
use thaum_geometry::f64::*;
struct Body; impl Frame for Body {}
struct World; impl Frame for World {}
struct Camera; impl Frame for Camera {}
let arm = Body::vector([1., 0., 0.] * meter);
let force = World::vector([0., 1., 0.] * newton);
let _ = arm.cross(force);
```

Only point multiplication is provided on a pose; vectors use a named method:

```compile_fail
use thaum_geometry::f64::*;
struct Body; impl Frame for Body {}
struct World; impl Frame for World {}
struct Camera; impl Frame for Camera {}
let _ = RigidTransform3::<Body, Body>::identity() * Body::vector([1., 0., 0.] * newton);
```

Angular velocity must be expressed in the selected integration frame:

```compile_fail
use thaum_geometry::f64::*;
struct Body; impl Frame for Body {}
struct World; impl Frame for World {}
struct Camera; impl Frame for Camera {}
let r = FrameRotation::<Body, World>::new(Rotation3::identity());
let omega = World::vector([0., 0., 1.] * radian / second);
let _ = r.integrate_body(omega, 0.1 * second);
```

Two differentiated operands must use the same precision:

```compile_fail
use thaum_geometry::f64::*;
struct Body; impl Frame for Body {}
struct World; impl Frame for World {}
struct Camera; impl Frame for Camera {}
let r = FrameRotation::<Body,World,thaum::family::f64::Perturbations>::from_rotation_z(0. * radian).unwrap();
let v = Body::vector([thaum::differentiation::Dual::constant(1. * thaum::f32::newton);3]);
let _ = r * v;
```

Construction cannot silently relabel an already framed vector:

```compile_fail
use thaum_geometry::f64::*;
struct Body; impl Frame for Body {}
struct World; impl Frame for World {}
struct Camera; impl Frame for Camera {}
let world = World::vector([1., 0., 0.] * newton);
let _ = Body::vector(world);
```

Unframed is a distinct default, not a wildcard frame:

```compile_fail
use thaum_geometry::f64::*;
struct Body; impl Frame for Body {}
struct World; impl Frame for World {}
struct Camera; impl Frame for Camera {}
let body = Body::vector([1., 0., 0.] * newton);
let _: Vector3<Force> = body;
```


Mapping and state rates retain frame identity:

```compile_fail
use thaum_geometry::f64::*;
struct Body; impl Frame for Body {}
struct World; impl Frame for World {}
let body = Body::vector([1.,0.,0.]*meter).map(|v| v/second);
let _: Vector3<Velocity,World> = body;
```

Points and orientations are not linear spaces:

```compile_fail
use thaum::{QuantitySpace};
use thaum_geometry::f64::*;
struct Body; impl Frame for Body {}
fn linear<S: QuantitySpace>(_: S) {}
linear(Body::point([0.;3]*meter));
```

```compile_fail
use thaum::{QuantitySpace};
use thaum_geometry::f64::*;
struct Body;
fn linear<S: QuantitySpace>(_: S) {}
linear(FrameRotation::<Body,Body>::identity());
```

Orientation updates require an explicit local convention:

```compile_fail
use thaum::{StateSpace};
use thaum_geometry::f64::*;
struct Body; impl Frame for Body {}
let r = FrameRotation::<Body,Body>::identity();
let _ = StateSpace::<thaum::state::Linear>::retract(r, Body::vector([0.;3]*radian));
```

A point displacement cannot be substituted for a generated velocity:

```compile_fail
use thaum::quantity_space;
use thaum_autodiff::linearize;
use thaum_geometry::f64::*;
struct World; impl Frame for World {}
quantity_space! { struct State => Rate { offset: Vector3<Length,World> } }
let state: State = State { offset: World::vector([0.;3]*meter) };
let local = linearize(|s:State<thaum::family::f64::Perturbations>|s,state).unwrap();
let _ = local.jacobian.apply_rate(state);
```

Differentiated geometry cannot enter an ordinary backend implicitly:

```compile_fail
use thaum::{family};
use thaum_geometry::f64::*;
struct Body;
let rotation = FrameRotation::<Body,Body,family::f64::Perturbations>::identity();
let _ = rotation.into_unframed();
```

Serde never silently asserts a static frame from an array:

```compile_fail
use thaum_geometry::f64::*;
struct Body;
let _: Vector3<Length,Body> = serde_json::from_str("[\"1m\",\"0m\",\"0m\"]").unwrap();
```

Array-friendly constructors still reject an already framed input:

```compile_fail
use thaum_geometry::f64::*;
struct Body; impl Frame for Body {}
struct World; impl Frame for World {}
let body = Body::vector([1.0 * meter; 3]);
let _ = World::vector(body);
```

Checked composition checks intermediate frames too:

```compile_fail
use thaum_geometry::f64::*;
struct Body; struct World; struct Camera;
let body_to_world = FrameRotation::<Body,World>::from_rotation_z(1.0 * radian).unwrap();
let world_to_camera = FrameRotation::<World,Camera>::from_rotation_z(0.5 * radian).unwrap();
let _ = world_to_camera.try_then(body_to_world);
```

Named body updates still require source-frame angular increments:

```compile_fail
use thaum_geometry::f64::*;
struct Body; struct World; impl Frame for World {}
let r = FrameRotation::<Body,World>::from_rotation_z(1.0 * radian).unwrap();
let _ = r.retract_body(World::vector([0.1 * radian; 3]));
```

Translation-only construction cannot silently assert alignment between frames:

```compile_fail
use thaum_geometry::f64::*;
struct Body; struct World; impl Frame for World {}
let _: RigidTransform3<Body,World> =
    RigidTransform3::from_translation(World::vector([1.,0.,0.] * meter));
```

Interpolation requires matching source and destination frames:

```compile_fail
use thaum_geometry::f64::*;
struct Body; struct World; struct Camera;
let a = FrameRotation::<Body,World>::from_rotation_x(1. * radian).unwrap();
let b = FrameRotation::<Body,Camera>::from_rotation_y(1. * radian).unwrap();
let _ = a.slerp(b, 0.5);
```

Ordinary interpolation does not silently discard derivatives:

```compile_fail
use thaum::{family};
use thaum_geometry::f64::*;
struct Body;
let a = FrameRotation::<Body,Body,family::f64::Perturbations>::identity();
let _ = a.slerp(a, 0.5);
```

Checked application retains the required source frame:

```compile_fail
use thaum_geometry::f64::*;
struct Body; struct World;
let r = FrameRotation::<Body,World>::from_rotation_z(1. * radian).unwrap();
let pose = RigidTransform3::from_rotation(r);
let _ = pose.try_transform_point(Point3::<World>::origin());
```

```compile_fail
use thaum_geometry::f64::*;
struct Body; struct World; impl Frame for World {}
let r = FrameRotation::<Body,World>::from_rotation_z(1. * radian).unwrap();
let _ = r.try_transform_vector(World::vector([1.,0.,0.] * newton));
```

Ordinary points work inside a family-generic model without an explicit lift:

```rust
use thaum::{QuantityFamily, RotationError};
use thaum_geometry::f64::*;
struct Body; impl Frame for Body {}
struct World;
fn sensor<Q: QuantityFamily>(angle: Q::Angle) -> Result<Point3<World,Q>,RotationError> {
    let pose = RigidTransform3::from_rotation(
        FrameRotation::<Body,World,Q>::from_rotation_z(angle)?);
    pose.try_transform_point(Body::point([2.,0.,0.] * meter))
}
let p = sensor::<thaum::family::f64::Perturbations>(
    thaum::differentiation::Dual::new(0. * radian, 1. * radian)).unwrap();
assert_eq!(p.coordinates()[1].tangent, 2. * meter);
```

Ordinary point promotion never changes a source frame:

```compile_fail
use thaum::{family};
use thaum_geometry::f64::*;
struct Body; struct World; impl Frame for World {}
let r = FrameRotation::<Body,World,family::f64::Perturbations>::from_rotation_z(
    thaum::differentiation::Dual::constant(0. * radian)).unwrap();
let _ = RigidTransform3::from_rotation(r)
    .try_transform_point(World::point([1.,0.,0.] * meter));
```

The differentiated result of ordinary-transform application cannot be assigned to an ordinary point:

```compile_fail
use thaum::{family};
use thaum_geometry::f64::*;
struct Body;
let pose = RigidTransform3::<Body,Body>::identity();
let p = Point3::<Body,family::f64::Perturbations>::origin();
let _: Point3<Body> = pose.try_transform_point(p).unwrap();
```

```compile_fail
use thaum::{family};
use thaum_geometry::f64::*;
struct Body;
let pose = RigidTransform3::<Body,Body>::identity();
let p = Point3::<Body,family::f64::Perturbations>::origin();
let _: Point3<Body> = pose * p;
```

Differentiated points do not undergo implicit precision conversion:

```compile_fail
use thaum::{family};
use thaum_geometry::f64::*;
struct Body;
let pose = RigidTransform3::<Body,Body,family::f64::Perturbations>::identity();
let p = Point3::<Body,family::f32::Perturbations>::origin();
let _ = pose.transform_point(p);
```

Composition also rejects mixed differentiated precisions:

```compile_fail
use thaum::{family};
use thaum_geometry::f64::*;
struct Body;
let a = RigidTransform3::<Body,Body,family::f32::Perturbations>::identity();
let b = RigidTransform3::<Body,Body,family::f64::Perturbations>::identity();
let _ = a.try_then(b);
```

```compile_fail
use thaum::{family};
use thaum_geometry::f64::*;
struct Body;
let a = Point3::<Body,family::f32::Perturbations>::origin();
let b = Point3::<Body,family::f64::Perturbations>::origin();
let _ = a - b;
```

Assignment cannot turn an ordinary point into a differentiated one:

```compile_fail
use thaum_autodiff::Dual;
use thaum_geometry::f64::*;
struct Body; impl Frame for Body {}
let mut p = Point3::<Body>::origin();
p += Body::vector([Dual::new(1.*meter,1.*meter);3]);
```

An explicitly selected constructor family cannot discard or change derivatives:

```compile_fail
use thaum_autodiff::Dual;
use thaum_geometry::f64::*;
struct Body;
let _ = FrameRotation::<Body,Body>::from_rotation_z(Dual::new(0.*radian,1.*radian));
```

```compile_fail
use thaum::family;
use thaum_autodiff::Dual;
use thaum_geometry::f64::*;
struct Body;
let angle = Dual::new(0.*thaum::f32::radian,1.*thaum::f32::radian);
let _ = FrameRotation::<Body,Body,family::f64::Perturbations>::from_rotation_z(angle);
```

Fixed constructor inputs still require the correct quantity kind:

```compile_fail
use thaum::{family};
use thaum_geometry::f64::*;
struct Body;
let _ = FrameRotation::<Body,Body,family::f64::Perturbations>::from_rotation_z(1.*meter);
```

```compile_fail
use thaum::{family};
use thaum_geometry::f64::*;
struct Body; impl Frame for Body {}
let r = FrameRotation::<Body,Body,family::f64::Perturbations>::identity();
let _ = RigidTransform3::from_parts(r,Body::vector([1.,0.,0.]*newton));
```

Different AD precisions cannot be combined through a timestep:

```compile_fail
use thaum::family;
use thaum_autodiff::Dual;
use thaum_geometry::f64::*;
struct Body; impl Frame for Body {}
let r = FrameRotation::<Body,Body,family::f64::Perturbations>::identity();
let dt = Dual::new(1.*thaum::f32::second,1.*thaum::f32::second);
let _ = r.integrate_body(Body::vector([0.,0.,1.]*radian/second),dt);
```

```compile_fail
use thaum::{assert_close};
use thaum_geometry::f64::*;
struct Body;
impl Frame for Body {}
struct World;
impl Frame for World {}
assert_close!(
    Body::point([1.0, 2.0, 3.0] * meter),
    World::point([1.0, 2.0, 3.0] * meter),
    Tolerance::from_absolute(1.0 * millimeter).unwrap(),
);
```


```compile_fail
use thaum_geometry::f64::*;

struct World;
impl Frame for World {}

let point = World::point([1.0, 2.0, 3.0] * meter);
let _ = [point].into_iter().sum_with::<Neumaier>();
```

A rotation needs an explicit update frame.

```compile_fail
use thaum_geometry::FrameRotation;

#[derive(Clone, Copy, thaum::StateSpace)]
struct Vehicle {
    attitude: FrameRotation<Body, World>,
}

struct Body;
struct World;
impl thaum::Frame for Body {}
impl thaum::Frame for World {}
```

A world rate cannot drive a body-frame field.

```compile_fail
use thaum_geometry::f64::*;

struct Body;
struct World;
impl Frame for Body {}
impl Frame for World {}

#[derive(Clone, Copy, thaum::StateSpace)]
struct Vehicle {
    #[state_space(body)]
    attitude: FrameRotation<Body, World>,
}

let _ = VehicleRate { attitude: World::vector([0., 0., 1.] * radian / second) };
```
