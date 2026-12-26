//! Fixed operands and differentiated operands share the same geometry API.

#![cfg(feature = "autodiff")]

use thaum::QuantityFamily;
use thaum_geometry::f64::*;

struct Body;
impl Frame for Body {}
struct Mount;
impl Frame for Mount {}
struct World;
impl Frame for World {}

// All fixed quantities in this model use the ordinary f64 vocabulary. The same
// single family bound must work for f32/f64 values and perturbations.
fn model<Q: QuantityFamily>(
    angle: Q::Angle,
    point: Point3<Body, Q>,
) -> Result<Point3<World, Q>, thaum::RotationError> {
    let rotation =
        FrameRotation::<Body, World, Q>::from_axis_angle(World::vector([0., 0., 1.]), angle)?;
    let pose = RigidTransform3::from_parts(rotation, World::vector([1., 2., 3.] * meter));
    let calibration =
        RigidTransform3::<World, World>::from_translation(World::vector([0., 1., 0.] * meter));
    pose.try_then(calibration)?
        .try_transform_point(point + Body::vector([1., 0., 0.] * meter))
}

fn integrate<Q: QuantityFamily>(
    rotation: FrameRotation<Body, Body, Q>,
    omega: Vector<Q::AngularVelocity, 3, Body>,
) -> Result<FrameRotation<Body, Body, Q>, thaum::RotationError> {
    rotation.integrate_body(omega, 0.25 * second)
}

macro_rules! suite {
    ($p:ident,$tol:expr) => {
        mod $p {
            use super::{Body, Mount, World};
            use thaum::{
                differentiation::{Dual, SeededState},
                family,
            };
            use thaum_geometry::$p::*;
            type AD = family::$p::Perturbations;

            fn close(actual: Vector3<Length, World>, expected: [$p; 3]) {
                assert!(
                    (actual - World::vector(expected * meter))
                        .norm()
                        .in_unit(meter)
                        < $tol
                );
            }
            fn seeded_point() -> Point3<Body, AD> {
                Body::point([
                    Dual::new(2. * meter, 1. * meter),
                    Dual::new(0. * meter, 2. * meter),
                    Dual::new(0. * meter, 3. * meter),
                ])
            }

            #[test]
            fn fixed_transform_retains_point_and_vector_derivatives() {
                let r = thaum_geometry::f64::FrameRotation::<Body, World>::from_rotation_z(
                    90. * thaum::f64::degree,
                )
                .unwrap();
                let pose = RigidTransform3::from_parts(r, World::vector([1., 2., 3.] * meter));
                let point = seeded_point();
                for out in [
                    pose * point,
                    pose.transform_point(point),
                    pose.try_transform_point(point).unwrap(),
                ] {
                    let (value, tangent) = out.split_state();
                    close(value.coordinates(), [1., 4., 3.]);
                    close(tangent, [-2., 1., 3.]);
                }
                let vector = point.coordinates();
                for out in [
                    r * vector,
                    r.try_transform_vector(vector).unwrap(),
                    pose.transform_vector(vector),
                    pose.try_transform_vector(vector).unwrap(),
                ] {
                    close(out.map(|v| v.value), [0., 2., 0.]);
                    close(out.map(|v| v.tangent), [-2., 1., 3.]);
                }
                // Raw direction vectors retain their primitive representation.
                let direction = Body::vector([
                    Dual::new(2. as $p, 1.),
                    Dual::new(0., 2.),
                    Dual::new(0., 3.),
                ]);
                let rotated: Vector3<Dual<$p, $p>, World> =
                    r.try_transform_vector(direction).unwrap();
                assert!(
                    (rotated.map(|d| d.tangent) - World::vector([-2. as $p, 1., 3.])).norm()
                        < $tol as $p
                );
            }

            #[test]
            fn differentiated_rotation_accepts_fixed_vectors_of_any_quantity() {
                let r = FrameRotation::<Body, World, AD>::from_rotation_z(Dual::new(
                    90. * degree,
                    0.4 * radian,
                ))
                .unwrap();
                let pose = RigidTransform3::from_parts(r, World::vector([1., 2., 3.] * meter));
                let force = Body::vector([2., 0., 0.] * thaum::f64::newton);
                for out in [
                    r * force,
                    r.try_transform_vector(force).unwrap(),
                    pose.transform_vector(force),
                    pose.try_transform_vector(force).unwrap(),
                ] {
                    let value = out.map(|v| v.value).in_unit(newton);
                    let tangent = out.map(|v| v.tangent).in_unit(newton);
                    assert!((value - World::vector([0. as $p, 2., 0.])).norm() < $tol as $p);
                    assert!((tangent - World::vector([-0.8 as $p, 0., 0.])).norm() < $tol as $p);
                }
                let direction: Vector3<Dual<$p, $p>, World> = r * Body::vector([2.0_f64, 0., 0.]);
                assert!(
                    (direction.map(|d| d.tangent) - World::vector([-0.8 as $p, 0., 0.])).norm()
                        < $tol as $p
                );
            }

            #[test]
            fn affine_arithmetic_preserves_motion_in_either_operand() {
                let point = seeded_point();
                let fixed = Body::point([1., 2., 3.] * thaum::f64::meter);
                let offset = Body::vector([1., 2., 3.] * thaum::f64::meter);
                let shifted = point + offset;
                let (value, tangent) = shifted.split_state();
                assert!(
                    (value - Body::point([3., 2., 3.] * meter))
                        .norm()
                        .in_unit(meter)
                        < $tol
                );
                assert_eq!(tangent, Body::vector([1., 2., 3.] * meter));
                assert_eq!(
                    (point - fixed).map(|v| v.tangent),
                    Body::vector([1., 2., 3.] * meter)
                );
                assert_eq!(
                    (fixed - point).map(|v| v.tangent),
                    Body::vector([-1., -2., -3.] * meter)
                );
                let moving_offset = point.coordinates();
                for (out, expected) in [
                    (fixed + moving_offset, [1., 2., 3.]),
                    (fixed - moving_offset, [-1., -2., -3.]),
                ] {
                    assert_eq!(
                        out.coordinates().map(|v| v.tangent),
                        Body::vector(expected * meter)
                    );
                }
                let mut updated = point;
                updated += offset;
                updated -= offset;
                assert_eq!(updated, point);
                updated += moving_offset;
                assert_eq!(
                    updated.coordinates().map(|v| v.tangent),
                    Body::vector([2., 4., 6.] * meter)
                );
            }

            #[test]
            fn composition_retains_derivatives_in_each_order() {
                let moving = FrameRotation::<Body, Mount, AD>::from_rotation_z(Dual::new(
                    0. * radian,
                    1. * radian,
                ))
                .unwrap();
                let fixed = FrameRotation::<Mount, World>::from_rotation_x(90. * degree).unwrap();
                let input = Body::vector([1., 0., 0.] * meter);
                for r in [
                    fixed * moving,
                    moving.then(fixed),
                    moving.try_then(fixed).unwrap(),
                    fixed.try_compose(moving).unwrap(),
                ] {
                    close((r * input).map(|v| v.tangent), [0., 0., 1.]);
                }
                let fixed_before =
                    FrameRotation::<Body, Mount>::from_rotation_x(90. * degree).unwrap();
                let moving_after = FrameRotation::<Mount, World, AD>::from_rotation_z(Dual::new(
                    0. * radian,
                    1. * radian,
                ))
                .unwrap();
                close(
                    ((moving_after * moving) * input).map(|v| v.tangent),
                    [0., 2., 0.],
                );
                for r in [
                    moving_after * fixed_before,
                    fixed_before.then(moving_after),
                    moving_after.try_compose(fixed_before).unwrap(),
                ] {
                    close((r * input).map(|v| v.tangent), [0., 1., 0.]);
                }
                let moving_pose = RigidTransform3::from_parts(
                    moving,
                    Mount::vector([
                        Dual::new(0. * meter, 1. * meter),
                        Dual::constant(0. * meter),
                        Dual::constant(0. * meter),
                    ]),
                );
                let fixed_pose =
                    RigidTransform3::from_parts(fixed, World::vector([0., 1., 0.] * meter));
                for pose in [
                    fixed_pose * moving_pose,
                    moving_pose.then(fixed_pose),
                    moving_pose.try_then(fixed_pose).unwrap(),
                    fixed_pose.try_compose(moving_pose).unwrap(),
                ] {
                    let (value, tangent) = (pose * Body::point([1., 0., 0.] * meter)).split_state();
                    close(value.coordinates(), [1., 1., 0.]);
                    close(tangent, [1., 0., 1.]);
                }
                let first = RigidTransform3::from_rotation(fixed_before);
                let next_pose = RigidTransform3::from_rotation(moving_after);
                close(
                    (first.try_then(next_pose).unwrap() * Body::point([1., 0., 0.] * meter))
                        .split_state()
                        .1,
                    [0., 1., 0.],
                );
            }

            #[test]
            fn constructors_and_integration_accept_fixed_inputs() {
                let point = Point3::<Body, AD>::from_coordinates([1., 0., 0.] * thaum::f64::meter);
                let output =
                    super::model::<AD>(Dual::new(0. * radian, 1. * radian), point).unwrap();
                let (value, tangent) = output.split_state();
                close(value.coordinates(), [3., 3., 3.]);
                close(tangent, [0., 2., 0.]);
                let axis = World::vector([
                    Dual::new(0. as $p, 1.),
                    Dual::new(0., 0.),
                    Dual::new(1., 0.),
                ]);
                let r = FrameRotation::<Body, World, AD>::from_axis_angle(
                    axis,
                    90. * thaum::f64::degree,
                )
                .unwrap();
                close(
                    (r * Body::vector([0., 1., 0.] * meter)).map(|v| v.tangent),
                    [0., 0., 1.],
                );

                let ordinary = FrameRotation::<Body, Body>::identity();
                let omega = Body::vector([
                    Dual::constant(0. * radian / second),
                    Dual::constant(0. * radian / second),
                    Dual::new(0. * radian / second, 2. * radian / second),
                ]);
                for r in [
                    ordinary
                        .integrate_body(omega, 0.25 * thaum::f64::second)
                        .unwrap(),
                    ordinary
                        .integrate_world(omega, 0.25 * thaum::f64::second)
                        .unwrap(),
                ] {
                    let out = r * Body::vector([1., 0., 0.] * meter);
                    assert!((out[1].tangent - 0.5 * meter).abs().in_unit(meter) < $tol);
                }
                let r = super::integrate::<AD>(FrameRotation::identity(), omega).unwrap();
                assert!(
                    ((r * Body::vector([1., 0., 0.] * meter))[1].tangent - 0.5 * meter)
                        .abs()
                        .in_unit(meter)
                        < $tol
                );
                let omega = Body::vector([0., 0., 2.] * radian / second);
                let r = ordinary
                    .integrate_body(omega, Dual::new(0. * second, 0.5 * second))
                    .unwrap();
                assert!(
                    ((r * Body::vector([1., 0., 0.] * meter))[1].tangent - 1. * meter)
                        .abs()
                        .in_unit(meter)
                        < $tol
                );

                let initial = FrameRotation::<Body, Body, AD>::from_rotation_z(Dual::new(
                    0. * radian,
                    0.3 * radian,
                ))
                .unwrap();
                let rates = Body::vector([
                    Dual::constant(0. * radian / second),
                    Dual::constant(0. * radian / second),
                    Dual::new(2. * radian / second, 1. * radian / second),
                ]);
                let result = initial
                    .integrate_body(rates, Dual::new(0.25 * second, 0.5 * second))
                    .unwrap()
                    * Body::vector([1., 0., 0.] * meter);
                let theta: $p = 0.5;
                let expected = Body::vector([-1.55 * theta.sin(), 1.55 * theta.cos(), 0.] * meter);
                assert!((result.map(|v| v.tangent) - expected).norm().in_unit(meter) < $tol);

                let fixed = FrameRotation::<Body, World>::from_rotation_z(0. * radian).unwrap();
                let translation = World::vector([Dual::new(1. * meter, 2. * meter); 3]);
                let pose: RigidTransform3<Body, World, AD> =
                    RigidTransform3::from_parts(fixed, translation);
                close(
                    pose.try_transform_point(Point3::<Body>::origin())
                        .unwrap()
                        .split_state()
                        .1,
                    [2., 2., 2.],
                );
                let fixed_ad =
                    FrameRotation::<Body, World, AD>::from_quaternion([1.0_f64, 0., 0., 0.])
                        .unwrap();
                assert_eq!((fixed_ad * point.coordinates())[0].tangent, 0. * meter);
                let fixed_ad = FrameRotation::<Body, World, AD>::from_scaled_axis(World::vector(
                    [0., 0., 0.] * thaum::f64::radian,
                ))
                .unwrap();
                assert_eq!((fixed_ad * point.coordinates())[0].tangent, 0. * meter);
            }
            #[test]
            fn checked_mixed_operations_reject_nonfinite_derivatives() {
                let fixed = FrameRotation::<Body, World>::from_rotation_z(0. * radian).unwrap();
                let invalid = Body::vector([Dual::new(0. * meter, $p::INFINITY * meter); 3]);
                assert!(fixed.try_transform_vector(invalid).is_err());
                let pose = RigidTransform3::from_rotation(fixed);
                assert!(
                    pose.try_transform_point(Point3::<Body, AD>::from_origin_displacement(invalid))
                        .is_err()
                );
                let bad_shift = RigidTransform3::<Body, Body, AD>::from_translation(invalid);
                assert!(bad_shift.try_then(pose).is_err());
                assert!(
                    FrameRotation::<Body, World, AD>::from_rotation_x(
                        f64::INFINITY * thaum::f64::radian
                    )
                    .is_err()
                );
                assert!(
                    fixed
                        .integrate_body(
                            Body::vector([1.; 3] * radian / second),
                            Dual::new(0. * second, $p::INFINITY * second)
                        )
                        .is_err()
                );
            }
        }
    };
}
suite!(f32, 3e-5);
suite!(f64, 2e-12);
