//! Integration tests for frames.

use thaum_geometry::f64::*;

// Deliberately no derives. Frame labels must not impose bounds on the payload.
struct Body;
impl Frame for Body {}
struct World;
impl Frame for World {}
struct Camera;
impl Frame for Camera {}

fn pose() -> RigidTransform3<Body, World> {
    RigidTransform3::from_parts(
        FrameRotation::<Body, World>::new(
            Rotation3::from_axis_angle(thaum::Vector3::new(0., 0., 1.), 90. * degree).unwrap(),
        ),
        World::vector([1., 2., 0.] * meter),
    )
}
fn camera() -> RigidTransform3<World, Camera> {
    RigidTransform3::from_parts(
        FrameRotation::<World, Camera>::new(
            Rotation3::from_axis_angle(thaum::Vector3::new(0., 0., 1.), -90. * degree).unwrap(),
        ),
        Camera::vector([0., 1., 0.] * meter),
    )
}
fn close(actual: Length, expected: Length) {
    assert!(
        Tolerance::new(1e-12 * meter, 1e-12)
            .unwrap()
            .is_close(actual, expected)
    );
}

#[test]
fn frame_scoped_constructors_infer_shape_quantity_and_precision() {
    use thaum::{Unframed, Vector2};
    let force: Vector3<Force, Body> = Body::vector([2., 0., 0.] * newton);
    let planar: Vector2<Length, Body> = Body::vector([3., 4.] * meter);
    assert_eq!(planar.norm(), 5. * meter);
    let raw: Vector3<Length> = Unframed::vector([1., 0., 0.] * meter);
    assert_eq!(raw.norm(), 1. * meter);
    let sensor: Point3<Body> = Body::point([10., 0., 0.] * centimeter);
    let orientation = Rotation3::from_axis_angle([0., 0., 1.].into(), 90. * degree).unwrap();
    let pose =
        RigidTransform3::<Body, World>::new(orientation, World::vector([1., 2., 0.] * meter));
    let transformed: Vector3<Force, World> = pose.transform_vector(force);
    assert!(
        Tolerance::new(1e-12 * newton, 0.)
            .unwrap()
            .is_close(transformed[1], 2. * newton)
    );
    close(
        (pose * sensor - World::point([1., 2.1, 0.] * meter)).norm(),
        0. * meter,
    );
    let from_parts = RigidTransform3::from_parts(pose.rotation(), pose.translation());
    close((pose * sensor - from_parts * sensor).norm(), 0. * meter);

    let single = Body::point([10.0_f32, 0., 0.] * thaum::f32::centimeter);
    let _: Point3<Body, thaum::family::f32::Values> = single;
    let single_pose = RigidTransform3::<Body, World, thaum::family::f32::Values>::new(
        thaum_geometry::f32::Rotation3::identity(),
        World::vector([1.0_f32, 0., 0.] * thaum::f32::meter),
    );
    let result: Point3<World, thaum::family::f32::Values> = single_pose * single;
    assert!(
        thaum::f32::Tolerance::new(1e-6 * thaum::f32::meter, 0.)
            .unwrap()
            .is_close(result.coordinates()[0], 1.1 * thaum::f32::meter)
    );
}

#[test]
fn hand_calculated_point_and_free_vectors() {
    let p = Body::point([0.1, 0., 0.] * meter);
    let expected = World::point([1., 2.1, 0.] * meter);
    close((pose() * p - expected).norm(), 0. * meter);
    let f = pose().transform_vector(Body::vector([2., 0., 0.] * newton));
    assert!(Tolerance::new(1e-12 * newton, 0.).unwrap().is_close(
        (f - World::vector([0., 2., 0.] * newton)).norm(),
        0. * newton
    ));
    let direction = pose().transform_vector(Body::vector(thaum::Vector3::new(1., 0., 0.)));
    assert!((direction.into_unframed() - thaum::Vector3::new(0., 1., 0.)).norm() < 1e-12);
}

#[test]
fn affine_arithmetic_and_unit_conversion() {
    let a = Body::point([10., 0., 0.] * centimeter);
    let b = Body::point([0., 2., 0.] * meter);
    close((a + (b - a) - b).norm(), 0. * meter);
    let meters = Body::point([0.1, 0., 0.] * meter);
    close((pose() * a - pose() * meters).norm(), 0. * meter);
    let numeric: Vector3<f64, Body> = (b - a).in_unit(centimeter);
    assert_eq!(numeric[1], 200.);
}

#[test]
fn composition_order_and_inverse_use_destination_translation() {
    let p = Body::point([0.1, 0., 0.] * meter);
    let composed = camera() * pose();
    // World (1, 2.1, 0) -> rotated (2.1, -1, 0) + camera translation (0, 1, 0).
    let expected = Camera::point([2.1, 0., 0.] * meter);
    close((composed * p - expected).norm(), 0. * meter);
    close((composed * p - camera() * (pose() * p)).norm(), 0. * meter);
    close(
        (composed * p - pose().then(camera()) * p).norm(),
        0. * meter,
    );
    close((composed.inverse() * (composed * p) - p).norm(), 0. * meter);
    close(((composed.inverse() * composed) * p - p).norm(), 0. * meter);
    close(
        ((composed * composed.inverse()) * expected - expected).norm(),
        0. * meter,
    );
    let f = Body::vector([1., 2., 3.] * newton);
    let by_rotation = camera().rotation() * pose().rotation() * f;
    assert!(Tolerance::new(1e-12 * newton, 0.).unwrap().is_close(
        (composed.transform_vector(f) - by_rotation).norm(),
        0. * newton
    ));
}

#[test]
fn quantity_changing_products_preserve_frame_and_nominal_kind() {
    let arm = Body::vector([1., 0., 0.] * meter);
    let force = Body::vector([0., 2., 0.] * newton);
    let torque: Vector3<Torque, Body> = arm.cross(force);
    assert_eq!(torque[2], 2. * newton_meter);
    let velocity = Body::vector([0., 3., 0.] * meter / second);
    let power: Power = force.dot(velocity);
    assert_eq!(power, 6. * watt);
    let displacement: Vector3<Length, Body> = velocity * (2. * second);
    close(displacement.norm(), 6. * meter);
    let direction: Vector3<f64, Body> = force.try_normalized().unwrap();
    assert_eq!(direction[1], 1.);
    assert!(
        Body::vector([0., 0., 0.] * newton)
            .try_normalized()
            .is_err()
    );
}

#[test]
fn body_and_world_angular_updates_agree() {
    let r = pose().rotation();
    let body = Body::vector([1., 2., 3.] * radian / second);
    let world = r * body;
    let a = r.integrate_body(body, 0.1 * second).unwrap();
    let b = r.integrate_world(world, 0.1 * second).unwrap();
    assert!(
        Tolerance::new(1e-12 * radian, 0.)
            .unwrap()
            .is_close(a.angle_to(b), 0. * radian)
    );
}

#[test]
fn velocity_reexpression_is_not_a_moving_point_derivative() {
    let stationary_in_body = Body::vector([0., 0., 0.] * meter / second);
    assert_eq!(
        pose().transform_vector(stationary_in_body).norm(),
        0. * meter / second
    );
    // A rotating frame carries even this body-stationary point through world space.
    let p = Body::point([1., 0., 0.] * meter);
    let dt = 1e-5 * second;
    let next_rotation = pose()
        .rotation()
        .integrate_body(Body::vector([0., 0., 1.] * radian / second), dt)
        .unwrap();
    let next_pose = RigidTransform3::from_parts(next_rotation, pose().translation());
    let actual_motion = (next_pose * p - pose() * p) / dt;
    assert!(
        Tolerance::new(1e-9 * meter / second, 0.)
            .unwrap()
            .is_close(actual_motion.norm(), 1. * meter / second)
    );
}

#[test]
fn quaternion_contract_is_inherited() {
    type R = FrameRotation<Body, World>;
    assert!(matches!(
        R::from_quaternion([0.; 4]),
        Err(thaum::RotationError::ZeroQuaternion)
    ));
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            R::from_quaternion([bad, 0., 0., 0.]),
            Err(thaum::RotationError::NonFinite)
        ));
    }
    let a = R::from_quaternion([2., 0., 0., 0.]).unwrap();
    let b = R::from_quaternion([-1., 0., 0., 0.]).unwrap();
    assert_eq!(a.angle_to(b), 0. * radian);
}

#[test]
fn marker_layout_and_trait_bounds() {
    fn copy_debug<T: Copy + std::fmt::Debug>(_: T) {}

    assert_eq!(
        size_of::<Vector3<Force, Body>>(),
        size_of::<thaum::Vector3<Force>>()
    );
    assert_eq!(
        align_of::<Vector3<Force, Body>>(),
        align_of::<thaum::Vector3<Force>>()
    );
    assert_eq!(
        size_of::<Point3<Body>>(),
        size_of::<thaum::Vector3<Length>>()
    );
    assert_eq!(
        size_of::<FrameRotation<Body, World>>(),
        size_of::<Rotation3>()
    );
    assert_eq!(
        size_of::<RigidTransform3<Body, World>>(),
        7 * size_of::<f64>()
    );

    copy_debug(pose());
    copy_debug(pose().rotation());
    copy_debug(Body::point([0., 0., 0.] * meter));
    #[cfg(feature = "euclid")]
    copy_debug(thaum_geometry::backends::EuclidRigidTransform3::from_transform(pose()));
    #[cfg(feature = "nalgebra")]
    copy_debug(thaum_geometry::backends::NalgebraRigidTransform3::from_transform(pose()));
}

#[test]
fn f32_points_composition_inverse_and_rotation_validation() {
    use thaum_geometry::f32::*;
    let r = FrameRotation::<Body, World, thaum::family::f32::Values>::new(
        Rotation3::from_axis_angle(thaum::Vector3::from_array([0., 0., 1.]), 90. * degree).unwrap(),
    );
    let pose = RigidTransform3::from_parts(r, World::vector([1., 2., 0.] * meter));
    let p = Body::point([10., 0., 0.] * centimeter);
    let q = World::point([1., 2.1, 0.] * meter);
    let tolerance = Tolerance::new(1e-6 * meter, 0.).unwrap();
    assert!(tolerance.is_close((pose * p - q).norm(), 0. * meter));
    assert!(tolerance.is_close((pose.inverse() * (pose * p) - p).norm(), 0. * meter));
    assert!(tolerance.is_close(((pose.inverse() * pose) * p - p).norm(), 0. * meter));
    assert_eq!(
        size_of::<RigidTransform3<Body, World, thaum::family::f32::Values>>(),
        7 * size_of::<f32>()
    );
    assert!(
        FrameRotation::<Body, World, thaum::family::f32::Values>::from_quaternion([
            f32::NAN,
            0.,
            0.,
            0.
        ])
        .is_err()
    );
    assert!(
        FrameRotation::<Body, World, thaum::family::f32::Values>::from_quaternion([0.; 4]).is_err()
    );
}

#[cfg(any(feature = "euclid", feature = "nalgebra"))]
#[test]
fn adapters_match_owned_for_general_rotations_composition_and_inverse() {
    #[cfg(feature = "euclid")]
    use thaum_geometry::backends::EuclidRigidTransform3;
    #[cfg(feature = "nalgebra")]
    use thaum_geometry::backends::NalgebraRigidTransform3;

    // Non-axis-aligned rotations catch quaternion coefficient ordering mistakes.
    for angle in [-179., -60., 0., 30., 179.] {
        let a = RigidTransform3::from_parts(
            FrameRotation::<Body, World>::new(
                Rotation3::from_axis_angle(thaum::Vector3::new(1., 2., 3.), angle * degree)
                    .unwrap(),
            ),
            World::vector([1., -2., 3.] * meter),
        );
        let b = RigidTransform3::from_parts(
            FrameRotation::<World, Camera>::new(
                Rotation3::from_axis_angle(thaum::Vector3::new(2., -3., 1.), 35. * degree).unwrap(),
            ),
            Camera::vector([4., 5., -6.] * meter),
        );
        let p = Body::point([0.1, 0.4, -0.7] * meter);
        let f = Body::vector([1., 2., -4.] * newton);
        let tolerance = Tolerance::new(1e-12 * newton, 0.).unwrap();
        let expected_point = (b * a) * p;
        let expected_vector = (b * a).transform_vector(f);

        #[cfg(feature = "euclid")]
        {
            let e = EuclidRigidTransform3::from_transform(a)
                .then(EuclidRigidTransform3::from_transform(b));

            close((e.transform_point(p) - expected_point).norm(), 0. * meter);
            close(
                (e.inverse().transform_point(e.transform_point(p)) - p).norm(),
                0. * meter,
            );
            assert!(tolerance.is_close(
                (e.transform_vector(f) - expected_vector).norm(),
                0. * newton
            ));
        }

        #[cfg(feature = "nalgebra")]
        {
            let n = NalgebraRigidTransform3::from_transform(a)
                .then(NalgebraRigidTransform3::from_transform(b));

            close((n.transform_point(p) - expected_point).norm(), 0. * meter);
            close(
                (n.inverse().transform_point(n.transform_point(p)) - p).norm(),
                0. * meter,
            );
            assert!(tolerance.is_close(
                (n.transform_vector(f) - expected_vector).norm(),
                0. * newton
            ));
        }
    }
}

#[test]
fn extreme_quaternions_and_vectors_retain_checked_rotation_behavior() {
    for scale in [1e-300, 1e300] {
        let r =
            FrameRotation::<Body, World>::from_quaternion([scale, scale, scale, scale]).unwrap();
        let v = Body::vector([1e300, -1e300, 0.5e300] * meter);
        let expected = World::vector(r.into_unframed() * v.into_unframed());
        assert!(
            Tolerance::new(1e285 * meter, 1e-14)
                .unwrap()
                .is_close((r * v - expected).norm(), 0. * meter)
        );
    }
    assert!(
        FrameRotation::<Body, World>::from_scaled_axis(World::vector(
            [f64::INFINITY, 0., 0.] * radian
        ))
        .is_err()
    );
    assert!(
        FrameRotation::<Body, World>::from_axis_angle(
            World::vector(Vector::from_array([Number::from(0.); 3])),
            0. * radian
        )
        .is_err()
    );
}

#[cfg(feature = "euclid")]
#[test]
fn euclid_imports_recheck_raw_values_and_round_trip() {
    use thaum_geometry::backends::EuclidRigidTransform3 as E;

    let e = E::from_transform(pose());
    let p = Body::point([0.1, 0.2, 0.3] * meter);

    close(
        (e.into_transform().unwrap() * p - pose() * p).norm(),
        0. * meter,
    );
    close(
        (E::try_from_raw(e.into_raw()).unwrap().transform_point(p) - pose() * p).norm(),
        0. * meter,
    );

    let mut raw = e.into_raw();
    raw.rotation.r = 0.;
    raw.rotation.i = 0.;
    raw.rotation.j = 0.;
    raw.rotation.k = 0.;
    assert!(E::try_from_raw(raw).is_err());
}

#[cfg(feature = "nalgebra")]
#[test]
fn nalgebra_imports_recheck_raw_values_and_round_trip() {
    use thaum_geometry::backends::NalgebraRigidTransform3 as N;

    let n = N::from_transform(pose());
    let p = Body::point([0.1, 0.2, 0.3] * meter);

    close(
        (n.into_transform().unwrap() * p - pose() * p).norm(),
        0. * meter,
    );
    close(
        (N::<Body, World>::try_from_raw_assert_frames(n.into_raw())
            .unwrap()
            .transform_point(p)
            - pose() * p)
            .norm(),
        0. * meter,
    );

    let mut raw = n.into_raw();
    raw.translation.vector.x = f64::NAN;
    assert!(N::<Body, World>::try_from_raw_assert_frames(raw).is_err());

    let mut raw = n.into_raw();
    raw.rotation = nalgebra::Unit::new_unchecked(nalgebra::Quaternion::new(0., 0., 0., 0.));
    assert!(N::<Body, World>::try_from_raw_assert_frames(raw).is_err());
}

#[test]
fn frame_constructors_accept_arrays_and_preserve_inferred_quantities() {
    let v: Vector3<Length, Body> = Body::vector([1. * meter, 20. * centimeter, 3. * meter]);
    assert_eq!(v, Body::vector([1., 0.2, 3.] * meter));
    let p: Point3<Body> = Body::point([1. * meter, 20. * centimeter, 3. * meter]);
    assert_eq!(p.coordinates(), v);
    let single: thaum_geometry::f32::Point3<Body> = Body::point([1. * thaum::f32::meter; 3]);
    assert_eq!(single.coordinates()[0], 1. * thaum::f32::meter);
}

#[test]
fn checked_composition_preserves_order_and_rejects_translation_overflow() {
    let p = Body::point([0.1, 0.2, 0.3] * meter);
    let a = pose();
    let b = camera();
    close(
        (a.try_then(b).unwrap() * p - (b * a) * p).norm(),
        0. * meter,
    );
    close(
        (b.try_compose(a).unwrap() * p - (b * a) * p).norm(),
        0. * meter,
    );
    let force = Body::vector([2., -1., 3.] * newton);
    let delta = a.rotation().try_then(b.rotation()).unwrap() * force
        - (b.rotation() * a.rotation()) * force;
    assert!(
        Tolerance::new(1e-12 * newton, 0.)
            .unwrap()
            .is_close(delta.norm(), 0. * newton)
    );
    let huge = RigidTransform3::<World, World>::new(
        Rotation3::identity(),
        World::vector([f64::MAX, 0., 0.] * meter),
    );
    assert!(matches!(
        huge.try_then(huge),
        Err(thaum::RotationError::NonFinite)
    ));
}

#[test]
fn yaw_constructor_matches_active_z_rotation_in_both_precisions() {
    let r = FrameRotation::<Body, World>::from_rotation_z(90. * degree).unwrap();
    close(
        (r * Body::vector([1., 0., 0.] * meter) - World::vector([0., 1., 0.] * meter)).norm(),
        0. * meter,
    );
    assert!(FrameRotation::<Body, World>::from_rotation_z(f64::NAN * radian).is_err());
    {
        use thaum_geometry::f32::*;
        let r = FrameRotation::<Body, World>::from_rotation_z(90. * degree).unwrap();
        let d = Body::vector([0.1, 0.2, 0.3] * radian);
        let next = r.retract_body(d).unwrap();
        let tolerance = Tolerance::new(1e-6 * radian, 0.).unwrap();
        assert!(tolerance.is_close((next.difference_body(r).unwrap() - d).norm(), 0. * radian));
        assert!(tolerance.is_close(next.angle_to(r.retract_world(r * d).unwrap()), 0. * radian));
    }
}

macro_rules! convenience_suite {
    ($precision:ident, $tolerance:expr) => {
        mod $precision {
            use super::{Body, World};
            use thaum::RotationError;
            use thaum_geometry::$precision::*;

            #[test]
            fn axes_origins_and_pure_transforms_preserve_frames() {
                let rotations = [
                    FrameRotation::<Body, World>::from_rotation_x(90. * degree).unwrap(),
                    FrameRotation::<Body, World>::from_rotation_y(90. * degree).unwrap(),
                    FrameRotation::<Body, World>::from_rotation_z(90. * degree).unwrap(),
                ];
                let inputs = [[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]];
                let expected = [[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]];
                let origin = Point3::<Body>::origin();
                for ((rotation, input), expected) in rotations.into_iter().zip(inputs).zip(expected)
                {
                    let pose = RigidTransform3::from_rotation(rotation);
                    let mapped: Point3<World> = pose * Body::point(input * meter);
                    assert!(
                        (mapped - World::point(expected * meter))
                            .norm()
                            .in_unit(meter)
                            < $tolerance
                    );
                    assert_eq!(pose * origin, Point3::<World>::origin());
                }
                let shift = Body::vector([1., 2., 3.] * meter);
                let pose = RigidTransform3::<Body, Body>::from_translation(shift);
                assert_eq!(pose * origin - origin, shift);
                let force = Body::vector([2., -1., 3.] * newton);
                assert_eq!(pose.transform_vector(force), force);
                assert_eq!(pose.try_inverse().unwrap() * (pose * origin), origin);
                assert!(
                    FrameRotation::<Body, World>::from_rotation_x($precision::NAN * radian)
                        .is_err()
                );
                assert!(
                    FrameRotation::<Body, World>::from_rotation_y($precision::INFINITY * radian)
                        .is_err()
                );
            }

            #[test]
            fn pose_increments_default_to_the_imported_precision() {
                let delta: PoseIncrement<Body> = PoseIncrement {
                    translation: Body::vector([1., 2., 3.] * meter),
                    rotation: Body::vector([0.; 3] * radian),
                };
                let pose = RigidTransform3::<Body, Body>::identity()
                    .retract_body(delta)
                    .unwrap();
                assert_eq!(pose.translation(), delta.translation);
            }

            #[test]
            fn two_stage_pose_history_reverses_the_signed_turn_in_each_frame() {
                use thaum::{
                    StateError, StateSpace,
                    state::{BodyUpdate, StepPath, WorldUpdate},
                };

                let start = RigidTransform3::<Body, Body>::identity();
                // Noncommuting turns, with a combined angle over half a turn.
                let first = PoseIncrement {
                    translation: Body::vector([1., 0., 0.] * meter),
                    rotation: Body::vector([120., 0., 0.] * degree),
                };
                let last = PoseIncrement {
                    translation: Body::vector([0., 2., 0.] * meter),
                    rotation: Body::vector([90., 90., 0.] * degree),
                };
                let path = StepPath::TwoStages {
                    first,
                    second: last,
                };
                let body = start
                    .retract_body(first)
                    .unwrap()
                    .retract_body(last)
                    .unwrap();
                let world = start
                    .retract_world(first)
                    .unwrap()
                    .retract_world(last)
                    .unwrap();

                let back = StateSpace::<BodyUpdate>::history_difference(start, body, path).unwrap();
                assert!(back.rotation.norm() > 180. * degree);
                let undo_body = body.retract_body(back).unwrap();

                let back =
                    StateSpace::<WorldUpdate>::history_difference(start, world, path).unwrap();
                assert!(back.rotation.norm() > 180. * degree);
                let undo_world = world.retract_world(back).unwrap();

                for undo in [undo_body, undo_world] {
                    assert!(undo.translation().norm().in_unit(meter) < $tolerance);
                    assert!(
                        undo.rotation().angle_to(start.rotation()).in_unit(radian) < $tolerance
                    );
                }

                let half = Body::vector([0., 0., -180.] * degree);
                let r = start.rotation();
                let end = r.retract_body(half).unwrap();
                let reverse =
                    StateSpace::<BodyUpdate>::history_difference(r, end, StepPath::Single(half))
                        .unwrap();
                assert_eq!(reverse, -half);
                assert!(matches!(
                    StateSpace::<BodyUpdate>::history_difference(
                        r,
                        r,
                        StepPath::TwoStages {
                            first: half,
                            second: half
                        }
                    ),
                    Err(StateError::AmbiguousHistory)
                ));
            }

            #[test]
            fn half_turn_slerp_is_independent_of_both_quaternion_signs() {
                for (start, end) in [
                    ([1., 0., 0., 0.], [0., 0., 0., 1.]),
                    ([0., 1., 0., 0.], [0., 0., 1., 0.]),
                ] {
                    let expected =
                        Rotation3::from_quaternion(std::array::from_fn(|i| start[i] + end[i]))
                            .unwrap();
                    for a in [start, start.map(|v| -v)] {
                        for b in [end, end.map(|v| -v)] {
                            let a = Rotation3::from_quaternion(a).unwrap();
                            let b = Rotation3::from_quaternion(b).unwrap();
                            let mid = a.slerp(b, 0.5).unwrap();
                            assert!(mid.angle_to(expected).in_unit(radian) < $tolerance);
                            let a = FrameRotation::<Body, World>::new(a);
                            let b = FrameRotation::<Body, World>::new(b);
                            let reverse_mid = b.slerp(a, 0.5).unwrap().into_unframed();
                            assert!(reverse_mid.angle_to(expected).in_unit(radian) < $tolerance);
                        }
                    }
                }
            }

            #[test]
            fn framed_slerp_takes_the_short_path_and_validates_fraction() {
                let a = FrameRotation::<Body, World>::from_rotation_z(170. * degree).unwrap();
                let b = FrameRotation::<Body, World>::from_rotation_z(-170. * degree).unwrap();
                let opposite = FrameRotation::from_quaternion(b.quaternion().map(|v| -v)).unwrap();
                let expected =
                    FrameRotation::<Body, World>::from_rotation_z(180. * degree).unwrap();
                let halfway: FrameRotation<Body, World> = a.slerp(b, 0.5).unwrap();
                assert!(halfway.angle_to(expected).in_unit(radian) < $tolerance);
                assert!(
                    halfway
                        .angle_to(a.slerp(opposite, 0.5).unwrap())
                        .in_unit(radian)
                        < $tolerance
                );
                assert!(a.slerp(b, 0.).unwrap().angle_to(a).in_unit(radian) < $tolerance);
                assert!(a.slerp(b, 1.).unwrap().angle_to(b).in_unit(radian) < $tolerance);
                assert!(a.slerp(a, 0.5).unwrap().angle_to(a).in_unit(radian) < $tolerance);
                for fraction in [-0.1, 1.1, $precision::NAN, $precision::INFINITY] {
                    assert!(matches!(
                        a.slerp(b, fraction),
                        Err(RotationError::InvalidFraction)
                    ));
                }
            }

            #[test]
            fn checked_geometry_rejects_nonfinite_inputs_and_overflow() {
                let rotation = FrameRotation::<Body, World>::from_rotation_z(45. * degree).unwrap();
                let pose =
                    RigidTransform3::from_parts(rotation, World::vector([1., 2., 3.] * meter));
                let point = Body::point([2., -3., 4.] * meter);
                let mapped: Point3<World> = pose.try_transform_point(point).unwrap();
                let inverse: RigidTransform3<World, Body> = pose.try_inverse().unwrap();
                assert!(
                    (inverse.try_transform_point(mapped).unwrap() - point)
                        .norm()
                        .in_unit(meter)
                        < $tolerance
                );
                let direction = Body::vector([1., 0., 0.]);
                let rotated: Vector3<$precision, World> =
                    rotation.try_transform_vector(direction).unwrap();
                assert!(
                    (rotated - pose.try_transform_vector(direction).unwrap()).norm()
                        < $tolerance as $precision
                );
                assert!(
                    pose.try_transform_point(Body::point([$precision::NAN; 3] * meter))
                        .is_err()
                );
                assert!(
                    rotation
                        .try_transform_vector(Body::vector([$precision::INFINITY; 3]))
                        .is_err()
                );
                let huge = Body::vector([$precision::MAX, $precision::MAX, 0.] * newton);
                assert!(matches!(
                    pose.try_transform_vector(huge),
                    Err(RotationError::NonFinite)
                ));
                let huge_translation = RigidTransform3::from_parts(
                    rotation,
                    World::vector([$precision::MAX, $precision::MAX, 0.] * meter),
                );
                assert!(matches!(
                    huge_translation.try_inverse(),
                    Err(RotationError::NonFinite)
                ));
                let shift = RigidTransform3::<Body, Body>::from_translation(Body::vector(
                    [$precision::MAX, 0., 0.] * meter,
                ));
                assert!(matches!(
                    shift.try_transform_point(Body::point([$precision::MAX, 0., 0.] * meter)),
                    Err(RotationError::NonFinite)
                ));
                let invalid = RigidTransform3::from_parts(
                    rotation,
                    World::vector([$precision::NAN; 3] * meter),
                );
                assert!(invalid.try_inverse().is_err());
                assert!(invalid.try_transform_point(point).is_err());
                // Translation has no part in re-expressing a free vector.
                assert!(invalid.try_transform_vector(direction).is_ok());
            }
        }
    };
}
convenience_suite!(f32, 2e-5);
convenience_suite!(f64, 2e-12);

#[cfg(feature = "nalgebra")]
#[test]
fn nalgebra_can_construct_quantity_zeros() {
    use thaum::num_traits::Zero;
    let single = nalgebra::DMatrix::<thaum::f32::Length>::zeros(2, 3);
    let double = nalgebra::DMatrix::<thaum::f64::Length>::zeros(2, 3);
    assert_eq!(single.shape(), (2, 3));
    assert_eq!(double.shape(), (2, 3));
    assert!(single.iter().all(Zero::is_zero));
    assert!(double.iter().all(Zero::is_zero));
}

#[cfg(feature = "nalgebra")]
#[test]
fn nalgebra_uses_the_same_dimensionless_identities_as_units() {
    use thaum::{One, Zero};
    let numbers = nalgebra::DMatrix::<thaum::Number<f32>>::identity(2, 2);
    let ratios = nalgebra::DMatrix::<thaum::f64::Ratio>::identity(2, 2);
    assert!(numbers[(1, 1)].is_one() && numbers[(0, 1)].is_zero());
    assert!(ratios[(0, 0)].is_one() && ratios[(1, 0)].is_zero());
}

#[test]
fn sum_pose_increments_preserves_small_terms() {
    let motions: [PoseIncrement<World>; 3] = [1e16, 1.0, -1e16].map(|x| PoseIncrement {
        translation: World::vector([x, -x, x] * meter),
        rotation: World::vector([x, x, -x] * radian),
    });
    let motion: PoseIncrement<World> = motions.iter().sum();
    assert_eq!(motion.translation, motions[1].translation);
    assert_eq!(motion.rotation, motions[1].rotation);
}
