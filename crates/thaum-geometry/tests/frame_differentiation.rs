//! Integration tests for frame differentiation.

#![cfg(feature = "autodiff")]

use thaum::{QuantityFamily, StateSpace, family, quantity_space};
use thaum_autodiff::{Dual, SeededState};
use thaum_autodiff::{finite_difference, linearize_state, try_linearize_state};
use thaum_geometry::f64::*;

struct Body;
impl Frame for Body {}
struct World;
impl Frame for World {}

#[test]
fn small_rotations_preserve_large_finite_scaled_axis_derivatives() {
    use thaum_geometry::f32::radian as rad32;

    for seed in [1e307, -1e307] {
        let angle = Dual::new(0.001 * radian, seed * radian);
        let rotation =
            FrameRotation::<Body, World, family::f64::Perturbations>::from_rotation_z(angle)
                .unwrap();
        let derivative = rotation.scaled_axis()[2].tangent.in_unit(radian);
        assert!((derivative / seed - 1.0).abs() < 1e-12);
    }

    for seed in [1e37_f32, -1e37_f32] {
        let angle = Dual::new(0.001_f32 * rad32, seed * rad32);
        let rotation =
            FrameRotation::<Body, World, family::f32::Perturbations>::from_rotation_z(angle)
                .unwrap();
        let derivative = rotation.scaled_axis()[2].tangent.in_unit(rad32);
        assert!((derivative / seed - 1.0).abs() < 1e-5);
    }
}

quantity_space! { struct Input => Rate { offset:Vector3<Length,World>, angle:Angle } }
fn model<Q: QuantityFamily>(s: Input<Q>) -> Result<Point3<World, Q>, thaum::RotationError> {
    let r = FrameRotation::<Body, World, Q>::from_rotation_z(s.angle)?;
    let t = RigidTransform3::from_parts(r, s.offset);
    let p = Body::point([2.0, 0.5, -1.0] * meter);
    // Exercise both differentiated inversion and composition before application.
    let other = RigidTransform3::<World, World>::new(
        Rotation3::from_axis_angle([1.0, 2.0, 3.0].into(), 0.3 * radian).unwrap(),
        World::vector([0.4, -0.3, 0.2] * meter),
    );
    t.try_then(other)?
        .try_inverse()?
        .try_inverse()?
        .try_transform_point(p)
}
#[test]
fn generated_rates_and_point_jacobian_agree_with_finite_differences() {
    for angle in [0.0, 1e-8, 0.3, 2.0] {
        let state: Input = Input {
            offset: World::vector([1.0, 2.0, 3.0] * meter),
            angle: angle * radian,
        };
        let rate = Rate {
            offset: World::vector([0.3, -0.2, 0.1] * meter / second),
            angle: 0.4 * radian / second,
        };
        let ad = try_linearize_state(model::<family::f64::Perturbations>, state).unwrap();
        let fd = finite_difference(
            |s: Input| model(s).unwrap().coordinates(),
            state,
            Input {
                offset: World::vector([1e-4; 3] * meter),
                angle: 1e-5 * radian,
            },
        )
        .unwrap();
        let speed: Vector3<Velocity, World> = ad.jacobian.apply_rate(rate);
        assert!(
            Tolerance::new(2e-9 * meter / second, 0.0)
                .unwrap()
                .is_close(
                    (speed - fd.jacobian.apply_rate(rate)).norm(),
                    0.0 * meter / second
                )
        );
        let next = ad.value.retract(speed * (0.01 * second)).unwrap();
        assert!(Tolerance::new(1e-12 * meter, 0.0).unwrap().is_close(
            (next.difference(ad.value).unwrap() - speed * (0.01 * second)).norm(),
            0.0 * meter
        ));
    }
}
#[test]
fn zero_primal_vectors_keep_their_nonzero_tangent() {
    let r = FrameRotation::<Body, World>::new(
        Rotation3::from_axis_angle([0., 0., 1.].into(), 90. * degree).unwrap(),
    );
    let p = Body::point([0.; 3] * meter);
    let map = linearize_state(
        |p: Point3<Body, family::f64::Perturbations>| {
            let r = <family::f64::Perturbations as QuantityFamily>::constant(r);
            Point3::<World, family::f64::Perturbations>::from_origin_displacement(
                r * p.coordinates(),
            )
        },
        p,
    )
    .unwrap();
    let result = map.jacobian * Body::vector([1., 0., 0.] * meter);
    assert!(Tolerance::new(1e-12 * meter, 0.).unwrap().is_close(
        (result - World::vector([0., 1., 0.] * meter)).norm(),
        0. * meter
    ));
}
#[test]
fn axis_angle_and_normalization_retain_rotation_derivatives() {
    let origin = Body::point([2., 0., 0.] * meter);
    let q = |v, d| thaum::Number::from_inner(Dual::new(v, d));
    let r = FrameRotation::<Body, World, family::f64::Perturbations>::from_axis_angle(
        World::vector(Vector::from_array([q(0., 0.), q(0., 0.), q(2., 0.)])),
        Dual::new(0.3 * radian, 1. * radian),
    )
    .unwrap();
    let value = RigidTransform3::from_parts(
        r,
        World::vector(Vector::from_array([Dual::new(0. * meter, 0. * meter); 3])),
    ) * <family::f64::Perturbations as QuantityFamily>::constant(origin);
    let (_, tangent) = value.split_state();
    let expected = World::vector([-2. * 0.3_f64.sin(), 2. * 0.3_f64.cos(), 0.] * meter);
    assert!(
        Tolerance::new(1e-12 * meter, 0.)
            .unwrap()
            .is_close((tangent - expected).norm(), 0. * meter)
    );
    assert!(
        FrameRotation::<Body, World, family::f64::Perturbations>::from_quaternion([
            q(1., f64::INFINITY),
            q(0., 0.),
            q(0., 0.),
            q(0., 0.)
        ])
        .is_err()
    );
}
#[test]
fn explicit_rotation_and_pose_charts_round_trip() {
    use thaum::state::BodyUpdate as Right;
    let r = FrameRotation::<Body, World>::new(
        Rotation3::from_axis_angle([1., 2., 3.].into(), 0.7 * radian).unwrap(),
    );
    let body = Body::vector([0.1, -0.2, 0.3] * radian);
    let next = r.retract_body(body).unwrap();
    let recovered = next.difference_body(r).unwrap();
    assert!(
        Tolerance::new(1e-12 * radian, 0.)
            .unwrap()
            .is_close((recovered - body).norm(), 0. * radian)
    );
    let by_world = r.retract_world(r * body).unwrap();
    assert!(
        Tolerance::new(1e-12 * radian, 0.)
            .unwrap()
            .is_close(next.angle_to(by_world), 0. * radian)
    );
    let pose = RigidTransform3::from_parts(r, World::vector([2., 3., 4.] * meter));
    let increment = PoseIncrement {
        translation: Body::vector([0.2, -0.1, 0.3] * meter),
        rotation: body,
    };
    let moved = pose.retract_body(increment).unwrap();
    let delta = moved.difference_body(pose).unwrap();
    assert!(Tolerance::new(1e-12 * meter, 0.).unwrap().is_close(
        (delta.translation - increment.translation).norm(),
        0. * meter
    ));
    assert!(
        Tolerance::new(1e-12 * radian, 0.)
            .unwrap()
            .is_close((delta.rotation - increment.rotation).norm(), 0. * radian)
    );
    let world = moved.difference_world(pose).unwrap();
    let again = pose.retract_world(world).unwrap();
    assert!(Tolerance::new(1e-12 * meter, 0.).unwrap().is_close(
        (again.translation() - moved.translation()).norm(),
        0. * meter
    ));
    assert!(StateSpace::<Right>::retract(r, Body::vector([f64::NAN; 3] * radian)).is_err());
    assert!(
        World::point([1.; 3] * meter)
            .retract(World::vector([f64::INFINITY; 3] * meter))
            .is_err()
    );
}
#[test]
fn single_precision_point_jacobian_preserves_precision() {
    use thaum_geometry::f32::*;
    let p = Body::point([1.0, 2.0, 3.0] * meter);
    let local = linearize_state(|p: Point3<Body, family::f32::Perturbations>| p, p).unwrap();
    let delta: Vector3<Length, Body> = local.jacobian * Body::vector([0.1, 0.2, 0.3] * meter);
    assert_eq!(delta, Body::vector([0.1, 0.2, 0.3] * meter));
}

#[test]
fn pose_rates_integrate_to_local_increments_before_updating() {
    use thaum::state::BodyUpdate as Right;
    use thaum_autodiff::PerSecond;
    let pose =
        RigidTransform3::<Body, World>::new(Rotation3::identity(), World::vector([0.; 3] * meter));
    let delta = PoseIncrement {
        translation: Body::vector([0.2, 0., 0.] * meter),
        rotation: Body::vector([0., 0., 0.1] * radian),
    };
    let delta = (delta + delta) * 0.5;
    let rate = PerSecond::over(delta, 0.1 * second);
    let rate = (rate + rate) * 0.5;
    let recovered = rate * (0.1 * second);
    let next = StateSpace::<Right>::retract(pose, recovered).unwrap();
    assert!(Tolerance::new(1e-12 * meter, 0.).unwrap().is_close(
        (next.translation() - World::vector([0.2, 0., 0.] * meter)).norm(),
        0. * meter
    ));
    assert!(
        Tolerance::new(1e-12 * radian, 0.)
            .unwrap()
            .is_close(next.rotation().angle_to(pose.rotation()), 0.1 * radian)
    );
}

#[test]
fn scaled_axis_logarithm_keeps_local_derivatives_at_zero_and_away() {
    for value in [0.0, 1e-8, 0.4] {
        let zero = Dual::new(0.0 * radian, 0.0 * radian);
        let input = World::vector(Vector::from_array([
            zero,
            zero,
            Dual::new(value * radian, 1.0 * radian),
        ]));
        let output =
            FrameRotation::<Body, World, family::f64::Perturbations>::from_scaled_axis(input)
                .unwrap()
                .scaled_axis();
        assert!(
            Tolerance::new(1e-12 * radian, 0.)
                .unwrap()
                .is_close(output[2].value, value * radian)
        );
        assert!(
            Tolerance::new(1e-12 * radian, 0.)
                .unwrap()
                .is_close(output[2].tangent, 1.0 * radian)
        );
    }
}

#[test]
fn local_difference_rejects_unrepresentable_body_translation() {
    let r = FrameRotation::<Body, World>::new(
        Rotation3::from_axis_angle([0., 0., 1.].into(), 45. * degree).unwrap(),
    );
    let reference = RigidTransform3::from_parts(r, World::vector([0.; 3] * meter));
    let value = RigidTransform3::from_parts(r, World::vector([f64::MAX, f64::MAX, 0.] * meter));
    assert!(StateSpace::<thaum::state::BodyUpdate>::difference(value, reference).is_err());
}

#[test]
fn single_precision_transform_derivatives_match_independent_differences() {
    use thaum_geometry::f32::*;
    let state = Input::<family::f32::Values> {
        offset: World::vector([1.0, 2.0, 3.0] * meter),
        angle: 0.4 * radian,
    };
    let rate = Rate::<family::f32::Values> {
        offset: World::vector([0.3, -0.2, 0.1] * meter / second),
        angle: 0.4 * radian / second,
    };
    let ad = try_linearize_state(model::<family::f32::Perturbations>, state).unwrap();
    let fd = finite_difference(
        |s: Input<family::f32::Values>| model(s).unwrap().coordinates(),
        state,
        Input {
            offset: World::vector([1e-2; 3] * meter),
            angle: 1e-2 * radian,
        },
    )
    .unwrap();
    let actual: Vector3<Velocity, World> = ad.jacobian.apply_rate(rate);
    assert!(
        Tolerance::new(1e-4 * meter / second, 0.0)
            .unwrap()
            .is_close(
                (actual - fd.jacobian.apply_rate(rate)).norm(),
                0.0 * meter / second
            )
    );
}

#[test]
fn checked_composition_and_integration_report_derivative_overflow() {
    type Q = family::f64::Perturbations;
    let n = |v, d| thaum::Number::from_inner(Dual::new(v, d));
    // Both the primal unit quaternion and each input derivative are finite.
    let rotation = FrameRotation::<Body, Body, Q>::from_quaternion([
        n(1., 0.),
        n(0., 1.5e308),
        n(0., 0.),
        n(0., 0.),
    ])
    .unwrap();
    assert!(matches!(
        rotation.try_compose(rotation),
        Err(thaum::RotationError::NonFinite)
    ));
    assert!(matches!(
        rotation.try_then(rotation),
        Err(thaum::RotationError::NonFinite)
    ));
    let zero = Dual::new(0. * radian / second, 0. * radian / second);
    let omega = Body::vector([
        Dual::new(0. * radian / second, 1e308 * radian / second),
        zero,
        zero,
    ]);
    let dt = Dual::new(1. * second, 0. * second);
    assert!(matches!(
        rotation.integrate_body(omega, dt),
        Err(thaum::RotationError::NonFinite)
    ));
    assert!(matches!(
        rotation.integrate_world(omega, dt),
        Err(thaum::RotationError::NonFinite)
    ));
    let pose = RigidTransform3::from_parts(
        rotation,
        Body::vector([Dual::new(0. * meter, 0. * meter); 3]),
    );
    assert!(matches!(
        pose.try_compose(pose),
        Err(thaum::RotationError::NonFinite)
    ));
    assert!(
        FrameRotation::<Body, Body, Q>::from_rotation_z(Dual::new(
            0. * radian,
            f64::INFINITY * radian
        ))
        .is_err()
    );
}

#[test]
fn state_jacobian_retains_validation_and_callback_error_contracts() {
    use std::cell::Cell;
    use thaum::DifferentiationError as E;
    use thaum_autodiff::LinearizationError;
    type SeededPoint = Point3<Body, family::f64::Perturbations>;
    let point = Body::point([1., 2., 3.] * meter);
    let calls = Cell::new(0);
    let identity = |p: Point3<Body, family::f64::Perturbations>| {
        calls.set(calls.get() + 1);
        p
    };
    let local = linearize_state(identity, point).unwrap();
    assert_eq!(local.evaluations, 3);
    assert_eq!(calls.get(), 3);
    let shift = Body::vector([0.1, 0.2, 0.3] * meter);
    assert_eq!(local.jacobian * shift, shift);
    calls.set(0);
    assert!(matches!(
        linearize_state(identity, Body::point([f64::NAN; 3] * meter)),
        Err(E::NonFinite)
    ));
    assert_eq!(calls.get(), 0);
    let impure = |p: Point3<Body, family::f64::Perturbations>| {
        calls.set(calls.get() + 1);
        p + Body::vector([Dual::new(calls.get() as f64 * meter, 0. * meter); 3])
    };
    assert!(matches!(
        linearize_state(impure, point),
        Err(E::InconsistentModel)
    ));
    let invalid = |_: Point3<Body, family::f64::Perturbations>| {
        Body::point([Dual::new(1. * meter, f64::INFINITY * meter); 3])
    };
    assert!(matches!(linearize_state(invalid, point), Err(E::NonFinite)));
    let failed = try_linearize_state(
        |_: SeededPoint| Err::<SeededPoint, _>("outside sensor domain"),
        point,
    );
    assert!(matches!(
        failed,
        Err(LinearizationError::Model("outside sensor domain"))
    ));
    let empty = Vector::<Length, 0>::from_array([]);
    assert!(matches!(
        linearize_state(|v: Vector<Dual<Length, Length>, 0>| v, empty),
        Err(E::EmptySpace)
    ));
}

macro_rules! convenience_derivatives {
    ($precision:ident, $tolerance:expr) => {
        mod $precision {
            use super::{Body, World};
            use thaum::{QuantityFamily, RotationError, family};
            use thaum_autodiff::{Dual, SeededState};
            use thaum_geometry::$precision::*;
            type Q = family::$precision::Perturbations;

            #[test]
            fn fixed_points_promote_and_seeded_points_keep_their_derivatives() {
                let rotation = FrameRotation::<Body, World, Q>::from_rotation_z(Dual::new(
                    90. * degree,
                    0.4 * radian,
                ))
                .unwrap();
                let pose = RigidTransform3::from_parts(
                    rotation,
                    World::vector([
                        Dual::new(1. * meter, 0.3 * meter),
                        Dual::new(2. * meter, -0.2 * meter),
                        Dual::new(3. * meter, 0.1 * meter),
                    ]),
                );
                let fixed64 = Body::point([2., 0., 0.] * thaum::f64::meter);
                let fixed32 = Body::point([2., 0., 0.] * thaum::f32::meter);
                let expected = World::point([1., 4., 3.] * meter);
                let fixed_derivative = World::vector([-0.5, -0.2, 0.1] * meter);
                let outputs: [Point3<World, Q>; 6] = [
                    pose.try_transform_point(fixed64).unwrap(),
                    pose.transform_point(fixed64),
                    pose * fixed64,
                    pose.try_transform_point(fixed32).unwrap(),
                    pose.transform_point(fixed32),
                    pose * fixed32,
                ];
                for output in outputs {
                    let (value, derivative) = output.split_state();
                    assert!((value - expected).norm().in_unit(meter) < $tolerance);
                    assert!((derivative - fixed_derivative).norm().in_unit(meter) < $tolerance);
                }

                // Input motion contributes R * dp in addition to the pose derivative.
                let seeded = Body::point([
                    Dual::new(2. * meter, 1. * meter),
                    Dual::new(0. * meter, 2. * meter),
                    Dual::new(0. * meter, 3. * meter),
                ]);
                let expected_derivative = World::vector([-2.5, 0.8, 3.1] * meter);
                for output in [
                    pose.try_transform_point(seeded).unwrap(),
                    pose.transform_point(seeded),
                    pose * seeded,
                ] {
                    let (value, derivative) = output.split_state();
                    assert!((value - expected).norm().in_unit(meter) < $tolerance);
                    assert!((derivative - expected_derivative).norm().in_unit(meter) < $tolerance);
                }
                let invalid = Body::point([Dual::new(0. * meter, $precision::INFINITY * meter); 3]);
                assert!(matches!(
                    pose.try_transform_point(invalid),
                    Err(RotationError::NonFinite)
                ));
                for invalid in [f64::NAN, f64::INFINITY] {
                    assert!(matches!(
                        pose.try_transform_point(Body::point([invalid; 3] * thaum::f64::meter)),
                        Err(RotationError::NonFinite)
                    ));
                }
            }

            #[test]
            fn named_axes_and_pure_transforms_retain_derivatives() {
                let origin = Point3::<Body, Q>::origin();
                let (value, tangent) = origin.split_state();
                assert_eq!(value, Point3::<Body>::origin());
                assert_eq!(tangent, Body::vector([0.; 3] * meter));
                let point = Q::constant(Body::point([2., 3., 4.] * meter));
                let angles: [$precision; 2] = [0., 0.3];
                for angle in angles {
                    let a = Dual::new(angle * radian, 1. * radian);
                    let rotations = [
                        FrameRotation::<Body, World, Q>::from_rotation_x(a).unwrap(),
                        FrameRotation::<Body, World, Q>::from_rotation_y(a).unwrap(),
                        FrameRotation::<Body, World, Q>::from_rotation_z(a).unwrap(),
                    ];
                    let (sin, cos) = angle.sin_cos();
                    let derivatives = [
                        [0., -3. * sin - 4. * cos, 3. * cos - 4. * sin],
                        [-2. * sin + 4. * cos, 0., -2. * cos - 4. * sin],
                        [-2. * sin - 3. * cos, 2. * cos - 3. * sin, 0.],
                    ];
                    for (rotation, expected) in rotations.into_iter().zip(derivatives) {
                        let pose = RigidTransform3::from_rotation(rotation);
                        let mapped = pose.try_transform_point(point).unwrap();
                        let (_, derivative) = mapped.split_state();
                        assert!(
                            (derivative - World::vector(expected * meter))
                                .norm()
                                .in_unit(meter)
                                < $tolerance
                        );
                        let recovered = pose
                            .try_inverse()
                            .unwrap()
                            .try_transform_point(mapped)
                            .unwrap();
                        let (_, derivative) = recovered.split_state();
                        assert!(derivative.norm().in_unit(meter) < $tolerance);
                    }
                }
                let shift = RigidTransform3::<Body, Body, Q>::from_translation(Body::vector(
                    [Dual::new(1. * meter, 2. * meter); 3],
                ));
                let (value, tangent) = shift.try_transform_point(origin).unwrap().split_state();
                assert_eq!(value, Body::point([1.; 3] * meter));
                assert_eq!(tangent, Body::vector([2.; 3] * meter));
            }

            #[test]
            fn checked_application_and_inverse_report_derivative_overflow() {
                let rotation = FrameRotation::<Body, World, Q>::from_rotation_x(Dual::new(
                    0. * radian,
                    ($precision::MAX / 2.) * radian,
                ))
                .unwrap();
                let v = Q::constant(Body::vector([0., 4., 0.] * meter));
                assert!(matches!(
                    rotation.try_transform_vector(v),
                    Err(RotationError::NonFinite)
                ));
                let pose = RigidTransform3::from_parts(
                    rotation,
                    Q::constant(World::vector([0., 4., 0.] * meter)),
                );
                assert!(matches!(pose.try_inverse(), Err(RotationError::NonFinite)));
                assert!(matches!(
                    pose.try_transform_point(Point3::<Body, Q>::from_origin_displacement(v)),
                    Err(RotationError::NonFinite)
                ));
                let large = Dual::new(0. * meter, $precision::MAX * meter);
                let shift =
                    RigidTransform3::<Body, Body, Q>::from_translation(Body::vector([large; 3]));
                assert!(matches!(
                    shift.try_transform_point(Body::point([large; 3])),
                    Err(RotationError::NonFinite)
                ));
                let invalid =
                    Body::vector([Dual::new(0. * meter, $precision::INFINITY * meter); 3]);
                assert!(matches!(
                    rotation.try_transform_vector(invalid),
                    Err(RotationError::NonFinite)
                ));
                let bad_angle = Dual::new(0. * radian, $precision::INFINITY * radian);
                assert!(FrameRotation::<Body, World, Q>::from_rotation_x(bad_angle).is_err());
                assert!(FrameRotation::<Body, World, Q>::from_rotation_y(bad_angle).is_err());
            }
        }
    };
}
convenience_derivatives!(f32, 2e-5);
convenience_derivatives!(f64, 2e-12);

#[test]
fn checked_point_promotion_rejects_overflow_at_the_selected_precision() {
    let huge = Body::point([f64::MAX, 0., 0.] * meter);
    let ordinary = thaum_geometry::f32::RigidTransform3::<Body, Body>::identity();
    let differentiated = RigidTransform3::<Body, Body, family::f32::Perturbations>::identity();
    assert!(matches!(
        ordinary.try_transform_point(huge),
        Err(thaum::RotationError::NonFinite)
    ));
    assert!(matches!(
        differentiated.try_transform_point(huge),
        Err(thaum::RotationError::NonFinite)
    ));
}
