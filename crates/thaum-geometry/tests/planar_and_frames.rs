//! Integration tests for planar and frames.

use std::f64::consts::PI;

use thaum::f64::*;
use thaum::{DbuScale, Tolerance, assert_close};
use thaum_geometry::{
    Aabb2, FramePoints, FrameRotation, FrameRotation2, Point2, Rect2, RigidTransform2,
    RigidTransform3, Rotation2, Rotation3, RotationError,
};

struct World;
impl thaum::Frame for World {}

struct Local;
impl thaum::Frame for Local {}

#[test]
fn point2_and_rect2_floating_length_operations() {
    let mm_tol = Tolerance::new(1e-12 * millimeter, 0.0).unwrap();
    let area_tol = Tolerance::new(1e-12 * square_millimeter, 0.0).unwrap();

    let p0 = Point2::<Length, World>::new(1.0 * millimeter, 2.0 * millimeter);
    let p1 = Point2::<Length, World>::new(4.0 * millimeter, 6.0 * millimeter);
    let disp = p1 - p0;
    assert_eq!(disp.into_array(), [3.0 * millimeter, 4.0 * millimeter]);
    assert_eq!(p0 + disp, p1);
    assert_close!(p0.distance(p1), 5.0 * millimeter, mm_tol);

    let r1 = Rect2::from_corners(p1, p0).unwrap();
    assert_eq!(r1.min(), p0);
    assert_eq!(r1.max(), p1);
    assert_close!(r1.width(), 3.0 * millimeter, mm_tol);
    assert_close!(r1.height(), 4.0 * millimeter, mm_tol);
    assert_close!(r1.area(), 12.0 * square_millimeter, area_tol);
    assert_close!(r1.perimeter(), 14.0 * millimeter, mm_tol);
    assert_eq!(
        r1.center(),
        Point2::<Length, World>::new(2.5 * millimeter, 4.0 * millimeter)
    );

    let r2: Aabb2<Length, World> = Rect2::from_xywh(
        7.0 * millimeter,
        10.0 * millimeter,
        2.0 * millimeter,
        3.0 * millimeter,
    )
    .unwrap();
    assert!(!r1.touches(r2));
    assert!(r1.intersection(r2).is_none());
    let (dx, dy) = r1.axis_separation(r2);
    assert_close!(dx, 3.0 * millimeter, mm_tol);
    assert_close!(dy, 4.0 * millimeter, mm_tol);
    assert_close!(r1.manhattan_distance_to(r2), 7.0 * millimeter, mm_tol);
    assert_close!(r1.distance_to(r2), 5.0 * millimeter, mm_tol);

    let inflated = r1.expand(1.0 * millimeter).unwrap();
    assert_eq!(
        inflated.min(),
        Point2::new(0.0 * millimeter, 1.0 * millimeter)
    );
    assert_eq!(
        inflated.max(),
        Point2::new(5.0 * millimeter, 7.0 * millimeter)
    );
    assert!(inflated.contains_rect(r1));
    assert!(r1.expand(-2.0 * millimeter).is_none());
}

#[test]
fn rect2_integer_dbu_and_dbu_scale_conversions() {
    type DbuLen = thaum::Quantity<thaum::kinds::Length, i64>;
    let nm_tol = Tolerance::new(1e-18 * meter, 0.0).unwrap();
    let scale = DbuScale::new(1.0 * nanometer).unwrap();

    let min_dbu = Point2::<DbuLen, Local>::new(DbuLen::from_raw(100), DbuLen::from_raw(250));
    let max_dbu = Point2::<DbuLen, Local>::new(DbuLen::from_raw(600), DbuLen::from_raw(750));
    let box_dbu = Rect2::new(min_dbu, max_dbu).unwrap();
    assert_eq!(box_dbu.width(), DbuLen::from_raw(500));
    assert_eq!(box_dbu.height(), DbuLen::from_raw(500));
    assert!(!box_dbu.is_degenerate());

    let len_rect = box_dbu.to_length_rect(scale);
    assert_close!(len_rect.min_x(), 100.0 * nanometer, nm_tol);
    assert_close!(len_rect.max_y(), 750.0 * nanometer, nm_tol);

    let fractional = Rect2::new(
        Point2::<Length, Local>::new(100.2 * nanometer, 250.8 * nanometer),
        Point2::<Length, Local>::new(599.1 * nanometer, 749.9 * nanometer),
    )
    .unwrap();
    let outward = Rect2::from_length_rect_outward(fractional, scale).unwrap();
    assert_eq!(outward.min_x(), DbuLen::from_raw(100));
    assert_eq!(outward.min_y(), DbuLen::from_raw(250));
    assert_eq!(outward.max_x(), DbuLen::from_raw(600));
    assert_eq!(outward.max_y(), DbuLen::from_raw(750));
}

#[test]
fn rotation2_and_rigid_transform2_compose_and_invert() {
    let m_tol = Tolerance::new(1e-12 * meter, 0.0).unwrap();
    let ang_tol = Tolerance::new(1e-12 * radian, 0.0).unwrap();

    let r = Rotation2::<f64>::from_angle(90.0 * degree).unwrap();
    let v = Vector::from_array([2.0 * meter, 0.0 * meter]);
    let rotated = r * v;
    assert_close!(rotated[0], 0.0 * meter, m_tol);
    assert_close!(rotated[1], 2.0 * meter, m_tol);

    let r_half = Rotation2::identity().slerp(r, 0.5).unwrap();
    assert_close!(r_half.angle(), 45.0 * degree, ang_tol);
    assert_close!(r_half.then(r_half), r, ang_tol);

    let rot = FrameRotation2::<Local, World, f64>::from_angle(90.0 * degree).unwrap();
    let trans = Vector::from_array([10.0 * meter, 20.0 * meter]).assert_frame::<World>();
    let tf = RigidTransform2::from_parts(rot, trans);
    let p_local = Point2::<Length, Local>::new(3.0 * meter, 1.0 * meter);
    let p_world = tf * p_local;
    assert_close!(p_world.x, 9.0 * meter, m_tol);
    assert_close!(p_world.y, 23.0 * meter, m_tol);

    let back = tf.inverse() * p_world;
    assert_close!(back.x, p_local.x, m_tol);
    assert_close!(back.y, p_local.y, m_tol);

    let rect_local =
        Rect2::<Length, Local>::from_xywh(0.0 * meter, 0.0 * meter, 2.0 * meter, 4.0 * meter)
            .unwrap();
    let aabb_world = tf.transform_rect_aabb(rect_local).unwrap();
    assert_close!(aabb_world.min_x(), 6.0 * meter, m_tol);
    assert_close!(aabb_world.max_x(), 10.0 * meter, m_tol);
    assert_close!(aabb_world.min_y(), 20.0 * meter, m_tol);
    assert_close!(aabb_world.max_y(), 22.0 * meter, m_tol);
}

#[test]
fn rotation3_slerp_near_identity_avoids_nlerp_cliff() {
    // At dot = 0.9996, angle = 2 * acos(0.9996) ≈ 0.05657 rad (3.24 deg).
    // Previously NLERP kicked in at dot > 0.9995 with ~1e-6 rad midpoint/quarter error!
    let theta = 2.0 * 0.9996_f64.acos();
    let z = Vector::from_array([0.0, 0.0, 1.0]);
    let x = Vector::from_array([1.0, 0.0, 0.0]);
    let a = Rotation3::<f64>::identity();
    let b = Rotation3::<f64>::from_axis_angle(z, theta * radian).unwrap();

    for t in [0.1, 0.25, 0.5, 0.75, 0.9] {
        let interp = a.slerp(b, t).unwrap();
        let exact = Rotation3::<f64>::from_axis_angle(z, (t * theta) * radian).unwrap();
        let err = interp.angle_to(exact).in_unit(radian);
        assert!(
            err < 1e-14,
            "slerp error at t={t} was {err} rad (expected < 1e-14)"
        );
    }

    // Ultra-small angle (1e-10 rad) also stays accurate and normalized.
    let tiny = Rotation3::<f64>::from_axis_angle(x, 1e-10 * radian).unwrap();
    let half_tiny = a.slerp(tiny, 0.5).unwrap();
    let expected_tiny = Rotation3::<f64>::from_axis_angle(x, 0.5e-10 * radian).unwrap();
    assert!(half_tiny.angle_to(expected_tiny).in_unit(radian) < 1e-15);
}

#[test]
fn rotation3_from_matrix_and_rotation_between_and_then() {
    let ang_tol = Tolerance::new(1e-12 * radian, 0.0).unwrap();
    let m_tol = Tolerance::new(1e-14 * meter, 0.0).unwrap();

    let axes = [
        ([1.0, 0.0, 0.0], 0.0),
        ([1.0, 0.0, 0.0], PI),
        ([0.0, 1.0, 0.0], PI),
        ([0.0, 0.0, 1.0], PI),
        ([1.0, 2.0, 3.0], 1.2345),
        ([-2.0, 1.0, -0.5], 2.7),
    ];
    for (axis, angle) in axes {
        let rot =
            Rotation3::<f64>::from_axis_angle(Vector::from_array(axis), angle * radian).unwrap();
        let mat = rot.to_matrix();
        let recovered = Rotation3::<f64>::from_matrix(mat).unwrap();
        assert_close!(recovered, rot, ang_tol);
    }

    // Reject reflection (det = -1) and non-orthogonal matrix.
    let reflection = Matrix::from_array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    assert!(Rotation3::<f64>::from_matrix(reflection).is_err());
    let shear = Matrix::from_array([[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    assert!(Rotation3::<f64>::from_matrix(shear).is_err());

    // rotation_between: general, parallel, anti-parallel, zero.
    let from = Vector::from_array([1.0 * meter, 0.0 * meter, 0.0 * meter]);
    let to = Vector::from_array([0.0 * meter, 2.0 * meter, 0.0 * meter]);
    let rot = Rotation3::rotation_between(from, to).unwrap();
    let aligned = rot * from;
    assert_close!(aligned[0], 0.0 * meter, m_tol);
    assert_close!(aligned[1], 1.0 * meter, m_tol);

    let opp = Vector::from_array([-3.0 * meter, 0.0 * meter, 0.0 * meter]);
    let flip = Rotation3::rotation_between(from, opp).unwrap();
    let flipped = flip * from;
    assert_close!(flipped[0], -1.0 * meter, m_tol);
    assert_close!(flipped[1], 0.0 * meter, m_tol);
    assert_close!(flipped[2], 0.0 * meter, m_tol);

    // `then` reading-order composition: r1.then(r2) == r2 * r1.
    let r1 = Rotation3::<f64>::from_axis_angle(Vector::from_array([1.0, 0.0, 0.0]), 30.0 * degree)
        .unwrap();
    let r2 = Rotation3::<f64>::from_axis_angle(Vector::from_array([0.0, 1.0, 0.0]), 45.0 * degree)
        .unwrap();
    assert_close!(r1.then(r2), r2 * r1, ang_tol);
}

#[test]
fn frame_rotation_and_rigid_transform3_new_methods() {
    let ang_tol = Tolerance::new(1e-12 * radian, 0.0).unwrap();
    let m_tol = Tolerance::new(1e-12 * meter, 0.0).unwrap();
    let z_world = Vector::from_array([0.0, 0.0, 1.0]).assert_frame::<World>();

    let rot = FrameRotation::<Local, World>::from_axis_angle(z_world, 90.0 * degree).unwrap();
    let mat = rot.to_matrix();
    let back = FrameRotation::<Local, World>::from_matrix(mat).unwrap();
    assert_close!(back, rot, ang_tol);

    let a = Vector::from_array([1.0 * meter, 0.0 * meter, 0.0 * meter]).assert_frame::<Local>();
    let b = Vector::from_array([0.0 * meter, 1.0 * meter, 0.0 * meter]).assert_frame::<World>();
    let between = FrameRotation::<Local, World>::rotation_between(a, b).unwrap();
    let rotated = between * a;
    assert_close!(rotated[1], 1.0 * meter, m_tol);

    // RigidTransform3::try_from_parts rejects NaN/Inf translation.
    let nan_trans =
        Vector::from_array([f64::NAN * meter, 0.0 * meter, 0.0 * meter]).assert_frame::<World>();
    assert!(matches!(
        RigidTransform3::<Local, World>::try_from_parts(rot, nan_trans),
        Err(RotationError::NonFinite)
    ));

    let t0 = RigidTransform3::<Local, World>::from_parts(
        FrameRotation::from_axis_angle(z_world, 0.0 * degree).unwrap(),
        Vector::from_array([0.0 * meter, 0.0 * meter, 0.0 * meter]).assert_frame::<World>(),
    );
    let t1 = RigidTransform3::<Local, World>::from_parts(
        rot,
        Vector::from_array([10.0 * meter, 20.0 * meter, 30.0 * meter]).assert_frame::<World>(),
    );
    let mid = t0.slerp(t1, 0.5).unwrap();
    let p_origin = Local::point([0.0 * meter, 0.0 * meter, 0.0 * meter]);
    let p_mid = mid * p_origin;
    let coords = p_mid.coordinates().into_array();
    assert_close!(coords[0], 5.0 * meter, m_tol);
    assert_close!(coords[1], 10.0 * meter, m_tol);
    assert_close!(coords[2], 15.0 * meter, m_tol);
    assert_close!(
        mid.rotation().into_unframed(),
        Rotation3::<f64>::from_axis_angle(Vector::from_array([0.0, 0.0, 1.0]), 45.0 * degree)
            .unwrap(),
        ang_tol
    );
}
