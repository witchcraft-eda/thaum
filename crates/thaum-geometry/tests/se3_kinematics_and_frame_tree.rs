//! Integration tests for se3 kinematics and frame tree.

use thaum::{Coordinate, Zero};
use thaum_geometry::RotationError;
use thaum_geometry::f64::*;

struct World;
impl Frame for World {}

struct Body;
impl Frame for Body {}

#[cfg(feature = "alloc")]
struct Sensor;
#[cfg(feature = "alloc")]
impl Frame for Sensor {}

#[cfg(feature = "alloc")]
struct Tripod;
#[cfg(feature = "alloc")]
impl Frame for Tripod {}

struct Camera;
impl Frame for Camera {}

fn make_transform<A, B>(
    axis: [f64; 3],
    angle_rad: f64,
    translation_m: [f64; 3],
) -> RigidTransform3<A, B> {
    let rot = FrameRotation::<A, B>::from_axis_angle(
        Vector::from_array(axis).assert_frame(),
        angle_rad * radian,
    )
    .expect("valid axis-angle");
    let trans = Vector::from_array(translation_m.map(|v| v * meter)).assert_frame();

    RigidTransform3::from_parts(rot, trans)
}

fn transform_error<A, B>(a: RigidTransform3<A, B>, b: RigidTransform3<A, B>) -> (f64, f64) {
    let angle_err = a.rotation().angle_to(b.rotation()).into_si();
    let trans_err = (a.translation() - b.translation()).norm().into_si();

    (angle_err, trans_err)
}

fn twist_error<F>(a: Se3Twist<F>, b: Se3Twist<F>) -> (f64, f64) {
    let lin_err = (a.linear - b.linear).norm().into_si();
    let ang_err = (a.angular - b.angular).norm().into_si();

    (lin_err, ang_err)
}

fn spatial_velocity_error<F>(a: SpatialVelocity<F>, b: SpatialVelocity<F>) -> (f64, f64) {
    let lin_err = (a.linear - b.linear).norm().into_si();
    let ang_err = (a.angular - b.angular).norm().into_si();

    (lin_err, ang_err)
}

fn spatial_force_error<F>(a: SpatialForce<F>, b: SpatialForce<F>) -> (f64, f64) {
    let force_err = (a.force - b.force).norm().into_si();
    let torque_err = (a.torque - b.torque).norm().into_si();

    (force_err, torque_err)
}

fn mat6_mul(a: [[f64; 6]; 6], b: [[f64; 6]; 6]) -> [[f64; 6]; 6] {
    core::array::from_fn(|i| core::array::from_fn(|j| (0..6).map(|k| a[i][k] * b[k][j]).sum()))
}

fn mat6_max_diff(a: [[f64; 6]; 6], b: [[f64; 6]; 6]) -> f64 {
    a.iter()
        .zip(b.iter())
        .flat_map(|(ra, rb)| ra.iter().zip(rb.iter()))
        .fold(0.0_f64, |acc, (va, vb)| acc.max((va - vb).abs()))
}

#[test]
fn se3_exp_log_roundtrip_across_angle_regimes() {
    let cases = [
        ("zero", [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        ("pure_translation", [1.5, -2.25, 3.75], [0.0, 0.0, 0.0]),
        (
            "tiny_1e-8",
            [0.7, -1.2, 0.4],
            [0.6e-8, -0.5e-8, 0.6244998e-8],
        ),
        (
            "below_taylor_cutoff",
            [2.0, -1.0, 0.5],
            [0.02, -0.03, 0.032],
        ),
        (
            "above_taylor_cutoff",
            [2.0, -1.0, 0.5],
            [0.025, -0.035, 0.03],
        ),
        ("moderate", [-1.3, 2.7, -0.8], [0.4, -0.9, 0.65]),
        ("large_near_pi", [3.1, -0.9, 1.4], [1.7, -1.8, 1.72]),
    ];

    for (label, lin, ang) in cases {
        let xi = Se3Twist::<World>::new(World::vector(lin * meter), World::vector(ang * radian));

        let t = RigidTransform3::<Body, World>::exp(xi).expect("valid exp");
        let xi_back = t.log().expect("valid log");
        let t_back = RigidTransform3::<Body, World>::exp(xi_back).expect("valid re-exp");

        let (lin_err, ang_err) = twist_error(xi, xi_back);
        let (rot_err, trans_err) = transform_error(t, t_back);

        assert!(
            lin_err < 1e-13 && ang_err < 1e-13,
            "case {label}: twist round-trip error ({lin_err}, {ang_err})"
        );
        assert!(
            rot_err < 1e-13 && trans_err < 1e-13,
            "case {label}: transform round-trip error ({rot_err}, {trans_err})"
        );
    }

    let id = RigidTransform3::<World, World>::identity();
    let id_log = id.log().expect("identity log");
    assert!(id_log.is_zero());

    let bad_twist = Se3Twist::<World>::new(
        World::vector([f64::NAN, 0.0, 0.0] * meter),
        World::vector([0.0, 0.0, 0.0] * radian),
    );
    assert_eq!(
        RigidTransform3::<Body, World>::exp(bad_twist).unwrap_err(),
        RotationError::NonFinite
    );
}

#[test]
fn se3_adjoint_homomorphism_inverse_and_conjugation() {
    let t1 = make_transform::<Body, World>([1.0, -2.0, 0.5], 0.85, [1.2, -0.7, 2.4]);
    let t2 = make_transform::<World, Camera>([-0.4, 0.9, 1.3], 1.45, [-0.5, 3.1, -1.8]);
    let t12 = t2 * t1;

    let ad1 = t1.adjoint_matrix();
    let ad2 = t2.adjoint_matrix();
    let ad12 = t12.adjoint_matrix();
    let ad_prod = mat6_mul(ad2, ad1);

    assert!(
        mat6_max_diff(ad12, ad_prod) < 1e-13,
        "Ad(T2 * T1) != Ad(T2) * Ad(T1)"
    );

    let ad1_inv = t1.inverse().adjoint_matrix();
    let prod_inv = mat6_mul(ad1, ad1_inv);
    let eye6: [[f64; 6]; 6] =
        core::array::from_fn(|i| core::array::from_fn(|j| if i == j { 1.0 } else { 0.0 }));

    assert!(
        mat6_max_diff(prod_inv, eye6) < 1e-13,
        "Ad(T) * Ad(T^-1) != I_6"
    );

    let xi_body = Se3Twist::<Body>::new(
        Body::vector([0.4, -0.6, 0.9] * meter),
        Body::vector([0.2, 0.5, -0.3] * radian),
    );

    let lhs = t1 * RigidTransform3::<Body, Body>::exp(xi_body).unwrap() * t1.inverse();
    let xi_world = t1.adjoint_twist(xi_body);
    let rhs = RigidTransform3::<World, World>::exp(xi_world).unwrap();

    let (rot_err, trans_err) = transform_error(lhs, rhs);
    assert!(rot_err < 1e-13 && trans_err < 1e-13);

    let xi_vec = [
        xi_body.linear[0].into_si(),
        xi_body.linear[1].into_si(),
        xi_body.linear[2].into_si(),
        xi_body.angular[0].into_si(),
        xi_body.angular[1].into_si(),
        xi_body.angular[2].into_si(),
    ];
    let expected: [f64; 6] = core::array::from_fn(|i| (0..6).map(|j| ad1[i][j] * xi_vec[j]).sum());

    let expected_twist = Se3Twist::<World>::new(
        World::vector([expected[0], expected[1], expected[2]] * meter),
        World::vector([expected[3], expected[4], expected[5]] * radian),
    );
    let (lin_err, ang_err) = twist_error(xi_world, expected_twist);
    assert!(lin_err < 1e-14 && ang_err < 1e-14);
}

#[test]
fn bch_so3_and_se3_achieve_fourth_order_accuracy() {
    let dir_a_ang = [0.6, -0.5, 0.624_499_8];
    let dir_b_ang = [-0.4, 0.8, 0.447_213_6];
    let dir_a_lin = [1.0, -0.7, 0.5];
    let dir_b_lin = [-0.6, 0.9, -0.8];

    let eval_so3_err = |scale: f64| -> f64 {
        let a = World::vector(dir_a_ang.map(|v| v * scale * radian));
        let b = World::vector(dir_b_ang.map(|v| v * scale * radian));

        let exact = (FrameRotation::<World, World>::from_scaled_axis(a).unwrap()
            * FrameRotation::<World, World>::from_scaled_axis(b).unwrap())
        .scaled_axis();
        let approx = so3_bch(a, b);

        (exact - approx).norm().into_si()
    };

    let so3_err_big = eval_so3_err(0.05);
    let so3_err_small = eval_so3_err(0.005);

    assert!(so3_err_big < 1e-7, "so3_bch(0.05) error = {so3_err_big}");
    assert!(
        so3_err_small < 1e-11,
        "so3_bch(0.005) error = {so3_err_small}"
    );
    assert!(
        so3_err_big / so3_err_small > 5e4,
        "expected O(h^5) scaling (~1e5), got {}",
        so3_err_big / so3_err_small
    );

    let eval_se3_err = |scale: f64| -> f64 {
        let a = Se3Twist::<World>::new(
            World::vector(dir_a_lin.map(|v| v * scale * meter)),
            World::vector(dir_a_ang.map(|v| v * scale * radian)),
        );
        let b = Se3Twist::<World>::new(
            World::vector(dir_b_lin.map(|v| v * scale * meter)),
            World::vector(dir_b_ang.map(|v| v * scale * radian)),
        );

        let exact = (RigidTransform3::<World, World>::exp(a).unwrap()
            * RigidTransform3::<World, World>::exp(b).unwrap())
        .log()
        .unwrap();
        let approx = se3_bch(a, b);
        let (lin_err, ang_err) = twist_error(exact, approx);

        lin_err.hypot(ang_err)
    };

    let se3_err_big = eval_se3_err(0.05);
    let se3_err_small = eval_se3_err(0.005);

    assert!(se3_err_big < 1e-7, "se3_bch(0.05) error = {se3_err_big}");
    assert!(
        se3_err_small < 1e-11,
        "se3_bch(0.005) error = {se3_err_small}"
    );
    assert!(
        se3_err_big / se3_err_small > 5e4,
        "expected O(h^5) scaling (~1e5), got {}",
        se3_err_big / se3_err_small
    );
}

#[test]
fn dual_quaternion_isomorphism_inverse_points_and_sclerp() {
    let t_bw = make_transform::<Body, World>([1.0, 2.0, -1.0], 1.1, [2.0, -1.5, 0.8]);
    let t_wc = make_transform::<World, Camera>([-0.5, 1.0, 2.0], 0.75, [-1.2, 0.4, 3.3]);
    let t_bc = t_wc * t_bw;

    let dq_bw = DualQuaternion::from_rigid_transform(t_bw).unwrap();
    let dq_wc = DualQuaternion::from_rigid_transform(t_wc).unwrap();
    let dq_bc = dq_wc * dq_bw;

    let real = dq_bc.real_part();
    let dual = dq_bc.dual_part();
    let norm_sq: f64 = real.iter().map(|v| v * v).sum();
    let ortho: f64 = real.iter().zip(dual).map(|(r, d)| r * d).sum();

    assert!((norm_sq - 1.0).abs() < 1e-14);
    assert!(ortho.abs() < 1e-14);

    let t_bc_from_dq = dq_bc.to_rigid_transform().unwrap();
    let (rot_err, trans_err) = transform_error(t_bc, t_bc_from_dq);
    assert!(rot_err < 1e-13 && trans_err < 1e-13);

    let p_body = Body::point([0.7, -2.3, 1.9] * meter);
    let p_cam_rigid = t_bc * p_body;
    let p_cam_dq = dq_bc.transform_point(p_body);
    let p_cam_mul = dq_bc * p_body;

    assert!((p_cam_rigid - p_cam_dq).norm().into_si() < 1e-13);
    assert!((p_cam_rigid - p_cam_mul).norm().into_si() < 1e-13);

    let inv_err = transform_error(
        dq_bw.inverse().to_rigid_transform().unwrap(),
        t_bw.inverse(),
    );
    assert!(inv_err.0 < 1e-13 && inv_err.1 < 1e-13);

    let id_roundtrip = (dq_bw * dq_bw.inverse()).to_rigid_transform().unwrap();
    let id_err = transform_error(id_roundtrip, RigidTransform3::<World, World>::identity());
    assert!(id_err.0 < 1e-13 && id_err.1 < 1e-13);

    // ScLERP matches Se3Geodesic and is invariant to double-cover sign flip.
    let t0 = make_transform::<Body, World>([0.2, -0.7, 0.6], 0.4, [1.0, -2.0, 0.5]);
    let t1 = make_transform::<Body, World>([-0.8, 0.3, 0.5], 2.3, [-2.5, 1.5, 4.0]);

    let dq0 = DualQuaternion::from_rigid_transform(t0).unwrap();
    let dq1 = DualQuaternion::from_rigid_transform(t1).unwrap();
    let dq1_neg = DualQuaternion::<Body, World>::from_real_dual(
        dq1.real_part().map(|v| -v),
        dq1.dual_part().map(|v| -v),
    )
    .unwrap();
    let geo = Se3Geodesic::new(t0, t1).unwrap();

    for u in [0.0, 0.25, 0.5, 0.75, 1.0] {
        let s_dq = dq0.sclerp(dq1, u).unwrap().to_rigid_transform().unwrap();
        let s_dq_neg = dq0
            .sclerp(dq1_neg, u)
            .unwrap()
            .to_rigid_transform()
            .unwrap();
        let s_geo = geo.sample(u).unwrap();

        let (r1, t1_err) = transform_error(s_dq, s_geo);
        let (r2, t2_err) = transform_error(s_dq_neg, s_geo);

        assert!(r1 < 1e-13 && t1_err < 1e-13, "u={u}: ({r1}, {t1_err})");
        assert!(
            r2 < 1e-13 && t2_err < 1e-13,
            "u={u} flipped: ({r2}, {t2_err})"
        );
    }

    // Pure translation ScLERP (zero rotation) stays exact.
    let p0 =
        RigidTransform3::<World, World>::from_translation(World::vector([1.0, 2.0, 3.0] * meter));
    let p1 =
        RigidTransform3::<World, World>::from_translation(World::vector([5.0, -2.0, 7.0] * meter));
    let mid = DualQuaternion::from_rigid_transform(p0)
        .unwrap()
        .sclerp(DualQuaternion::from_rigid_transform(p1).unwrap(), 0.25)
        .unwrap()
        .to_rigid_transform()
        .unwrap();
    let expected_mid =
        RigidTransform3::<World, World>::from_translation(World::vector([2.0, 1.0, 4.0] * meter));
    let (r_err, t_err) = transform_error(mid, expected_mid);
    assert!(r_err < 1e-14 && t_err < 1e-14);

    assert_eq!(
        dq0.sclerp(dq1, -0.01).unwrap_err(),
        RotationError::InvalidFraction
    );
    assert_eq!(
        dq0.sclerp(dq1, 1.01).unwrap_err(),
        RotationError::InvalidFraction
    );
    assert_eq!(
        dq0.sclerp(dq1, f64::NAN).unwrap_err(),
        RotationError::InvalidFraction
    );
}

#[test]
fn geodesics_endpoints_and_analytic_velocities() {
    let r0 = FrameRotation::<Body, World>::from_axis_angle(
        World::vector([0.3, 0.8, -0.5]),
        0.5 * radian,
    )
    .unwrap();
    let r1 = FrameRotation::<Body, World>::from_axis_angle(
        World::vector([-0.6, 0.4, 0.7]),
        2.1 * radian,
    )
    .unwrap();
    let duration = 2.5 * second;

    let so3_geo = So3Geodesic::new(r0, r1).unwrap();
    assert!(so3_geo.sample(0.0).unwrap().angle_to(r0).into_si() < 1e-14);
    assert!(so3_geo.sample(1.0).unwrap().angle_to(r1).into_si() < 1e-14);

    let omega_body = so3_geo.angular_velocity(duration).unwrap();
    let h = 1e-6;
    let r_plus = so3_geo.sample(0.4 + h).unwrap();
    let r_minus = so3_geo.sample(0.4 - h).unwrap();
    let omega_fd = (r_minus.inverse() * r_plus).scaled_axis() / (2.0 * h * duration);

    assert!((omega_body - omega_fd).norm().into_si() < 1e-9);

    let t0 = make_transform::<Body, World>([0.3, 0.8, -0.5], 0.5, [1.2, -0.4, 2.1]);
    let t1 = make_transform::<Body, World>([-0.6, 0.4, 0.7], 2.1, [-1.5, 3.0, -0.7]);
    let se3_geo = Se3Geodesic::new(t0, t1).unwrap();

    let (r_start, t_start) = transform_error(se3_geo.sample(0.0).unwrap(), t0);
    let (r_end, t_end) = transform_error(se3_geo.sample(1.0).unwrap(), t1);
    assert!(r_start < 1e-14 && t_start < 1e-14);
    assert!(r_end < 1e-13 && t_end < 1e-13);

    let v_spatial = se3_geo.spatial_velocity(duration).unwrap();
    let t_plus = se3_geo.sample(0.6 + h).unwrap();
    let t_minus = se3_geo.sample(0.6 - h).unwrap();
    let delta_xi = (t_plus * t_minus.inverse()).log().unwrap();
    let v_fd = SpatialVelocity::new(
        delta_xi.linear / (2.0 * h * duration),
        delta_xi.angular / (2.0 * h * duration),
    );
    let (lin_err, ang_err) = spatial_velocity_error(v_spatial, v_fd);

    assert!(lin_err < 1e-9 && ang_err < 1e-9);
    assert_eq!(
        se3_geo.spatial_velocity(0.0 * second).unwrap_err(),
        RotationError::InvalidFraction
    );
    assert_eq!(
        se3_geo.spatial_velocity(f64::NAN * second).unwrap_err(),
        RotationError::NonFinite
    );
}

#[cfg(feature = "alloc")]
#[test]
fn so3_cubic_spline_continuity_and_analytic_velocity() {
    let dt = 0.8 * second;
    let controls = vec![
        FrameRotation::<Body, World>::from_axis_angle(World::vector([1.0, 0.0, 0.0]), 0.1 * radian)
            .unwrap(),
        FrameRotation::<Body, World>::from_axis_angle(World::vector([0.2, 1.0, 0.3]), 0.6 * radian)
            .unwrap(),
        FrameRotation::<Body, World>::from_axis_angle(
            World::vector([-0.4, 0.5, 1.0]),
            1.2 * radian,
        )
        .unwrap(),
        FrameRotation::<Body, World>::from_axis_angle(
            World::vector([0.8, -0.3, 0.4]),
            1.7 * radian,
        )
        .unwrap(),
        FrameRotation::<Body, World>::from_axis_angle(
            World::vector([-0.2, -0.9, 0.5]),
            2.1 * radian,
        )
        .unwrap(),
        FrameRotation::<Body, World>::from_axis_angle(
            World::vector([0.5, 0.4, -0.8]),
            1.4 * radian,
        )
        .unwrap(),
    ];

    let spline = So3CubicSpline::new(controls.clone(), dt).unwrap();
    assert_eq!(spline.segment_count(), 3);
    assert!((spline.total_duration() - 2.4 * second).into_si().abs() < 1e-14);

    // Analytic angular velocity matches central SO(3) finite differences.
    let h = 1e-5 * second;
    for t_s in [0.15, 0.55, 0.8, 1.15, 1.6, 2.05] {
        let t = t_s * second;
        let omega = spline.angular_velocity(t).unwrap();
        let r_plus = spline.sample(t + h).unwrap();
        let r_minus = spline.sample(t - h).unwrap();
        let omega_fd = (r_plus * r_minus.inverse()).scaled_axis() / (2.0 * h);

        let err = (omega - omega_fd).norm().into_si();
        assert!(err < 1e-8, "t={t_s}: angular velocity FD error = {err}");
    }

    // C^0, C^1, and C^2 continuity across interior knots (t = 0.8s, 1.6s).
    let eps = 1e-8 * second;
    let h_acc = 1e-6 * second;
    for knot_s in [0.8, 1.6] {
        let knot = knot_s * second;

        let r_left = spline.sample(knot - eps).unwrap();
        let r_at = spline.sample(knot).unwrap();
        let r_right = spline.sample(knot + eps).unwrap();
        assert!(r_left.angle_to(r_at).into_si() < 1e-6);
        assert!(r_right.angle_to(r_at).into_si() < 1e-6);

        let w_left = spline.angular_velocity(knot - eps).unwrap();
        let w_at = spline.angular_velocity(knot).unwrap();
        let w_right = spline.angular_velocity(knot + eps).unwrap();
        assert!((w_left - w_at).norm().into_si() < 1e-6);
        assert!((w_right - w_at).norm().into_si() < 1e-6);

        let alpha_left = (spline.angular_velocity(knot).unwrap()
            - spline.angular_velocity(knot - h_acc).unwrap())
            / h_acc;
        let alpha_right = (spline.angular_velocity(knot + h_acc).unwrap()
            - spline.angular_velocity(knot).unwrap())
            / h_acc;
        let c2_err = (alpha_right - alpha_left).norm().into_si();
        assert!(c2_err < 1e-4, "knot={knot_s}: C^2 jump = {c2_err}");
    }

    assert_eq!(
        So3CubicSpline::new(controls[..3].to_vec(), dt).unwrap_err(),
        RotationError::InvalidFraction
    );
    assert_eq!(
        spline.sample(-0.01 * second).unwrap_err(),
        RotationError::InvalidFraction
    );
    assert_eq!(
        spline.sample(2.41 * second).unwrap_err(),
        RotationError::InvalidFraction
    );
}

#[cfg(feature = "alloc")]
#[test]
fn se3_cubic_spline_continuity_and_analytic_spatial_velocity() {
    let dt = 1.0 * second;
    let controls = vec![
        make_transform::<Body, World>([1.0, 0.0, 0.0], 0.1, [0.0, 0.0, 0.0]),
        make_transform::<Body, World>([0.2, 1.0, 0.3], 0.7, [1.2, 0.5, -0.3]),
        make_transform::<Body, World>([-0.4, 0.6, 1.0], 1.3, [2.5, -0.8, 1.1]),
        make_transform::<Body, World>([0.7, -0.5, 0.4], 1.8, [1.0, -2.1, 2.4]),
        make_transform::<Body, World>([-0.3, -0.8, 0.6], 2.2, [-0.6, -1.0, 3.2]),
        make_transform::<Body, World>([0.6, 0.3, -0.7], 1.5, [-1.5, 1.2, 2.0]),
    ];

    let spline = Se3CubicSpline::new(controls.clone(), dt).unwrap();
    assert_eq!(spline.segment_count(), 3);
    assert!((spline.total_duration() - 3.0 * second).into_si().abs() < 1e-14);

    // Analytic spatial velocity matches central SE(3) finite differences.
    let h = 1e-5 * second;
    for t_s in [0.2, 0.65, 1.0, 1.45, 2.0, 2.65] {
        let t = t_s * second;
        let v_analytic = spline.spatial_velocity(t).unwrap();
        let t_plus = spline.sample(t + h).unwrap();
        let t_minus = spline.sample(t - h).unwrap();
        let delta_xi = (t_plus * t_minus.inverse()).log().unwrap();
        let v_fd = SpatialVelocity::new(delta_xi.linear / (2.0 * h), delta_xi.angular / (2.0 * h));

        let (lin_err, ang_err) = spatial_velocity_error(v_analytic, v_fd);
        assert!(
            lin_err < 1e-8 && ang_err < 1e-8,
            "t={t_s}: spatial velocity FD error ({lin_err}, {ang_err})"
        );
    }

    // C^0, C^1, and C^2 continuity across interior knots (t = 1.0s, 2.0s).
    let eps = 1e-8 * second;
    let h_acc = 1e-6 * second;
    for knot_s in [1.0, 2.0] {
        let knot = knot_s * second;

        let p_left = spline.sample(knot - eps).unwrap();
        let p_at = spline.sample(knot).unwrap();
        let p_right = spline.sample(knot + eps).unwrap();
        let (r_l, t_l) = transform_error(p_left, p_at);
        let (r_r, t_r) = transform_error(p_right, p_at);
        assert!(r_l < 1e-6 && t_l < 1e-6);
        assert!(r_r < 1e-6 && t_r < 1e-6);

        let v_left = spline.spatial_velocity(knot - eps).unwrap();
        let v_at = spline.spatial_velocity(knot).unwrap();
        let v_right = spline.spatial_velocity(knot + eps).unwrap();
        let (vl_err, wl_err) = spatial_velocity_error(v_left, v_at);
        let (vr_err, wr_err) = spatial_velocity_error(v_right, v_at);
        assert!(vl_err < 1e-5 && wl_err < 1e-5);
        assert!(vr_err < 1e-5 && wr_err < 1e-5);

        let v_before = spline.spatial_velocity(knot - h_acc).unwrap();
        let v_after = spline.spatial_velocity(knot + h_acc).unwrap();
        let acc_lin_left = (v_at.linear - v_before.linear) / h_acc;
        let acc_lin_right = (v_after.linear - v_at.linear) / h_acc;
        let acc_ang_left = (v_at.angular - v_before.angular) / h_acc;
        let acc_ang_right = (v_after.angular - v_at.angular) / h_acc;

        assert!((acc_lin_right - acc_lin_left).norm().into_si() < 1e-3);
        assert!((acc_ang_right - acc_ang_left).norm().into_si() < 1e-3);
    }

    assert_eq!(
        Se3CubicSpline::new(controls[..3].to_vec(), dt).unwrap_err(),
        RotationError::InvalidFraction
    );
    assert_eq!(
        spline.sample(3.01 * second).unwrap_err(),
        RotationError::InvalidFraction
    );
}

#[test]
fn spatial_velocity_wrench_arithmetic_and_exact_power_invariance() {
    let twist_a = SpatialVelocity::<Body>::from_components(
        [
            1.5 * meter_per_second,
            -2.3 * meter_per_second,
            0.8 * meter_per_second,
        ],
        [
            0.4 * radian_per_second,
            -1.1 * radian_per_second,
            2.2 * radian_per_second,
        ],
    );
    let wrench_a = SpatialForce::<Body>::from_components(
        [12.0 * newton, -4.5 * newton, 7.25 * newton],
        [
            -3.0 * newton_meter,
            8.5 * newton_meter,
            -1.75 * newton_meter,
        ],
    );

    assert!(twist_a.is_finite());
    assert!(wrench_a.is_finite());
    assert!(SpatialVelocity::<Body>::ZERO.is_zero());
    assert!(SpatialForce::<Body>::ZERO.is_zero());

    let scaled = (2.0 * twist_a + (-twist_a)) / 1.0;
    let (lin_err, ang_err) = spatial_velocity_error(scaled, twist_a);
    assert!(lin_err < 1e-14 && ang_err < 1e-14);

    let scaled_w = (wrench_a * 3.0 - wrench_a) / 2.0;
    let (f_err, tau_err) = spatial_force_error(scaled_w, wrench_a);
    assert!(f_err < 1e-14 && tau_err < 1e-14);

    let power_a = wrench_a.power(twist_a);
    assert_eq!(power_a, twist_a.power(wrench_a));

    // Exact power invariance under arbitrary chained SE(3) frame transport.
    let t_bw = make_transform::<Body, World>([0.7, -0.4, 0.9], 1.35, [2.4, -3.1, 1.7]);
    let t_wc = make_transform::<World, Camera>([-0.8, 0.5, -0.3], 2.05, [-1.9, 0.6, -4.2]);
    let t_bc = t_wc * t_bw;

    let twist_w = t_bw.transform_spatial_velocity(twist_a);
    let wrench_w = t_bw.transform_spatial_force(wrench_a);
    let power_w = wrench_w.power(twist_w);

    assert!(
        (power_w - power_a).into_si().abs() < 1e-13,
        "power invariance violated: {power_a:?} vs {power_w:?}"
    );

    let twist_c_chained = t_wc.transform_spatial_velocity(twist_w);
    let twist_c_direct = t_bc.transform_spatial_velocity(twist_a);
    let (v_hom_lin, v_hom_ang) = spatial_velocity_error(twist_c_chained, twist_c_direct);
    assert!(v_hom_lin < 1e-13 && v_hom_ang < 1e-13);

    let wrench_c_chained = t_wc.transform_spatial_force(wrench_w);
    let wrench_c_direct = t_bc.transform_spatial_force(wrench_a);
    let (w_hom_f, w_hom_t) = spatial_force_error(wrench_c_chained, wrench_c_direct);
    assert!(w_hom_f < 1e-13 && w_hom_t < 1e-13);

    let power_c = wrench_c_direct.power(twist_c_direct);
    assert!((power_c - power_a).into_si().abs() < 1e-13);

    // Round-trip inverse transport recovers original twist and wrench.
    let twist_back = t_bw.inverse().transform_spatial_velocity(twist_w);
    let wrench_back = t_bw.inverse().transform_spatial_force(wrench_w);
    let (rl, ra) = spatial_velocity_error(twist_back, twist_a);
    let (rf, rt) = spatial_force_error(wrench_back, wrench_a);
    assert!(rl < 1e-13 && ra < 1e-13);
    assert!(rf < 1e-13 && rt < 1e-13);
}

#[cfg(feature = "serde")]
#[test]
fn spatial_unframed_serde_roundtrip() {
    let twist = SpatialVelocity::<Unframed>::from_components(
        [
            1.0 * meter_per_second,
            -2.0 * meter_per_second,
            3.0 * meter_per_second,
        ],
        [
            0.5 * radian_per_second,
            -0.25 * radian_per_second,
            1.5 * radian_per_second,
        ],
    );
    let wrench = SpatialForce::<Unframed>::from_components(
        [10.0 * newton, -5.0 * newton, 2.5 * newton],
        [1.0 * newton_meter, 2.0 * newton_meter, -3.0 * newton_meter],
    );

    let twist_json = serde_json::to_string(&twist).unwrap();
    let twist_back: SpatialVelocity<Unframed> = serde_json::from_str(&twist_json).unwrap();
    let (vl, va) = spatial_velocity_error(twist, twist_back);
    assert!(vl < 1e-12 && va < 1e-12);

    let wrench_json = serde_json::to_string(&wrench).unwrap();
    let wrench_back: SpatialForce<Unframed> = serde_json::from_str(&wrench_json).unwrap();
    let (wf, wt) = spatial_force_error(wrench, wrench_back);
    assert!(wf < 1e-12 && wt < 1e-12);
}

#[cfg(feature = "alloc")]
#[test]
fn frame_tree_multibranch_lookup_update_reparent_and_errors() {
    let (mut tree, world_id) = FrameTree::new("world").unwrap();
    assert_eq!(tree.root(), world_id);
    assert_eq!(tree.len(), 1);
    assert!(!tree.is_empty());
    assert_eq!(tree.frame_name(world_id), Some("world"));
    assert_eq!(tree.frame_id("world"), Some(world_id));

    let t_body_world = make_transform::<Body, World>([0.0, 0.0, 1.0], 0.9, [3.0, -1.5, 0.5]);
    let t_sensor_body = make_transform::<Sensor, Body>([1.0, 0.0, 0.0], 0.4, [0.25, 0.1, 0.8]);
    let t_tripod_world = make_transform::<Tripod, World>([0.0, 1.0, 0.0], -0.6, [-2.0, 4.0, 1.2]);
    let t_camera_tripod = make_transform::<Camera, Tripod>([0.5, -0.5, 0.7], 1.1, [0.0, 0.3, 1.4]);

    let body_id = tree.add_child(world_id, "body", t_body_world).unwrap();
    let sensor_id = tree.add_child(body_id, "sensor", t_sensor_body).unwrap();
    let tripod_id = tree.add_child(world_id, "tripod", t_tripod_world).unwrap();
    let camera_id = tree
        .add_child(tripod_id, "camera", t_camera_tripod)
        .unwrap();
    assert_eq!(tree.len(), 5);

    // Direct child -> parent and inverse parent -> child lookups.
    let direct_bw = tree.lookup_typed::<Body, World>(body_id, world_id).unwrap();
    let inv_wb = tree.lookup_typed::<World, Body>(world_id, body_id).unwrap();
    let (r_bw, t_bw_err) = transform_error(direct_bw, t_body_world);
    let (r_wb, t_wb_err) = transform_error(inv_wb, t_body_world.inverse());
    assert!(r_bw < 1e-14 && t_bw_err < 1e-14);
    assert!(r_wb < 1e-14 && t_wb_err < 1e-14);

    // Cross-branch lookup: Sensor -> Body -> World -> Tripod -> Camera.
    let sensor_to_camera = tree
        .lookup_typed::<Sensor, Camera>(sensor_id, camera_id)
        .unwrap();
    let camera_to_sensor = tree
        .lookup_typed::<Camera, Sensor>(camera_id, sensor_id)
        .unwrap();
    let expected_sc =
        t_camera_tripod.inverse() * t_tripod_world.inverse() * t_body_world * t_sensor_body;

    let (r_sc, t_sc) = transform_error(sensor_to_camera, expected_sc);
    assert!(r_sc < 1e-13 && t_sc < 1e-13);

    // Automatic inverse composition: T_{S->C} * T_{C->S} == I.
    let roundtrip = sensor_to_camera * camera_to_sensor;
    let (r_id, t_id) = transform_error(roundtrip, RigidTransform3::<Camera, Camera>::identity());
    assert!(r_id < 1e-13 && t_id < 1e-13);

    let p_sensor = Sensor::point([0.6, -1.1, 2.2] * meter);
    let p_cam_tree = sensor_to_camera * p_sensor;
    let p_cam_manual = t_camera_tripod.inverse()
        * (t_tripod_world.inverse() * (t_body_world * (t_sensor_body * p_sensor)));
    assert!((p_cam_tree - p_cam_manual).norm().into_si() < 1e-13);

    // Lookup by name matches lookup_typed.
    let by_name = tree
        .lookup_by_name::<Sensor, Camera>("sensor", "camera")
        .unwrap();
    let (rn, tn) = transform_error(by_name, sensor_to_camera);
    assert!(rn < 1e-14 && tn < 1e-14);

    // Update transform on an existing non-root edge.
    let t_body_world_new = make_transform::<Body, World>([0.2, 0.7, -0.5], 1.4, [5.0, 2.0, -1.0]);
    tree.update_transform(body_id, t_body_world_new).unwrap();

    let updated_sc = tree
        .lookup_typed::<Sensor, Camera>(sensor_id, camera_id)
        .unwrap();
    let expected_updated =
        t_camera_tripod.inverse() * t_tripod_world.inverse() * t_body_world_new * t_sensor_body;
    let (ru, tu) = transform_error(updated_sc, expected_updated);
    assert!(ru < 1e-13 && tu < 1e-13);

    // Cycle detection in reparent: self, ancestor->descendant, and root.
    assert_eq!(
        tree.reparent(body_id, body_id, RigidTransform3::<Body, Body>::identity())
            .unwrap_err(),
        FrameTreeError::CycleDetected
    );
    assert_eq!(
        tree.reparent(body_id, sensor_id, t_sensor_body.inverse())
            .unwrap_err(),
        FrameTreeError::CycleDetected
    );
    assert_eq!(
        tree.reparent(world_id, body_id, t_body_world_new.inverse())
            .unwrap_err(),
        FrameTreeError::CycleDetected
    );

    // Valid reparenting: move Sensor under Tripod.
    let t_sensor_tripod = make_transform::<Sensor, Tripod>([0.0, 0.0, 1.0], 0.5, [0.4, -0.2, 0.3]);
    tree.reparent(sensor_id, tripod_id, t_sensor_tripod)
        .unwrap();
    assert_eq!(tree.parent(sensor_id), Some(tripod_id));

    let reparented_sc = tree
        .lookup_typed::<Sensor, Camera>(sensor_id, camera_id)
        .unwrap();
    let expected_reparented = t_camera_tripod.inverse() * t_sensor_tripod;
    let (rr, tr) = transform_error(reparented_sc, expected_reparented);
    assert!(rr < 1e-13 && tr < 1e-13);

    // Error handling: empty name, duplicate name, root update, unknown frame/name, non-finite.
    assert_eq!(FrameTree::new("").unwrap_err(), FrameTreeError::EmptyName);
    assert_eq!(
        tree.add_child(world_id, "", t_body_world).unwrap_err(),
        FrameTreeError::EmptyName
    );
    assert_eq!(
        tree.add_child(world_id, "body", t_body_world).unwrap_err(),
        FrameTreeError::DuplicateName
    );
    assert_eq!(
        tree.update_transform(world_id, RigidTransform3::<World, World>::identity())
            .unwrap_err(),
        FrameTreeError::RootHasNoParent
    );
    assert_eq!(
        tree.lookup_by_name::<World, Body>("world", "missing")
            .unwrap_err(),
        FrameTreeError::UnknownName
    );

    let non_finite = RigidTransform3::<Body, World>::from_parts(
        t_body_world.rotation(),
        World::vector([f64::INFINITY, 0.0, 0.0] * meter),
    );
    assert_eq!(
        tree.update_transform(body_id, non_finite).unwrap_err(),
        FrameTreeError::NonFiniteTransform
    );

    // Construct a bigger tree to obtain a FrameId out of bounds for `tree`.
    let (mut other, other_root) = FrameTree::new("r").unwrap();
    let mut foreign_id = other_root;
    for i in 0..6 {
        foreign_id = other
            .add_child(
                other_root,
                format!("f{i}"),
                RigidTransform3::<World, World>::identity(),
            )
            .unwrap();
    }
    assert_eq!(
        tree.lookup(world_id, foreign_id).unwrap_err(),
        FrameTreeError::UnknownFrame(foreign_id)
    );
}
