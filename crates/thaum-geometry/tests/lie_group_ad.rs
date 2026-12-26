//! Integration tests for lie group ad.

#![cfg(feature = "autodiff")]

use thaum::{
    LinearMap, QuantitySpace, RealScalar, RotationError, StateSpace, Zero,
    differentiation::{DifferentiableState, DifferentiationError, SeededState},
    state::{BodyUpdate, Linear, WorldUpdate},
};
use thaum_autodiff::{
    LinearizationError, finite_difference_state, linearize_state, try_linearize_state,
};

struct Body;
impl thaum::Frame for Body {}

struct Link;
impl thaum::Frame for Link {}

struct Tool;
impl thaum::Frame for Tool {}

struct World;
impl thaum::Frame for World {}

struct Camera;
impl thaum::Frame for Camera {}

fn map_to_rows<A, B>(map: &LinearMap<A, B>) -> Vec<Vec<f64>>
where
    A: QuantitySpace,
    B: QuantitySpace<Scalar = A::Scalar>,
    A::Scalar: RealScalar,
{
    map.si_rows()
        .as_ref()
        .iter()
        .map(|row| row.as_ref().iter().map(|v| v.to_f64()).collect())
        .collect()
}

fn chart_central_diff<A, B, C, D>(
    model: &impl Fn(A) -> B,
    state: A,
    h: <A::Increment as QuantitySpace>::Scalar,
) -> Vec<Vec<f64>>
where
    A: StateSpace<C>,
    B: StateSpace<D>,
    <A::Increment as QuantitySpace>::Scalar: RealScalar,
    B::Increment: QuantitySpace<Scalar = <A::Increment as QuantitySpace>::Scalar>,
{
    let n = A::Increment::DIMENSION;
    let m = B::Increment::DIMENSION;
    let base = model(state);
    let zero = <<A::Increment as QuantitySpace>::Scalar as Zero>::zero();
    let denom = 2.0 * h.to_f64();
    let mut cols = vec![vec![0.0_f64; m]; n];

    for (col, col_out) in cols.iter_mut().enumerate().take(n) {
        let mut inc_p = A::Increment::splat(zero);
        let mut inc_m = A::Increment::splat(zero);
        inc_p.as_mut()[col] = h;
        inc_m.as_mut()[col] = -h;

        let plus = state
            .retract(A::Increment::from_coordinates(inc_p))
            .unwrap();
        let minus = state
            .retract(A::Increment::from_coordinates(inc_m))
            .unwrap();

        let dp = model(plus).difference(base).unwrap().into_coordinates();
        let dm = model(minus).difference(base).unwrap().into_coordinates();

        for (row, entry) in col_out.iter_mut().enumerate().take(m) {
            *entry = (dp.as_ref()[row].to_f64() - dm.as_ref()[row].to_f64()) / denom;
        }
    }

    (0..m)
        .map(|row| (0..n).map(|col| cols[col][row]).collect())
        .collect()
}

fn richardson_chart_jacobian<A, B, C, D>(
    model: impl Fn(A) -> B,
    state: A,
    h: <A::Increment as QuantitySpace>::Scalar,
) -> Vec<Vec<f64>>
where
    A: StateSpace<C>,
    B: StateSpace<D>,
    <A::Increment as QuantitySpace>::Scalar: RealScalar,
    B::Increment: QuantitySpace<Scalar = <A::Increment as QuantitySpace>::Scalar>,
{
    let half = <<A::Increment as QuantitySpace>::Scalar as RealScalar>::from_f64(0.5 * h.to_f64());
    let d1 = chart_central_diff(&model, state, h);
    let d2 = chart_central_diff(&model, state, half);

    d1.into_iter()
        .zip(d2)
        .map(|(r1, r2)| {
            r1.into_iter()
                .zip(r2)
                .map(|(a, b)| (4.0 * b - a) / 3.0)
                .collect()
        })
        .collect()
}

fn assert_jacobians_close(ad: &[Vec<f64>], reference: &[Vec<f64>], tol: f64, label: &str) {
    assert_eq!(ad.len(), reference.len(), "{label}: row count mismatch");

    let mut max_err = 0.0_f64;

    for (r, (ad_row, ref_row)) in ad.iter().zip(reference).enumerate() {
        assert_eq!(
            ad_row.len(),
            ref_row.len(),
            "{label}: col count mismatch at row {r}"
        );

        for (c, (&a, &b)) in ad_row.iter().zip(ref_row).enumerate() {
            let err = (a - b).abs();
            max_err = max_err.max(err);

            assert!(
                err < tol,
                "{label}: entry ({r}, {c}) mismatch: ad={a}, ref={b}, err={err:e}, tol={tol:e}"
            );
        }
    }

    assert!(
        max_err < tol,
        "{label}: max error {max_err:e} >= tol {tol:e}"
    );
}

fn mat3_to_rows<F: RealScalar>(mat: thaum::Matrix<F, 3, 3>) -> Vec<Vec<f64>> {
    mat.into_array()
        .into_iter()
        .map(|row| row.into_iter().map(RealScalar::to_f64).collect())
        .collect()
}

fn neg_rows(rows: &[Vec<f64>]) -> Vec<Vec<f64>> {
    rows.iter()
        .map(|row| row.iter().map(|v| -v).collect())
        .collect()
}

fn eye3() -> Vec<Vec<f64>> {
    vec![
        vec![1.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0],
        vec![0.0, 0.0, 1.0],
    ]
}

macro_rules! lie_group_suite {
    ($mod_name:ident, $precision:ident, $scalar:ty, $tol:expr, $fd_h:expr, $analytic_tol:expr, $fd_direct_h:expr, $fd_direct_tol:expr) => {
        mod $mod_name {
            use super::*;
            use thaum::{AffineState, QuantityFamily, family};
            use thaum_geometry::$precision::*;

            thaum::state_space! {
                struct ThermalPoint {
                    position: Point3<World>,
                    temperature: Temperature,
                }
            }

            thaum::state_space! {
                struct Robot {
                    /// Vehicle position in world frame.
                    position: Point3<World>,
                    /// Body orientation in body-frame tangent chart.
                    #[state_space(body)]
                    attitude: FrameRotation<Body, World>,
                    /// Tool pose in world-frame tangent chart.
                    #[state_space(world)]
                    tool_pose: RigidTransform3<Tool, World>,
                }
            }

            thaum::state_space! {
                struct FleetMember {
                    #[state_space(local)]
                    robot: Robot,
                    heading_bias: Angle,
                }
            }

            fn sample_axes() -> [[$scalar; 3]; 5] {
                [
                    [0.0, 0.0, 0.0],
                    [1e-6, -2e-6, 1.5e-6],
                    [0.45, -0.7, 0.3],
                    [1.1, -1.35, 1.2],
                    [-0.4, 2.55, 0.3],
                ]
            }

            fn robot_sensor_to_camera<Q: QuantityFamily>(s: Robot<Q>) -> Point3<Camera, Q> {
                let body_offset = Body::vector([0.65, -0.35, 0.5] * meter);
                let tool_tip = Tool::point([-0.4, 0.55, -0.25] * meter);

                let sensor_world = s.position + (s.attitude * body_offset);
                let tip_world = s.tool_pose * tool_tip;

                let blended_coords = sensor_world.coordinates() * Q::constant(0.6_f64)
                    + tip_world.coordinates() * Q::constant(0.4_f64);
                let blended = Point3::<World, Q>::from_origin_displacement(blended_coords);

                let world_to_camera = RigidTransform3::from_parts(
                    FrameRotation::<World, Camera>::from_scaled_axis(Camera::vector(
                        [0.35, -0.8, 0.5] * radian,
                    ))
                    .unwrap(),
                    Camera::vector([0.3, -0.5, 0.7] * meter),
                );

                Q::constant(world_to_camera) * blended
            }

            fn robot_kinematic_map<Q: QuantityFamily>(s: Robot<Q>) -> Robot<Q> {
                let body_to_world =
                    RigidTransform3::from_parts(s.attitude, s.position.coordinates());
                let body_arm = Body::vector([0.45, -0.25, 0.3] * meter);
                let tool_in_body = body_to_world.inverse() * s.tool_pose;

                let world_twist = FrameRotation::<World, World>::from_scaled_axis(World::vector(
                    [0.25, -0.4, 0.55] * radian,
                ))
                .unwrap();
                let mount_offset = RigidTransform3::from_parts(
                    FrameRotation::<Body, World>::from_scaled_axis(World::vector(
                        [-0.5, 0.3, 0.4] * radian,
                    ))
                    .unwrap(),
                    World::vector([0.2, -0.4, 0.35] * meter),
                );
                let tool_to_body_fixed = FrameRotation::<Tool, Body>::from_scaled_axis(
                    Body::vector([0.2, 0.35, -0.3] * radian),
                )
                .unwrap();
                let rel_body = FrameRotation::<Body, Body>::from_scaled_axis(Body::vector(
                    [0.15, -0.25, 0.35] * radian,
                ))
                .unwrap();

                let next_position = Point3::<World, Q>::from_origin_displacement(
                    s.position.coordinates() * Q::constant(0.7_f64)
                        + (s.attitude * body_arm)
                        + s.tool_pose.translation() * Q::constant(0.3_f64),
                );
                let next_attitude = Q::constant(world_twist)
                    * s.attitude
                    * Q::constant(rel_body)
                    * (s.attitude.inverse()
                        * s.tool_pose.rotation()
                        * Q::constant(tool_to_body_fixed).inverse());
                let next_tool_pose = Q::constant(mount_offset) * tool_in_body;

                Robot {
                    position: next_position,
                    attitude: next_attitude,
                    tool_pose: next_tool_pose,
                }
            }

            fn fleet_tip<Q: QuantityFamily>(
                member: FleetMember<Q>,
            ) -> Result<Point3<World, Q>, RotationError> {
                let yaw = FrameRotation::<World, World, Q>::from_rotation_z(member.heading_bias)?;
                let arm = Body::vector([0.5, 0.25, -0.35] * meter);
                let tool_tip = Tool::point([0.3, -0.4, 0.2] * meter);

                let combined = (member.robot.position + (member.robot.attitude * arm))
                    .coordinates()
                    + (member.robot.tool_pose * tool_tip).coordinates();

                Ok(Point3::from_origin_displacement(yaw * combined))
            }

            #[test]
            fn frame_rotation_body_and_world_jacobians_match_chart_fd_and_analytics() {
                let b_offset = FrameRotation::<Body, Body>::from_scaled_axis(Body::vector(
                    [0.3, -0.5, 0.4] * radian,
                ))
                .unwrap();
                let w2c = FrameRotation::<World, Camera>::from_scaled_axis(Camera::vector(
                    [-0.6, 0.45, 0.7] * radian,
                ))
                .unwrap();
                let body_vec = Body::vector([0.75, -0.45, 0.6] * meter);

                for (idx, axis) in sample_axes().into_iter().enumerate() {
                    let r0 = FrameRotation::<Body, World>::from_scaled_axis(World::vector(
                        axis * radian,
                    ))
                    .unwrap();

                    // Chained rotation acting on a vector: BodyUpdate -> Linear
                    let ad_body_vec = linearize_state::<_, _, BodyUpdate, Linear>(
                        |r: FrameRotation<Body, World, family::$precision::Perturbations>| {
                            w2c * (r * body_vec)
                        },
                        r0,
                    )
                    .unwrap();
                    let fd_body_vec = richardson_chart_jacobian::<_, _, BodyUpdate, Linear>(
                        |r: FrameRotation<Body, World>| w2c * (r * body_vec),
                        r0,
                        $fd_h,
                    );
                    assert_jacobians_close(
                        &map_to_rows(&ad_body_vec.jacobian),
                        &fd_body_vec,
                        $tol,
                        &format!("FrameRotation BodyUpdate->Linear case {idx}"),
                    );

                    // Direct finite_difference_state spot check
                    let fds_body_vec = finite_difference_state::<_, _, BodyUpdate, Linear>(
                        |r: FrameRotation<Body, World>| w2c * (r * body_vec),
                        r0,
                        Body::vector([$fd_direct_h; 3] * radian),
                    )
                    .unwrap();
                    assert_jacobians_close(
                        &map_to_rows(&ad_body_vec.jacobian),
                        &map_to_rows(&fds_body_vec.jacobian),
                        $fd_direct_tol,
                        &format!("FrameRotation finite_difference_state BodyUpdate case {idx}"),
                    );

                    // Chained rotation acting on a vector: WorldUpdate -> Linear
                    let ad_world_vec = linearize_state::<_, _, WorldUpdate, Linear>(
                        |r: FrameRotation<Body, World, family::$precision::Perturbations>| {
                            w2c * (r * body_vec)
                        },
                        r0,
                    )
                    .unwrap();
                    let fd_world_vec = richardson_chart_jacobian::<_, _, WorldUpdate, Linear>(
                        |r: FrameRotation<Body, World>| w2c * (r * body_vec),
                        r0,
                        $fd_h,
                    );
                    assert_jacobians_close(
                        &map_to_rows(&ad_world_vec.jacobian),
                        &fd_world_vec,
                        $tol,
                        &format!("FrameRotation WorldUpdate->Linear case {idx}"),
                    );

                    // Chart conversion BodyUpdate -> WorldUpdate equals R0
                    let ad_b2w = linearize_state::<_, _, BodyUpdate, WorldUpdate>(
                        |r: FrameRotation<Body, World, family::$precision::Perturbations>| r,
                        r0,
                    )
                    .unwrap();
                    let fd_b2w = richardson_chart_jacobian::<_, _, BodyUpdate, WorldUpdate>(
                        |r: FrameRotation<Body, World>| r,
                        r0,
                        $fd_h,
                    );
                    let r0_mat = mat3_to_rows(r0.to_matrix());
                    assert_jacobians_close(
                        &map_to_rows(&ad_b2w.jacobian),
                        &fd_b2w,
                        $tol,
                        &format!("FrameRotation Body->World FD case {idx}"),
                    );
                    assert_jacobians_close(
                        &map_to_rows(&ad_b2w.jacobian),
                        &r0_mat,
                        $analytic_tol,
                        &format!("FrameRotation Body->World analytic case {idx}"),
                    );

                    // Chart conversion WorldUpdate -> BodyUpdate equals R0^T
                    let ad_w2b = linearize_state::<_, _, WorldUpdate, BodyUpdate>(
                        |r: FrameRotation<Body, World, family::$precision::Perturbations>| r,
                        r0,
                    )
                    .unwrap();
                    let r0_inv_mat = mat3_to_rows(r0.inverse().to_matrix());
                    assert_jacobians_close(
                        &map_to_rows(&ad_w2b.jacobian),
                        &r0_inv_mat,
                        $analytic_tol,
                        &format!("FrameRotation World->Body analytic case {idx}"),
                    );

                    // Composed chain w2c * r * b_offset in both BodyUpdate and WorldUpdate
                    let ad_chain_b = linearize_state::<_, _, BodyUpdate, BodyUpdate>(
                        |r: FrameRotation<Body, World, family::$precision::Perturbations>| {
                            w2c * r * b_offset
                        },
                        r0,
                    )
                    .unwrap();
                    let fd_chain_b = richardson_chart_jacobian::<_, _, BodyUpdate, BodyUpdate>(
                        |r: FrameRotation<Body, World>| w2c * r * b_offset,
                        r0,
                        $fd_h,
                    );
                    assert_jacobians_close(
                        &map_to_rows(&ad_chain_b.jacobian),
                        &fd_chain_b,
                        $tol,
                        &format!("FrameRotation chain Body->Body case {idx}"),
                    );

                    let ad_chain_w = linearize_state::<_, _, WorldUpdate, WorldUpdate>(
                        |r: FrameRotation<Body, World, family::$precision::Perturbations>| {
                            w2c * r * b_offset
                        },
                        r0,
                    )
                    .unwrap();
                    let fd_chain_w = richardson_chart_jacobian::<_, _, WorldUpdate, WorldUpdate>(
                        |r: FrameRotation<Body, World>| w2c * r * b_offset,
                        r0,
                        $fd_h,
                    );
                    assert_jacobians_close(
                        &map_to_rows(&ad_chain_w.jacobian),
                        &fd_chain_w,
                        $tol,
                        &format!("FrameRotation chain World->World case {idx}"),
                    );
                    assert_jacobians_close(
                        &map_to_rows(&ad_chain_w.jacobian),
                        &mat3_to_rows(w2c.to_matrix()),
                        $analytic_tol,
                        &format!("FrameRotation chain World->World analytic case {idx}"),
                    );

                    // Inverse: Body->World is -I_3, Body->Body is -R0
                    let ad_inv_b2w = linearize_state::<_, _, BodyUpdate, WorldUpdate>(
                        |r: FrameRotation<Body, World, family::$precision::Perturbations>| {
                            r.inverse()
                        },
                        r0,
                    )
                    .unwrap();
                    assert_jacobians_close(
                        &map_to_rows(&ad_inv_b2w.jacobian),
                        &neg_rows(&eye3()),
                        $analytic_tol,
                        &format!("FrameRotation inverse Body->World case {idx}"),
                    );

                    let ad_inv_b2b = linearize_state::<_, _, BodyUpdate, BodyUpdate>(
                        |r: FrameRotation<Body, World, family::$precision::Perturbations>| {
                            r.inverse()
                        },
                        r0,
                    )
                    .unwrap();
                    let fd_inv_b2b = richardson_chart_jacobian::<_, _, BodyUpdate, BodyUpdate>(
                        |r: FrameRotation<Body, World>| r.inverse(),
                        r0,
                        $fd_h,
                    );
                    assert_jacobians_close(
                        &map_to_rows(&ad_inv_b2b.jacobian),
                        &fd_inv_b2b,
                        $tol,
                        &format!("FrameRotation inverse Body->Body FD case {idx}"),
                    );
                    assert_jacobians_close(
                        &map_to_rows(&ad_inv_b2b.jacobian),
                        &neg_rows(&r0_mat),
                        $analytic_tol,
                        &format!("FrameRotation inverse Body->Body analytic case {idx}"),
                    );
                }
            }

            #[test]
            fn rigid_transform3_multi_link_chain_body_and_world_jacobians() {
                let b2l_fixed = RigidTransform3::from_parts(
                    FrameRotation::<Body, Link>::from_scaled_axis(Link::vector(
                        [0.35, -0.5, 0.25] * radian,
                    ))
                    .unwrap(),
                    Link::vector([0.4, -0.3, 0.5] * meter),
                );
                let w2c_fixed = RigidTransform3::from_parts(
                    FrameRotation::<World, Camera>::from_scaled_axis(Camera::vector(
                        [-0.45, 0.6, -0.35] * radian,
                    ))
                    .unwrap(),
                    Camera::vector([-0.25, 0.5, 0.35] * meter),
                );
                let p_body = Body::point([0.5, -0.35, 0.4] * meter);

                for (idx, axis) in sample_axes().into_iter().enumerate() {
                    let t_lw = RigidTransform3::from_parts(
                        FrameRotation::<Link, World>::from_scaled_axis(World::vector(
                            axis * radian,
                        ))
                        .unwrap(),
                        World::vector([0.6, -0.45, 0.3] * meter),
                    );

                    // 3-link chain mapping Body point to Camera point wrt middle link pose
                    let ad_pt_body = linearize_state::<_, _, BodyUpdate, Linear>(
                        |t: RigidTransform3<Link, World, family::$precision::Perturbations>| {
                            (w2c_fixed * (t * b2l_fixed)) * p_body
                        },
                        t_lw,
                    )
                    .unwrap();
                    let fd_pt_body = richardson_chart_jacobian::<_, _, BodyUpdate, Linear>(
                        |t: RigidTransform3<Link, World>| (w2c_fixed * (t * b2l_fixed)) * p_body,
                        t_lw,
                        $fd_h,
                    );
                    assert_jacobians_close(
                        &map_to_rows(&ad_pt_body.jacobian),
                        &fd_pt_body,
                        $tol,
                        &format!("RigidTransform3 middle-link point BodyUpdate case {idx}"),
                    );

                    let ad_pt_world = linearize_state::<_, _, WorldUpdate, Linear>(
                        |t: RigidTransform3<Link, World, family::$precision::Perturbations>| {
                            (w2c_fixed * (t * b2l_fixed)) * p_body
                        },
                        t_lw,
                    )
                    .unwrap();
                    let fd_pt_world = richardson_chart_jacobian::<_, _, WorldUpdate, Linear>(
                        |t: RigidTransform3<Link, World>| (w2c_fixed * (t * b2l_fixed)) * p_body,
                        t_lw,
                        $fd_h,
                    );
                    assert_jacobians_close(
                        &map_to_rows(&ad_pt_world.jacobian),
                        &fd_pt_world,
                        $tol,
                        &format!("RigidTransform3 middle-link point WorldUpdate case {idx}"),
                    );

                    // Direct finite_difference_state check on WorldUpdate -> Point3
                    let fds_pt_world = finite_difference_state::<_, _, WorldUpdate, Linear>(
                        |t: RigidTransform3<Link, World>| (w2c_fixed * (t * b2l_fixed)) * p_body,
                        t_lw,
                        PoseIncrement {
                            translation: World::vector([$fd_direct_h; 3] * meter),
                            rotation: World::vector([$fd_direct_h; 3] * radian),
                        },
                    )
                    .unwrap();
                    assert_jacobians_close(
                        &map_to_rows(&ad_pt_world.jacobian),
                        &map_to_rows(&fds_pt_world.jacobian),
                        $fd_direct_tol,
                        &format!("RigidTransform3 finite_difference_state WorldUpdate case {idx}"),
                    );

                    // 3-link composed pose output across all 4 chart combinations
                    let ad_bb = linearize_state::<_, _, BodyUpdate, BodyUpdate>(
                        |t: RigidTransform3<Link, World, family::$precision::Perturbations>| {
                            w2c_fixed * (t * b2l_fixed)
                        },
                        t_lw,
                    )
                    .unwrap();
                    let fd_bb = richardson_chart_jacobian::<_, _, BodyUpdate, BodyUpdate>(
                        |t: RigidTransform3<Link, World>| w2c_fixed * (t * b2l_fixed),
                        t_lw,
                        $fd_h,
                    );
                    assert_jacobians_close(
                        &map_to_rows(&ad_bb.jacobian),
                        &fd_bb,
                        $tol,
                        &format!("RigidTransform3 chain Body->Body case {idx}"),
                    );

                    let ad_bw = linearize_state::<_, _, BodyUpdate, WorldUpdate>(
                        |t: RigidTransform3<Link, World, family::$precision::Perturbations>| {
                            w2c_fixed * (t * b2l_fixed)
                        },
                        t_lw,
                    )
                    .unwrap();
                    let fd_bw = richardson_chart_jacobian::<_, _, BodyUpdate, WorldUpdate>(
                        |t: RigidTransform3<Link, World>| w2c_fixed * (t * b2l_fixed),
                        t_lw,
                        $fd_h,
                    );
                    assert_jacobians_close(
                        &map_to_rows(&ad_bw.jacobian),
                        &fd_bw,
                        $tol,
                        &format!("RigidTransform3 chain Body->World case {idx}"),
                    );

                    let ad_wb = linearize_state::<_, _, WorldUpdate, BodyUpdate>(
                        |t: RigidTransform3<Link, World, family::$precision::Perturbations>| {
                            w2c_fixed * (t * b2l_fixed)
                        },
                        t_lw,
                    )
                    .unwrap();
                    let fd_wb = richardson_chart_jacobian::<_, _, WorldUpdate, BodyUpdate>(
                        |t: RigidTransform3<Link, World>| w2c_fixed * (t * b2l_fixed),
                        t_lw,
                        $fd_h,
                    );
                    assert_jacobians_close(
                        &map_to_rows(&ad_wb.jacobian),
                        &fd_wb,
                        $tol,
                        &format!("RigidTransform3 chain World->Body case {idx}"),
                    );

                    let ad_ww = linearize_state::<_, _, WorldUpdate, WorldUpdate>(
                        |t: RigidTransform3<Link, World, family::$precision::Perturbations>| {
                            w2c_fixed * (t * b2l_fixed)
                        },
                        t_lw,
                    )
                    .unwrap();
                    let fd_ww = richardson_chart_jacobian::<_, _, WorldUpdate, WorldUpdate>(
                        |t: RigidTransform3<Link, World>| w2c_fixed * (t * b2l_fixed),
                        t_lw,
                        $fd_h,
                    );
                    assert_jacobians_close(
                        &map_to_rows(&ad_ww.jacobian),
                        &fd_ww,
                        $tol,
                        &format!("RigidTransform3 chain World->World case {idx}"),
                    );

                    // Pose inverse in both BodyUpdate and WorldUpdate
                    let ad_inv_b = linearize_state::<_, _, BodyUpdate, BodyUpdate>(
                        |t: RigidTransform3<Link, World, family::$precision::Perturbations>| {
                            t.inverse()
                        },
                        t_lw,
                    )
                    .unwrap();
                    let fd_inv_b = richardson_chart_jacobian::<_, _, BodyUpdate, BodyUpdate>(
                        |t: RigidTransform3<Link, World>| t.inverse(),
                        t_lw,
                        $fd_h,
                    );
                    assert_jacobians_close(
                        &map_to_rows(&ad_inv_b.jacobian),
                        &fd_inv_b,
                        $tol,
                        &format!("RigidTransform3 inverse Body->Body case {idx}"),
                    );

                    let ad_inv_w = linearize_state::<_, _, WorldUpdate, WorldUpdate>(
                        |t: RigidTransform3<Link, World, family::$precision::Perturbations>| {
                            t.inverse()
                        },
                        t_lw,
                    )
                    .unwrap();
                    let fd_inv_w = richardson_chart_jacobian::<_, _, WorldUpdate, WorldUpdate>(
                        |t: RigidTransform3<Link, World>| t.inverse(),
                        t_lw,
                        $fd_h,
                    );
                    assert_jacobians_close(
                        &map_to_rows(&ad_inv_w.jacobian),
                        &fd_inv_w,
                        $tol,
                        &format!("RigidTransform3 inverse World->World case {idx}"),
                    );
                }
            }

            #[test]
            fn unframed_rotation3_and_dual_rotation3_body_and_world_jacobians() {
                let left = Rotation3::from_scaled_axis([0.4, -0.5, 0.3] * radian).unwrap();
                let right = Rotation3::from_scaled_axis([-0.25, 0.35, 0.45] * radian).unwrap();
                let vec = [0.6, -0.4, 0.7] * meter;

                for (idx, axis) in sample_axes().into_iter().enumerate() {
                    let r0 = Rotation3::from_scaled_axis(axis * radian).unwrap();

                    // Vector rotation via Mul and .rotate() in both charts
                    let ad_body = linearize_state::<_, _, BodyUpdate, Linear>(
                        |r: DualRotation3| (left * r * right) * vec,
                        r0,
                    )
                    .unwrap();
                    let fd_body = richardson_chart_jacobian::<_, _, BodyUpdate, Linear>(
                        |r: Rotation3| (left * r * right) * vec,
                        r0,
                        $fd_h,
                    );
                    assert_jacobians_close(
                        &map_to_rows(&ad_body.jacobian),
                        &fd_body,
                        $tol,
                        &format!("Rotation3 BodyUpdate->Linear case {idx}"),
                    );

                    let ad_world = linearize_state::<_, _, WorldUpdate, Linear>(
                        |r: DualRotation3| r.then(DualRotation3::constant(left)).rotate(vec),
                        r0,
                    )
                    .unwrap();
                    let fd_world = richardson_chart_jacobian::<_, _, WorldUpdate, Linear>(
                        |r: Rotation3| r.then(left) * vec,
                        r0,
                        $fd_h,
                    );
                    assert_jacobians_close(
                        &map_to_rows(&ad_world.jacobian),
                        &fd_world,
                        $tol,
                        &format!("Rotation3 WorldUpdate->Linear case {idx}"),
                    );

                    // .as_frame_rotation() preserves exact derivatives
                    let ad_as_framed = linearize_state::<_, _, BodyUpdate, Linear>(
                        |r: DualRotation3| r.as_frame_rotation() * vec,
                        r0,
                    )
                    .unwrap();
                    let fd_as_framed = richardson_chart_jacobian::<_, _, BodyUpdate, Linear>(
                        |r: Rotation3| r * vec,
                        r0,
                        $fd_h,
                    );
                    assert_jacobians_close(
                        &map_to_rows(&ad_as_framed.jacobian),
                        &fd_as_framed,
                        $tol,
                        &format!("DualRotation3 as_frame_rotation case {idx}"),
                    );

                    // Chart conversion BodyUpdate -> WorldUpdate equals r0.to_matrix()
                    let ad_b2w =
                        linearize_state::<_, _, BodyUpdate, WorldUpdate>(|r: DualRotation3| r, r0)
                            .unwrap();
                    assert_jacobians_close(
                        &map_to_rows(&ad_b2w.jacobian),
                        &mat3_to_rows(r0.to_matrix()),
                        $analytic_tol,
                        &format!("Rotation3 Body->World analytic case {idx}"),
                    );

                    // Inverse in both charts
                    let ad_inv_b = linearize_state::<_, _, BodyUpdate, BodyUpdate>(
                        |r: DualRotation3| r.inverse(),
                        r0,
                    )
                    .unwrap();
                    let fd_inv_b = richardson_chart_jacobian::<_, _, BodyUpdate, BodyUpdate>(
                        |r: Rotation3| r.inverse(),
                        r0,
                        $fd_h,
                    );
                    assert_jacobians_close(
                        &map_to_rows(&ad_inv_b.jacobian),
                        &fd_inv_b,
                        $tol,
                        &format!("Rotation3 inverse Body->Body case {idx}"),
                    );

                    let ad_inv_w = linearize_state::<_, _, WorldUpdate, WorldUpdate>(
                        |r: DualRotation3| r.inverse(),
                        r0,
                    )
                    .unwrap();
                    let fd_inv_w = richardson_chart_jacobian::<_, _, WorldUpdate, WorldUpdate>(
                        |r: Rotation3| r.inverse(),
                        r0,
                        $fd_h,
                    );
                    assert_jacobians_close(
                        &map_to_rows(&ad_inv_w.jacobian),
                        &fd_inv_w,
                        $tol,
                        &format!("Rotation3 inverse World->World case {idx}"),
                    );

                    // scaled_axis() derivative (including identity where J = I_3)
                    let ad_log = linearize_state::<_, _, BodyUpdate, Linear>(
                        |r: DualRotation3| r.scaled_axis(),
                        r0,
                    )
                    .unwrap();
                    let fd_log = richardson_chart_jacobian::<_, _, BodyUpdate, Linear>(
                        |r: Rotation3| r.scaled_axis(),
                        r0,
                        $fd_h,
                    );
                    assert_jacobians_close(
                        &map_to_rows(&ad_log.jacobian),
                        &fd_log,
                        $tol,
                        &format!("Rotation3 scaled_axis BodyUpdate case {idx}"),
                    );
                }
            }

            #[test]
            fn linear_state_space_retains_affine_state_and_partial_eq() {
                let state: ThermalPoint = ThermalPoint {
                    position: World::point([1.0, -2.0, 3.0] * meter),
                    temperature: kelvin.at(300.0),
                };

                let disp = state.displacement();
                let rebuilt = ThermalPoint::try_from_origin(disp).unwrap();
                assert_eq!(rebuilt, state);
            }

            #[test]
            fn state_space_robot_and_nested_local_member_jacobians() {
                for (idx, axis) in [
                    [0.0, 0.0, 0.0],
                    [1e-6, -1.5e-6, 2e-6],
                    [0.5, -0.65, 0.4],
                    [1.0, -1.2, 1.1],
                ]
                .into_iter()
                .enumerate()
                {
                    let robot: Robot = Robot {
                        position: World::point([0.7, -0.4, 0.5] * meter),
                        attitude: FrameRotation::<Body, World>::from_scaled_axis(World::vector(
                            axis * radian,
                        ))
                        .unwrap(),
                        tool_pose: RigidTransform3::from_parts(
                            FrameRotation::<Tool, World>::from_scaled_axis(World::vector(
                                [-0.55, 0.75, -0.35] * radian,
                            ))
                            .unwrap(),
                            World::vector([-0.3, 0.8, 0.25] * meter),
                        ),
                    };

                    // Robot (12-DOF) -> Point3<Camera> (3-DOF)
                    let ad_cam =
                        linearize_state::<_, _, Linear, Linear>(robot_sensor_to_camera, robot)
                            .unwrap();
                    assert_eq!(ad_cam.evaluations, 12);
                    let fd_cam = richardson_chart_jacobian::<_, _, Linear, Linear>(
                        robot_sensor_to_camera,
                        robot,
                        $fd_h,
                    );
                    assert_jacobians_close(
                        &map_to_rows(&ad_cam.jacobian),
                        &fd_cam,
                        $tol,
                        &format!("state_space! Robot -> Point3<Camera> case {idx}"),
                    );

                    // Direct finite_difference_state on Robot -> Point3<Camera>
                    let steps = RobotIncrement {
                        position: World::vector([$fd_direct_h; 3] * meter),
                        attitude: Body::vector([$fd_direct_h; 3] * radian),
                        tool_pose: PoseIncrement {
                            translation: World::vector([$fd_direct_h; 3] * meter),
                            rotation: World::vector([$fd_direct_h; 3] * radian),
                        },
                    };
                    let fds_cam = finite_difference_state::<_, _, Linear, Linear>(
                        robot_sensor_to_camera,
                        robot,
                        steps,
                    )
                    .unwrap();
                    assert_jacobians_close(
                        &map_to_rows(&ad_cam.jacobian),
                        &map_to_rows(&fds_cam.jacobian),
                        $fd_direct_tol,
                        &format!("state_space! Robot finite_difference_state case {idx}"),
                    );

                    // Robot (12-DOF) -> Robot (12-DOF) coupled manifold map
                    let ad_step =
                        linearize_state::<_, _, Linear, Linear>(robot_kinematic_map, robot)
                            .unwrap();
                    assert_eq!(ad_step.evaluations, 12);
                    let fd_step = richardson_chart_jacobian::<_, _, Linear, Linear>(
                        robot_kinematic_map,
                        robot,
                        $fd_h,
                    );
                    assert_jacobians_close(
                        &map_to_rows(&ad_step.jacobian),
                        &fd_step,
                        $tol,
                        &format!("state_space! Robot -> Robot case {idx}"),
                    );

                    // Nested state_space! with #[state_space(local)] (13-DOF) via try_linearize_state
                    let member: FleetMember = FleetMember {
                        robot,
                        heading_bias: 0.42 * radian,
                    };
                    let ad_fleet =
                        try_linearize_state::<_, _, _, Linear, Linear>(fleet_tip, member).unwrap();
                    assert_eq!(ad_fleet.evaluations, 13);
                    let fd_fleet = richardson_chart_jacobian::<_, _, Linear, Linear>(
                        |m: FleetMember| fleet_tip(m).unwrap(),
                        member,
                        $fd_h,
                    );
                    assert_jacobians_close(
                        &map_to_rows(&ad_fleet.jacobian),
                        &fd_fleet,
                        $tol,
                        &format!("state_space! FleetMember(local) -> Point3<World> case {idx}"),
                    );
                }
            }

            #[test]
            fn non_finite_inputs_and_seeds_return_non_finite_without_panicking() {
                let r0 = FrameRotation::<Body, World>::from_scaled_axis(World::vector(
                    [0.3, -0.4, 0.5] * radian,
                ))
                .unwrap();
                let pose0 = RigidTransform3::from_parts(r0, World::vector([1.0, 2.0, 3.0] * meter));
                let unframed0 = Rotation3::from_scaled_axis([0.3, -0.4, 0.5] * radian).unwrap();

                // Direct non-finite seeds never panic and propagate non-finite tangents.
                for bad in [<$scalar>::NAN, <$scalar>::INFINITY, <$scalar>::NEG_INFINITY] {
                    let bad_body = Body::vector([bad, 0.0, 0.0] * radian);
                    let bad_world = World::vector([0.0, bad, 0.0] * radian);
                    let bad_unframed = [0.0, 0.0, bad] * radian;

                    let (_, tan_rb) = SeededState::<BodyUpdate>::split_state(
                        DifferentiableState::<BodyUpdate>::seed_state(r0, bad_body),
                    );
                    assert!(!tan_rb.is_finite());

                    let (_, tan_rw) = SeededState::<WorldUpdate>::split_state(
                        DifferentiableState::<WorldUpdate>::seed_state(r0, bad_world),
                    );
                    assert!(!tan_rw.is_finite());

                    let (_, tan_ub) = SeededState::<BodyUpdate>::split_state(
                        DifferentiableState::<BodyUpdate>::seed_state(unframed0, bad_unframed),
                    );
                    assert!(!tan_ub.is_finite());

                    let (_, tan_uw) = SeededState::<WorldUpdate>::split_state(
                        DifferentiableState::<WorldUpdate>::seed_state(unframed0, bad_unframed),
                    );
                    assert!(!tan_uw.is_finite());

                    let bad_pose_body = PoseIncrement {
                        translation: Body::vector([bad, 0.0, 0.0] * meter),
                        rotation: bad_body,
                    };
                    let (_, tan_pb) = SeededState::<BodyUpdate>::split_state(
                        DifferentiableState::<BodyUpdate>::seed_state(pose0, bad_pose_body),
                    );
                    assert!(!tan_pb.translation.is_finite() && !tan_pb.rotation.is_finite());

                    let bad_pose_world = PoseIncrement {
                        translation: World::vector([0.0, bad, 0.0] * meter),
                        rotation: bad_world,
                    };
                    let (_, tan_pw) = SeededState::<WorldUpdate>::split_state(
                        DifferentiableState::<WorldUpdate>::seed_state(pose0, bad_pose_world),
                    );
                    assert!(!tan_pw.translation.is_finite() && !tan_pw.rotation.is_finite());

                    // Non-finite pose input returns Err(DifferentiationError::NonFinite).
                    let bad_pose =
                        RigidTransform3::from_parts(r0, World::vector([bad, 0.0, 0.0] * meter));
                    assert_eq!(
                        linearize_state::<_, _, BodyUpdate, BodyUpdate>(
                            |t: RigidTransform3<Body, World, family::$precision::Perturbations>| t,
                            bad_pose,
                        )
                        .unwrap_err(),
                        DifferentiationError::NonFinite,
                    );
                    assert_eq!(
                        linearize_state::<_, _, WorldUpdate, WorldUpdate>(
                            |t: RigidTransform3<Body, World, family::$precision::Perturbations>| t,
                            bad_pose,
                        )
                        .unwrap_err(),
                        DifferentiationError::NonFinite,
                    );

                    // Non-finite state_space! input returns Err(DifferentiationError::NonFinite).
                    let bad_robot: Robot = Robot {
                        position: World::point([bad, 0.0, 0.0] * meter),
                        attitude: r0,
                        tool_pose: RigidTransform3::from_parts(
                            FrameRotation::<Tool, World>::from_scaled_axis(World::vector(
                                [0.2, 0.3, -0.1] * radian,
                            ))
                            .unwrap(),
                            World::vector([1.0, 0.0, 0.0] * meter),
                        ),
                    };
                    assert_eq!(
                        linearize_state::<_, _, Linear, Linear>(robot_sensor_to_camera, bad_robot)
                            .unwrap_err(),
                        DifferentiationError::NonFinite,
                    );

                    // Non-finite model output/derivative returns Err(DifferentiationError::NonFinite).
                    let nan_vec = Body::vector([bad, 1.0, 0.0] * meter);
                    assert_eq!(
                        linearize_state::<_, _, BodyUpdate, Linear>(
                            |r: FrameRotation<Body, World, family::$precision::Perturbations>| {
                                r * nan_vec
                            },
                            r0,
                        )
                        .unwrap_err(),
                        DifferentiationError::NonFinite,
                    );
                    assert_eq!(
                        linearize_state::<_, _, WorldUpdate, Linear>(
                            |r: DualRotation3| r * ([bad, 1.0, 0.0] * meter),
                            unframed0,
                        )
                        .unwrap_err(),
                        DifferentiationError::NonFinite,
                    );
                    assert_eq!(
                        try_linearize_state::<_, _, _, BodyUpdate, Linear>(
                            |r: FrameRotation<Body, World, family::$precision::Perturbations>| {
                                r.try_transform_vector(nan_vec)
                            },
                            r0,
                        )
                        .unwrap_err(),
                        LinearizationError::Model(RotationError::NonFinite),
                    );
                    assert_eq!(
                        try_linearize_state::<_, _, _, BodyUpdate, BodyUpdate>(
                            |t: RigidTransform3<Body, World, family::$precision::Perturbations>| {
                                Ok::<_, RotationError>(RigidTransform3::from_parts(
                                    t.rotation(),
                                    t.translation()
                                        + World::vector([bad, 0.0, 0.0] * meter)
                                            .map(thaum::differentiation::Dual::constant),
                                ))
                            },
                            pose0,
                        )
                        .unwrap_err(),
                        LinearizationError::Differentiation(DifferentiationError::NonFinite),
                    );
                    assert_eq!(
                        try_linearize_state::<_, _, _, BodyUpdate, BodyUpdate>(
                            |t: RigidTransform3<Body, World, family::$precision::Perturbations>| {
                                let bad_tangent = World::vector([
                                    thaum::differentiation::Dual::new(0.0 * meter, bad * meter),
                                    thaum::differentiation::Dual::constant(0.0 * meter),
                                    thaum::differentiation::Dual::constant(0.0 * meter),
                                ]);
                                Ok::<_, RotationError>(RigidTransform3::from_parts(
                                    t.rotation(),
                                    t.translation() + bad_tangent,
                                ))
                            },
                            pose0,
                        )
                        .unwrap_err(),
                        LinearizationError::Differentiation(DifferentiationError::NonFinite),
                    );
                }
            }
        }
    };
}

lie_group_suite!(
    double_precision,
    f64,
    f64,
    1e-11,
    2e-3_f64,
    1e-13,
    1e-5_f64,
    1e-8
);
lie_group_suite!(
    single_precision,
    f32,
    f32,
    1e-4,
    3e-2_f32,
    1e-5,
    5e-3_f32,
    5e-4
);
