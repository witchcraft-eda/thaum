//! Direct Lie-group `SE(3)` automatic differentiation through the `thaum` facade.
//!
//! Linearizes a rigid sensor-to-world pose `RigidTransform3<Body, World, Q>`
//! mapping a fixed lidar/camera target in the `Body` frame into `World`, verifies
//! the forward-mode AD tangent Jacobian against the analytical rigid-body velocity
//! `v_W = R_{B->W} (v_B + omega_B x p_B)`, and checks finite-step consistency
//! under Lie-group retraction (`retract_body`).

use std::error::Error;

use thaum::autodiff::{PerSecond, try_linearize_state};
use thaum::geometry::f64::*;
use thaum::state::{BodyUpdate, Linear};
use thaum::{QuantityFamily, RotationError};

struct Body;
impl Frame for Body {}

struct World;
impl Frame for World {}

const TARGET_BODY_M: [f64; 3] = [2.4, -0.8, 0.35];

struct SensorJacobianReport {
    evaluations: usize,
    target_world: Point3<World>,
    ad_velocity: Vector3<Velocity, World>,
    analytic_velocity: Vector3<Velocity, World>,
    velocity_error: Velocity,
    step_dt: Time,
    retract_step_error: Length,
    half_step_error: Length,
    convergence_ratio: f64,
    translation_roundtrip_error: Length,
    rotation_roundtrip_error: Angle,
}

fn observe_target<Q: QuantityFamily>(
    pose: RigidTransform3<Body, World, Q>,
) -> Result<Point3<World, Q>, RotationError> {
    let target_body = Body::point(TARGET_BODY_M * meter);

    pose.try_transform_point(target_body)
}

fn verify_sensor_jacobian() -> Result<SensorJacobianReport, Box<dyn Error>> {
    let orientation =
        FrameRotation::<Body, World>::from_scaled_axis(World::vector([0.35, -0.55, 0.7] * radian))?;
    let pose =
        RigidTransform3::try_from_parts(orientation, World::vector([4.2, -1.5, 0.85] * meter))?;
    let target_body = Body::point(TARGET_BODY_M * meter);

    let local = try_linearize_state::<_, _, _, BodyUpdate, Linear>(observe_target, pose)?;

    let v_body = Body::vector([1.2, -0.4, 0.15] * meter / second);
    let omega_body = Body::vector([0.35, -0.5, 0.8] * radian / second);
    let unit_time = 1.0 * second;
    let body_rate = PerSecond::over(
        PoseIncrement {
            translation: v_body * unit_time,
            rotation: omega_body * unit_time,
        },
        unit_time,
    );

    let ad_velocity = local.jacobian.apply_rate(body_rate);
    let analytic_velocity =
        pose.rotation() * (v_body + omega_body.cross(target_body.coordinates()));
    let velocity_error = (ad_velocity - analytic_velocity).norm();

    assert_eq!(local.evaluations, 6);
    assert!(
        velocity_error < 1e-12 * meter / second,
        "AD vs analytic velocity mismatch: {}",
        velocity_error.display_si(),
    );

    let step_dt = 1.0 * millisecond;
    let step = body_rate * step_dt;
    let next_pose = pose.retract_body(step)?;
    let next_target = next_pose.try_transform_point(target_body)?;
    let actual_displacement = next_target - local.value;
    let linear_displacement = local.jacobian * step;
    let retract_step_error = (actual_displacement - linear_displacement).norm();

    let half_step = body_rate * (0.5 * step_dt);
    let half_pose = pose.retract_body(half_step)?;
    let half_target = half_pose.try_transform_point(target_body)?;
    let half_step_error = ((half_target - local.value) - (local.jacobian * half_step)).norm();
    let convergence_ratio = retract_step_error.in_unit(meter) / half_step_error.in_unit(meter);

    assert!(
        retract_step_error < 2e-6 * meter,
        "1 ms retraction residual too large: {}",
        retract_step_error.display_si(),
    );
    assert!(
        (convergence_ratio - 4.0).abs() < 0.05,
        "expected O(dt^2) convergence ratio ~4.0, got {convergence_ratio:.4}",
    );

    let recovered = next_pose.difference_body(pose)?;
    let translation_roundtrip_error = (recovered.translation - step.translation).norm();
    let rotation_roundtrip_error = (recovered.rotation - step.rotation).norm();

    assert!(translation_roundtrip_error < 1e-14 * meter);
    assert!(rotation_roundtrip_error < 1e-14 * radian);

    Ok(SensorJacobianReport {
        evaluations: local.evaluations,
        target_world: local.value,
        ad_velocity,
        analytic_velocity,
        velocity_error,
        step_dt,
        retract_step_error,
        half_step_error,
        convergence_ratio,
        translation_roundtrip_error,
        rotation_roundtrip_error,
    })
}

fn main() -> Result<(), Box<dyn Error>> {
    let report = verify_sensor_jacobian()?;
    let pos = report
        .target_world
        .coordinates()
        .in_unit(meter)
        .into_array();
    let v_ad = report.ad_velocity.in_unit(meter / second).into_array();
    let v_an = report
        .analytic_velocity
        .in_unit(meter / second)
        .into_array();

    println!(
        "SE(3) target Jacobian linearized in {} forward-mode evaluations",
        report.evaluations,
    );
    println!(
        "Target position (World): [{:.4}, {:.4}, {:.4}] m",
        pos[0], pos[1], pos[2],
    );
    println!(
        "AD velocity     (World): [{:.6}, {:.6}, {:.6}] m/s",
        v_ad[0], v_ad[1], v_ad[2],
    );
    println!(
        "Analytic vel    (World): [{:.6}, {:.6}, {:.6}] m/s (error = {:.3e} m/s)",
        v_an[0],
        v_an[1],
        v_an[2],
        report.velocity_error.in_unit(meter / second),
    );
    println!(
        "Retract dt = {:.1}: |actual - J*step| = {:.3} (dt/2 = {:.3}, ratio = {:.3})",
        report.step_dt.display_si(),
        report.retract_step_error.display_si(),
        report.half_step_error.display_si(),
        report.convergence_ratio,
    );
    println!(
        "Body retract/difference round-trip: trans = {:.3e} m, rot = {:.3e} rad",
        report.translation_roundtrip_error.in_unit(meter),
        report.rotation_roundtrip_error.in_unit(radian),
    );

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn framed_sensor_jacobian_matches_rigid_body_kinematics() {
        let report = verify_sensor_jacobian().expect("Lie-group AD verification failed");

        assert_eq!(report.evaluations, 6);
        assert!(report.velocity_error < 1e-12 * meter / second);
        assert!(report.retract_step_error < 2e-6 * meter);
        assert!((report.convergence_ratio - 4.0).abs() < 0.05);
        assert!(report.translation_roundtrip_error < 1e-14 * meter);
        assert!(report.rotation_roundtrip_error < 1e-14 * radian);
    }
}
