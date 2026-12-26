//! Integration tests for framed pose boundary.

use serde::{Deserialize, Serialize};
use thaum::assert_close;
use thaum_geometry::f64::*;

struct Body;
impl Frame for Body {}

struct World;
impl Frame for World {}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PosePacket {
    version: u8,
    from: String,
    to: String,
    quaternion_wxyz: [f64; 4],
    translation_meters: [f64; 3],
}

fn decode(packet: PosePacket) -> Result<RigidTransform3<Body, World>, &'static str> {
    if packet.version != 1 || packet.from != "robot-7/body" || packet.to != "lab/world" {
        return Err("unexpected schema or frame identity");
    }

    if !packet.translation_meters.iter().all(|v| v.is_finite()) {
        return Err("non-finite translation");
    }

    let rotation =
        Rotation3::from_quaternion(packet.quaternion_wxyz).map_err(|_| "invalid quaternion")?;

    Ok(RigidTransform3::new(
        rotation,
        World::vector(packet.translation_meters * meter),
    ))
}

fn encode(pose: RigidTransform3<Body, World>) -> PosePacket {
    PosePacket {
        version: 1,
        from: "robot-7/body".into(),
        to: "lab/world".into(),
        quaternion_wxyz: pose.rotation().into_unframed().quaternion(),
        translation_meters: pose.translation().in_unit(meter).into_array(),
    }
}

// Independent wire fixture: +90 degrees about Z, followed by a world-space
// translation of [1, 2, 3] meters. Do not generate it with `encode`.
const INCOMING_POSE: &str = r#"{
    "version": 1,
    "from": "robot-7/body",
    "to": "lab/world",
    "quaternion_wxyz": [0.7071067811865476, 0.0, 0.0, 0.7071067811865476],
    "translation_meters": [1.0, 2.0, 3.0]
}"#;

#[test]
fn incoming_packet_maps_origin_and_axes_to_known_world_coordinates() {
    let pose = decode(serde_json::from_str(INCOMING_POSE).unwrap()).unwrap();
    let tolerance = Tolerance::from_absolute(1e-12 * meter).unwrap();

    // Origin and three independent offsets pin down translation, rotation
    // direction, quaternion ordering, and the wire's meter scale.
    for (body_cm, world_m) in [
        ([0., 0., 0.], [1., 2., 3.]),
        ([10., 0., 0.], [1., 2.1, 3.]),
        ([0., 20., 0.], [0.8, 2., 3.]),
        ([0., 0., 30.], [1., 2., 3.3]),
    ] {
        let actual: Point3<World> = pose * Body::point(body_cm * centimeter);
        let expected = World::point(world_m * meter);
        assert_close!(
            actual,
            expected,
            tolerance,
            "incorrect mapping for {body_cm:?} cm"
        );
        let recovered: Point3<Body> = pose.inverse() * expected;
        assert_close!(recovered, Body::point(body_cm * centimeter), tolerance,);
    }
}

#[test]
fn outgoing_packet_uses_declared_frames_quaternion_order_and_meter_scale() {
    let pose = RigidTransform3::from_parts(
        FrameRotation::<Body, World>::from_rotation_z(90. * degree).unwrap(),
        World::vector([100., 200., 300.] * centimeter),
    );
    let actual = serde_json::to_value(encode(pose)).unwrap();
    let expected: serde_json::Value = serde_json::from_str(INCOMING_POSE).unwrap();

    for field in ["version", "from", "to", "translation_meters"] {
        assert_eq!(actual[field], expected[field], "incorrect {field}");
    }
    let tolerance = Tolerance::from_absolute(1e-12).unwrap();
    for i in 0..4 {
        let actual = actual["quaternion_wxyz"][i].as_f64().unwrap();
        let expected = expected["quaternion_wxyz"][i].as_f64().unwrap();
        assert_close!(actual, expected, tolerance, "quaternion component {i}");
    }
}

#[test]
fn rejects_wrong_schema_instances_and_transform_direction() {
    for (field, value) in [
        ("version", serde_json::json!(2)),
        ("from", serde_json::json!("robot-8/body")),
        ("to", serde_json::json!("other/world")),
        ("from", serde_json::json!("lab/world")),
        ("to", serde_json::json!("robot-7/body")),
    ] {
        let mut packet: serde_json::Value = serde_json::from_str(INCOMING_POSE).unwrap();
        packet[field] = value;
        let result = decode(serde_json::from_value(packet).unwrap());
        assert_eq!(result.err(), Some("unexpected schema or frame identity"));
    }
}

#[test]
fn rejects_wrong_unit_fields_and_malformed_component_arrays() {
    for json in [
        INCOMING_POSE.replace("translation_meters", "translation_centimeters"),
        INCOMING_POSE.replace("quaternion_wxyz", "quaternion_xyzw"),
        INCOMING_POSE.replace("[1.0, 2.0, 3.0]", "[1.0, 2.0]"),
        INCOMING_POSE.replace("\"version\": 1,", "\"version\": 1, \"extra\": true,"),
    ] {
        assert!(serde_json::from_str::<PosePacket>(&json).is_err());
    }
}

#[test]
fn rejects_zero_quaternion_and_nonfinite_geometry() {
    let good: PosePacket = serde_json::from_str(INCOMING_POSE).unwrap();
    let mut bad = good.clone();
    bad.quaternion_wxyz = [0.; 4];
    assert_eq!(decode(bad).err(), Some("invalid quaternion"));

    // JSON cannot represent these values, but the typed packet can also be
    // constructed directly. Validate every component before assigning frames.
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for i in 0..4 {
            let mut bad = good.clone();
            bad.quaternion_wxyz[i] = value;
            assert_eq!(decode(bad).err(), Some("invalid quaternion"));
        }
        for i in 0..3 {
            let mut bad = good.clone();
            bad.translation_meters[i] = value;
            assert_eq!(decode(bad).err(), Some("non-finite translation"));
        }
    }
}
