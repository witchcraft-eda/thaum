//! Integration tests for vectors.

#![cfg(feature = "linear")]

use thaum::NormalizeError;
use thaum::f64::*;
#[cfg(feature = "model")]
use thaum::{Coordinate, QuantitySpace, linear_map};

#[test]
fn constructors_units_and_component_access_preserve_quantity_types() {
    let mut position = Vector3::new(1.0 * meter, 20.0 * centimeter, 0.0 * meter);
    assert_eq!(position, [1.0, 0.2, 0.0] * meter);
    assert_eq!(Vector3::new(1.0, 0.2, 0.0) * meter, position);
    position[2] = 30.0 * centimeter;
    assert_eq!(
        position.in_unit(centimeter).into_array(),
        [100.0, 20.0, 30.0]
    );
    let copied: Vector3<Length> = position.into_array().into();
    assert_eq!(copied, position);
    assert_eq!(
        std::mem::size_of_val(&position),
        3 * std::mem::size_of::<f64>()
    );
    let vector = Vector::<Length, 5>::from_array([1.0 * meter; 5]);
    assert_eq!(vector[4], 1.0 * meter);
}

#[test]
fn arithmetic_changes_component_quantity_kinds() {
    let mut position = [0.0, 1.5, 0.0] * meter;
    let mut velocity = [2.0, 0.0, 0.0] * meter / second;
    let gravity = [0.0, -9.81, 0.0] * meter / second / second;
    velocity += gravity * (0.1 * second);
    position += velocity * (0.1 * second);
    assert!((position[1].in_unit(meter) - 1.4019).abs() < 1e-14);
    assert_eq!(position[0], 0.2 * meter);
    assert_eq!(
        (-velocity).into_array(),
        [-velocity[0], -velocity[1], -velocity[2]]
    );
    assert_eq!(2.0 * velocity, velocity * 2.0);
    assert_eq!((2.0 * second) * velocity, velocity * (2.0 * second));
    assert_eq!(
        ([1.0, 2.0] * meter) / (1.0 * meter),
        Vector2::new(Number::from(1.0), Number::from(2.0))
    );
    let launch = [1.0, 0.0, 0.0] * (10.0 * meter / second);
    assert_eq!(launch[0], 10.0 * meter / second);
}

#[test]
fn norms_and_normalization_are_stable_at_extreme_magnitudes() {
    let velocity = [3.0, 4.0, 0.0] * meter / second;
    assert_eq!(velocity.norm(), 5.0 * meter / second);
    let direction = velocity.try_normalized().unwrap();
    assert_eq!(direction, Vector3::new(0.6, 0.8, 0.0));
    assert_eq!(direction * velocity.norm(), velocity);
    assert_eq!(([3.0, 4.0] * radian).norm(), 5.0 * radian);

    for magnitude in [1.7e308, 1e-308] {
        let vector = [magnitude; 3] * meter;
        let direction = vector.try_normalized().unwrap();
        assert!((direction.norm() - 1.0).abs() < 1e-15);

        for value in direction.into_array() {
            assert!((value - 1.0 / 3.0_f64.sqrt()).abs() < 1e-15);
        }
    }
    assert!(matches!(
        ([0.0; 3] * meter).try_normalized(),
        Err(NormalizeError::Zero)
    ));

    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            ([value, 1.0, 0.0] * meter).try_normalized(),
            Err(NormalizeError::NonFinite)
        ));
    }

    let empty = Vector::<Length, 0>::from_array([]);
    assert_eq!(empty.norm(), Length::ZERO);
    assert_eq!(empty.try_normalized(), Err(NormalizeError::Zero));
}

#[test]
fn dot_and_cross_products_select_energy_and_torque() {
    let lever = [1.0, 0.0, 0.0] * meter;
    let force = [2.0, 3.0, 0.0] * newton;
    let work: Energy = lever.dot(force);
    assert_eq!(work, 2.0 * joule);
    assert_eq!(force.dot(lever), work);
    let torque: Vector3<Torque> = lever.cross(force);
    assert_eq!(torque[2], "3N*m".parse().unwrap());
    assert_eq!(torque[0], Torque::ZERO);
    assert_eq!(force.cross(lever), -torque);
    let velocity = [3.0, 4.0, 0.0] * meter / second;
    let kinetic = 0.5 * (2.0 * kilogram) * velocity.dot(velocity);
    assert_eq!(kinetic, 25.0 * joule);
    let area = lever.cross([0.0, 2.0, 0.0] * meter);
    assert_eq!(area[2].in_unit(meter * meter), 2.0);
    assert_eq!(lever.dot(lever).in_unit(meter * meter), 1.0);
    let angular_momentum: AngularMomentum = "3kg*m^2/s".parse().unwrap();
    let momentum = [1.0, 1.0, 0.0] * angular_momentum;
    let omega = [0.0, 2.0, 0.0] * radian / second;
    assert_eq!(omega.dot(momentum), 6.0 * joule);
    assert_eq!(omega.cross(momentum)[2], "-6N*m".parse().unwrap());
}

#[cfg(feature = "model")]
#[derive(Clone, Copy, Debug, PartialEq, QuantitySpace)]
#[quantity_space(rate = Rate)]
struct State {
    position: Vector3<Length>,
    phase: Angle,
    velocity: Vector3<Velocity>,
}

#[test]
#[cfg(feature = "model")]
fn vector_state_fields_integrate_and_maps_preserve_flattened_field_offsets() {
    let state = State {
        position: [1.0, 2.0, 3.0] * meter,
        phase: 0.5 * radian,
        velocity: [4.0, 5.0, 6.0] * meter / second,
    };
    assert_eq!(State::DIMENSION, 7);
    assert_eq!(State::from_coordinates(state.into_coordinates()), state);
    let restoring: InverseTimeSquared = "0.25s^-2".parse().unwrap();
    let dynamics = linear_map!(|s: State| Rate {
        position: s.velocity,
        phase: s.phase / (1.0 * second),
        velocity: -restoring * s.position,
    });
    let rate = dynamics * state;
    assert_eq!(rate.position, state.velocity);
    assert_eq!(rate.phase, 0.5 * radian / second);
    assert_eq!(rate.velocity[2], -0.75 * meter / second / second);
    let advanced = state + rate * (2.0 * second);
    assert_eq!(advanced.position, [9.0, 12.0, 15.0] * meter);
    assert_eq!(advanced.phase, 1.5 * radian);
    let map = linear_map! { State => State {
        position: { position: 2.0 }, phase: { phase: 3.0 }, velocity: { velocity: 4.0 }
    } };
    assert_eq!(map.solve(map * state).unwrap(), state);
}

#[test]
#[cfg(feature = "model")]
fn f32_provides_the_same_vector_and_rate_api() {
    use thaum::f32::*;
    #[derive(Clone, Copy, QuantitySpace)]
    #[quantity_space(rate = SingleRate)]
    struct SingleState {
        position: Vector2<Length>,
        velocity: Vector2<Velocity>,
    }

    let velocity = [3.0, 4.0] * meter / second;
    assert_eq!(velocity.norm(), 5.0 * meter / second);
    assert!((velocity.try_normalized().unwrap().norm() - 1.0).abs() < 1e-6);
    let state = SingleState {
        position: [0.0, 1.0] * meter,
        velocity,
    };

    let rate = SingleRate {
        position: state.velocity,
        velocity: [0.0, -9.81] * meter / second / second,
    };

    let next = state + rate * (0.1 * second);
    assert!((next.position[1].in_unit(meter) - 1.4).abs() < 1e-6);
    assert!((next.velocity[1].in_unit(meter / second) - 3.019).abs() < 1e-6);
    let force = [0.0, 1.0, 0.0] * newton;
    let torque = ([2.0, 0.0, 0.0] * meter).cross(force);
    assert_eq!(torque[2].into_si(), 2.0_f32);
}

#[cfg(feature = "serde")]
#[test]
fn serde_uses_fixed_length_arrays_of_quantity_strings() {
    let value: Vector3<Length> = serde_json::from_str(r#"["1m", "20cm", "0m"]"#).unwrap();
    assert_eq!(value, [1.0, 0.2, 0.0] * meter);
    let encoded = serde_json::to_string(&value).unwrap();
    assert_eq!(
        serde_json::from_str::<Vector3<Length>>(&encoded).unwrap(),
        value
    );
    assert_eq!(encoded, r#"["1 m","200 mm","0 m"]"#);

    for invalid in [
        r#"["1m","2m"]"#,
        r#"["1m","2m","3m","4m"]"#,
        r#"["1m","2s","3m"]"#,
        "[1,2,3]",
    ] {
        assert!(serde_json::from_str::<Vector3<Length>>(invalid).is_err());
    }

    let numeric = Vector3::new(1.0, 2.0, 3.0);
    assert_eq!(serde_json::to_string(&numeric).unwrap(), "[1.0,2.0,3.0]");
    let many = Vector::<Length, 40>::from_array([1.0 * meter; 40]);
    let encoded = serde_json::to_string(&many).unwrap();
    assert_eq!(
        serde_json::from_str::<Vector<Length, 40>>(&encoded).unwrap(),
        many
    );
}
