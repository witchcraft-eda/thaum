//! Integration tests for family units.

use thaum::f64 as types;
use thaum::prelude::*;
use thaum_autodiff::{Dual, directional_derivative, linearize};

quantity_space! { struct Input { length: types::Length, number: types::Number } }

// Unit imports describe fixed scales; the caller's family selects value storage.
fn polynomial<Q: QuantityFamily>(s: Input<Q>) -> Q::Length {
    use thaum::f64::{centimeter, meter};
    let x = s.length / meter.erase();
    (1.0 + x * x) * centimeter.erase()
}

fn reverse<Q: QuantityFamily>(s: Input<Q>) -> Q::Length {
    use thaum::f32::{centimeter, meter};
    let x = s.length / meter.erase();
    centimeter.erase() * (1.0 + x * x)
}

fn inverse<Q: QuantityFamily>(s: Input<Q>) -> Q::InverseTime {
    use thaum::f64::{meter, millisecond};
    (meter / millisecond).erase() / s.length
}

fn velocity<Q: QuantityFamily>(s: Input<Q>) -> Q::Velocity {
    use thaum::f32::second;
    s.length / second.erase()
}

fn compound<Q: QuantityFamily>(s: Input<Q>) -> Q::AngularAcceleration {
    use thaum::f64::{degree, second};
    s.number * (degree / second / second).erase()
}

fn reciprocal<Q: QuantityFamily>(s: Input<Q>) -> Q::InverseTime {
    s.number / thaum::f32::millisecond.erase()
}

fn area<Q: QuantityFamily>(s: Input<Q>) -> Q::Area {
    thaum::f64::centimeter.erase() * s.length
}

fn ratio<Q: QuantityFamily>(s: Input<Q>) -> Q::Number {
    thaum::f32::meter.erase() / s.length
}

macro_rules! suite {
    ($precision:ident, $tolerance:expr) => {
        mod $precision {
            use super::*;
            use thaum::family::$precision::Values;
            use thaum::$precision::*;

            fn near(a: $precision, b: $precision) {
                assert!((a - b).abs() <= $tolerance * (1.0 + b.abs()), "{a} != {b}");
            }

            #[test]
            fn generic_formulas_keep_the_selected_family_in_both_orders() {
                let state: Input<Values> = Input {
                    length: 2.0 * meter,
                    number: 3.0.into(),
                };
                let delta = Input {
                    length: 0.5 * meter,
                    number: 0.2.into(),
                };
                let local = linearize(polynomial, state).unwrap();
                near(local.value.in_unit(centimeter), 5.0);
                near((local.jacobian * delta).in_unit(centimeter), 2.0);
                let backwards = linearize(reverse, state).unwrap();
                assert_eq!(local.value, backwards.value);
                assert_eq!(local.jacobian * delta, backwards.jacobian * delta);
                let result: Length = polynomial(state);
                assert_eq!(result, local.value);

                let squared = linearize(area, state).unwrap();
                near(squared.value.in_unit(meter * meter), 0.02);
                near((squared.jacobian * delta).in_unit(meter * meter), 0.005);
                let speed = linearize(velocity, state).unwrap();
                near(speed.value.in_unit(meter / second), 2.0);
                near((speed.jacobian * delta).in_unit(meter / second), 0.5);
            }

            #[test]
            fn compound_and_reciprocal_units_follow_analytic_derivatives() {
                let state: Input<Values> = Input {
                    length: 2.0 * meter,
                    number: 3.0.into(),
                };
                let delta = Input {
                    length: 0.5 * meter,
                    number: 0.2.into(),
                };
                let local = linearize(inverse, state).unwrap();
                near(local.value.in_unit(hertz), 500.0);
                near((local.jacobian * delta).in_unit(hertz), -125.0);
                let local = linearize(reciprocal, state).unwrap();
                near(local.value.in_unit(hertz), 3000.0);
                near((local.jacobian * delta).in_unit(hertz), 200.0);
                let local = linearize(compound, state).unwrap();
                near(local.value.in_unit(degree / second / second), 3.0);
                near(
                    (local.jacobian * delta).in_unit(degree / second / second),
                    0.2,
                );
                let local = linearize(ratio, state).unwrap();
                near(local.value.into_inner(), 0.5);
                near((local.jacobian * delta).into_inner(), -0.125);
            }

            #[test]
            fn same_unit_division_is_arithmetic_and_in_unit_is_numeric_extraction() {
                let length = 25.0 * centimeter;
                let count: Number = length / centimeter;
                assert_eq!(count, 25.0);
                assert_eq!((1.0 + count * count).into_inner(), 626.0);
                let raw: $precision = length.in_unit(centimeter);
                assert_eq!(raw, 25.0);
                let vectors = [1.0, 2.0] * meter;
                let normalized: Vector2<Number> = vectors / centimeter;
                assert_eq!(normalized[0], 100.0);
                assert_eq!(vectors.in_unit(centimeter).into_array(), [100.0, 200.0]);
                let matrix = [[1.0, 2.0], [3.0, 4.0]] * meter;
                assert_eq!(
                    matrix.in_unit(centimeter).into_array(),
                    [[100.0, 200.0], [300.0, 400.0]]
                );
                assert_eq!(second * (vectors / second), vectors);
                assert_eq!(second * (matrix / second), matrix);
                assert_eq!((meter * 2.0).in_unit(meter), 2.0);
                let complex = Complex::new(2.0 * meter, 3.0 * meter);
                let raw = complex.in_unit(centimeter);
                assert_eq!(raw.re, 200.0);
                assert_eq!(raw.im, 300.0);
                let scaled = second * Complex::new(2.0 * meter / second, 3.0 * meter / second);
                assert_eq!(scaled, complex);
            }

            #[test]
            fn low_level_duals_preserve_distinct_tangent_kinds() {
                let x = Dual::new(2.0 * meter, 0.5 * meter / second);
                let normalized = (x / thaum::f64::centimeter).into_inner();
                let _: $precision = normalized.value;
                let _: InverseTime = normalized.tangent;
                near(normalized.value, 200.0);
                near(normalized.tangent.in_unit(hertz), 50.0);
                let scaled = thaum::Number::from_inner(normalized) * thaum::f32::centimeter;
                assert_eq!(scaled.value, x.value);
                assert_eq!(scaled.tangent, x.tangent);
                let inverse = (thaum::f64::meter / x).into_inner();
                near(inverse.value, 0.5);
                near(inverse.tangent.in_unit(hertz), -0.125);

                let angle = Dual::new(30.0 * degree, 2.0 * radian / second);
                let wave = angle.sin() * thaum::f32::meter;
                let _: Velocity = wave.tangent;
                near(
                    wave.tangent.in_unit(meter / second),
                    2.0 * (30.0_f64.to_radians().cos() as $precision),
                );
            }

            #[test]
            fn custom_unit_scales_work_without_new_family_registration() {
                let definition =
                    UnitDefinition::exact_ratio("pitch", "fixture pitch", 1, 50, meter).unwrap();
                let pitch = definition.unit();
                let local = linearize(|x| x / pitch, 3.0 * meter).unwrap();
                near(local.value.into_inner(), 150.0);
                near((local.jacobian * (0.5 * meter)).into_inner(), 25.0);
                let local = linearize(|n| pitch * n, Number::from_inner(3.0)).unwrap();
                near(local.value.in_unit(meter), 0.06);
                near(
                    (local.jacobian * Number::from_inner(0.5)).in_unit(meter),
                    0.01,
                );
            }
        }
    };
}
suite!(f32, 2e-6);
suite!(f64, 1e-12);

#[test]
fn unit_namespace_does_not_promote_or_prematurely_round_f32_values() {
    use thaum::f32::*;
    let x = Number::from_inner(1.0e20_f32);
    let area: Area = x * (thaum::f64::yoctometer * thaum::f64::yoctometer);
    assert!(area.in_unit(meter * meter) > 0.0);
    let local = linearize(|n| n * (thaum::f64::yoctometer * thaum::f64::yoctometer), x).unwrap();
    assert_eq!(local.value, area);
    // A representable directional derivative survives even when one SI-unit
    // basis derivative would underflow at this precision.
    let derivative = directional_derivative(
        |n| n * (thaum::f64::yoctometer * thaum::f64::yoctometer),
        x,
        x,
    )
    .unwrap();
    assert_eq!(derivative, area);
}
