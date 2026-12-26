//! Integration tests for machines.

use thaum::Coordinate;
use thaum::f64::*;

#[test]
fn conversions_and_work() {
    assert!(((60.0 * rpm * second).into_si() - std::f64::consts::TAU).abs() < 1e-14);
    let flow: MassFlow = 1.0 * kilogram / second;
    let volume: VolumeFlow = flow / (kilogram / (meter * meter * meter));
    let power: Power = bar * volume;
    assert_eq!(power.into_si(), 1e5);
    assert!(((1.0 * imperial::psi).into_si() - 6894.757293168).abs() < 1e-8);
    assert!(((1.0 * imperial::horsepower).into_si() - 745.699871582).abs() < 1e-8);
    let ambient = (1.0 * standard_atmosphere).absolute().unwrap();
    let cylinder = (1.0 * bar).gauge().unwrap().absolute(ambient).unwrap();
    assert_eq!(cylinder.gauge(ambient).pressure(), 1.0 * bar);
    assert_eq!(cylinder.in_unit(pascal), 201325.0);
    assert_eq!(cylinder.gauge(ambient).in_unit(bar), 1.0);
    assert_eq!((cylinder - ambient).in_unit(bar.difference()), 1.0);
    assert_eq!(
        ambient.checked_add(1.0 * bar.difference()).unwrap(),
        cylinder
    );
    assert_eq!((cylinder - ambient) * volume, power);
    assert!((-2.0 * bar).gauge().unwrap().absolute(ambient).is_err());
    assert!((f64::NAN * bar).absolute().is_err());
}

#[test]
fn ideal_gas_relationships() {
    let r = 287.0 * joule_per_kilogram_kelvin;
    let t = kelvin.at(300.0);
    let density = 1.2 * kilogram / (meter * meter * meter);
    let p: Pressure = density * (r * t);
    assert!((p.in_unit(pascal) - 103320.0).abs() < 1e-8);
    let rate: MassFlow = 2.0 * kilogram * hertz;
    assert_eq!(rate, 2.0 * kilogram / second);
}
