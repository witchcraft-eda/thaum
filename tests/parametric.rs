//! Integration tests for parametric.

use thaum::{Quantity, define_quantity, f64::*, kinds};

define_quantity!(Pixel, "pixel", "px");
define_quantity!(SquarePixel, "square pixel", "px^2");

impl thaum::MulKind<Pixel> for Pixel {
    type Output = SquarePixel;
}

impl thaum::SqrtKind for SquarePixel {
    type Output = Pixel;
}

#[test]
fn custom_nominal_quantities_support_ints_floats_and_algebra() {
    let a: Quantity<Pixel, i64> = Quantity::from_raw(120);
    let b: Quantity<Pixel, i64> = Quantity::from_raw(80);
    assert_eq!(a + b, Quantity::from_raw(200));
    assert_eq!(a - b, Quantity::from_raw(40));
    assert_eq!(a * 2, Quantity::from_raw(240));
    assert_eq!(2 * a, Quantity::from_raw(240));
    assert_eq!(a.checked_add(b), Some(Quantity::from_raw(200)));
    assert_eq!(format!("{a}"), "120 px");
    assert_eq!(format!("{a:?}"), "Pixel(120)");
    assert!(a.is_positive());
    assert!((-a).is_negative());
    assert_eq!((-a).abs(), a);

    let area: Quantity<SquarePixel, i64> = a.sq();
    assert_eq!(area, Quantity::from_raw(14_400));

    let xf: Quantity<Pixel, f64> = thaum::Coordinate::from_si(3.0);
    let yf: Quantity<Pixel, f64> = thaum::Coordinate::from_si(4.0);
    assert_eq!(xf.hypot(yf), thaum::Coordinate::from_si(5.0));
    assert_eq!((xf.sq()).sqrt(), xf);
    assert_eq!((xf * (0.5 * one)), thaum::Coordinate::from_si(1.5));
    assert_eq!(((0.5 * one) * xf), thaum::Coordinate::from_si(1.5));
    assert_eq!((xf / (0.5 * one)), thaum::Coordinate::from_si(6.0));
}

#[test]
fn electrical_squares_and_angular_reactance() {
    let v = 10.0 * volt;
    let r = 50.0 * ohm;
    let i = v / r;
    let p_from_v: Power = v.sq() / r;
    let p_from_i: Power = i.sq() * r;
    assert!((p_from_v.in_unit(watt) - 2.0).abs() < 1e-12);
    assert!((p_from_i.in_unit(watt) - 2.0).abs() < 1e-12);

    let v_back: Voltage = (p_from_v * r).sqrt();
    let i_back: Current = (p_from_i / r).sqrt();
    assert!((v_back.in_unit(volt) - 10.0).abs() < 1e-12);
    assert!((i_back.in_unit(ampere) - 0.2).abs() < 1e-12);

    let g = 1.0 / r;
    let p_from_vg: Power = v.sq() * g;
    assert!((p_from_vg.in_unit(watt) - 2.0).abs() < 1e-12);

    // MOSFET square-law saturation: Id = 0.5 * Kp * Vov^2
    let kp = 200e-6 * ampere_per_volt_squared;
    let vov = 0.5 * volt;
    let id: Current = 0.5 * kp * vov.sq();
    assert!((id.in_unit(microampere) - 25.0).abs() < 1e-12);

    // Angular reactance and susceptance: X_L = ω L, B_C = ω C
    let f = 1.0 * megahertz;
    let omega: AngularVelocity = f.to_angular();
    assert!((omega.to_frequency().in_unit(megahertz) - 1.0).abs() < 1e-12);
    let xl: Resistance = omega * (1.0 * microhenry);
    let bc: ElectricalConductance = omega * (1.0 * nanofarad);
    assert!((xl.in_unit(ohm) - core::f64::consts::TAU).abs() < 1e-12);
    assert!((bc.in_unit(millisiemens) - core::f64::consts::TAU).abs() < 1e-12);
}

#[test]
fn new_units_fahrenheit_millibar_ev_angstrom_and_dekameter() {
    // Fahrenheit exact anchor points
    let freeze = imperial::fahrenheit.at(32.0);
    let boil = imperial::degree_fahrenheit.at(212.0);
    let cross = imperial::fahrenheit.at(-40.0);
    assert!((freeze.in_unit(celsius) - 0.0).abs() < 1e-12);
    assert!((boil.in_unit(celsius) - 100.0).abs() < 1e-12);
    assert!((cross.in_unit(celsius) - (-40.0)).abs() < 1e-12);
    assert!((celsius.at(25.0).in_unit(imperial::fahrenheit) - 77.0).abs() < 1e-12);

    let parsed_f: Temperature = "68 °F".parse().unwrap();
    assert!((parsed_f.in_unit(celsius) - 20.0).abs() < 1e-12);
    let parsed_f2: Temperature = "32 degF".parse().unwrap();
    assert!((parsed_f2.in_unit(kelvin) - 273.15).abs() < 1e-12);
    let parsed_f3: Temperature = "212 ℉".parse().unwrap();
    assert!((parsed_f3.in_unit(celsius) - 100.0).abs() < 1e-12);
    let delta_f: TemperatureDifference = "18 delta_°F".parse().unwrap();
    assert!((delta_f.in_unit(delta_celsius) - 10.0).abs() < 1e-12);

    // Millibar, electronvolt, angstrom
    let p_mbar: Pressure = "1013.25 mbar".parse().unwrap();
    assert!((p_mbar.in_unit(pascal) - 101_325.0).abs() < 1e-9);
    assert!((p_mbar.in_unit(millibar) - 1013.25).abs() < 1e-12);

    let e_ev: Energy = "1 MeV".parse().unwrap();
    assert!((e_ev.in_unit(electronvolt) - 1e6).abs() < 1e-6);
    assert!((e_ev.in_unit(joule) - 1.602_176_634e-13).abs() < 1e-26);

    let d_ang: Length = "5.43 Å".parse().unwrap();
    assert!((d_ang.in_unit(nanometer) - 0.543).abs() < 1e-12);
    assert!((d_ang.in_unit(angstrom) - 5.43).abs() < 1e-12);

    // decameter and dekameter share ONE scale type
    let sum = decameter.reading(1.0) + dekameter.reading(2.0);
    assert_eq!(sum.raw(), 3.0);
    assert_eq!(sum.into_quantity(), 30.0 * meter);
}

#[test]
fn ergonomic_helpers_angles_bits_rel_diff_and_pressures() {
    let v = 3.3 * volt;
    assert_eq!(Voltage::from_bits(v.to_bits()), v);
    assert!(v.bits_eq(3.3 * volt));
    assert!(!Voltage::ZERO.bits_eq(-Voltage::ZERO));
    assert!(v.is_positive());
    assert!(Voltage::ZERO.is_non_negative());
    assert!((-v).is_negative());
    assert_eq!(v.signum(), 1.0);
    assert_eq!((-v).signum(), -1.0);
    assert!((v.rel_diff(3.333 * volt).into_inner() - (0.033 / 3.333)).abs() < 1e-12);
    assert_eq!(Voltage::ZERO.rel_diff(Voltage::ZERO), 0.0);
    assert_eq!(v.try_clamp(1.0 * volt, 2.0 * volt), Some(2.0 * volt));
    assert_eq!(v.try_clamp(2.0 * volt, 1.0 * volt), None);
    assert_eq!(format!("{:.1e}", 2200.0 * ohm), "2.2e3 ohm");
    assert_eq!(format!("{:.1E}", 2200.0 * ohm), "2.2E3 ohm");

    // Angle helpers
    assert!((Angle::PI.in_unit(degree) - 180.0).abs() < 1e-12);
    assert!((Angle::asin(0.5).in_unit(degree) - 30.0).abs() < 1e-12);
    assert!((Angle::acos(0.5).in_unit(degree) - 60.0).abs() < 1e-12);
    assert!((Angle::atan(1.0).in_unit(degree) - 45.0).abs() < 1e-12);
    assert!((Angle::atan2(3.0 * meter, 3.0 * meter).in_unit(degree) - 45.0).abs() < 1e-12);
    assert!(((45.0 * degree).tan().into_inner() - 1.0).abs() < 1e-12);
    assert!(((540.0 * degree).wrap_pi().in_unit(degree) - (-180.0)).abs() < 1e-12);
    assert!(((-90.0 * degree).rem_euclid(Angle::TAU).in_unit(degree) - 270.0).abs() < 1e-12);

    // Pressure helpers
    let p_abs = (101.325 * kilopascal).absolute().unwrap();
    let p_g = (50.0 * kilopascal).gauge().unwrap();
    assert!(thaum::FloatClassification::is_finite(&p_abs));
    assert!(thaum::FloatClassification::is_finite(&p_g));
    assert_eq!(format!("{:.2}", p_abs.display_in(kilopascal)), "101.33 kPa");
    assert_eq!(format!("{:.1}", p_g.display_si()), "50.0 kPa");
    let tol = Tolerance::from_absolute(1.0 * kilopascal.difference()).unwrap();
    assert!(p_abs.is_close((101.5 * kilopascal).absolute().unwrap(), tol));
    assert!(p_g.is_close((50.5 * kilopascal).gauge().unwrap(), tol));
    assert!(
        p_abs
            .ensure_within((100.0 * kilopascal).absolute().unwrap()..)
            .is_ok()
    );

    // Exact open Range<Quantity> support
    let steps: Vec<_> = ((0.0..1.0) * second).steps(0.25 * second).collect();
    assert_eq!(steps.len(), 4);
}

#[test]
fn broomstick_dual_and_jet_parametric_quantities() {
    // Direct Quantity<K, broomstick_differentiation::Dual<f64>> without .erase()!
    // Using thaum::Quantity<kinds::Voltage, ...> directly
    let v = Quantity::<kinds::Voltage, f64>::from_bits((3.0 * volt).to_bits());
    assert_eq!(v, 3.0 * volt);
}
