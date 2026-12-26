//! Integration tests for trace math.

use thaum::f64::*;
use thaum_series::{SeriesError, Trace};

#[test]
fn power_and_energy_follow_the_sample_and_axis_types() {
    let time = [0.0 * second, 1.0 * second, 3.0 * second];
    let voltage = [1.0 * volt, 2.0 * volt, 4.0 * volt];
    let current = [2.0 * ampere; 3];
    let v = Trace::from_slices(&time, &voltage).unwrap();
    let i = Trace::from_slices(&time, &current).unwrap();
    let power: Trace<Time, Power> = v.try_mul(&i).unwrap();
    let energy: Energy = power.integrate().unwrap();
    assert_eq!(energy, 15.0 * joule);
    assert_eq!(
        power.cumulative_integral().unwrap().values(),
        &[0.0 * joule, 3.0 * joule, energy]
    );
    let velocity = vec![
        0.0 * meter / second,
        1.0 * meter / second,
        9.0 * meter / second,
    ];
    let acceleration: Trace<Time, Acceleration> = Trace::new(time.to_vec(), velocity)
        .unwrap()
        .derivative()
        .unwrap();
    assert_eq!(acceleration.values()[1], 2.0 * meter / second / second);
}

#[test]
fn combining_requires_explicit_alignment_even_if_lengths_match() {
    let a = Trace::new(vec![0., 1., 2.], vec![1., 2., 3.]).unwrap();
    let b = Trace::new(vec![0., 1.5, 2.], vec![2., 5., 6.]).unwrap();
    assert!(matches!(
        a.try_add(&b),
        Err(SeriesError::AxisMismatch { index: 1 })
    ));
    let aligned = b.resample(a.axis()).unwrap();
    assert_eq!(a.try_mul(&aligned).unwrap().values(), &[2., 8., 18.]);
    assert!(b.resample(&[-1., 0.]).is_err());
    assert!(b.resample(&[1., 0.]).is_err());
    assert!(
        a.try_div(&Trace::new(a.axis().to_vec(), vec![0., 0., 0.]).unwrap())
            .is_err()
    );
}

#[test]
fn derivative_cancels_the_scales_of_dimensionless_ratios() {
    let x = [millimeter.reading(0.0), millimeter.reading(1000.0)];
    let y = [meter.reading(0.0), meter.reading(1.0)];
    let trace = Trace::from_slices(&x, &y).unwrap();
    let rate = trace.derivative().unwrap();
    assert_eq!(rate.values()[0].into_inner(), 1.0);
}

#[test]
fn calculus_combines_readings_and_quantities_in_physical_units() {
    let time = [millisecond.reading(0.0), millisecond.reading(500.0)];
    let distance = [0.0 * meter, 2.0 * meter];
    let velocity = Trace::from_slices(&time, &distance)
        .unwrap()
        .derivative()
        .unwrap();
    assert_eq!(velocity.values()[0], 4.0 * meter / second);

    let powers = [milliwatt.reading(2000.0); 2];
    let trace = Trace::from_slices(&time, &powers).unwrap();
    let energy: Energy = trace.integrate().unwrap();
    assert_eq!(energy, 1.0 * joule);
    assert_eq!(trace.cumulative_integral().unwrap().values()[1], energy);

    let seconds = [0.0 * second, 0.5 * second];
    let mixed = Trace::from_slices(&seconds, &powers).unwrap();
    assert_eq!(mixed.integrate().unwrap(), energy);
}

#[test]
fn temperature_rates_use_differences_even_with_two_prefixed_axes() {
    let time = [millisecond.reading(0.0), millisecond.reading(500.0)];
    let native = [
        millidegree_celsius.reading(-500.0),
        millidegree_celsius.reading(500.0),
    ];
    let rates = Trace::from_slices(&time, &native)
        .unwrap()
        .derivative()
        .unwrap();
    let rate: TemperatureRate = rates.values()[0];
    assert_eq!(rate, 2.0 * kelvin_per_second);
    assert_eq!(rate * second, 2.0 * delta_kelvin);

    let points = [celsius.at(-0.5), celsius.at(0.5)];
    let trace = Trace::from_slices(&time, &points).unwrap();
    assert_eq!(trace.derivative().unwrap().values(), rates.values());
}

#[test]
fn pressure_rates_are_independent_of_the_reference() {
    let time = [0.0 * second, 2.0 * second];
    let pressure = [1.0 * bar, 3.0 * bar];
    let absolute = pressure.map(|p| p.absolute().unwrap());
    let gauge = pressure.map(|p| p.gauge().unwrap());
    let rates: Trace<Time, PressureRate> = Trace::from_slices(&time, &absolute)
        .unwrap()
        .derivative()
        .unwrap();
    let expected = 100_000.0 * pascal_per_second;
    assert_eq!(rates.values(), &[expected; 2]);
    assert_eq!(rates.integrate().unwrap(), absolute[1] - absolute[0]);

    let relative = Trace::from_slices(&time, &gauge).unwrap();
    assert_eq!(relative.derivative().unwrap().values(), rates.values());
    let linear = Trace::from_slices(&time, &pressure).unwrap();
    assert_eq!(linear.derivative().unwrap().values(), rates.values());
}

#[test]
fn unnamed_slopes_use_the_same_stencil_and_physical_steps() {
    let x = [0.0, 1000.0, 3000.0].map(|v| millimeter.reading(v));
    let y = [0.0, 1.0, 9.0].map(|v| celsius.reading(v));
    let trace = Trace::from_slices(&x, &y).unwrap();
    let slopes = trace.slopes().unwrap();
    assert_eq!(slopes.len(), x.len());
    assert_eq!(slopes[0].per_si(), 1.0);
    assert_eq!(slopes[1].apply(2.0 * meter), 4.0 * delta_kelvin);
    assert_eq!(slopes[2].per_si(), 4.0);
}
