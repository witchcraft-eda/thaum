//! Integration tests for traces.

use thaum::f64::*;
use thaum_series::Trace;

#[test]
fn borrow_and_interpolate_checked_samples() {
    let x = [0.0 * second, 1.0 * second, 3.0 * second];
    let y = [2.0 * volt, 5.0 * volt, 3.0 * volt];
    let trace = Trace::from_slices(&x, &y).unwrap();

    assert_eq!(trace.axis().as_ptr(), x.as_ptr());
    assert_eq!(trace.duration(), 3.0 * second);
    assert_eq!(trace.max(), 5.0 * volt);
    assert_eq!(trace.interpolate(2.0 * second).unwrap(), 4.0 * volt);
    assert!(trace.interpolate(4.0 * second).is_err());
    assert!(Trace::from_slices(&x, &y[..2]).is_err());
    assert!(Trace::from_slices(&[x[0], x[0], x[1]], &y).is_err());
    assert!(Trace::from_slices(&[x[0], x[2], x[1]], &y).is_err());
    assert!(Trace::from_slices(&x, &[y[0], f64::NAN * volt, y[2]]).is_err());
    assert!(Trace::from_slices(&x[..1], &y[..1]).is_err());

    #[cfg(feature = "tables")]
    {
        let table = trace
            .to_curve(
                thaum_tables::Boundary::Clamp,
                thaum_tables::Interpolation::Linear,
            )
            .unwrap();
        assert_eq!(table.sample(4.0 * second).unwrap(), y[2]);
    }
}

#[cfg(feature = "serde")]
#[test]
fn traces_keep_axis_dimensions_and_revalidate_on_input() {
    let trace = Trace::new(
        vec![1000.0 * hertz, 2000.0 * hertz],
        vec![1.0 * volt, 2.0 * volt],
    )
    .unwrap();
    let mut json = serde_json::to_value(&trace).unwrap();
    assert_eq!(json["x"]["unit"], "Hz");
    assert_eq!(json["y"]["unit"], "V");
    let loaded: Trace<Frequency, Voltage> = serde_json::from_value(json.clone()).unwrap();
    assert_eq!(loaded.axis(), trace.axis());
    assert!(serde_json::from_value::<Trace<Time, Voltage>>(json.clone()).is_err());
    json["x"]["values"] = serde_json::json!([2, 1]);
    assert!(serde_json::from_value::<Trace<Frequency, Voltage>>(json).is_err());
}

#[test]
fn single_precision_traces_keep_time_and_value_types() {
    use thaum::f32::*;

    let trace = Trace::new(
        vec![1.0 * second, 2.0 * second],
        vec![2.0 * volt, 4.0 * volt],
    )
    .unwrap();
    assert_eq!(trace.duration(), 1.0 * second);
    assert_eq!(trace.interpolate(1.5 * second), Ok(3.0 * volt));
}

#[cfg(feature = "serde")]
#[test]
fn trace_wire_preserves_points_and_native_readings() {
    use thaum::scales::{Celsius, Millivolt};
    type T = Reading<Temperature, Celsius>;
    type V = Reading<Voltage, Millivolt>;
    let time = vec![0.0 * second, 2.0 * second];
    let native = Trace::new(
        time.clone(),
        vec![celsius.reading(20.0), celsius.reading(30.0)],
    )
    .unwrap();
    let json = serde_json::to_value(&native).unwrap();
    assert_eq!(json["y"]["unit"], "degC");
    let stored: Trace<Time, T> = serde_json::from_value(json.clone()).unwrap();
    assert_eq!(
        stored.interpolate(1.0 * second).unwrap(),
        celsius.reading(25.0)
    );
    let points: Trace<Time, Temperature> = serde_json::from_value(json).unwrap();
    let json = serde_json::to_value(&points).unwrap();
    assert!(serde_json::from_value::<Trace<Time, TemperatureDifference>>(json.clone()).is_err());
    let restored: Trace<Time, Temperature> = serde_json::from_value(json).unwrap();
    assert_eq!(restored.values(), points.values());

    let volts = Trace::new(
        time,
        vec![millivolt.reading(-0.0), millivolt.reading(125.0)],
    )
    .unwrap();
    let json = serde_json::to_value(&volts).unwrap();
    assert_eq!(json["y"]["prefix"], "m");
    let restored: Trace<Time, V> = serde_json::from_value(json).unwrap();
    assert!(restored.values()[0].raw().is_sign_negative());
    assert_eq!(restored.values(), volts.values());
}

#[cfg(feature = "serde")]
#[test]
fn pressure_references_survive_import_interpolation_and_export() {
    use thaum_series::UnitSeries;
    let input = UnitSeries::from_label_auto("bar(g)", &[-1.0, 3.0]).unwrap();
    assert!(input.to_samples::<AbsolutePressure>().is_err());
    assert!(input.to_samples::<Pressure>().is_err());
    assert!(UnitSeries::from_label_auto("bar(a)", &[-1.0]).is_err());
    let points = input.to_samples::<GaugePressure>().unwrap();
    let trace = Trace::new(vec![0.0 * second, 1.0 * second], points).unwrap();
    assert_eq!(trace.interpolate(0.5 * second).unwrap().in_unit(bar), 1.0);
    let json = serde_json::to_value(&trace).unwrap();
    assert!(serde_json::from_value::<Trace<Time, AbsolutePressure>>(json.clone()).is_err());
    let restored: Trace<Time, GaugePressure> = serde_json::from_value(json).unwrap();
    assert_eq!(restored.values(), trace.values());

    let points = UnitSeries::from_label_auto("psia", &[1., 2.])
        .unwrap()
        .to_samples::<AbsolutePressure>()
        .unwrap();
    let trace = Trace::new(trace.axis().to_vec(), points).unwrap();
    let restored: Trace<Time, AbsolutePressure> =
        serde_json::from_str(&serde_json::to_string(&trace).unwrap()).unwrap();
    assert_eq!(restored.values(), trace.values());
}

#[cfg(feature = "serde")]
#[test]
fn prefixed_celsius_traces_preserve_the_native_samples_and_origin() {
    use thaum_series::UnitSeries;

    let raw = [-273150.0, 1e-16, 1000.0];
    let readings = raw.map(|x| millidegree_celsius.reading(x));
    let column = UnitSeries::from_samples(&readings).unwrap();
    assert_eq!((column.prefix(), column.unit()), ("m", "degC"));
    assert_eq!(column.values(), raw);
    assert_eq!(column.to_celsius_vec().unwrap(), raw.map(|x| x / 1000.0));
    assert_eq!(column.to_si_vec().unwrap(), [0., 273.15, 274.15]);
    for label in ["mdegC", "m°C", "millidegree_celsius"] {
        let series = UnitSeries::from_label_auto(label, &raw).unwrap();
        assert_eq!(series.to_si_vec().unwrap(), column.to_si_vec().unwrap());
        assert_eq!(
            series.to_samples::<Temperature>().unwrap(),
            readings.map(|r| r.into_quantity())
        );
    }

    let axis = vec![0.0 * second, 1.0 * second, 2.0 * second];
    let trace = Trace::new(axis, readings.to_vec()).unwrap();
    let json = serde_json::to_string(&trace).unwrap();
    let restored: Trace<Time, Reading<Temperature, thaum::scales::MillidegreeCelsius>> =
        serde_json::from_str(&json).unwrap();
    assert_eq!(restored.values(), readings);
}

#[cfg(feature = "tables")]
#[test]
fn native_trace_and_curve_agree_without_rounding_through_kelvin() {
    use thaum_tables::{Boundary, Interpolation};

    let x = [millisecond.reading(0.0), millisecond.reading(500.0)];
    let y = [celsius.reading(-1.0), celsius.reading(1.0)];
    let trace = Trace::from_slices(&x, &y).unwrap();
    let curve = trace
        .to_curve(Boundary::Reject, Interpolation::Linear)
        .unwrap();
    let query = millisecond.reading(125.0);
    let (value, slope) = curve.sample_with_slope(query).unwrap();

    assert_eq!(curve.data().axis.knots, x);
    assert_eq!(curve.data().values, y);
    assert_eq!(value, trace.interpolate(query).unwrap());
    assert_eq!(value.raw(), -0.5);
    assert_eq!(slope.per_si(), trace.slopes().unwrap()[0].per_si());
    let rate: TemperatureRate = slope.try_quantity().unwrap();
    assert_eq!(rate, 4.0 * kelvin_per_second);
    assert_eq!(rate, trace.derivative().unwrap().values()[0]);

    let tiny = [celsius.reading(0.0), celsius.reading(2.0 * f64::EPSILON)];
    let curve = Trace::from_slices(&x, &tiny)
        .unwrap()
        .to_curve(Boundary::Reject, Interpolation::Linear)
        .unwrap();
    assert_eq!(
        curve.sample(millisecond.reading(250.0)).unwrap().raw(),
        f64::EPSILON
    );
}

#[cfg(feature = "tables")]
#[test]
fn slope_conversion_precedes_range_checks() {
    use thaum_tables::{Boundary, Interpolation};

    let time = [0.0 * second, 0.01 * second];
    let position = [micrometer.reading(0.0), micrometer.reading(1e307)];
    let trace = Trace::from_slices(&time, &position).unwrap();
    let rate = trace.slopes().unwrap()[0].per_si();
    assert!((rate / 1e303 - 1.0).abs() < 1e-14);
    let curve = trace
        .to_curve(Boundary::Reject, Interpolation::Linear)
        .unwrap();
    assert_eq!(curve.sample_with_slope(time[0]).unwrap().1.per_si(), rate);

    let time = [millisecond.reading(0.0), millisecond.reading(1e300)];
    let position = [kilometer.reading(0.0), kilometer.reading(1e-25)];
    let trace = Trace::from_slices(&time, &position).unwrap();
    assert_eq!(trace.slopes().unwrap()[0].per_si(), 1e-319);
}
