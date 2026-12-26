//! Integration tests for maps.

use Boundary::*;
use Interpolation::MonotoneCubic;
#[cfg(feature = "autodiff")]
use thaum::differentiation::Dual;
use thaum::f64::*;
use thaum_tables::*;

#[test]
fn cubic_preserves_plateaus_and_extrema() {
    let c = Curve::new(
        Axis::new(vec![0.0, 1.0, 1.5, 4.0], Clamp),
        vec![0.0, 1.0, 1.0, 0.0],
        MonotoneCubic,
    )
    .unwrap();
    let mut cursor = Cursor::default();
    for i in -10..=410 {
        let x = i as f64 / 100.0;
        let (y, d) = c.sample_with_slope_and_cursor(x, &mut cursor).unwrap();
        assert!((0.0..=1.0).contains(&y));
        if (1.0..=1.5).contains(&x) {
            assert_eq!(y, 1.0);
            assert_eq!(d.per_si(), 0.0)
        }
    }
    assert_eq!(c.sample_with_slope(-1.0).unwrap().1.per_si(), 0.0);
    assert_eq!(c.sample(f64::NAN), Err(Error::NonFinite));
}

#[test]
fn seam_and_temperature_tangent() {
    let c = Curve::new(
        Axis::new(vec![0.0, 1.0, 2.0], Periodic),
        vec![kelvin.at(300.0), kelvin.at(400.0), kelvin.at(300.0)],
        Interpolation::Linear,
    )
    .unwrap();
    assert_eq!(c.sample(-0.25), c.sample(1.75));
    #[cfg(feature = "autodiff")]
    assert_eq!(
        c.sample_dual(Dual::new(0.5, 0.01)).unwrap().tangent,
        kelvin.at(1.0) - kelvin.at(0.0)
    );
    assert_eq!(
        Curve::new(
            Axis::new(vec![0.0, 1.0], Periodic),
            vec![2.0, 3.0],
            Interpolation::Linear
        )
        .unwrap_err(),
        Error::OpenSeam {
            axis: 0,
            first: 0,
            last: 1
        }
    );
}

#[test]
fn heterogeneous_map_gradient_and_dual() {
    let torque = Torque::from(1.0 * newton * meter);
    let map = Table2::new(
        Axis::new(vec![0.0 * rpm, 1000.0 * rpm], Reject),
        Axis::new(vec![0.0, 1.0], Clamp),
        vec![0.0 * torque, 1.0 * torque, 2.0 * torque, 5.0 * torque],
    )
    .unwrap();
    let (v, dx, dy) = map.sample_with_gradient(500.0 * rpm, 0.5).unwrap();
    assert_eq!(v, 2.0 * torque);
    assert_eq!(dy.apply(0.5), 1.0 * torque);
    assert!(
        (dx.apply(100.0 * rpm) - 0.3 * torque)
            .in_unit(newton_meter)
            .abs()
            < 1e-12
    );
    #[cfg(feature = "autodiff")]
    let tangent = map
        .sample_dual(Dual::new(500.0 * rpm, 100.0 * rpm), Dual::new(0.5, 0.5))
        .unwrap()
        .tangent;
    #[cfg(feature = "autodiff")]
    assert_eq!(tangent, dx.apply(100.0 * rpm) + 1.0 * torque);
    assert_eq!(map.sample(2000.0 * rpm, 0.5), Err(Error::Outside));
    let a = Axis::new(vec![0.0, 1.0], Boundary::Linear);
    let grid = Table3::new(a.clone(), a.clone(), a, (0..8).map(f64::from).collect()).unwrap();
    let (v, x, y, z) = grid.sample_with_gradient(1.5, 0.5, 0.25).unwrap();
    assert_eq!(
        (v, x.per_si(), y.per_si(), z.per_si()),
        (7.25, 4.0, 2.0, 1.0)
    );
}

#[cfg(feature = "serde")]
#[test]
fn serialized_data_is_revalidated() {
    let c = Curve::new(
        Axis::new(vec![0.0 * meter, 1.0 * meter], Reject),
        vec![0.0, 2.0],
        Interpolation::Linear,
    )
    .unwrap();
    let mut data: CurveData<Length, f64> =
        serde_json::from_str(&serde_json::to_string(c.data()).unwrap()).unwrap();
    assert_eq!(
        Curve::try_from(data.clone()).unwrap().sample(0.5 * meter),
        Ok(1.0)
    );
    data.axis.knots.reverse();
    assert_eq!(
        Curve::try_from(data).unwrap_err(),
        Error::NonIncreasing { axis: 0, index: 1 }
    )
}

#[test]
fn absolute_pressure_uses_signed_differences() {
    let p = |v: f64| (v * bar).absolute().unwrap();
    let curve = Curve::new(
        Axis::new(vec![p(1.), p(2.)], Boundary::Linear),
        vec![p(1.), p(3.)],
        Interpolation::Linear,
    )
    .unwrap();
    let (value, slope) = curve.sample_with_slope(p(1.5)).unwrap();
    assert_eq!(value, p(2.));
    assert_eq!(slope.apply(p(1.) - p(2.)), p(1.) - p(3.));
    assert!(matches!(curve.sample(p(0.)), Err(Error::Outside)));
}

#[cfg(feature = "serde")]
#[test]
fn direct_deserialization_rebuilds_curves_and_rejects_bad_grids() {
    let axis = || Axis::new(vec![0.0 * meter, 1.0 * meter], Reject);
    let curve = Curve::new(axis(), vec![0.0, 2.0], Interpolation::Linear).unwrap();
    let json = serde_json::to_value(&curve).unwrap();
    let loaded: Curve<Length, f64> = serde_json::from_value(json.clone()).unwrap();
    assert_eq!(loaded.sample(0.5 * meter), Ok(1.0));
    let mut reversed = json;
    reversed["axis"]["knots"].as_array_mut().unwrap().reverse();
    assert!(serde_json::from_value::<Curve<Length, f64>>(reversed).is_err());

    let table = thaum_tables::Table2::new(axis(), axis(), vec![0., 1., 2., 3.]).unwrap();
    let mut json = serde_json::to_value(&table).unwrap();
    assert!(
        serde_json::from_value::<thaum_tables::Table2<Length, Length, f64>>(json.clone()).is_ok()
    );
    json["values"].as_array_mut().unwrap().pop();
    assert!(serde_json::from_value::<thaum_tables::Table2<Length, Length, f64>>(json).is_err());

    let cube = thaum_tables::Table3::new(axis(), axis(), axis(), vec![1.; 8]).unwrap();
    let json = serde_json::to_string(&cube).unwrap();
    assert!(
        serde_json::from_str::<thaum_tables::Table3<Length, Length, Length, f64>>(&json).is_ok()
    );
}

#[test]
fn reading_grids_preserve_native_values_and_return_physical_partials() {
    let time = |x| millisecond.reading(x);
    let distance = |x| thaum::f32::centimeter.reading(x);
    let temperature = |x| thaum::f32::celsius.reading(x);
    let grid = Table2::new(
        Axis::new(vec![time(0.0), time(500.0)], Reject),
        Axis::new(vec![distance(0.0), distance(200.0)], Clamp),
        vec![
            temperature(-2.0),
            temperature(4.0),
            temperature(0.0),
            temperature(6.0),
        ],
    )
    .unwrap();

    let (value, dt, dx) = grid
        .sample_with_gradient(time(250.0), distance(100.0))
        .unwrap();
    assert_eq!(value.raw(), 2.0_f32);
    assert_eq!(dt.per_si(), 4.0);
    assert_eq!(dx.per_si(), 3.0);
    assert_eq!(dt.apply(0.5 * second), 2.0 * thaum::f32::delta_kelvin);
    assert_eq!(
        dx.apply(2.0 * thaum::f32::meter),
        6.0 * thaum::f32::delta_kelvin
    );
    let (_, _, clamped) = grid
        .sample_with_gradient(time(250.0), distance(-10.0))
        .unwrap();
    assert_eq!(clamped.per_si(), 0.0);

    #[cfg(feature = "autodiff")]
    {
        let dual = grid
            .sample_dual(
                Dual::new(time(250.0), 0.5 * second),
                Dual::new(distance(100.0), 2.0 * thaum::f32::meter),
            )
            .unwrap();
        assert_eq!(dual.value, value);
        assert_eq!(dual.tangent, 8.0 * thaum::f32::delta_kelvin);
    }
    #[cfg(feature = "serde")]
    {
        let restored = round_trip(&grid);
        assert_eq!(
            restored.sample(time(250.0), distance(100.0)).unwrap(),
            value
        );
        assert_eq!(restored.data().values, grid.data().values);
    }
}

#[cfg(feature = "serde")]
fn round_trip<T: serde::Serialize + serde::de::DeserializeOwned>(value: &T) -> T {
    serde_json::from_str(&serde_json::to_string(value).unwrap()).unwrap()
}

#[test]
fn temperature_reading_axis_uses_a_difference_for_the_tangent() {
    let axis = |x| millidegree_celsius.reading(x);
    let curve = Curve::new(
        Axis::new(vec![axis(-500.0), axis(500.0)], Reject),
        vec![millivolt.reading(0.0), millivolt.reading(2000.0)],
        Interpolation::MonotoneCubic,
    )
    .unwrap();
    #[cfg(feature = "serde")]
    let curve = round_trip(&curve);

    let (v, slope) = curve.sample_with_slope(axis(0.0)).unwrap();
    assert_eq!(v.raw(), 1000.0);
    assert_eq!(slope.apply(0.5 * delta_kelvin), 1.0 * volt);

    #[cfg(feature = "autodiff")]
    {
        let dual = curve
            .sample_dual(Dual::new(axis(0.0), 0.5 * delta_kelvin))
            .unwrap();
        assert_eq!(dual.value, v);
        assert_eq!(dual.tangent, 1.0 * volt);
    }
}
