//! Integration tests for interpolation and derivatives.

use thaum::f64::*;
use thaum_tables::*;

#[test]
fn typed_spline_crossings_integrate_borrowed_and_f32_overflow_error() {
    // 1. TypedSplineBoundary with Reading scales (ms vs mV)
    // Cubic polynomial y(t) = 2 * t^3 on t in [0, 2] s => y'(0) = 0 V/s, y'(2) = 24 V/s
    let knots = [0.0, 500.0, 1000.0, 1500.0, 2000.0].map(|t| millisecond.reading(t));
    let vals = [0.0, 250.0, 2000.0, 6750.0, 16000.0].map(|v| millivolt.reading(v));
    let boundary = TypedSplineBoundary::Clamped(
        Slope::try_from_si(0.0).unwrap(),
        Slope::try_from_si(24.0).unwrap(),
    );
    let spline = Curve::new_with_typed_spline(
        Axis::new(knots.to_vec(), Boundary::Reject),
        vals.to_vec(),
        boundary,
    )
    .unwrap();
    assert_eq!(spline.domain(), (knots[0], knots[4]));

    let (v_mid, d_mid) = spline
        .sample_with_slope(millisecond.reading(1250.0))
        .unwrap();
    // 2 * 1.25^3 = 3.90625 V = 3906.25 mV, derivative = 6 * 1.25^2 = 9.375 V/s
    assert!((v_mid.raw() - 3906.25).abs() < 1e-10);
    assert!((d_mid.per_si() - 9.375).abs() < 1e-10);

    // Exact cubic integral ∫_0^2 2 t^3 dt = 8 V·s = 8 Wb
    let flux: MagneticFlux = spline.integrate().unwrap();
    assert!((flux.in_unit(weber) - 8.0).abs() < 1e-11);

    // Crossings & sample_many & zero-copy Curve::from_slices
    let borrowed = Curve::from_slices(
        &knots,
        &vals,
        Boundary::Reject,
        Interpolation::MonotoneCubic,
    )
    .unwrap();
    let cross = borrowed.first_crossing(millivolt.reading(2000.0)).unwrap();
    assert!((cross.raw() - 1000.0).abs() < 1e-10);
    let mut batch = [millivolt.reading(0.0); 3];
    borrowed
        .sample_many(
            &[
                millisecond.reading(0.0),
                millisecond.reading(1000.0),
                millisecond.reading(2000.0),
            ],
            &mut batch,
        )
        .unwrap();
    assert_eq!(batch[1].raw(), 2000.0);

    // 2. f32 overflow must be reported as Error::NonFinite, NOT Error::Outside!
    let c32 = Curve::new(
        Axis::new(
            vec![0.0_f32 * thaum::f32::second, 1.0_f32 * thaum::f32::second],
            Boundary::Linear,
        ),
        vec![0.0_f32 * thaum::f32::volt, 1e35_f32 * thaum::f32::volt],
        Interpolation::Linear,
    )
    .unwrap();
    assert_eq!(
        c32.sample(1e10_f32 * thaum::f32::second),
        Err(Error::NonFinite)
    );
}

#[test]
fn bicubic_grid_and_log_curve() {
    // Bicubic $C^2$ NotAKnot reproduces bilinear + cubic surfaces f(vgs, vds) = vgs^2 * vds
    let xs = vec![0.0 * volt, 1.0 * volt, 2.0 * volt, 3.0 * volt];
    let ys = vec![0.0 * volt, 1.0 * volt, 2.0 * volt, 3.0 * volt];
    let mut vals = Vec::new();
    for &x in &xs {
        for &y in &ys {
            vals.push((x.in_unit(volt).powi(2) * y.in_unit(volt)) * milliampere);
        }
    }
    let grid = BicubicGrid::with_spline(
        Axis::new(xs.clone(), Boundary::Reject),
        Axis::new(ys.clone(), Boundary::Reject),
        vals.clone(),
        SplineBoundary::NotAKnot,
    )
    .unwrap();

    let (id, gm, gds) = grid.sample_with_gradient(1.5 * volt, 2.5 * volt).unwrap();
    // Id = 1.5^2 * 2.5 = 5.625 mA, gm = 2 * 1.5 * 2.5 = 7.5 mS, gds = 1.5^2 = 2.25 mS
    assert!((id.in_unit(milliampere) - 5.625).abs() < 1e-11);
    let gm_s: ElectricalConductance = gm.try_quantity().unwrap();
    let gds_s: ElectricalConductance = gds.try_quantity().unwrap();
    assert!((gm_s.in_unit(millisiemens) - 7.5).abs() < 1e-11);
    assert!((gds_s.in_unit(millisiemens) - 2.25).abs() < 1e-11);

    // Borrowed BicubicGrid::from_slices agrees
    let borrowed = BicubicGrid::from_slices_with_spline(
        SliceAxis::new(&xs, Boundary::Reject),
        SliceAxis::new(&ys, Boundary::Reject),
        &vals,
        SplineBoundary::NotAKnot,
    )
    .unwrap();
    assert_eq!(borrowed.sample(1.5 * volt, 2.5 * volt).unwrap(), id);

    #[cfg(feature = "serde")]
    {
        let json = serde_json::to_string(&grid).unwrap();
        let restored: BicubicGrid<Voltage, Voltage, Current> = serde_json::from_str(&json).unwrap();
        assert_eq!(restored, grid);
        assert_eq!(restored.sample(1.5 * volt, 2.5 * volt).unwrap(), id);
    }

    // LogCurve: exact 1/f power law in Log-Log space
    let log_c = LogCurve::from_slices(
        &[10.0 * hertz, 1000.0 * hertz],
        &[100.0 * volt, 1.0 * volt],
        Boundary::Reject,
        LogScale::Log,
        Interpolation::Linear,
    )
    .unwrap();
    // Geometric midpoint 100 Hz -> 10 V
    assert!((log_c.sample(100.0 * hertz).unwrap().in_unit(volt) - 10.0).abs() < 1e-11);
    let f_10v = log_c.first_crossing(10.0 * volt).unwrap();
    assert!((f_10v.in_unit(hertz) - 100.0).abs() < 1e-10);
}

#[cfg(feature = "complex")]
#[test]
fn complex_curve_polar_and_cartesian() {
    use thaum::Complex;

    // Constant-magnitude unit circle rotating from 0 to pi/2 across [1 GHz, 2 GHz]
    let freqs = [1.0 * gigahertz, 2.0 * gigahertz];
    let s21 = [
        Complex::new(1.0_f64, 0.0_f64),
        Complex::new(0.0_f64, 1.0_f64),
    ];
    let polar = ComplexCurve::from_slices(
        &freqs,
        &s21,
        Boundary::Reject,
        LogScale::Linear,
        ComplexInterpolation::Polar,
        Interpolation::Linear,
    )
    .unwrap();
    let mid = polar.sample(1.5 * gigahertz).unwrap();
    // Polar preserves unit magnitude at pi/4!
    let expected = std::f64::consts::FRAC_1_SQRT_2;
    assert!((mid.re - expected).abs() < 1e-12);
    assert!((mid.im - expected).abs() < 1e-12);

    // Typed Complex<Resistance> impedance curve
    let z = [
        Complex::new(50.0 * ohm, 0.0 * ohm),
        Complex::new(50.0 * ohm, 50.0 * ohm),
    ];
    let z_curve = ComplexCurve::from_slices(
        &freqs,
        &z,
        Boundary::Reject,
        LogScale::Linear,
        ComplexInterpolation::Cartesian,
        Interpolation::Linear,
    )
    .unwrap();
    let z_mid = z_curve.sample(1.5 * gigahertz).unwrap();
    assert!((z_mid.re.in_unit(ohm) - 50.0).abs() < 1e-12);
    assert!((z_mid.im.in_unit(ohm) - 25.0).abs() < 1e-12);
}

#[cfg(feature = "serde")]
#[test]
fn serde_denies_unknown_fields() {
    let bad = r#"{"knots":["0 m","1 m"],"boundary":"Reject","extra":123}"#;
    assert!(serde_json::from_str::<Axis<Length>>(bad).is_err());
}
