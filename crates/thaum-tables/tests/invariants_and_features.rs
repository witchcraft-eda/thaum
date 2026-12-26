//! Integration tests for invariants and features.

use thaum::f32 as q32;
use thaum::f64::*;
use thaum_tables::{
    Axis, BicubicGrid, Boundary, Curve, Error, Interpolation, LogCurve, LogScale, SliceAxis,
    SplineBoundary, Table3, TypedSplineBoundary,
};

#[test]
fn clamped_typed_cubic_spline_reproduces_cubic_polynomial_and_slope() {
    // y(t) = 2 t^3 - 3 t^2 + 4 t + 1  =>  y'(t) = 6 t^2 - 6 t + 4
    let f = |t: f64| 2.0 * t.powi(3) - 3.0 * t.powi(2) + 4.0 * t + 1.0;
    let df = |t: f64| 6.0 * t.powi(2) - 6.0 * t + 4.0;

    let ts = [0.0, 0.5, 1.2, 2.0, 3.0];
    let knots: Vec<Time> = ts.iter().map(|&t| t * second).collect();
    let vals: Vec<Voltage> = ts.iter().map(|&t| f(t) * volt).collect();

    let left_slope = thaum_tables::Slope::<Time, Voltage>::try_from_si(df(0.0)).unwrap();
    let right_slope = thaum_tables::Slope::<Time, Voltage>::try_from_si(df(3.0)).unwrap();

    let curve = Curve::new_with_typed_spline(
        Axis::new(knots.clone(), Boundary::Reject),
        vals.clone(),
        TypedSplineBoundary::Clamped(left_slope, right_slope),
    )
    .unwrap();

    let borrowed = Curve::from_slices_with_typed_spline(
        &knots,
        &vals,
        Boundary::Reject,
        TypedSplineBoundary::Clamped(left_slope, right_slope),
    )
    .unwrap();

    for &t in &[0.15, 0.85, 1.6, 2.75] {
        let (v, s) = curve.sample_with_slope(t * second).unwrap();
        let v_ref = borrowed.sample(t * second).unwrap();

        assert!((v.in_unit(volt) - f(t)).abs() < 1e-11);
        assert!((s.per_si() - df(t)).abs() < 1e-10);
        assert!((v - v_ref).in_unit(volt).abs() < 1e-13);
    }

    let mut bad_out = [Voltage::ZERO; 1];
    assert!(matches!(
        curve.sample_many(&[0.5 * second, 1.0 * second], &mut bad_out),
        Err(Error::SampleCount {
            expected: 2,
            actual: 1
        })
    ));
}

#[test]
fn bicubic_surface_analytical_gradients_match_central_finite_differences() {
    let xs: Vec<Length> = (0..6).map(|i| (i as f64 * 0.4) * meter).collect();
    let ys: Vec<Time> = (0..5).map(|j| (j as f64 * 0.5) * second).collect();
    let eval = |x: f64, y: f64| (x.sin() * y.cos()) + 0.5 * x * x * y;

    let mut values = Vec::with_capacity(xs.len() * ys.len());
    for &x in &xs {
        for &y in &ys {
            values.push(eval(x.in_unit(meter), y.in_unit(second)) * volt);
        }
    }

    let pchip = BicubicGrid::new(
        Axis::new(xs.clone(), Boundary::Reject),
        Axis::new(ys.clone(), Boundary::Reject),
        values.clone(),
    )
    .unwrap();
    let spline = BicubicGrid::with_spline(
        Axis::new(xs.clone(), Boundary::Reject),
        Axis::new(ys.clone(), Boundary::Reject),
        values.clone(),
        SplineBoundary::NotAKnot,
    )
    .unwrap();
    let borrowed = BicubicGrid::from_slices_with_spline(
        SliceAxis::new(&xs, Boundary::Reject),
        SliceAxis::new(&ys, Boundary::Reject),
        &values,
        SplineBoundary::NotAKnot,
    )
    .unwrap();

    assert_eq!(
        spline.domains(),
        ((0.0 * meter, 2.0 * meter), (0.0 * second, 2.0 * second))
    );
    assert_eq!(spline.spline_boundary(), Some(SplineBoundary::NotAKnot));
    assert_eq!(pchip.spline_boundary(), None);

    let h = 1e-6;
    for grid in [&pchip, &spline] {
        for &(x, y) in &[(0.55, 0.73), (1.35, 1.18)] {
            let (v, gx, gy) = grid.sample_with_gradient(x * meter, y * second).unwrap();
            let fd_x = (grid
                .sample((x + h) * meter, y * second)
                .unwrap()
                .in_unit(volt)
                - grid
                    .sample((x - h) * meter, y * second)
                    .unwrap()
                    .in_unit(volt))
                / (2.0 * h);
            let fd_y = (grid
                .sample(x * meter, (y + h) * second)
                .unwrap()
                .in_unit(volt)
                - grid
                    .sample(x * meter, (y - h) * second)
                    .unwrap()
                    .in_unit(volt))
                / (2.0 * h);

            assert!(v.is_finite());
            assert!((gx.per_si() - fd_x).abs() < 1e-6);
            assert!((gy.per_si() - fd_y).abs() < 1e-6);
        }
    }

    assert!(
        (borrowed.sample(0.55 * meter, 0.73 * second).unwrap()
            - spline.sample(0.55 * meter, 0.73 * second).unwrap())
        .in_unit(volt)
        .abs()
            < 1e-13
    );

    let mut out = [Voltage::ZERO; 2];
    spline
        .sample_many(
            &[(0.4 * meter, 0.5 * second), (1.2 * meter, 1.5 * second)],
            &mut out,
        )
        .unwrap();
    assert!((out[0].in_unit(volt) - eval(0.4, 0.5)).abs() < 1e-12);
    assert!((out[1].in_unit(volt) - eval(1.2, 1.5)).abs() < 1e-12);
}

#[test]
fn grid3d_and_log_curve_invariants() {
    let xs = [0.0 * meter, 1.0 * meter, 2.0 * meter];
    let ys = [0.0 * second, 2.0 * second];
    let zs = [0.0 * volt, 3.0 * volt];

    // Trilinear function f(x, y, z) = 2x + 3y + 5z + 1
    let mut vals = Vec::new();
    for &x in &xs {
        for &y in &ys {
            for &z in &zs {
                vals.push(
                    (2.0 * x.in_unit(meter)
                        + 3.0 * y.in_unit(second)
                        + 5.0 * z.in_unit(volt)
                        + 1.0)
                        * watt,
                );
            }
        }
    }

    let grid = Table3::from_slices(
        SliceAxis::new(&xs, Boundary::Clamp),
        SliceAxis::new(&ys, Boundary::Clamp),
        SliceAxis::new(&zs, Boundary::Clamp),
        &vals,
    )
    .unwrap();

    let (v, gx, gy, gz) = grid
        .sample_with_gradient(0.5 * meter, 1.0 * second, 1.5 * volt)
        .unwrap();

    assert!((v.in_unit(watt) - (1.0 + 3.0 + 7.5 + 1.0)).abs() < 1e-12);
    assert!((gx.per_si() - 2.0).abs() < 1e-12);
    assert!((gy.per_si() - 3.0).abs() < 1e-12);
    assert!((gz.per_si() - 5.0).abs() < 1e-12);

    // Power-law curve y = 10 * f^2 is exact in Log-Log interpolation.
    let freqs = vec![10.0 * hertz, 100.0 * hertz, 1_000.0 * hertz];
    let powers = vec![1e3 * watt, 1e5 * watt, 1e7 * watt];
    let log_curve = LogCurve::new(
        Axis::new(freqs, Boundary::Reject),
        powers,
        LogScale::Log,
        Interpolation::Linear,
    )
    .unwrap();

    let mid = log_curve.sample(30.0 * hertz).unwrap();
    assert!((mid.in_unit(watt) - 9_000.0).abs() / 9_000.0 < 1e-12);

    let crossing = log_curve.first_crossing(1e4 * watt).unwrap();
    assert!((crossing.in_unit(hertz) - 10_f64.sqrt() * 10.0).abs() < 1e-10);
}

#[test]
fn f32_overflow_reports_non_finite_and_absolute_pressure_overshoot_reports_outside() {
    let curve_f32 = Curve::new(
        Axis::new(vec![0.0 * q32::second, 1.0 * q32::second], Boundary::Linear),
        vec![0.0 * q32::volt, (f32::MAX / 2.0) * q32::volt],
        Interpolation::Linear,
    )
    .unwrap();

    assert_eq!(curve_f32.sample(10.0 * q32::second), Err(Error::NonFinite));

    // Sharp step into zero triggers cubic spline undershoot below 0 Pa (invalid AbsolutePressure).
    let p_knots = vec![0.0 * second, 1.0 * second, 2.0 * second, 3.0 * second];
    let p_vals = vec![
        AbsolutePressure::new(100.0 * pascal).unwrap(),
        AbsolutePressure::new(0.0 * pascal).unwrap(),
        AbsolutePressure::new(0.0 * pascal).unwrap(),
        AbsolutePressure::new(100.0 * pascal).unwrap(),
    ];
    let p_curve = Curve::new(
        Axis::new(p_knots, Boundary::Reject),
        p_vals,
        Interpolation::CubicSpline(SplineBoundary::Natural),
    )
    .unwrap();

    assert_eq!(p_curve.sample(1.5 * second), Err(Error::Outside));
}

#[cfg(feature = "autodiff")]
#[test]
fn sample_dual_propagates_analytical_gradients_on_curve_grid_and_bicubic() {
    use thaum::differentiation::Dual;

    let curve = Curve::new(
        Axis::new(
            vec![0.0 * second, 1.0 * second, 2.0 * second],
            Boundary::Reject,
        ),
        vec![0.0 * volt, 2.0 * volt, 8.0 * volt],
        Interpolation::CubicSpline(SplineBoundary::Natural),
    )
    .unwrap();

    let t = Dual::new(1.25 * second, 2.5 * second);
    let dual = curve.sample_dual(t).unwrap();
    let (v, slope) = curve.sample_with_slope(1.25 * second).unwrap();

    assert!((dual.value - v).in_unit(volt).abs() < 1e-13);
    assert!((dual.tangent.in_unit(volt) - slope.per_si() * 2.5).abs() < 1e-12);

    let xs = vec![0.0 * meter, 1.0 * meter, 2.0 * meter];
    let ys = vec![0.0 * second, 1.0 * second, 2.0 * second];
    let mut vals = Vec::new();
    for &x in &xs {
        for &y in &ys {
            vals.push((x.in_unit(meter).powi(2) + 3.0 * y.in_unit(second)) * volt);
        }
    }

    let bicubic = BicubicGrid::new(
        Axis::new(xs, Boundary::Reject),
        Axis::new(ys, Boundary::Reject),
        vals,
    )
    .unwrap();

    let x_d = Dual::new(0.7 * meter, 1.5 * meter);
    let y_d = Dual::new(1.3 * second, -0.5 * second);
    let out = bicubic.sample_dual(x_d, y_d).unwrap();
    let (v2, gx, gy) = bicubic
        .sample_with_gradient(0.7 * meter, 1.3 * second)
        .unwrap();

    assert!((out.value - v2).in_unit(volt).abs() < 1e-13);
    assert!((out.tangent.in_unit(volt) - (gx.per_si() * 1.5 - gy.per_si() * 0.5)).abs() < 1e-12);
}

#[cfg(feature = "complex")]
#[test]
fn complex_curve_interpolates_cartesian_and_polar_representations() {
    use thaum::Complex;
    use thaum_tables::{ComplexCurve, ComplexInterpolation};

    let freqs = vec![1.0 * hertz, 10.0 * hertz, 100.0 * hertz];
    let z = vec![
        Complex::new(1.0 * ohm, 0.0 * ohm),
        Complex::new(0.0 * ohm, 1.0 * ohm),
        Complex::new(-1.0 * ohm, 0.0 * ohm),
    ];

    let polar = ComplexCurve::new(
        Axis::new(freqs.clone(), Boundary::Reject),
        &z,
        LogScale::Log,
        ComplexInterpolation::Polar,
        Interpolation::Linear,
    )
    .unwrap();

    // At geometric midpoint sqrt(10) Hz, polar interpolation stays on the unit circle (angle 45°).
    let mid = polar.sample(10.0_f64.sqrt() * hertz).unwrap();
    assert!((mid.magnitude().in_unit(ohm) - 1.0).abs() < 1e-12);
    assert!((mid.re.in_unit(ohm) - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-12);
    assert!((mid.im.in_unit(ohm) - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-12);

    let cart = ComplexCurve::new(
        Axis::new(freqs, Boundary::Reject),
        &z,
        LogScale::Log,
        ComplexInterpolation::Cartesian,
        Interpolation::Linear,
    )
    .unwrap();

    let mid_c = cart.sample(10.0_f64.sqrt() * hertz).unwrap();
    assert!((mid_c.re.in_unit(ohm) - 0.5).abs() < 1e-12);
    assert!((mid_c.im.in_unit(ohm) - 0.5).abs() < 1e-12);
}

#[cfg(feature = "serde")]
#[test]
fn serde_round_trips_curve_and_rejects_unsorted_or_nan_knots() {
    use thaum_tables::CurveData;

    let curve = Curve::new(
        Axis::new(
            vec![0.0 * second, 1.0 * second, 2.0 * second],
            Boundary::Clamp,
        ),
        vec![0.0 * volt, 3.0 * volt, 6.0 * volt],
        Interpolation::Linear,
    )
    .unwrap();

    let json = serde_json::to_string(&curve).unwrap();
    let restored: Curve<Time, Voltage> = serde_json::from_str(&json).unwrap();
    assert_eq!(restored, curve);

    let unsorted = CurveData {
        axis: Axis::new(vec![2.0 * second, 1.0 * second], Boundary::Clamp),
        values: vec![0.0 * volt, 1.0 * volt],
        interpolation: Interpolation::Linear,
    };
    assert!(Curve::try_from(unsorted).is_err());

    let with_nan = CurveData {
        axis: Axis::new(vec![0.0 * second, f64::NAN * second], Boundary::Clamp),
        values: vec![0.0 * volt, 1.0 * volt],
        interpolation: Interpolation::Linear,
    };
    assert!(Curve::try_from(with_nan).is_err());
}
