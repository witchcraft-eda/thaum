//! Integration tests for makima chebyshev batch.

use core::f64::consts::TAU;

#[cfg(feature = "autodiff")]
use thaum::differentiation::Dual;
use thaum::f64::*;
use thaum_tables::{
    Axis, Boundary, ChebyshevCurve, Cursor, Curve, Error, Interpolation, SplineBoundary,
};

fn damped_sine(t: f64) -> f64 {
    5.0 * (-0.4 * t).exp() * (2.5 * t + 0.3).sin()
}

fn damped_sine_deriv(t: f64) -> f64 {
    let e = (-0.4 * t).exp();
    let angle = 2.5 * t + 0.3;

    5.0 * e * (-0.4 * angle.sin() + 2.5 * angle.cos())
}

fn damped_sine_antideriv(t: f64) -> f64 {
    let a = -0.4_f64;
    let w = 2.5_f64;
    let angle = w * t + 0.3;

    5.0 * (a * t).exp() / (a * a + w * w) * (a * angle.sin() - w * angle.cos())
}

fn thermistor_resistance(t_kelvin: f64) -> f64 {
    10_000.0 * (3_500.0 * (1.0 / t_kelvin - 1.0 / 298.15)).exp()
}

fn thermistor_resistance_deriv(t_kelvin: f64) -> f64 {
    thermistor_resistance(t_kelvin) * (-3_500.0 / (t_kelvin * t_kelvin))
}

#[test]
fn makima_linear_reproduction_owned_and_borrowed() {
    let knots = vec![
        0.0 * second,
        0.3 * second,
        1.1 * second,
        2.7 * second,
        5.0 * second,
    ];
    let values: Vec<Voltage> = knots
        .iter()
        .map(|&t| (3.5 * t.in_unit(second) - 2.0) * volt)
        .collect();

    let owned = Curve::new(
        Axis::new(knots.clone(), Boundary::Reject),
        values.clone(),
        Interpolation::Makima,
    )
    .unwrap();
    let borrowed =
        Curve::from_slices(&knots, &values, Boundary::Reject, Interpolation::Makima).unwrap();

    assert_eq!(owned.interpolation(), Interpolation::Makima);
    assert_eq!(borrowed.interpolation(), Interpolation::Makima);
    assert_eq!(owned.domain(), (0.0 * second, 5.0 * second));
    assert_eq!(borrowed.domain(), (0.0 * second, 5.0 * second));

    for &t_s in &[0.0, 0.15, 0.3, 0.7, 1.1, 2.0, 3.85, 5.0] {
        let t = t_s * second;
        let expected = 3.5 * t_s - 2.0;

        let v_owned = owned.sample(t).unwrap().in_unit(volt);
        let v_borrowed = borrowed.sample(t).unwrap().in_unit(volt);
        let d_owned = owned.derivative(t).unwrap().per_si();
        let d_borrowed = borrowed.derivative(t).unwrap().per_si();

        assert!((v_owned - expected).abs() < 1e-13);
        assert!((v_borrowed - expected).abs() < 1e-13);
        assert!((d_owned - 3.5).abs() < 1e-13);
        assert!((d_borrowed - 3.5).abs() < 1e-13);
    }

    // Two-knot special case (n = 2): constant secant slope.
    let two_knot = Curve::new(
        Axis::new(vec![1.0 * second, 4.0 * second], Boundary::Reject),
        vec![1.5 * volt, 12.0 * volt],
        Interpolation::Makima,
    )
    .unwrap();

    assert!((two_knot.sample(2.5 * second).unwrap().in_unit(volt) - 6.75).abs() < 1e-13);
    assert!((two_knot.derivative(2.5 * second).unwrap().per_si() - 3.5).abs() < 1e-13);
}

#[test]
fn makima_quadratic_convergence_and_vertex_accuracy() {
    let quad = |t: f64| 1.5 * t * t - 3.0 * t + 4.0;

    let build = |steps: usize| {
        let knots: Vec<Time> = (0..=steps)
            .map(|i| (2.0 * (i as f64) / (steps as f64)) * second)
            .collect();
        let values: Vec<Voltage> = knots
            .iter()
            .map(|&t| quad(t.in_unit(second)) * volt)
            .collect();

        Curve::new(
            Axis::new(knots, Boundary::Reject),
            values,
            Interpolation::Makima,
        )
        .unwrap()
    };

    let coarse = build(8);
    let fine = build(40);

    // Exact interpolation at knots and exact zero slope at symmetric vertex t = 1.0 s.
    for i in 0..=8 {
        let t_s = 2.0 * (i as f64) / 8.0;
        let v = coarse.sample(t_s * second).unwrap().in_unit(volt);

        assert!((v - quad(t_s)).abs() < 1e-14);
    }

    assert!(coarse.derivative(1.0 * second).unwrap().per_si().abs() < 1e-13);

    let max_err = |curve: &Curve<Time, Voltage>| {
        (0..=200)
            .map(|i| {
                let t_s = 2.0 * (i as f64) / 200.0;
                let got = curve.sample(t_s * second).unwrap().in_unit(volt);

                (got - quad(t_s)).abs()
            })
            .fold(0.0_f64, f64::max)
    };

    let err_coarse = max_err(&coarse);
    let err_fine = max_err(&fine);

    assert!(err_fine < 1e-3, "fine error too large: {err_fine}");
    assert!(
        err_fine < err_coarse / 10.0,
        "expected rapid convergence: coarse={err_coarse}, fine={err_fine}"
    );
}

#[test]
fn makima_reduces_overshoot_on_step_and_flat_ramp_vs_cubic_spline() {
    // Classic step transition between flat plateaus.
    let step_knots: Vec<Time> = (0..=7).map(|i| (i as f64) * second).collect();
    let step_vals: Vec<Voltage> = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
        .into_iter()
        .map(|v| v * volt)
        .collect();

    let makima = Curve::new(
        Axis::new(step_knots.clone(), Boundary::Reject),
        step_vals.clone(),
        Interpolation::Makima,
    )
    .unwrap();
    let spline = Curve::new(
        Axis::new(step_knots, Boundary::Reject),
        step_vals,
        Interpolation::CubicSpline(SplineBoundary::NotAKnot),
    )
    .unwrap();

    let mut makima_overshoot = 0.0_f64;
    let mut spline_overshoot = 0.0_f64;

    for i in 0..=700 {
        let t = (7.0 * (i as f64) / 700.0) * second;
        let vm = makima.sample(t).unwrap().in_unit(volt);
        let vs = spline.sample(t).unwrap().in_unit(volt);

        let om = (vm - 1.0).max(0.0).max(-vm);
        let os = (vs - 1.0).max(0.0).max(-vs);

        makima_overshoot = makima_overshoot.max(om);
        spline_overshoot = spline_overshoot.max(os);
    }

    assert!(
        makima_overshoot < 1e-12,
        "makima should not overshoot flat step: {makima_overshoot}"
    );
    assert!(
        spline_overshoot > 0.03,
        "cubic spline should ring on step: {spline_overshoot}"
    );

    // Flat -> ramp -> flat transition.
    let ramp_knots: Vec<Time> = (0..=6).map(|i| (i as f64) * second).collect();
    let ramp_vals: Vec<Voltage> = [0.0, 0.0, 0.0, 1.0, 2.0, 2.0, 2.0]
        .into_iter()
        .map(|v| v * volt)
        .collect();

    let ramp_makima = Curve::new(
        Axis::new(ramp_knots.clone(), Boundary::Reject),
        ramp_vals.clone(),
        Interpolation::Makima,
    )
    .unwrap();
    let ramp_spline = Curve::new(
        Axis::new(ramp_knots, Boundary::Reject),
        ramp_vals,
        Interpolation::CubicSpline(SplineBoundary::NotAKnot),
    )
    .unwrap();

    let mut ramp_makima_ov = 0.0_f64;
    let mut ramp_spline_ov = 0.0_f64;

    for i in 0..=600 {
        let t = (6.0 * (i as f64) / 600.0) * second;
        let vm = ramp_makima.sample(t).unwrap().in_unit(volt);
        let vs = ramp_spline.sample(t).unwrap().in_unit(volt);

        ramp_makima_ov = ramp_makima_ov.max((vm - 2.0).max(0.0).max(-vm));
        ramp_spline_ov = ramp_spline_ov.max((vs - 2.0).max(0.0).max(-vs));
    }

    assert!(ramp_makima_ov < 1e-12);
    assert!(ramp_makima_ov < 0.1 * ramp_spline_ov);
}

#[test]
fn makima_c1_continuity_and_derivative_fd_parity() {
    let raw_knots = [0.0_f64, 0.4, 0.9, 1.6, 2.5, 3.3, 4.0];
    let knots: Vec<Time> = raw_knots.iter().map(|&t| t * second).collect();
    let values: Vec<Voltage> = raw_knots
        .iter()
        .map(|&t| (2.0 * (1.3 * t).sin() + 0.5 * (0.7 * t).cos()) * volt)
        .collect();

    let curve = Curve::new(
        Axis::new(knots, Boundary::Reject),
        values,
        Interpolation::Makima,
    )
    .unwrap();

    // C^1 continuity across every interior knot.
    let eps = 1e-7_f64;

    for &k in &raw_knots[1..raw_knots.len() - 1] {
        let vl = curve.sample((k - eps) * second).unwrap().in_unit(volt);
        let vr = curve.sample((k + eps) * second).unwrap().in_unit(volt);
        let dl = curve.derivative((k - eps) * second).unwrap().per_si();
        let dr = curve.derivative((k + eps) * second).unwrap().per_si();
        let dk = curve.derivative(k * second).unwrap().per_si();

        assert!((vl - vr).abs() < 1e-5, "value discontinuity at knot {k}");
        assert!((dl - dr).abs() < 1e-4, "slope discontinuity at knot {k}");
        assert!((dk - dl.midpoint(dr)).abs() < 1e-5);
    }

    // Central finite difference parity at interior segment points.
    let h = 1e-6_f64;
    let mut cursor = Cursor::default();

    for &q in &[0.2, 0.65, 1.25, 2.05, 2.9, 3.7] {
        let fd = (curve.sample((q + h) * second).unwrap().in_unit(volt)
            - curve.sample((q - h) * second).unwrap().in_unit(volt))
            / (2.0 * h);
        let d_direct = curve.derivative(q * second).unwrap().per_si();
        let d_cursor = curve
            .derivative_with_cursor(q * second, &mut cursor)
            .unwrap()
            .per_si();

        assert!(
            (d_direct - fd).abs() < 1e-7,
            "q={q}: analytic={d_direct}, fd={fd}"
        );
        assert!((d_cursor - d_direct).abs() < 1e-14);
    }

    // Native Reading scale conversion: 2 mV / ms == 2 V / s.
    let ms_knots = vec![
        millisecond.reading(0.0),
        millisecond.reading(1.0),
        millisecond.reading(3.0),
        millisecond.reading(6.0),
    ];
    let mv_vals = vec![
        millivolt.reading(0.0),
        millivolt.reading(2.0),
        millivolt.reading(6.0),
        millivolt.reading(12.0),
    ];
    let reading_curve = Curve::new(
        Axis::new(ms_knots, Boundary::Reject),
        mv_vals,
        Interpolation::Makima,
    )
    .unwrap();
    let rate: VoltageRate = reading_curve
        .derivative(millisecond.reading(2.0))
        .unwrap()
        .try_quantity()
        .unwrap();

    assert!((rate.in_unit(volt_per_second) - 2.0).abs() < 1e-13);
}

#[test]
fn makima_boundaries_periodic_crossings_and_integrate() {
    // Periodic C^1 Makima curve on [0, 2*pi].
    let n = 12usize;
    let knots: Vec<Time> = (0..=n)
        .map(|i| (TAU * (i as f64) / (n as f64)) * second)
        .collect();
    let mut values: Vec<Voltage> = knots
        .iter()
        .map(|&t| {
            let x = t.in_unit(second);
            (3.0 * x.sin() + (2.0 * x).cos()) * volt
        })
        .collect();
    values[n] = values[0];

    let periodic = Curve::new(
        Axis::new(knots.clone(), Boundary::Periodic),
        values,
        Interpolation::Makima,
    )
    .unwrap();

    for &t_s in &[0.15, 1.4, 3.7, 5.8] {
        let base = periodic.sample(t_s * second).unwrap().in_unit(volt);
        let plus = periodic.sample((t_s + TAU) * second).unwrap().in_unit(volt);
        let minus = periodic
            .sample((t_s - 2.0 * TAU) * second)
            .unwrap()
            .in_unit(volt);

        assert!((plus - base).abs() < 1e-12);
        assert!((minus - base).abs() < 1e-12);
    }

    // Periodic C^1 seam continuity at 0 and 2*pi.
    let eps = 1e-7_f64;
    let d_right = periodic.derivative(eps * second).unwrap().per_si();
    let d_left = periodic.derivative((TAU - eps) * second).unwrap().per_si();
    let d0 = periodic.derivative(0.0 * second).unwrap().per_si();
    let d_end = periodic.derivative(TAU * second).unwrap().per_si();

    assert!((d_right - d_left).abs() < 1e-4);
    assert!((d0 - d_end).abs() < 1e-13);

    // Periodic open seam is rejected identically to broomstick_interpolation.
    let open = Curve::new(
        Axis::new(
            vec![0.0 * second, 1.0 * second, 2.0 * second],
            Boundary::Periodic,
        ),
        vec![0.0 * volt, 1.0 * volt, 2.0 * volt],
        Interpolation::Makima,
    );

    assert_eq!(
        open.unwrap_err(),
        Error::OpenSeam {
            axis: 0,
            first: 0,
            last: 2,
        }
    );

    // Clamp, Linear, and Reject boundary policies.
    let base_knots = vec![0.0 * second, 1.0 * second, 2.0 * second, 3.0 * second];
    let base_vals = vec![1.0 * volt, 2.5 * volt, 2.0 * volt, 4.0 * volt];

    let clamped = Curve::new(
        Axis::new(base_knots.clone(), Boundary::Clamp),
        base_vals.clone(),
        Interpolation::Makima,
    )
    .unwrap();
    let linear_ext = Curve::new(
        Axis::new(base_knots.clone(), Boundary::Linear),
        base_vals.clone(),
        Interpolation::Makima,
    )
    .unwrap();
    let reject = Curve::new(
        Axis::new(base_knots, Boundary::Reject),
        base_vals,
        Interpolation::Makima,
    )
    .unwrap();

    assert_eq!(clamped.sample(-1.0 * second).unwrap(), 1.0 * volt);
    assert_eq!(clamped.sample(5.0 * second).unwrap(), 4.0 * volt);
    assert_eq!(clamped.derivative(-1.0 * second).unwrap().per_si(), 0.0);
    assert_eq!(clamped.derivative(5.0 * second).unwrap().per_si(), 0.0);

    let d_left_end = linear_ext.derivative(0.0 * second).unwrap().per_si();
    let d_right_end = linear_ext.derivative(3.0 * second).unwrap().per_si();

    assert!(
        (linear_ext.sample(-2.0 * second).unwrap().in_unit(volt) - (1.0 - 2.0 * d_left_end)).abs()
            < 1e-13
    );
    assert!(
        (linear_ext.sample(5.0 * second).unwrap().in_unit(volt) - (4.0 + 2.0 * d_right_end)).abs()
            < 1e-13
    );
    assert!((linear_ext.derivative(-2.0 * second).unwrap().per_si() - d_left_end).abs() < 1e-13);
    assert!((linear_ext.derivative(5.0 * second).unwrap().per_si() - d_right_end).abs() < 1e-13);

    assert_eq!(reject.sample(-0.1 * second), Err(Error::Outside));
    assert_eq!(reject.derivative(3.1 * second), Err(Error::Outside));

    // Crossings and first_crossing.
    let target = 2.0 * volt;
    let crossings = reject.crossings(target);

    assert!(crossings.len() >= 2);
    assert_eq!(reject.first_crossing(target), crossings.first().copied());

    for win in crossings.windows(2) {
        assert!(win[0] < win[1]);
    }

    for &root in &crossings {
        let val = reject.sample(root).unwrap().in_unit(volt);

        assert!((val - 2.0).abs() < 1e-12);
    }

    // Exact cubic Hermite integration verified against fine Simpson quadrature.
    let power_curve = Curve::new(
        Axis::new(
            vec![
                0.0 * second,
                0.5 * second,
                1.2 * second,
                2.0 * second,
                3.0 * second,
            ],
            Boundary::Reject,
        ),
        vec![
            10.0 * watt,
            25.0 * watt,
            18.0 * watt,
            40.0 * watt,
            30.0 * watt,
        ],
        Interpolation::Makima,
    )
    .unwrap();

    let energy: Energy = power_curve.integrate().unwrap();
    let panels = 3_000usize;
    let h = 3.0 / (panels as f64);
    let mut simpson = power_curve.sample(0.0 * second).unwrap().in_unit(watt)
        + power_curve.sample(3.0 * second).unwrap().in_unit(watt);

    for i in 1..panels {
        let w = if i % 2 == 0 { 2.0 } else { 4.0 };
        let t = (i as f64) * h;

        simpson += w * power_curve.sample(t * second).unwrap().in_unit(watt);
    }

    simpson *= h / 3.0;

    assert!((energy.in_unit(joule) - simpson).abs() < 1e-11);
}

#[cfg(feature = "autodiff")]
#[test]
fn makima_autodiff_dual_parity() {
    let curve = Curve::new(
        Axis::new(
            vec![0.0 * second, 1.0 * second, 2.5 * second, 4.0 * second],
            Boundary::Reject,
        ),
        vec![0.0 * volt, 3.0 * volt, 1.5 * volt, 5.0 * volt],
        Interpolation::Makima,
    )
    .unwrap();

    let dt = 0.25 * second;

    for &t_s in &[0.3, 1.0, 1.8, 3.2] {
        let t = t_s * second;
        let (v, slope) = curve.sample_with_slope(t).unwrap();
        let dual = curve.sample_dual(Dual::new(t, dt)).unwrap();

        assert!((dual.value.in_unit(volt) - v.in_unit(volt)).abs() < 1e-15);
        assert!((dual.tangent.in_unit(volt) - slope.apply(dt).in_unit(volt)).abs() < 1e-14);
    }
}

#[cfg(feature = "serde")]
#[test]
fn makima_serde_roundtrip_and_validation() {
    let curve = Curve::new(
        Axis::new(
            vec![0.0 * second, 1.0 * second, 2.0 * second, 4.0 * second],
            Boundary::Linear,
        ),
        vec![0.0 * volt, 2.0 * volt, 2.0 * volt, 5.0 * volt],
        Interpolation::Makima,
    )
    .unwrap();

    let json = serde_json::to_string(&curve).unwrap();
    let decoded: Curve<Time, Voltage> = serde_json::from_str(&json).unwrap();

    assert_eq!(decoded, curve);
    assert_eq!(decoded.interpolation(), Interpolation::Makima);
    assert_eq!(decoded.domain(), curve.domain());

    for &t_s in &[-0.5, 0.0, 0.5, 1.5, 3.0, 4.5] {
        let t = t_s * second;

        assert!(
            (decoded.sample(t).unwrap().in_unit(volt) - curve.sample(t).unwrap().in_unit(volt))
                .abs()
                < 1e-15
        );
        assert!(
            (decoded.derivative(t).unwrap().per_si() - curve.derivative(t).unwrap().per_si()).abs()
                < 1e-15
        );
    }

    // Corrupted JSON with non-increasing knots is rejected on deserialize.
    let bad_data = thaum_tables::CurveData {
        axis: Axis::new(
            vec![0.0 * second, 2.0 * second, 1.0 * second],
            Boundary::Reject,
        ),
        values: vec![0.0 * volt, 1.0 * volt, 2.0 * volt],
        interpolation: Interpolation::Makima,
    };
    let bad_json = serde_json::to_string(&bad_data).unwrap();

    assert!(serde_json::from_str::<Curve<Time, Voltage>>(&bad_json).is_err());
}

#[test]
fn curve_sample_many_into_parity_and_error_atomicity() {
    let knots = vec![
        0.0 * second,
        1.0 * second,
        2.5 * second,
        4.0 * second,
        6.0 * second,
    ];
    let values = vec![0.0 * volt, 2.0 * volt, 1.5 * volt, 4.0 * volt, 3.0 * volt];

    let modes = [
        Interpolation::Linear,
        Interpolation::MonotoneCubic,
        Interpolation::Makima,
        Interpolation::CubicSpline(SplineBoundary::NotAKnot),
    ];

    let queries = [
        0.0 * second,
        0.5 * second,
        1.0 * second,
        2.1 * second,
        3.5 * second,
        6.0 * second,
        1.75 * second,
        0.25 * second,
    ];

    for mode in modes {
        let curve = Curve::new(
            Axis::new(knots.clone(), Boundary::Reject),
            values.clone(),
            mode,
        )
        .unwrap();

        let mut out = vec![0.0 * volt; queries.len()];
        curve.sample_many_into(&queries, &mut out).unwrap();

        for (&q, &got) in queries.iter().zip(&out) {
            let expected = curve.sample(q).unwrap();

            assert!(
                (got.in_unit(volt) - expected.in_unit(volt)).abs() < 1e-15,
                "mode={mode:?}, q={q:?}"
            );
        }

        // Empty batch succeeds.
        let mut empty = [];
        curve.sample_many_into(&[], &mut empty).unwrap();

        // Mismatched length leaves `out` untouched.
        let sentinel = [99.0 * volt, 88.0 * volt];
        let mut buf = sentinel;

        assert_eq!(
            curve.sample_many_into(&[0.5 * second, 1.0 * second, 2.0 * second], &mut buf),
            Err(Error::SampleCount {
                expected: 3,
                actual: 2,
            })
        );
        assert_eq!(buf, sentinel);

        // Out-of-domain coordinate leaves `out` untouched.
        assert_eq!(
            curve.sample_many_into(&[0.5 * second, 7.0 * second], &mut buf),
            Err(Error::Outside)
        );
        assert_eq!(buf, sentinel);

        // Non-finite coordinate leaves `out` untouched.
        assert_eq!(
            curve.sample_many_into(&[0.5 * second, f64::NAN * second], &mut buf),
            Err(Error::NonFinite)
        );
        assert_eq!(buf, sentinel);
    }
}

#[test]
fn chebyshev_spectral_convergence_damped_sine_and_thermistor() {
    // 1. Damped sine: Time -> Voltage on [0 s, 4 s].
    let lo = 0.0 * second;
    let hi = 4.0 * second;
    let cheb =
        ChebyshevCurve::from_function(lo, hi, 32, |t: Time| damped_sine(t.in_unit(second)) * volt)
            .unwrap();

    assert_eq!(cheb.domain(), (lo, hi));
    assert_eq!(cheb.degree(), 32);
    assert_eq!(cheb.coefficients().len(), 33);
    assert_eq!(cheb.boundary(), Boundary::Reject);

    for i in 0..=40 {
        let t_s = 4.0 * (i as f64) / 40.0;
        let t = t_s * second;

        let got_v = cheb.sample(t).unwrap().in_unit(volt);
        let exact_v = damped_sine(t_s);
        let got_d = cheb.derivative(t).unwrap().per_si();
        let exact_d = damped_sine_deriv(t_s);

        assert!(
            (got_v - exact_v).abs() < 1e-13,
            "t={t_s}: got {got_v}, exact {exact_v}"
        );
        assert!(
            (got_d - exact_d).abs() < 1e-12,
            "t={t_s}: deriv got {got_d}, exact {exact_d}"
        );
    }

    // Exact integral checks: full domain, subinterval, reversed, zero-width.
    let full_flux: MagneticFlux = cheb.integral(lo, hi).unwrap();
    let exact_full = damped_sine_antideriv(4.0) - damped_sine_antideriv(0.0);

    assert!((full_flux.in_unit(weber) - exact_full).abs() < 1e-12);

    let sub_flux: MagneticFlux = cheb.integral(0.7 * second, 3.1 * second).unwrap();
    let exact_sub = damped_sine_antideriv(3.1) - damped_sine_antideriv(0.7);

    assert!((sub_flux.in_unit(weber) - exact_sub).abs() < 1e-12);

    let rev_flux: MagneticFlux = cheb.integral(3.1 * second, 0.7 * second).unwrap();

    assert!((rev_flux.in_unit(weber) + sub_flux.in_unit(weber)).abs() < 1e-14);

    let zero_flux: MagneticFlux = cheb.integral(1.5 * second, 1.5 * second).unwrap();

    assert_eq!(zero_flux.in_unit(weber), 0.0);

    // from_samples using ChebyshevCurve::nodes matches from_function.
    let nodes = ChebyshevCurve::<Time, Voltage>::nodes(lo, hi, 33).unwrap();
    let samples: Vec<Voltage> = nodes
        .iter()
        .map(|&t| damped_sine(t.in_unit(second)) * volt)
        .collect();
    let from_samples = ChebyshevCurve::from_samples(lo, hi, &samples).unwrap();

    assert_eq!(nodes.first().copied(), Some(lo));
    assert_eq!(nodes.last().copied(), Some(hi));

    for win in nodes.windows(2) {
        assert!(win[0] < win[1]);
    }

    for &t_s in &[0.0, 0.83, 2.17, 3.61, 4.0] {
        let a = cheb.sample(t_s * second).unwrap().in_unit(volt);
        let b = from_samples.sample(t_s * second).unwrap().in_unit(volt);

        assert!((a - b).abs() < 1e-14);
    }

    // 2. Exponential NTC thermistor: Temperature -> Resistance on [-20 degC, 125 degC].
    let t_lo = celsius.at(-20.0);
    let t_hi = celsius.at(125.0);
    let ntc = ChebyshevCurve::from_function(t_lo, t_hi, 32, |temp: Temperature| {
        thermistor_resistance(temp.in_unit(kelvin)) * ohm
    })
    .unwrap();

    for i in 0..=30 {
        let deg_c = -20.0 + 145.0 * (i as f64) / 30.0;
        let temp = celsius.at(deg_c);
        let tk = temp.in_unit(kelvin);

        let got_r = ntc.sample(temp).unwrap().in_unit(ohm);
        let exact_r = thermistor_resistance(tk);
        let got_dr = ntc.derivative(temp).unwrap().per_si();
        let exact_dr = thermistor_resistance_deriv(tk);

        assert!(
            (got_r - exact_r).abs() / exact_r < 1e-13,
            "T={deg_c}C: got {got_r}, exact {exact_r}"
        );
        assert!(
            (got_dr - exact_dr).abs() / exact_dr.abs() < 1e-12,
            "T={deg_c}C: dR/dT got {got_dr}, exact {exact_dr}"
        );
    }
}

#[test]
fn chebyshev_exact_polynomial_and_from_coefficients() {
    let poly =
        |t: f64| 0.5 * t.powi(5) - 2.0 * t.powi(4) + 3.0 * t.powi(3) - 1.5 * t * t + 4.0 * t - 1.0;
    let poly_d = |t: f64| 2.5 * t.powi(4) - 8.0 * t.powi(3) + 9.0 * t * t - 3.0 * t + 4.0;
    let poly_int = |t: f64| {
        (0.5 / 6.0) * t.powi(6) - (2.0 / 5.0) * t.powi(5) + (3.0 / 4.0) * t.powi(4)
            - 0.5 * t.powi(3)
            + 2.0 * t * t
            - t
    };

    let lo = -1.0 * second;
    let hi = 2.0 * second;
    let cheb =
        ChebyshevCurve::from_function(lo, hi, 6, |t: Time| poly(t.in_unit(second)) * watt).unwrap();

    for &t_s in &[-1.0, -0.4, 0.0, 0.75, 1.3, 2.0] {
        let t = t_s * second;

        assert!((cheb.sample(t).unwrap().in_unit(watt) - poly(t_s)).abs() < 1e-13);
        assert!((cheb.derivative(t).unwrap().per_si() - poly_d(t_s)).abs() < 1e-12);
    }

    let energy: Energy = cheb.integral(-0.5 * second, 1.75 * second).unwrap();
    let exact_energy = poly_int(1.75) - poly_int(-0.5);

    assert!((energy.in_unit(joule) - exact_energy).abs() < 1e-12);

    // Direct construction from Chebyshev coefficients [1, 2, 3, 4] on [2 s, 6 s].
    let direct: ChebyshevCurve<Time, Voltage> =
        ChebyshevCurve::from_coefficients(2.0 * second, 6.0 * second, vec![1.0, 2.0, 3.0, 4.0])
            .unwrap();

    assert_eq!(direct.degree(), 3);
    assert_eq!(direct.coefficients(), &[1.0, 2.0, 3.0, 4.0]);

    for &u in &[-1.0_f64, -0.5, 0.0, 0.25, 1.0] {
        let t = (4.0 + 2.0 * u) * second;
        let expected =
            1.0 + 2.0 * u + 3.0 * (2.0 * u * u - 1.0) + 4.0 * (4.0 * u * u * u - 3.0 * u);
        let got = direct.sample(t).unwrap().in_unit(volt);

        assert!((got - expected).abs() < 1e-14);
    }

    // Degree-0 constant curve from coefficients.
    let constant: ChebyshevCurve<Time, Power> =
        ChebyshevCurve::from_coefficients(0.0 * second, 5.0 * second, vec![7.5]).unwrap();

    assert_eq!(constant.degree(), 0);
    assert!((constant.sample(2.3 * second).unwrap().in_unit(watt) - 7.5).abs() < 1e-15);
    assert_eq!(constant.derivative(2.3 * second).unwrap().per_si(), 0.0);

    let const_energy: Energy = constant.integral(1.0 * second, 4.0 * second).unwrap();

    assert!((const_energy.in_unit(joule) - 22.5).abs() < 1e-14);
}

#[test]
fn chebyshev_boundaries_batch_and_validation() {
    let lo = 0.0 * second;
    let hi = 2.0 * second;
    let base = ChebyshevCurve::from_function(lo, hi, 4, |t: Time| {
        let x = t.in_unit(second);
        (x * x + 1.0) * watt
    })
    .unwrap();

    // Reject (default).
    assert_eq!(base.sample(-0.5 * second), Err(Error::Outside));
    assert_eq!(base.derivative(2.5 * second), Err(Error::Outside));
    assert_eq!(
        base.integral::<Energy>(-0.1 * second, 1.0 * second),
        Err(Error::Outside)
    );

    // Clamp: value held constant, derivative zero outside, integral exact.
    let clamped = base.clone().with_boundary(Boundary::Clamp);

    assert_eq!(clamped.boundary(), Boundary::Clamp);
    assert!((clamped.sample(-1.0 * second).unwrap().in_unit(watt) - 1.0).abs() < 1e-14);
    assert!((clamped.sample(3.5 * second).unwrap().in_unit(watt) - 5.0).abs() < 1e-14);
    assert_eq!(clamped.derivative(-1.0 * second).unwrap().per_si(), 0.0);
    assert_eq!(clamped.derivative(3.5 * second).unwrap().per_si(), 0.0);

    // Integral on [-1, 3]: left clamp 1*1 + interior (8/3 + 2) + right clamp 5*1 = 32/3.
    let clamped_energy: Energy = clamped.integral(-1.0 * second, 3.0 * second).unwrap();

    assert!((clamped_energy.in_unit(joule) - (32.0 / 3.0)).abs() < 1e-12);

    // Linear: tangent extension at x = 0 (slope 0) and x = 2 (slope 4).
    let linear = base.clone().with_boundary(Boundary::Linear);

    assert_eq!(linear.boundary(), Boundary::Linear);
    assert!((linear.sample(-2.0 * second).unwrap().in_unit(watt) - 1.0).abs() < 1e-13);
    assert!((linear.sample(3.0 * second).unwrap().in_unit(watt) - 9.0).abs() < 1e-13);
    assert!(linear.derivative(-2.0 * second).unwrap().per_si().abs() < 1e-13);
    assert!((linear.derivative(3.0 * second).unwrap().per_si() - 4.0).abs() < 1e-13);

    // Integral on [-1, 3]: left (1) + interior (14/3) + right (avg(5, 9) * 1 = 7) = 38/3.
    let linear_energy: Energy = linear.integral(-1.0 * second, 3.0 * second).unwrap();

    assert!((linear_energy.in_unit(joule) - (38.0 / 3.0)).abs() < 1e-12);

    // Batch evaluation parity and atomic error handling.
    let xs = [0.0 * second, 0.5 * second, 1.25 * second, 2.0 * second];
    let mut out = [0.0 * watt; 4];

    base.sample_many_into(&xs, &mut out).unwrap();

    for (&x, &got) in xs.iter().zip(&out) {
        let expected = base.sample(x).unwrap();

        assert!((got.in_unit(watt) - expected.in_unit(watt)).abs() < 1e-15);
    }

    let sentinel = [42.0 * watt, 43.0 * watt];
    let mut buf = sentinel;

    assert_eq!(
        base.sample_many_into(&xs, &mut buf),
        Err(Error::SampleCount {
            expected: 4,
            actual: 2,
        })
    );
    assert_eq!(buf, sentinel);

    assert_eq!(
        base.sample_many_into(&[0.5 * second, 2.5 * second], &mut buf),
        Err(Error::Outside)
    );
    assert_eq!(buf, sentinel);

    assert_eq!(
        base.sample_many_into(&[0.5 * second, f64::NAN * second], &mut buf),
        Err(Error::NonFinite)
    );
    assert_eq!(buf, sentinel);

    // Construction validation errors.
    assert_eq!(
        ChebyshevCurve::<Time, Voltage>::nodes(lo, hi, 1),
        Err(Error::TooFewKnots { axis: 0, count: 1 })
    );
    assert_eq!(
        ChebyshevCurve::from_function(lo, hi, 0, |_: Time| 1.0 * volt).unwrap_err(),
        Error::TooFewKnots { axis: 0, count: 1 }
    );
    assert_eq!(
        ChebyshevCurve::from_samples(lo, hi, &[1.0 * volt]).unwrap_err(),
        Error::TooFewKnots { axis: 0, count: 1 }
    );
    assert_eq!(
        ChebyshevCurve::<Time, Voltage>::from_coefficients(lo, hi, vec![]).unwrap_err(),
        Error::TooFewKnots { axis: 0, count: 0 }
    );
    assert_eq!(
        ChebyshevCurve::<Time, Voltage>::from_coefficients(hi, lo, vec![1.0]).unwrap_err(),
        Error::NonIncreasing { axis: 0, index: 1 }
    );
    assert_eq!(
        ChebyshevCurve::<Time, Voltage>::from_coefficients(lo, hi, vec![1.0, f64::NAN])
            .unwrap_err(),
        Error::NonFiniteSample { index: 1 }
    );
}

#[cfg(feature = "autodiff")]
#[test]
fn chebyshev_autodiff_dual_parity() {
    let cheb = ChebyshevCurve::from_function(0.0 * second, 4.0 * second, 32, |t: Time| {
        damped_sine(t.in_unit(second)) * volt
    })
    .unwrap();

    let dt = 0.2 * second;

    for &t_s in &[0.0, 1.1, 2.7, 4.0] {
        let t = t_s * second;
        let dual = cheb.sample_dual(Dual::new(t, dt)).unwrap();
        let expected_v = damped_sine(t_s);
        let expected_tan = damped_sine_deriv(t_s) * 0.2;

        assert!((dual.value.in_unit(volt) - expected_v).abs() < 1e-13);
        assert!((dual.tangent.in_unit(volt) - expected_tan).abs() < 1e-12);
    }
}

#[cfg(feature = "serde")]
#[test]
fn chebyshev_serde_roundtrip_and_validation() {
    let cheb = ChebyshevCurve::from_function(0.0 * second, 4.0 * second, 24, |t: Time| {
        damped_sine(t.in_unit(second)) * volt
    })
    .unwrap()
    .with_boundary(Boundary::Linear);

    let json = serde_json::to_string(&cheb).unwrap();
    let decoded: ChebyshevCurve<Time, Voltage> = serde_json::from_str(&json).unwrap();

    assert_eq!(decoded.domain(), cheb.domain());
    assert_eq!(decoded.degree(), cheb.degree());
    assert_eq!(decoded.coefficients().len(), cheb.coefficients().len());

    for (&dec, &orig) in decoded.coefficients().iter().zip(cheb.coefficients()) {
        let ulp_diff = dec.to_bits().abs_diff(orig.to_bits());
        assert!(ulp_diff <= 1, "coefficient drift: {dec:?} vs {orig:?}");
    }

    assert_eq!(decoded.boundary(), Boundary::Linear);

    for &t_s in &[-0.5, 0.0, 1.3, 3.2, 4.5] {
        let t = t_s * second;

        assert!(
            (decoded.sample(t).unwrap().in_unit(volt) - cheb.sample(t).unwrap().in_unit(volt))
                .abs()
                < 1e-15
        );
        assert!(
            (decoded.derivative(t).unwrap().per_si() - cheb.derivative(t).unwrap().per_si()).abs()
                < 1e-15
        );
    }

    let flux_orig: MagneticFlux = cheb.integral(0.5 * second, 3.5 * second).unwrap();
    let flux_dec: MagneticFlux = decoded.integral(0.5 * second, 3.5 * second).unwrap();

    assert!((flux_dec.in_unit(weber) - flux_orig.in_unit(weber)).abs() < 1e-15);

    // Invalid deserialized payloads are rejected.
    let mut empty_coeffs: serde_json::Value = serde_json::from_str(&json).unwrap();
    empty_coeffs["coefficients"] = serde_json::json!([]);

    let mut inverted_bounds: serde_json::Value = serde_json::from_str(&json).unwrap();
    let orig_lower = inverted_bounds["lower"].clone();
    inverted_bounds["lower"] = inverted_bounds["upper"].clone();
    inverted_bounds["upper"] = orig_lower;

    assert!(serde_json::from_value::<ChebyshevCurve<Time, Voltage>>(empty_coeffs).is_err());
    assert!(serde_json::from_value::<ChebyshevCurve<Time, Voltage>>(inverted_bounds).is_err());
}
