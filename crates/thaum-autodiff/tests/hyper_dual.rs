//! Integration tests for hyper dual.

use core::cell::Cell;

use thaum::f64::*;
use thaum::{One, QuantitySpace, Zero, quantity_space};
use thaum_autodiff::{
    CheckedBranch, DifferentiationError, DualRevVar, DynamicHessian, HyperDual, LinearizationError,
    RealFunctions, SecondDerivative, SquareRoot, TypedHessian, hessian, hessian_dynamic,
    hessian_forward_over_reverse, hessian_forward_over_reverse_dynamic, hvp, hvp_dynamic,
    second_derivative, try_hessian, try_hessian_dynamic, try_hessian_forward_over_reverse,
    try_hessian_forward_over_reverse_dynamic, try_hvp, try_hvp_dynamic, try_second_derivative,
};

fn assert_close_f64(actual: f64, expected: f64, tol: f64, label: &str) {
    let scale = expected.abs().max(1.0);
    let err = (actual - expected).abs();

    assert!(
        err <= tol * scale,
        "{label}: actual={actual:.17e}, expected={expected:.17e}, err={err:.3e}, limit={:.3e}",
        tol * scale
    );
}

fn assert_close_f32(actual: f32, expected: f32, tol: f32, label: &str) {
    let scale = expected.abs().max(1.0);
    let err = (actual - expected).abs();

    assert!(
        err <= tol * scale,
        "{label}: actual={actual:.9e}, expected={expected:.9e}, err={err:.3e}, limit={:.3e}",
        tol * scale
    );
}

fn fd1_5pt_f64(f: impl Fn(f64) -> f64, x: f64, h: f64) -> f64 {
    (-f(x + 2.0 * h) + 8.0 * f(x + h) - 8.0 * f(x - h) + f(x - 2.0 * h)) / (12.0 * h)
}

fn fd2_5pt_f64(f: impl Fn(f64) -> f64, x: f64, h: f64) -> f64 {
    (-f(x + 2.0 * h) + 16.0 * f(x + h) - 30.0 * f(x) + 16.0 * f(x - h) - f(x - 2.0 * h))
        / (12.0 * h * h)
}

fn fd1_5pt_f32(f: impl Fn(f32) -> f32, x: f32, h: f32) -> f32 {
    (-f(x + 2.0 * h) + 8.0 * f(x + h) - 8.0 * f(x - h) + f(x - 2.0 * h)) / (12.0 * h)
}

fn verify_unary_f64(
    name: &str,
    x: f64,
    f_hd: impl Fn(HyperDual<f64>) -> HyperDual<f64>,
    f_real: impl Fn(f64) -> f64,
    exact_d1: f64,
    exact_d2: f64,
) {
    let direct = f_hd(HyperDual::variable(x));
    let exact_val = f_real(x);

    assert_close_f64(direct.value, exact_val, 1e-14, &format!("{name} value"));
    assert_close_f64(direct.eps1, exact_d1, 1e-13, &format!("{name} exact d1"));
    assert_close_f64(direct.eps2, exact_d1, 1e-13, &format!("{name} exact eps2"));
    assert_close_f64(direct.eps12, exact_d2, 1e-13, &format!("{name} exact d2"));

    let fd_d1 = fd1_5pt_f64(&f_real, x, 1e-3);
    let fd_d2 = fd1_5pt_f64(|t| f_hd(HyperDual::variable(t)).eps1, x, 1e-3);
    let fd_d2_primal = fd2_5pt_f64(&f_real, x, 2e-3);

    assert_close_f64(direct.eps1, fd_d1, 1e-10, &format!("{name} fd d1"));
    assert_close_f64(direct.eps12, fd_d2, 1e-10, &format!("{name} fd d2"));
    assert_close_f64(
        direct.eps12,
        fd_d2_primal,
        1e-8,
        &format!("{name} primal fd d2"),
    );

    // Exercise the `d1 * u.eps12` chain-rule term via u(t) = t + 0.15 * (t - x)^2,
    // which has u(x) = x, u'(x) = 1, u''(x) = 0.3.
    let dx = HyperDual::variable(x) - x;
    let curved = HyperDual::variable(x) + 0.15 * dx.square();
    let composed = f_hd(curved);
    let expected_composed_d2 = 0.3 * exact_d1 + exact_d2;

    assert_close_f64(
        composed.value,
        exact_val,
        1e-14,
        &format!("{name} composed value"),
    );
    assert_close_f64(
        composed.eps1,
        exact_d1,
        1e-13,
        &format!("{name} composed d1"),
    );
    assert_close_f64(
        composed.eps12,
        expected_composed_d2,
        1e-13,
        &format!("{name} composed d2"),
    );
}

fn verify_unary_f32(
    name: &str,
    x: f32,
    f_hd: impl Fn(HyperDual<f32>) -> HyperDual<f32>,
    f_real: impl Fn(f32) -> f32,
    exact_d1: f64,
    exact_d2: f64,
) {
    let direct = f_hd(HyperDual::variable(x));
    let exact_val = f_real(x);

    assert_close_f32(direct.value, exact_val, 1e-5, &format!("{name} f32 value"));
    assert_close_f32(
        direct.eps1,
        exact_d1 as f32,
        1e-5,
        &format!("{name} f32 exact d1"),
    );
    assert_close_f32(
        direct.eps2,
        exact_d1 as f32,
        1e-5,
        &format!("{name} f32 exact eps2"),
    );
    assert_close_f32(
        direct.eps12,
        exact_d2 as f32,
        1e-5,
        &format!("{name} f32 exact d2"),
    );

    let fd_d1 = fd1_5pt_f32(&f_real, x, 1.5e-2);
    let fd_d2 = fd1_5pt_f32(|t| f_hd(HyperDual::variable(t)).eps1, x, 1.5e-2);

    assert_close_f32(direct.eps1, fd_d1, 1e-4, &format!("{name} f32 fd d1"));
    assert_close_f32(direct.eps12, fd_d2, 1e-4, &format!("{name} f32 fd d2"));

    let dx = HyperDual::variable(x) - x;
    let curved = HyperDual::variable(x) + 0.15_f32 * dx.square();
    let composed = f_hd(curved);
    let expected_composed_d2 = (0.3 * exact_d1 + exact_d2) as f32;

    assert_close_f32(
        composed.eps12,
        expected_composed_d2,
        1e-5,
        &format!("{name} f32 composed d2"),
    );
}

#[test]
fn hyper_dual_constructors_accessors_display_and_scalar_arithmetic() {
    let a = HyperDual::new(2.0_f64, 3.0, 5.0, 7.0);
    let c = HyperDual::constant(4.0_f64);
    let v = HyperDual::variable(1.5_f64);
    let p1 = HyperDual::partial1(1.5_f64);
    let p2 = HyperDual::partial2(1.5_f64);

    assert_eq!(a.value(), 2.0);
    assert_eq!(a.eps1(), 3.0);
    assert_eq!(a.eps2(), 5.0);
    assert_eq!(a.eps12(), 7.0);
    assert_eq!(a.into_parts(), (2.0, 3.0, 5.0, 7.0));
    assert_eq!(c, HyperDual::from(4.0_f64));
    assert_eq!(v, HyperDual::new(1.5, 1.0, 1.0, 0.0));
    assert_eq!(p1, HyperDual::new(1.5, 1.0, 0.0, 0.0));
    assert_eq!(p2, HyperDual::new(1.5, 0.0, 1.0, 0.0));
    assert!(HyperDual::<f64>::ZERO.is_zero());
    assert!(HyperDual::<f64>::ONE.is_one());
    assert!(!v.is_zero());
    assert!(!v.is_one());
    assert!(a.is_finite());
    assert!(!HyperDual::new(1.0_f64, 0.0, 0.0, f64::NAN).is_finite());
    assert_eq!(format!("{a}"), "2 + 3ε₁ + 5ε₂ + 7ε₁ε₂");

    let mut acc = a;
    acc += c;
    assert_eq!(acc, HyperDual::new(6.0, 3.0, 5.0, 7.0));
    acc -= c;
    assert_eq!(acc, a);
    acc *= 2.0_f64;
    assert_eq!(acc, 2.0_f64 * a);
    acc /= 2.0_f64;
    assert_eq!(acc, a);
    acc *= HyperDual::constant(3.0_f64);
    acc /= HyperDual::constant(3.0_f64);
    assert_eq!(acc, a);

    let x = HyperDual::variable(2.5_f64);
    let expr_right = (x + 3.0_f64) - 1.0_f64;
    let expr_left = 10.0_f64 / (6.0_f64 - 2.0_f64 * x);
    let expr_f32 = 5.0_f32 / (4.0_f32 + 2.0_f32 * HyperDual::variable(1.5_f32)) - 1.0_f32;

    assert_eq!(expr_right, HyperDual::new(4.5, 1.0, 1.0, 0.0));
    // f(x) = 10 / (6 - 2x) = 5 / (3 - x) => f(2.5) = 10, f'(2.5) = 5 / 0.25 = 20, f''(2.5) = 10 / 0.125 = 80.
    assert_close_f64(expr_left.value, 10.0, 1e-14, "left scalar div value");
    assert_close_f64(expr_left.eps1, 20.0, 1e-13, "left scalar div d1");
    assert_close_f64(expr_left.eps12, 80.0, 1e-13, "left scalar div d2");

    // g(x) = 5 / (4 + 2x) - 1 at x = 1.5: denom = 7, g' = -10 / 49, g'' = 40 / 343.
    assert_close_f32(expr_f32.value, 5.0 / 7.0 - 1.0, 1e-6, "f32 scalar value");
    assert_close_f32(expr_f32.eps1, -10.0 / 49.0, 1e-6, "f32 scalar d1");
    assert_close_f32(expr_f32.eps12, 40.0 / 343.0, 1e-6, "f32 scalar d2");
}

#[test]
fn elementary_unary_functions_f64_match_analytic_and_fd() {
    let ln2 = core::f64::consts::LN_2;
    let ln10 = core::f64::consts::LN_10;

    let x = 1.7;
    verify_unary_f64(
        "recip",
        x,
        HyperDual::recip,
        f64::recip,
        -1.0 / (x * x),
        2.0 / (x * x * x),
    );

    let x = -1.3;
    verify_unary_f64("square", x, HyperDual::square, |t| t * t, 2.0 * x, 2.0);

    let x = 2.25_f64;
    let r = x.sqrt();
    verify_unary_f64(
        "sqrt",
        x,
        HyperDual::sqrt,
        f64::sqrt,
        0.5 / r,
        -0.25 / (x * r),
    );

    for x in [1.728_f64, -8.0] {
        let r = x.cbrt();
        verify_unary_f64(
            "cbrt",
            x,
            HyperDual::cbrt,
            f64::cbrt,
            1.0 / (3.0 * r * r),
            -2.0 / (9.0 * x * r * r),
        );
    }

    let x = -1.4;
    verify_unary_f64(
        "powi(3)",
        x,
        |u| u.powi(3),
        |t| t.powi(3),
        3.0 * x * x,
        6.0 * x,
    );

    let x = 1.5;
    verify_unary_f64(
        "powi(-2)",
        x,
        |u| u.powi(-2),
        |t| t.powi(-2),
        -2.0 * x.powi(-3),
        6.0 * x.powi(-4),
    );

    let x = 1.6;
    verify_unary_f64(
        "powf(const 2.5)",
        x,
        |u| u.powf(HyperDual::constant(2.5)),
        |t| t.powf(2.5),
        2.5 * x.powf(1.5),
        2.5 * 1.5 * x.powf(0.5),
    );

    let x = 1.4_f64;
    let val = x.powf(x);
    let l = x.ln() + 1.0;
    verify_unary_f64(
        "powf(x^x)",
        x,
        |u| u.powf(u),
        |t| t.powf(t),
        val * l,
        val * (l * l + 1.0 / x),
    );

    let x = 0.6_f64;
    let e = x.exp();
    verify_unary_f64("exp", x, HyperDual::exp, f64::exp, e, e);

    let x = 0.7_f64;
    let e2 = x.exp2();
    verify_unary_f64(
        "exp2",
        x,
        HyperDual::exp2,
        f64::exp2,
        e2 * ln2,
        e2 * ln2 * ln2,
    );

    for x in [0.4_f64, 1e-6] {
        let e = x.exp();
        verify_unary_f64("exp_m1", x, HyperDual::exp_m1, f64::exp_m1, e, e);
    }

    let x = 1.9;
    verify_unary_f64("ln", x, HyperDual::ln, f64::ln, 1.0 / x, -1.0 / (x * x));

    for x in [0.5, 1e-6] {
        let w = 1.0 + x;
        verify_unary_f64(
            "ln_1p",
            x,
            HyperDual::ln_1p,
            f64::ln_1p,
            1.0 / w,
            -1.0 / (w * w),
        );
    }

    let x = 2.5;
    verify_unary_f64(
        "log2",
        x,
        HyperDual::log2,
        f64::log2,
        1.0 / (x * ln2),
        -1.0 / (x * x * ln2),
    );

    let x = 3.2;
    verify_unary_f64(
        "log10",
        x,
        HyperDual::log10,
        f64::log10,
        1.0 / (x * ln10),
        -1.0 / (x * x * ln10),
    );

    let x = 0.7_f64;
    verify_unary_f64("sin", x, HyperDual::sin, f64::sin, x.cos(), -x.sin());
    verify_unary_f64("cos", x, HyperDual::cos, f64::cos, -x.sin(), -x.cos());
    assert_eq!(
        HyperDual::variable(x).sin_cos(),
        (HyperDual::variable(x).sin(), HyperDual::variable(x).cos())
    );

    let x = 0.5_f64;
    let c = x.cos();
    let sec2 = 1.0 / (c * c);
    verify_unary_f64(
        "tan",
        x,
        HyperDual::tan,
        f64::tan,
        sec2,
        2.0 * x.tan() * sec2,
    );

    let x = 0.4_f64;
    let u = 1.0 - x * x;
    let s = u.sqrt();
    verify_unary_f64("asin", x, HyperDual::asin, f64::asin, 1.0 / s, x / (u * s));
    verify_unary_f64(
        "acos",
        x,
        HyperDual::acos,
        f64::acos,
        -1.0 / s,
        -x / (u * s),
    );

    let x = 0.8;
    let u = 1.0 + x * x;
    verify_unary_f64(
        "atan",
        x,
        HyperDual::atan,
        f64::atan,
        1.0 / u,
        -2.0 * x / (u * u),
    );

    let x = 0.6_f64;
    verify_unary_f64("sinh", x, HyperDual::sinh, f64::sinh, x.cosh(), x.sinh());
    verify_unary_f64("cosh", x, HyperDual::cosh, f64::cosh, x.sinh(), x.cosh());

    let ch = x.cosh();
    let sech2 = 1.0 / (ch * ch);
    verify_unary_f64(
        "tanh",
        x,
        HyperDual::tanh,
        f64::tanh,
        sech2,
        -2.0 * x.tanh() * sech2,
    );

    let x = 0.7_f64;
    let u = 1.0 + x * x;
    let s = u.sqrt();
    verify_unary_f64(
        "asinh",
        x,
        HyperDual::asinh,
        f64::asinh,
        1.0 / s,
        -x / (u * s),
    );

    let x = 1.8_f64;
    let u = x * x - 1.0;
    let s = u.sqrt();
    verify_unary_f64(
        "acosh",
        x,
        HyperDual::acosh,
        f64::acosh,
        1.0 / s,
        -x / (u * s),
    );

    let x = 0.4;
    let u = 1.0 - x * x;
    verify_unary_f64(
        "atanh",
        x,
        HyperDual::atanh,
        f64::atanh,
        1.0 / u,
        2.0 * x / (u * u),
    );

    for x in [-2.3, 2.3] {
        verify_unary_f64("abs", x, HyperDual::abs, f64::abs, x.signum(), 0.0);
    }

    // Exercise powi edge cases at 0 and mul_add composition.
    assert_eq!(HyperDual::variable(0.0_f64).powi(0), HyperDual::ONE);
    assert_eq!(
        HyperDual::variable(0.0_f64).powi(1),
        HyperDual::variable(0.0_f64)
    );
    assert_eq!(
        HyperDual::variable(0.0_f64).powi(2),
        HyperDual::new(0.0, 0.0, 0.0, 2.0)
    );

    let x = 0.7_f64;
    let expected_ma_d1 = 2.0 * x * x.sin() + x * x * x.cos() + x.exp();
    let expected_ma_d2 = (2.0 - x * x) * x.sin() + 4.0 * x * x.cos() + x.exp();
    verify_unary_f64(
        "mul_add",
        x,
        |u| u.square().mul_add(u.sin(), u.exp()),
        |t| (t * t).mul_add(t.sin(), t.exp()),
        expected_ma_d1,
        expected_ma_d2,
    );
}

#[test]
fn elementary_unary_functions_f32_match_analytic_and_fd() {
    let ln2 = core::f64::consts::LN_2;
    let ln10 = core::f64::consts::LN_10;

    let x = 1.7_f32;
    let xd = f64::from(x);
    verify_unary_f32(
        "recip",
        x,
        HyperDual::recip,
        f32::recip,
        -1.0 / (xd * xd),
        2.0 / (xd * xd * xd),
    );

    let x = -1.3_f32;
    let xd = f64::from(x);
    verify_unary_f32("square", x, HyperDual::square, |t| t * t, 2.0 * xd, 2.0);

    let x = 2.25_f32;
    let xd = f64::from(x);
    let r = xd.sqrt();
    verify_unary_f32(
        "sqrt",
        x,
        HyperDual::sqrt,
        f32::sqrt,
        0.5 / r,
        -0.25 / (xd * r),
    );

    for x in [1.728_f32, -8.0_f32] {
        let xd = f64::from(x);
        let r = xd.cbrt();
        verify_unary_f32(
            "cbrt",
            x,
            HyperDual::cbrt,
            f32::cbrt,
            1.0 / (3.0 * r * r),
            -2.0 / (9.0 * xd * r * r),
        );
    }

    let x = -1.4_f32;
    let xd = f64::from(x);
    verify_unary_f32(
        "powi(3)",
        x,
        |u| u.powi(3),
        |t| t.powi(3),
        3.0 * xd * xd,
        6.0 * xd,
    );

    let x = 1.5_f32;
    let xd = f64::from(x);
    verify_unary_f32(
        "powi(-2)",
        x,
        |u| u.powi(-2),
        |t| t.powi(-2),
        -2.0 * xd.powi(-3),
        6.0 * xd.powi(-4),
    );

    let x = 1.6_f32;
    let xd = f64::from(x);
    verify_unary_f32(
        "powf(const 2.5)",
        x,
        |u| u.powf(HyperDual::constant(2.5_f32)),
        |t| t.powf(2.5),
        2.5 * xd.powf(1.5),
        2.5 * 1.5 * xd.powf(0.5),
    );

    let x = 1.4_f32;
    let xd = f64::from(x);
    let val = xd.powf(xd);
    let l = xd.ln() + 1.0;
    verify_unary_f32(
        "powf(x^x)",
        x,
        |u| u.powf(u),
        |t| t.powf(t),
        val * l,
        val * (l * l + 1.0 / xd),
    );

    let x = 0.6_f32;
    let xd = f64::from(x);
    let e = xd.exp();
    verify_unary_f32("exp", x, HyperDual::exp, f32::exp, e, e);

    let x = 0.7_f32;
    let xd = f64::from(x);
    let e2 = xd.exp2();
    verify_unary_f32(
        "exp2",
        x,
        HyperDual::exp2,
        f32::exp2,
        e2 * ln2,
        e2 * ln2 * ln2,
    );

    for x in [0.4_f32, 1e-4_f32] {
        let xd = f64::from(x);
        let e = xd.exp();
        verify_unary_f32("exp_m1", x, HyperDual::exp_m1, f32::exp_m1, e, e);
    }

    let x = 1.9_f32;
    let xd = f64::from(x);
    verify_unary_f32("ln", x, HyperDual::ln, f32::ln, 1.0 / xd, -1.0 / (xd * xd));

    for x in [0.5_f32, 1e-4_f32] {
        let xd = f64::from(x);
        let w = 1.0 + xd;
        verify_unary_f32(
            "ln_1p",
            x,
            HyperDual::ln_1p,
            f32::ln_1p,
            1.0 / w,
            -1.0 / (w * w),
        );
    }

    let x = 2.5_f32;
    let xd = f64::from(x);
    verify_unary_f32(
        "log2",
        x,
        HyperDual::log2,
        f32::log2,
        1.0 / (xd * ln2),
        -1.0 / (xd * xd * ln2),
    );

    let x = 3.2_f32;
    let xd = f64::from(x);
    verify_unary_f32(
        "log10",
        x,
        HyperDual::log10,
        f32::log10,
        1.0 / (xd * ln10),
        -1.0 / (xd * xd * ln10),
    );

    let x = 0.7_f32;
    let xd = f64::from(x);
    verify_unary_f32("sin", x, HyperDual::sin, f32::sin, xd.cos(), -xd.sin());
    verify_unary_f32("cos", x, HyperDual::cos, f32::cos, -xd.sin(), -xd.cos());
    assert_eq!(
        HyperDual::variable(x).sin_cos(),
        (HyperDual::variable(x).sin(), HyperDual::variable(x).cos())
    );

    let x = 0.5_f32;
    let xd = f64::from(x);
    let c = xd.cos();
    let sec2 = 1.0 / (c * c);
    verify_unary_f32(
        "tan",
        x,
        HyperDual::tan,
        f32::tan,
        sec2,
        2.0 * xd.tan() * sec2,
    );

    let x = 0.4_f32;
    let xd = f64::from(x);
    let u = 1.0 - xd * xd;
    let s = u.sqrt();
    verify_unary_f32("asin", x, HyperDual::asin, f32::asin, 1.0 / s, xd / (u * s));
    verify_unary_f32(
        "acos",
        x,
        HyperDual::acos,
        f32::acos,
        -1.0 / s,
        -xd / (u * s),
    );

    let x = 0.8_f32;
    let xd = f64::from(x);
    let u = 1.0 + xd * xd;
    verify_unary_f32(
        "atan",
        x,
        HyperDual::atan,
        f32::atan,
        1.0 / u,
        -2.0 * xd / (u * u),
    );

    let x = 0.6_f32;
    let xd = f64::from(x);
    verify_unary_f32("sinh", x, HyperDual::sinh, f32::sinh, xd.cosh(), xd.sinh());
    verify_unary_f32("cosh", x, HyperDual::cosh, f32::cosh, xd.sinh(), xd.cosh());

    let ch = xd.cosh();
    let sech2 = 1.0 / (ch * ch);
    verify_unary_f32(
        "tanh",
        x,
        HyperDual::tanh,
        f32::tanh,
        sech2,
        -2.0 * xd.tanh() * sech2,
    );

    let x = 0.7_f32;
    let xd = f64::from(x);
    let u = 1.0 + xd * xd;
    let s = u.sqrt();
    verify_unary_f32(
        "asinh",
        x,
        HyperDual::asinh,
        f32::asinh,
        1.0 / s,
        -xd / (u * s),
    );

    let x = 1.8_f32;
    let xd = f64::from(x);
    let u = xd * xd - 1.0;
    let s = u.sqrt();
    verify_unary_f32(
        "acosh",
        x,
        HyperDual::acosh,
        f32::acosh,
        1.0 / s,
        -xd / (u * s),
    );

    let x = 0.4_f32;
    let xd = f64::from(x);
    let u = 1.0 - xd * xd;
    verify_unary_f32(
        "atanh",
        x,
        HyperDual::atanh,
        f32::atanh,
        1.0 / u,
        2.0 * xd / (u * u),
    );

    for x in [-2.3_f32, 2.3_f32] {
        let xd = f64::from(x);
        verify_unary_f32("abs", x, HyperDual::abs, f32::abs, xd.signum(), 0.0);
    }

    let x = 0.7_f32;
    let xd = f64::from(x);
    verify_unary_f32(
        "mul_add",
        x,
        |u| u.square().mul_add(u.sin(), u.exp()),
        |t| (t * t).mul_add(t.sin(), t.exp()),
        2.0 * xd * xd.sin() + xd * xd * xd.cos() + xd.exp(),
        (2.0 - xd * xd) * xd.sin() + 4.0 * xd * xd.cos() + xd.exp(),
    );
}

#[test]
fn elementary_binary_functions_atan2_hypot_powf_in_f64_and_f32() {
    // atan2(y, x) across quadrants in f64.
    for (y, x) in [(1.2_f64, 1.7_f64), (-1.3_f64, -0.9_f64)] {
        let r2 = x * x + y * y;
        let r4 = r2 * r2;

        let h = hessian_dynamic(|p: &[HyperDual<f64>]| p[0].atan2(p[1]), &[y, x]).unwrap();

        assert_close_f64(h.value, y.atan2(x), 1e-14, "atan2 value");
        assert_close_f64(h.gradient[0], x / r2, 1e-13, "atan2 dy");
        assert_close_f64(h.gradient[1], -y / r2, 1e-13, "atan2 dx");
        assert_close_f64(h.entry(0, 0), -2.0 * x * y / r4, 1e-13, "atan2 dyy");
        assert_close_f64(h.entry(1, 1), 2.0 * x * y / r4, 1e-13, "atan2 dxx");
        assert_close_f64(h.entry(0, 1), (y * y - x * x) / r4, 1e-13, "atan2 dyx");
        assert_eq!(h.entry(0, 1), h.entry(1, 0));

        let fd_dyx = fd1_5pt_f64(
            |t| HyperDual::partial1(y).atan2(HyperDual::constant(t)).eps1,
            x,
            1e-3,
        );
        assert_close_f64(h.entry(0, 1), fd_dyx, 1e-10, "atan2 fd dyx");
    }

    // atan2 in f32.
    let (y32, x32) = (1.2_f32, 1.7_f32);
    let (yd, xd) = (f64::from(y32), f64::from(x32));
    let r2 = xd * xd + yd * yd;
    let r4 = r2 * r2;
    let h32 = hessian_dynamic(|p: &[HyperDual<f32>]| p[0].atan2(p[1]), &[y32, x32]).unwrap();

    assert_close_f32(h32.gradient[0], (xd / r2) as f32, 1e-5, "atan2 f32 dy");
    assert_close_f32(h32.gradient[1], (-yd / r2) as f32, 1e-5, "atan2 f32 dx");
    assert_close_f32(
        h32.entry(0, 0),
        (-2.0 * xd * yd / r4) as f32,
        1e-5,
        "atan2 f32 dyy",
    );
    assert_close_f32(
        h32.entry(0, 1),
        ((yd * yd - xd * xd) / r4) as f32,
        1e-5,
        "atan2 f32 dyx",
    );

    // hypot(x, y) in f64 and f32.
    for (x, y) in [(1.5_f64, 2.0_f64), (-1.5_f64, 2.0_f64)] {
        let r = x.hypot(y);
        let r3 = r * r * r;
        let h = hessian_dynamic(|p: &[HyperDual<f64>]| p[0].hypot(p[1]), &[x, y]).unwrap();

        assert_close_f64(h.value, r, 1e-14, "hypot value");
        assert_close_f64(h.gradient[0], x / r, 1e-13, "hypot dx");
        assert_close_f64(h.gradient[1], y / r, 1e-13, "hypot dy");
        assert_close_f64(h.entry(0, 0), y * y / r3, 1e-13, "hypot dxx");
        assert_close_f64(h.entry(1, 1), x * x / r3, 1e-13, "hypot dyy");
        assert_close_f64(h.entry(0, 1), -x * y / r3, 1e-13, "hypot dxy");
    }

    let h32 =
        hessian_dynamic(|p: &[HyperDual<f32>]| p[0].hypot(p[1]), &[1.5_f32, 2.0_f32]).unwrap();
    let r = 2.5_f64;
    let r3 = r * r * r;

    assert_close_f32(h32.entry(0, 0), (4.0 / r3) as f32, 1e-5, "hypot f32 dxx");
    assert_close_f32(h32.entry(1, 1), (2.25 / r3) as f32, 1e-5, "hypot f32 dyy");
    assert_close_f32(h32.entry(0, 1), (-3.0 / r3) as f32, 1e-5, "hypot f32 dxy");

    // hypot origin cases.
    assert_eq!(
        HyperDual::ZERO.hypot(HyperDual::<f64>::ZERO),
        HyperDual::ZERO
    );
    assert!(
        !HyperDual::variable(0.0_f64)
            .hypot(HyperDual::constant(0.0))
            .is_finite()
    );

    // 2-variable powf(x, y) in f64 and f32.
    let (x, y) = (1.8_f64, 2.3_f64);
    let val = x.powf(y);
    let lnx = x.ln();
    let h = hessian_dynamic(|p: &[HyperDual<f64>]| p[0].powf(p[1]), &[x, y]).unwrap();

    assert_close_f64(h.value, val, 1e-14, "powf value");
    assert_close_f64(h.gradient[0], y * x.powf(y - 1.0), 1e-13, "powf dx");
    assert_close_f64(h.gradient[1], val * lnx, 1e-13, "powf dy");
    assert_close_f64(
        h.entry(0, 0),
        y * (y - 1.0) * x.powf(y - 2.0),
        1e-13,
        "powf dxx",
    );
    assert_close_f64(h.entry(1, 1), val * lnx * lnx, 1e-13, "powf dyy");
    assert_close_f64(
        h.entry(0, 1),
        x.powf(y - 1.0) * (1.0 + y * lnx),
        1e-13,
        "powf dxy",
    );

    let h32 = hessian_dynamic(|p: &[HyperDual<f32>]| p[0].powf(p[1]), &[1.8_f32, 2.3_f32]).unwrap();
    let (xd, yd) = (f64::from(1.8_f32), f64::from(2.3_f32));

    assert_close_f32(
        h32.entry(0, 1),
        (xd.powf(yd - 1.0) * (1.0 + yd * xd.ln())) as f32,
        1e-5,
        "powf f32 dxy",
    );
}

#[test]
fn typed_second_derivative_kinematics_and_spring_energy() {
    // Time -> Length: s(t) = 3t + 2t^2 + 2 sin(1.5t).
    let at: Time = 2000.0 * millisecond;
    let t = at.in_unit(second);

    let kin: SecondDerivative<Time, Length> = second_derivative(
        |tau: HyperDual<f64>| 3.0 * tau + 2.0 * tau.square() + 2.0 * (1.5 * tau).sin(),
        at,
    )
    .unwrap();

    let expected_s = 3.0 * t + 2.0 * t * t + 2.0 * (1.5 * t).sin();
    let expected_v = 3.0 + 4.0 * t + 3.0 * (1.5 * t).cos();
    let expected_a = 4.0 - 4.5 * (1.5 * t).sin();

    let pos: Length = kin.value();
    let vel: Velocity = kin.first();
    let acc: Acceleration = kin.second();

    assert_close_f64(pos.in_unit(meter), expected_s, 1e-14, "kinematics s");
    assert_close_f64(
        vel.in_unit(meter / second),
        expected_v,
        1e-13,
        "kinematics v",
    );
    assert_close_f64(
        acc.in_unit(meter / second / second),
        expected_a,
        1e-13,
        "kinematics a",
    );
    assert_close_f64(kin.first_si(), expected_v, 1e-14, "kinematics first_si");
    assert_close_f64(kin.second_si(), expected_a, 1e-13, "kinematics second_si");

    let dt = 250.0 * millisecond;
    let dt_s = dt.in_unit(second);

    assert_close_f64(
        kin.directional_first(dt).in_unit(meter),
        expected_v * dt_s,
        1e-13,
        "directional_first",
    );
    assert_close_f64(
        kin.directional_second(dt).in_unit(meter),
        expected_a * dt_s * dt_s,
        1e-13,
        "directional_second",
    );
    assert_close_f64(
        kin.taylor_second_order(dt).in_unit(meter),
        expected_s + expected_v * dt_s + 0.5 * expected_a * dt_s * dt_s,
        1e-13,
        "taylor_second_order",
    );

    // Pure quadratic motion: second-order Taylor expansion is exact for arbitrary dt.
    let g = 9.80665_f64;
    let drop: SecondDerivative<Time, Length> =
        second_derivative(|tau: HyperDual<f64>| 0.5 * g * tau.square(), 1.2 * second).unwrap();
    let big_dt = 0.75 * second;
    let exact_future = 0.5 * g * (1.2 + 0.75_f64).powi(2);

    assert_close_f64(
        drop.taylor_second_order(big_dt).in_unit(meter),
        exact_future,
        1e-14,
        "quadratic taylor exact",
    );

    // Length -> Energy: Duffing spring U(x) = 0.5 k x^2 + 0.25 beta x^4.
    let k = 120.0;
    let beta = 50.0;
    let x_pos: Length = 25.0 * centimeter;
    let x = x_pos.in_unit(meter);

    let spring: SecondDerivative<Length, Energy> = second_derivative(
        |u: HyperDual<f64>| 0.5 * k * u.square() + 0.25 * beta * u.powi(4),
        x_pos,
    )
    .unwrap();

    let force: Force = spring.first();
    let stiffness: Stiffness = spring.second();

    assert_close_f64(
        spring.value().in_unit(joule),
        0.5 * k * x * x + 0.25 * beta * x.powi(4),
        1e-14,
        "spring energy",
    );
    assert_close_f64(
        force.in_unit(newton),
        k * x + beta * x.powi(3),
        1e-13,
        "spring force",
    );
    assert_close_f64(
        stiffness.in_unit(newton / meter),
        k + 3.0 * beta * x * x,
        1e-13,
        "spring stiffness",
    );
}

quantity_space! {
    struct PendulumState {
        mass: Mass,
        length: Length,
        angle: Angle,
    }
}

quantity_space! {
    struct KineticState {
        mass: Mass,
        velocity: Velocity,
    }
}

quantity_space! {
    struct RlcState {
        resistance: Resistance,
        inductance: Inductance,
        capacitance: Capacitance,
        omega: AngularFrequency,
    }
}

#[test]
fn typed_hessian_pendulum_energy() {
    let g = 9.80665_f64;
    let state: PendulumState = PendulumState {
        mass: 2.5 * kilogram,
        length: 120.0 * centimeter,
        angle: 30.0 * degree,
    };

    let m = state.mass.in_unit(kilogram);
    let l = state.length.in_unit(meter);
    let theta = state.angle.in_unit(radian);

    let res: TypedHessian<PendulumState, Energy> = hessian(
        |[m, l, th]: [HyperDual<f64>; 3]| m * g * l * (1.0 - th.cos()),
        state,
    )
    .unwrap();

    let one_minus_cos = 1.0 - theta.cos();
    let expected_val = m * g * l * one_minus_cos;
    let expected_grad = [
        g * l * one_minus_cos,
        m * g * one_minus_cos,
        m * g * l * theta.sin(),
    ];
    let expected_hess = [
        [0.0, g * one_minus_cos, g * l * theta.sin()],
        [g * one_minus_cos, 0.0, m * g * theta.sin()],
        [
            g * l * theta.sin(),
            m * g * theta.sin(),
            m * g * l * theta.cos(),
        ],
    ];

    assert_eq!(res.evaluations, 6);
    assert_close_f64(res.value.in_unit(joule), expected_val, 1e-14, "pendulum U");

    for i in 0..3 {
        assert_close_f64(
            res.gradient_si[i],
            expected_grad[i],
            1e-13,
            &format!("pendulum grad[{i}]"),
        );

        for (j, &expected) in expected_hess[i].iter().enumerate() {
            assert_close_f64(
                res.entry_si(i, j),
                expected,
                1e-13,
                &format!("pendulum H[{i}][{j}]"),
            );
            assert_eq!(res.entry_si(i, j), res.entry_si(j, i));
        }
    }

    // Cross-check quadratic_form symmetry and second-order Taylor accuracy.
    let u: PendulumState = PendulumState {
        mass: 0.1 * kilogram,
        length: 2.0 * centimeter,
        angle: 1.5 * degree,
    };
    let v: PendulumState = PendulumState {
        mass: -0.05 * kilogram,
        length: 3.0 * centimeter,
        angle: -2.0 * degree,
    };

    let q_uv: Energy = res.quadratic_form(u, v);
    let q_vu: Energy = res.quadratic_form(v, u);

    assert_close_f64(
        q_uv.in_unit(joule),
        q_vu.in_unit(joule),
        1e-14,
        "quadratic_form symmetry",
    );

    let dx: PendulumState = PendulumState {
        mass: 0.002 * kilogram,
        length: 0.2 * centimeter,
        angle: 0.1 * degree,
    };
    let m2 = (state.mass + dx.mass).in_unit(kilogram);
    let l2 = (state.length + dx.length).in_unit(meter);
    let th2 = (state.angle + dx.angle).in_unit(radian);
    let exact_shifted = m2 * g * l2 * (1.0 - th2.cos());
    let taylor = res.taylor_second_order(dx).in_unit(joule);
    let first_only = (res.value + res.directional_derivative(dx)).in_unit(joule);

    assert!((exact_shifted - taylor).abs() < 1e-6);
    assert!((exact_shifted - taylor).abs() * 100.0 < (exact_shifted - first_only).abs());
}

#[test]
fn typed_hessian_kinetic_energy() {
    let state: KineticState = KineticState {
        mass: 4.0 * kilogram,
        velocity: 15.0 * meter / second,
    };

    let res: TypedHessian<KineticState, Energy> =
        hessian(|[m, v]: [HyperDual<f64>; 2]| 0.5 * m * v.square(), state).unwrap();

    assert_eq!(res.evaluations, 3);
    assert_close_f64(res.value.in_unit(joule), 450.0, 1e-14, "kinetic E");
    assert_close_f64(res.gradient_si[0], 112.5, 1e-14, "kinetic dE/dm");
    assert_close_f64(res.gradient_si[1], 60.0, 1e-14, "kinetic dE/dv");
    assert_close_f64(res.entry_si(0, 0), 0.0, 1e-14, "kinetic H00");
    assert_close_f64(res.entry_si(0, 1), 15.0, 1e-14, "kinetic H01");
    assert_close_f64(res.entry_si(1, 0), 15.0, 1e-14, "kinetic H10");
    assert_close_f64(res.entry_si(1, 1), 4.0, 1e-14, "kinetic H11");

    // Exact cubic remainder check: K(m + dm, v + dv) - taylor_2 = 0.5 * dm * dv^2.
    let dx: KineticState = KineticState {
        mass: 0.5 * kilogram,
        velocity: 2.0 * meter / second,
    };
    let exact_shifted = 0.5 * 4.5 * 17.0_f64.powi(2);
    let taylor = res.taylor_second_order(dx).in_unit(joule);

    assert_close_f64(
        exact_shifted - taylor,
        0.5 * 0.5 * 4.0,
        1e-13,
        "kinetic exact cubic remainder",
    );
}

#[test]
fn typed_hessian_rlc_impedance_squared_matches_analytic_and_fd() {
    let state: RlcState = RlcState {
        resistance: 50.0 * ohm,
        inductance: 10.0 * millihenry,
        capacitance: 2.0 * microfarad,
        omega: 5000.0 * radian / second,
    };

    let eval_hd = |[r, l, c, w]: [HyperDual<f64>; 4]| {
        let reactance = w * l - (w * c).recip();
        r.square() + reactance.square()
    };
    let eval_real = |[r, l, c, w]: [f64; 4]| {
        let reactance = w * l - 1.0 / (w * c);
        r * r + reactance * reactance
    };

    let res: TypedHessian<RlcState, f64> = hessian(eval_hd, state).unwrap();

    let r = state.resistance.in_unit(ohm);
    let l = state.inductance.in_unit(henry);
    let c = state.capacitance.in_unit(farad);
    let w = state.omega.in_unit(radian / second);

    let x = w * l - 1.0 / (w * c);
    let x_l = w;
    let x_c = 1.0 / (w * c * c);
    let x_w = l + 1.0 / (w * w * c);

    let x_lw = 1.0;
    let x_cc = -2.0 / (w * c * c * c);
    let x_cw = -1.0 / (w * w * c * c);
    let x_ww = -2.0 / (w * w * w * c);

    let expected_grad = [2.0 * r, 2.0 * x * x_l, 2.0 * x * x_c, 2.0 * x * x_w];
    let expected_hess = [
        [2.0, 0.0, 0.0, 0.0],
        [
            0.0,
            2.0 * x_l * x_l,
            2.0 * x_l * x_c,
            2.0 * (x_l * x_w + x * x_lw),
        ],
        [
            0.0,
            2.0 * x_l * x_c,
            2.0 * (x_c * x_c + x * x_cc),
            2.0 * (x_c * x_w + x * x_cw),
        ],
        [
            0.0,
            2.0 * (x_l * x_w + x * x_lw),
            2.0 * (x_c * x_w + x * x_cw),
            2.0 * (x_w * x_w + x * x_ww),
        ],
    ];

    assert_eq!(res.evaluations, 10);
    assert_close_f64(res.value, r * r + x * x, 1e-14, "rlc |Z|^2");

    let coords = state.into_coordinates();

    for i in 0..4 {
        assert_close_f64(
            res.gradient_si[i],
            expected_grad[i],
            1e-13,
            &format!("rlc grad[{i}]"),
        );

        let hi = 1e-3 * coords[i].abs();
        let fd_gi = fd1_5pt_f64(
            |t| {
                let mut p = coords;
                p[i] = t;
                eval_real(p)
            },
            coords[i],
            hi,
        );
        assert_close_f64(
            res.gradient_si[i],
            fd_gi,
            1e-10,
            &format!("rlc fd grad[{i}]"),
        );

        for j in 0..4 {
            assert_close_f64(
                res.entry_si(i, j),
                expected_hess[i][j],
                1e-12,
                &format!("rlc H[{i}][{j}]"),
            );
            assert_eq!(res.entry_si(i, j), res.entry_si(j, i));

            let hj = 1e-3 * coords[j].abs();
            let fd_hij = fd1_5pt_f64(
                |t| {
                    let mut p = coords.map(HyperDual::constant);
                    p[j] = HyperDual::constant(t);
                    p[i] = HyperDual::partial1(if i == j { t } else { coords[i] });
                    eval_hd(p).eps1
                },
                coords[j],
                hj,
            );
            assert_close_f64(
                res.entry_si(i, j),
                fd_hij,
                1e-10,
                &format!("rlc fd H[{i}][{j}]"),
            );
        }
    }
}

#[test]
fn dynamic_hessian_rosenbrock_and_coupled_4d() {
    // Rosenbrock: f(x, y) = (1 - x)^2 + 100 (y - x^2)^2.
    let state = [1.2_f64, 1.5_f64];
    let x = state[0];
    let y = state[1];

    let h: DynamicHessian<f64> = hessian_dynamic(
        |p: &[HyperDual<f64>]| (1.0 - p[0]).square() + 100.0 * (p[1] - p[0].square()).square(),
        &state,
    )
    .unwrap();

    assert_eq!(h.dim(), 2);
    assert_eq!(h.evaluations, 3);
    assert_close_f64(
        h.value,
        (1.0 - x).powi(2) + 100.0 * (y - x * x).powi(2),
        1e-14,
        "rosenbrock value",
    );
    assert_close_f64(
        h.gradient[0],
        -2.0 * (1.0 - x) - 400.0 * x * (y - x * x),
        1e-13,
        "rosenbrock dx",
    );
    assert_close_f64(h.gradient[1], 200.0 * (y - x * x), 1e-13, "rosenbrock dy");
    assert_close_f64(
        h.entry(0, 0),
        2.0 - 400.0 * y + 1200.0 * x * x,
        1e-13,
        "rosenbrock H00",
    );
    assert_close_f64(h.entry(0, 1), -400.0 * x, 1e-13, "rosenbrock H01");
    assert_close_f64(h.entry(1, 0), -400.0 * x, 1e-13, "rosenbrock H10");
    assert_close_f64(h.entry(1, 1), 200.0, 1e-13, "rosenbrock H11");
    assert_eq!(h.row(0), &[h.entry(0, 0), h.entry(0, 1)]);
    assert_eq!(h.row(1), &[h.entry(1, 0), h.entry(1, 1)]);

    let dx = [0.01_f64, -0.02_f64];
    let expected_df = h.gradient[0] * dx[0] + h.gradient[1] * dx[1];
    let expected_qf = dx[0] * (h.entry(0, 0) * dx[0] + h.entry(0, 1) * dx[1])
        + dx[1] * (h.entry(1, 0) * dx[0] + h.entry(1, 1) * dx[1]);

    assert_close_f64(
        h.directional_derivative(&dx).unwrap(),
        expected_df,
        1e-13,
        "dynamic directional_derivative",
    );
    assert_close_f64(
        h.quadratic_form(&dx, &dx).unwrap(),
        expected_qf,
        1e-13,
        "dynamic quadratic_form",
    );
    assert_close_f64(
        h.taylor_second_order(&dx).unwrap(),
        h.value + expected_df + 0.5 * expected_qf,
        1e-13,
        "dynamic taylor_second_order",
    );

    assert_eq!(
        h.directional_derivative(&[1.0]),
        Err(DifferentiationError::InvalidStep)
    );
    assert_eq!(
        h.quadratic_form(&[1.0], &[1.0, 2.0]),
        Err(DifferentiationError::InvalidStep)
    );
    assert_eq!(
        h.taylor_second_order(&[1.0, 2.0, 3.0]),
        Err(DifferentiationError::InvalidStep)
    );

    // Coupled 4D transcendental function verified against central FD.
    let p4 = [0.4_f64, -0.7, 0.9, 1.3];
    let model4 = |p: &[HyperDual<f64>]| {
        (p[0] * p[1]).exp() + p[2].sin() * (p[3].square()).ln_1p() + p[0] * p[2] * p[3]
    };
    let h4 = hessian_dynamic(model4, &p4).unwrap();

    assert_eq!(h4.dim(), 4);
    assert_eq!(h4.evaluations, 10);

    for i in 0..4 {
        for j in 0..4 {
            assert_eq!(h4.entry(i, j), h4.entry(j, i));

            let fd_hij = fd1_5pt_f64(
                |t| {
                    let mut seeds: Vec<HyperDual<f64>> =
                        p4.iter().copied().map(HyperDual::constant).collect();
                    seeds[j] = HyperDual::constant(t);
                    seeds[i] = HyperDual::partial1(if i == j { t } else { p4[i] });
                    model4(&seeds).eps1
                },
                p4[j],
                1e-3,
            );
            assert_close_f64(
                h4.entry(i, j),
                fd_hij,
                1e-10,
                &format!("4D coupled fd H[{i}][{j}]"),
            );
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct EmptySpace;

impl QuantitySpace for EmptySpace {
    type Scalar = f64;
    type Array<T: Copy> = [T; 0];
    const DIMENSION: usize = 0;

    fn splat<T: Copy>(_value: T) -> [T; 0] {
        []
    }

    fn into_coordinates(self) -> [f64; 0] {
        []
    }

    fn from_coordinates(_values: [f64; 0]) -> Self {
        Self
    }
}

#[test]
fn error_handling_empty_nonfinite_inconsistent_and_fallible() {
    // EmptySpace.
    assert_eq!(
        hessian::<EmptySpace, f64>(|_| HyperDual::ONE, EmptySpace),
        Err(DifferentiationError::EmptySpace)
    );
    assert_eq!(
        hessian_dynamic::<f64>(|_| HyperDual::ONE, &[]),
        Err(DifferentiationError::EmptySpace)
    );

    // NonFinite inputs and outputs.
    assert_eq!(
        second_derivative::<Length, Area>(|x| x.square(), f64::NAN * meter),
        Err(DifferentiationError::NonFinite)
    );
    assert_eq!(
        second_derivative::<Length, Area>(|x| x.square(), f64::INFINITY * meter),
        Err(DifferentiationError::NonFinite)
    );
    assert_eq!(
        second_derivative::<f64, f64>(HyperDual::sqrt, -1.0),
        Err(DifferentiationError::NonFinite)
    );
    assert_eq!(
        second_derivative::<f64, f64>(HyperDual::sqrt, 0.0),
        Err(DifferentiationError::NonFinite)
    );

    let bad_state: KineticState = KineticState {
        mass: f64::NAN * kilogram,
        velocity: 2.0 * meter / second,
    };
    assert_eq!(
        hessian::<KineticState, Energy>(
            |[m, v]: [HyperDual<f64>; 2]| 0.5 * m * v.square(),
            bad_state
        ),
        Err(DifferentiationError::NonFinite)
    );
    assert_eq!(
        hessian_dynamic(|p: &[HyperDual<f64>]| p[0].ln() + p[1], &[-1.0_f64, 2.0]),
        Err(DifferentiationError::NonFinite)
    );
    assert_eq!(
        hessian_dynamic(
            |p: &[HyperDual<f64>]| p[0] + p[1],
            &[1.0_f64, f64::INFINITY]
        ),
        Err(DifferentiationError::NonFinite)
    );

    // NonFinite occurring only on an off-diagonal evaluation.
    let call_nf = Cell::new(0usize);
    assert_eq!(
        hessian_dynamic(
            |p: &[HyperDual<f64>]| {
                let n = call_nf.get();
                call_nf.set(n + 1);
                if n == 1 {
                    HyperDual::new(p[0].value + p[1].value, 1.0, 1.0, f64::INFINITY)
                } else {
                    p[0] + p[1]
                }
            },
            &[1.0_f64, 2.0]
        ),
        Err(DifferentiationError::NonFinite)
    );

    // InconsistentModel on typed hessian (diagonal vs off-diagonal).
    let calls_typed = Cell::new(0usize);
    let ok_state: KineticState = KineticState {
        mass: 2.0 * kilogram,
        velocity: 3.0 * meter / second,
    };
    assert_eq!(
        hessian::<KineticState, Energy>(
            |[m, v]: [HyperDual<f64>; 2]| {
                let n = calls_typed.get();
                calls_typed.set(n + 1);
                0.5 * m * v.square() + (n as f64)
            },
            ok_state
        ),
        Err(DifferentiationError::InconsistentModel)
    );

    // InconsistentModel on dynamic hessian.
    let calls_dyn = Cell::new(0usize);
    assert_eq!(
        hessian_dynamic(
            |p: &[HyperDual<f64>]| {
                let n = calls_dyn.get();
                calls_dyn.set(n + 1);
                let shift = if n == 2 { 1.0 } else { 0.0 };
                p[0] * p[1] + shift
            },
            &[2.0_f64, 3.0]
        ),
        Err(DifferentiationError::InconsistentModel)
    );

    // Fallible callback errors preserved in LinearizationError::Model.
    assert_eq!(
        try_second_derivative::<f64, f64, &str>(|_| Err("custom_1d"), 1.0),
        Err(LinearizationError::Model("custom_1d"))
    );

    let calls_err = Cell::new(0usize);
    assert_eq!(
        try_hessian::<KineticState, Energy, u32>(
            |[m, v]: [HyperDual<f64>; 2]| {
                let n = calls_err.get();
                calls_err.set(n + 1);
                if n == 1 {
                    Err(42)
                } else {
                    Ok(0.5 * m * v.square())
                }
            },
            ok_state
        ),
        Err(LinearizationError::Model(42))
    );

    assert_eq!(
        try_hessian_dynamic::<f64, &str>(|_| Err("abort_dyn"), &[1.0, 2.0]),
        Err(LinearizationError::Model("abort_dyn"))
    );

    // Checked RealFunctions / SquareRoot / CheckedBranch on HyperDual.
    assert_eq!(
        try_second_derivative::<f64, f64, DifferentiationError>(
            |x: HyperDual<f64>| x.try_ln(),
            -2.0
        ),
        Err(LinearizationError::Model(
            DifferentiationError::OutsideDomain
        ))
    );
    assert_eq!(
        HyperDual::variable(0.0_f64).try_sqrt(),
        Err(DifferentiationError::Nondifferentiable)
    );
    assert_eq!(
        HyperDual::variable(-1.0_f64).try_sqrt(),
        Err(DifferentiationError::OutsideDomain)
    );
    assert_eq!(
        HyperDual::variable(0.0_f64).try_abs(),
        Err(DifferentiationError::Nondifferentiable)
    );
    assert_eq!(
        HyperDual::variable(1.0_f64).try_asin(),
        Err(DifferentiationError::Nondifferentiable)
    );
    assert_eq!(
        HyperDual::variable(1.5_f64).try_acos(),
        Err(DifferentiationError::OutsideDomain)
    );
    assert_eq!(
        HyperDual::variable(1.0_f64).try_acosh(),
        Err(DifferentiationError::Nondifferentiable)
    );
    assert_eq!(
        HyperDual::variable(1.0_f64).try_atanh(),
        Err(DifferentiationError::OutsideDomain)
    );
    assert_eq!(
        HyperDual::variable(2.0_f64).try_clamp(HyperDual::constant(3.0), HyperDual::constant(1.0)),
        Err(DifferentiationError::OutsideDomain)
    );
    assert_eq!(
        HyperDual::variable(2.0_f64).try_clamp(HyperDual::constant(2.0), HyperDual::constant(5.0)),
        Err(DifferentiationError::Nondifferentiable)
    );
}

#[test]
fn hyper_dual_one_recip_extreme_scales_subnormals_and_pow_edges() {
    // Huge denominators where 1 / d underflows to subnormal/zero (cold fallback preserves exact ratio).
    let huge = 1e308_f64;
    let a = HyperDual::new(huge, huge, 0.5 * huge, 0.25 * huge);
    let b = HyperDual::new(huge, 0.0, 0.0, 0.0);
    let q = a / b;

    assert_close_f64(q.value, 1.0, 1e-14, "huge div value");
    assert_close_f64(q.eps1, 1.0, 1e-14, "huge div eps1");
    assert_close_f64(q.eps2, 0.5, 1e-14, "huge div eps2");
    assert_close_f64(q.eps12, 0.25, 1e-14, "huge div eps12");

    let qs = a / huge;
    assert_close_f64(qs.value, 1.0, 1e-14, "huge div_scalar value");
    assert_close_f64(qs.eps12, 0.25, 1e-14, "huge div_scalar eps12");

    // Tiny subnormal denominators where 1 / d overflows to +inf.
    let tiny = f64::MIN_POSITIVE * 0.25;
    let a_tiny = HyperDual::new(tiny, tiny, 2.0 * tiny, 0.0);
    let b_tiny = HyperDual::new(tiny, 0.0, 0.0, 0.0);
    let q_tiny = a_tiny / b_tiny;

    assert_close_f64(q_tiny.value, 1.0, 1e-14, "subnormal div value");
    assert_close_f64(q_tiny.eps1, 1.0, 1e-14, "subnormal div eps1");
    assert_close_f64(q_tiny.eps2, 2.0, 1e-14, "subnormal div eps2");
    assert_close_f64(q_tiny.eps12, 0.0, 1e-14, "subnormal div eps12");

    // Large tanh saturates cleanly without inf/inf NaN.
    let th_pos = HyperDual::variable(1000.0_f64).tanh();
    let th_neg = HyperDual::variable(-1000.0_f64).tanh();

    assert_eq!(th_pos, HyperDual::new(1.0, 0.0, 0.0, 0.0));
    assert_eq!(th_neg, HyperDual::new(-1.0, 0.0, 0.0, 0.0));

    // Large atan avoids x^2 overflow via hypot fallback.
    let at_huge = HyperDual::variable(1e200_f64).atan();

    assert!(at_huge.is_finite());
    assert_close_f64(
        at_huge.value,
        core::f64::consts::FRAC_PI_2,
        1e-14,
        "huge atan value",
    );
    assert_eq!(at_huge.eps1, 0.0);

    // Large hypot and atan2 avoid intermediate overflow.
    let hy_huge = HyperDual::partial1(3e200_f64).hypot(HyperDual::partial2(4e200_f64));

    assert!(hy_huge.is_finite());
    assert_close_f64(hy_huge.value, 5e200, 1e-14, "huge hypot value");
    assert_close_f64(hy_huge.eps1, 0.6, 1e-14, "huge hypot eps1");
    assert_close_f64(hy_huge.eps2, 0.8, 1e-14, "huge hypot eps2");

    // powi / powf_real edge exponents (including x = 0 and negative/fractional exponents).
    for exp in [-3_i32, -2, -1, 0, 1, 2, 3, 4, 5, 7] {
        let x = 1.6_f64;
        let p = HyperDual::variable(x).powi(exp);
        let ef = f64::from(exp);

        assert_close_f64(p.value, x.powi(exp), 1e-14, &format!("powi({exp}) val"));
        assert_close_f64(
            p.eps1,
            ef * x.powi(exp - 1),
            1e-13,
            &format!("powi({exp}) d1"),
        );
        assert_close_f64(
            p.eps12,
            ef * (ef - 1.0) * x.powi(exp - 2),
            1e-13,
            &format!("powi({exp}) d2"),
        );
    }

    for exp in [3_i32, 4, 5] {
        assert_eq!(HyperDual::variable(0.0_f64).powi(exp), HyperDual::ZERO);
    }

    for exp in [-2.5_f64, -1.0, -0.5, 0.5, 1.5, 2.0, 3.5] {
        let x = 1.8_f64;
        let p = HyperDual::variable(x).powf_real(exp);

        assert_close_f64(
            p.value,
            x.powf(exp),
            1e-14,
            &format!("powf_real({exp}) val"),
        );
        assert_close_f64(
            p.eps1,
            exp * x.powf(exp - 1.0),
            1e-13,
            &format!("powf_real({exp}) d1"),
        );
        assert_close_f64(
            p.eps12,
            exp * (exp - 1.0) * x.powf(exp - 2.0),
            1e-13,
            &format!("powf_real({exp}) d2"),
        );
    }

    assert_eq!(HyperDual::variable(0.0_f64).powf_real(3.5), HyperDual::ZERO);
    assert!(HyperDual::variable(f64::NAN).recip().value.is_nan());
    assert!(HyperDual::variable(0.0_f64).recip().value.is_infinite());
}

#[test]
fn forward_over_reverse_typed_spaces_hvp_and_elementary_parity() {
    // 1. PendulumState: TypedHessian via FoR (3 evals) vs HyperDual (6 evals) + HVP.
    let g = 9.80665_f64;
    let state: PendulumState = PendulumState {
        mass: 2.5 * kilogram,
        length: 120.0 * centimeter,
        angle: 30.0 * degree,
    };

    let hd: TypedHessian<PendulumState, Energy> = hessian(
        |[m, l, th]: [HyperDual<f64>; 3]| m * g * l * (1.0 - th.cos()),
        state,
    )
    .unwrap();
    let for_res: TypedHessian<PendulumState, Energy> = hessian_forward_over_reverse(
        |_tape, [m, l, th]: [DualRevVar<'_, f64>; 3]| m * g * l * (1.0 - th.cos()),
        state,
    )
    .unwrap();

    assert_eq!(hd.evaluations, 6);
    assert_eq!(for_res.evaluations, 3);
    assert_close_f64(
        for_res.value.in_unit(joule),
        hd.value.in_unit(joule),
        1e-14,
        "pendulum FoR value",
    );

    for i in 0..3 {
        assert_close_f64(
            for_res.gradient_si[i],
            hd.gradient_si[i],
            1e-13,
            &format!("pendulum FoR grad[{i}]"),
        );

        for j in 0..3 {
            assert_eq!(for_res.entry_si(i, j), for_res.entry_si(j, i));
            assert_close_f64(
                for_res.entry_si(i, j),
                hd.entry_si(i, j),
                1e-13,
                &format!("pendulum FoR H[{i}][{j}]"),
            );
        }
    }

    let dir: PendulumState = PendulumState {
        mass: 0.3 * kilogram,
        length: -0.15 * meter,
        angle: 5.0 * degree,
    };
    let hvp_res =
        hvp::<PendulumState, Energy>(|_tape, [m, l, th]| m * g * l * (1.0 - th.cos()), state, dir)
            .unwrap();
    let dir_coords = dir.into_coordinates();

    for i in 0..3 {
        let mut expected_hv = 0.0_f64;

        for (j, &dj) in dir_coords.iter().enumerate() {
            expected_hv += hd.entry_si(i, j) * dj;
        }

        assert_close_f64(
            hvp_res.gradient_si[i],
            hd.gradient_si[i],
            1e-13,
            &format!("pendulum HVP grad[{i}]"),
        );
        assert_close_f64(
            hvp_res.product_si[i],
            expected_hv,
            1e-13,
            &format!("pendulum HVP[{i}]"),
        );
    }

    assert_close_f64(
        hvp_res.directional_derivative(dir).in_unit(joule),
        hd.directional_derivative(dir).in_unit(joule),
        1e-13,
        "pendulum HVP directional_derivative",
    );
    assert_close_f64(
        hvp_res.curvature(dir).in_unit(joule),
        hd.quadratic_form(dir, dir).in_unit(joule),
        1e-13,
        "pendulum HVP curvature",
    );

    // 2. RLC impedance squared: 4 evals vs 10 evals.
    let rlc_state: RlcState = RlcState {
        resistance: 50.0 * ohm,
        inductance: 10.0 * millihenry,
        capacitance: 2.0 * microfarad,
        omega: 5000.0 * radian / second,
    };
    let rlc_hd: TypedHessian<RlcState, f64> = hessian(
        |[r, l, c, w]: [HyperDual<f64>; 4]| {
            let reactance = w * l - (w * c).recip();
            r.square() + reactance.square()
        },
        rlc_state,
    )
    .unwrap();
    let rlc_for: TypedHessian<RlcState, f64> = hessian_forward_over_reverse(
        |_tape, [r, l, c, w]: [DualRevVar<'_, f64>; 4]| {
            let reactance = w * l - (w * c).recip();
            r.square() + reactance.square()
        },
        rlc_state,
    )
    .unwrap();

    assert_eq!(rlc_for.evaluations, 4);

    for i in 0..4 {
        assert_close_f64(
            rlc_for.gradient_si[i],
            rlc_hd.gradient_si[i],
            1e-13,
            &format!("rlc FoR grad[{i}]"),
        );

        for j in 0..4 {
            assert_close_f64(
                rlc_for.entry_si(i, j),
                rlc_hd.entry_si(i, j),
                1e-13,
                &format!("rlc FoR H[{i}][{j}]"),
            );
        }
    }

    // 3. Comprehensive elementary function parity on DualRevVar vs HyperDual.
    let p = [0.55_f64, 1.45, 0.35, 1.85];
    let elem_hd = hessian_dynamic(
        |x: &[HyperDual<f64>]| {
            let (s0, c0) = x[0].sin_cos();
            let (sh2, ch2) = x[2].sinh_cosh();
            s0 * x[1].exp()
                + c0 * x[1].ln()
                + x[0].tan() * x[2].tanh()
                + x[0].asin() * x[2].acos()
                + x[1].atan() * x[0].atan2(x[1])
                + sh2.mul_add(ch2, x[3].acosh())
                + x[0].asinh() * x[2].atanh()
                + x[1].sqrt() * x[3].cbrt()
                + x[1].powi(3)
                + x[3].powf_real(1.7)
                + x[1].powf(x[2])
                + x[0].hypot(x[1])
                + x[0].exp2()
                + x[2].exp_m1()
                + x[2].ln_1p()
                + x[1].log2()
                + x[3].log10()
                + x[3].log(3.0)
                + (-x[0]).abs()
        },
        &p,
    )
    .unwrap();
    let elem_for = hessian_forward_over_reverse_dynamic(
        |x: &[DualRevVar<'_, f64>]| {
            let (s0, c0) = x[0].sin_cos();
            let (sh2, ch2) = x[2].sinh_cosh();
            s0 * x[1].exp()
                + c0 * x[1].ln()
                + x[0].tan() * x[2].tanh()
                + x[0].asin() * x[2].acos()
                + x[1].atan() * x[0].atan2(x[1])
                + sh2.mul_add(ch2, x[3].acosh())
                + x[0].asinh() * x[2].atanh()
                + x[1].sqrt() * x[3].cbrt()
                + x[1].powi(3)
                + x[3].powf(1.7)
                + x[1].pow_var(x[2])
                + x[0].hypot(x[1])
                + x[0].exp2()
                + x[2].exp_m1()
                + x[2].ln_1p()
                + x[1].log2()
                + x[3].log10()
                + x[3].log(3.0)
                + (-x[0]).abs()
        },
        &p,
    )
    .unwrap();

    assert_eq!(elem_for.evaluations, 4);
    assert_close_f64(elem_for.value, elem_hd.value, 1e-14, "elem FoR value");

    for i in 0..4 {
        assert_close_f64(
            elem_for.gradient[i],
            elem_hd.gradient[i],
            1e-13,
            &format!("elem FoR grad[{i}]"),
        );

        for j in 0..4 {
            assert_eq!(elem_for.entry(i, j), elem_for.entry(j, i));
            assert_close_f64(
                elem_for.entry(i, j),
                elem_hd.entry(i, j),
                1e-13,
                &format!("elem FoR H[{i}][{j}]"),
            );
        }
    }

    // 4. erf / erfc second derivatives on DualRevVar against closed-form analytic derivatives.
    let x_erf = 0.7_f64;
    let h_erf = hessian_forward_over_reverse_dynamic(
        |x: &[DualRevVar<'_, f64>]| x[0].erf() + 2.0 * x[1].erfc(),
        &[x_erf, -0.4],
    )
    .unwrap();
    let c = core::f64::consts::FRAC_2_SQRT_PI;
    let e0 = (-x_erf * x_erf).exp();
    let e1 = (-0.16_f64).exp();

    assert_close_f64(h_erf.gradient[0], c * e0, 1e-13, "erf d1");
    assert_close_f64(h_erf.entry(0, 0), -2.0 * x_erf * c * e0, 1e-13, "erf d2");
    assert_close_f64(h_erf.gradient[1], -2.0 * c * e1, 1e-13, "erfc d1");
    assert_close_f64(h_erf.entry(1, 1), 4.0 * (-0.4) * c * e1, 1e-13, "erfc d2");

    // 5. f32 precision FoR Hessian matches f32 HyperDual.
    let p32 = [0.6_f32, 1.3, -0.4];
    let hd32 = hessian_dynamic(
        |x: &[HyperDual<f32>]| (x[0] * x[1]).exp() + x[2].sin() / (1.0_f32 + x[0].square()),
        &p32,
    )
    .unwrap();
    let for32 = hessian_forward_over_reverse_dynamic(
        |x: &[DualRevVar<'_, f32>]| (x[0] * x[1]).exp() + x[2].sin() / (1.0_f32 + x[0].square()),
        &p32,
    )
    .unwrap();

    assert_eq!(for32.evaluations, 3);

    for i in 0..3 {
        assert_close_f32(for32.gradient[i], hd32.gradient[i], 1e-5, "f32 FoR grad");

        for j in 0..3 {
            assert_close_f32(for32.entry(i, j), hd32.entry(i, j), 1e-5, "f32 FoR H");
        }
    }
}

#[test]
fn forward_over_reverse_20d_and_100d_hessian_parity_under_1e13() {
    // ── 20-variable dense coupled nonlinear benchmark ─────────────────────────
    const N20: usize = 20;
    const N100: usize = 100;
    let x20: Vec<f64> = (0..N20)
        .map(|i| 0.25 + 0.04 * (i as f64) * if i % 2 == 0 { 1.0 } else { -0.7 })
        .collect();

    let hd20 = hessian_dynamic(
        |x: &[HyperDual<f64>]| {
            let mut sum = HyperDual::ZERO;
            let mut mean = HyperDual::ZERO;

            for i in 0..x.len() {
                let next = x[(i + 1) % x.len()];
                let skip = x[(i + 5) % x.len()];
                sum += (0.2 * x[i] * next).exp()
                    + x[i].sin() * (skip.square()).ln_1p()
                    + (1.0 - x[i]).square() / (2.0 + next.square());
                mean += x[i];
            }

            let scaled_mean = mean / (x.len() as f64);
            sum + 0.5 * scaled_mean.powi(3)
        },
        &x20,
    )
    .unwrap();

    let for20 = hessian_forward_over_reverse_dynamic(
        |x: &[DualRevVar<'_, f64>]| {
            let mut sum = x[0].tape().constant(0.0);
            let mut mean = x[0].tape().constant(0.0);

            for i in 0..x.len() {
                let next = x[(i + 1) % x.len()];
                let skip = x[(i + 5) % x.len()];
                sum += (0.2 * x[i] * next).exp()
                    + x[i].sin() * (skip.square()).ln_1p()
                    + (1.0 - x[i]).square() / (2.0 + next.square());
                mean += x[i];
            }

            let scaled_mean = mean / (x.len() as f64);
            sum + 0.5 * scaled_mean.powi(3)
        },
        &x20,
    )
    .unwrap();

    assert_eq!(hd20.evaluations, N20 * (N20 + 1) / 2);
    assert_eq!(for20.evaluations, N20);
    assert_close_f64(for20.value, hd20.value, 1e-14, "20D value");

    for i in 0..N20 {
        assert_close_f64(
            for20.gradient[i],
            hd20.gradient[i],
            1e-13,
            &format!("20D grad[{i}]"),
        );

        for j in 0..N20 {
            assert_eq!(for20.entry(i, j), for20.entry(j, i));
            assert_close_f64(
                for20.entry(i, j),
                hd20.entry(i, j),
                1e-13,
                &format!("20D H[{i}][{j}]"),
            );
        }
    }

    // ── 100-variable dense coupled nonlinear benchmark ────────────────────────
    // 100 evaluations for FoR vs 5050 for HyperDual (50.5x fewer evals).
    let x100: Vec<f64> = (0..N100)
        .map(|i| 0.15 + 0.008 * ((i as f64) - 50.0))
        .collect();
    let v100: Vec<f64> = (0..N100)
        .map(|i| if i % 3 == 0 { 0.5 } else { -0.25 } + 0.003 * (i as f64))
        .collect();

    let for100 = hessian_forward_over_reverse_dynamic(
        |x: &[DualRevVar<'_, f64>]| {
            let mut sum = x[0].tape().constant(0.0);
            let mut mean = x[0].tape().constant(0.0);

            for i in 0..x.len() {
                let next = x[(i + 1) % x.len()];
                let far = x[(i + 13) % x.len()];
                sum += (0.15 * x[i] * next).exp()
                    + x[i].cos() * (far.square()).ln_1p()
                    + (1.0 - x[i]).square() / (2.5 + next.square());
                mean += x[i];
            }

            let scaled_mean = mean / (x.len() as f64);
            sum + 2.0 * scaled_mean.powi(3)
        },
        &x100,
    )
    .unwrap();

    assert_eq!(for100.evaluations, N100);
    assert_eq!(for100.dim(), N100);

    // Verify full 100x100 Hessian parity (< 1e-13 relative error) against HyperDual
    // across all diagonal entries plus a dense cross-section of off-diagonal entries
    // (including nearest-neighbor, stride-13, and mean-field dense couplings).
    let eval_100_hd = |x: &[HyperDual<f64>]| {
        let mut sum = HyperDual::ZERO;
        let mut mean = HyperDual::ZERO;

        for i in 0..x.len() {
            let next = x[(i + 1) % x.len()];
            let far = x[(i + 13) % x.len()];
            sum += (0.15 * x[i] * next).exp()
                + x[i].cos() * (far.square()).ln_1p()
                + (1.0 - x[i]).square() / (2.5 + next.square());
            mean += x[i];
        }

        let scaled_mean = mean / (x.len() as f64);
        sum + 2.0 * scaled_mean.powi(3)
    };

    let mut seeds: Vec<HyperDual<f64>> = x100.iter().copied().map(HyperDual::constant).collect();

    for i in 0..N100 {
        seeds[i] = HyperDual::variable(x100[i]);
        let diag = eval_100_hd(&seeds);
        seeds[i] = HyperDual::constant(x100[i]);

        assert_close_f64(
            for100.gradient[i],
            diag.eps1,
            1e-13,
            &format!("100D grad[{i}]"),
        );
        assert_close_f64(
            for100.entry(i, i),
            diag.eps12,
            1e-13,
            &format!("100D H[{i}][{i}]"),
        );

        for offset in [1_usize, 13, 37] {
            let j = (i + offset) % N100;
            seeds[i] = HyperDual::partial1(x100[i]);
            seeds[j] = HyperDual::partial2(x100[j]);
            let mixed = eval_100_hd(&seeds);
            seeds[i] = HyperDual::constant(x100[i]);
            seeds[j] = HyperDual::constant(x100[j]);

            assert_eq!(for100.entry(i, j), for100.entry(j, i));
            assert_close_f64(
                for100.entry(i, j),
                mixed.eps12,
                1e-13,
                &format!("100D H[{i}][{j}]"),
            );
        }
    }

    // Also verify single-pass 100D HVP against the full 100x100 Hessian * v100.
    let hvp100 = hvp_dynamic(
        |x: &[DualRevVar<'_, f64>]| {
            let mut sum = x[0].tape().constant(0.0);
            let mut mean = x[0].tape().constant(0.0);

            for i in 0..x.len() {
                let next = x[(i + 1) % x.len()];
                let far = x[(i + 13) % x.len()];
                sum += (0.15 * x[i] * next).exp()
                    + x[i].cos() * (far.square()).ln_1p()
                    + (1.0 - x[i]).square() / (2.5 + next.square());
                mean += x[i];
            }

            let scaled_mean = mean / (x.len() as f64);
            sum + 2.0 * scaled_mean.powi(3)
        },
        &x100,
        &v100,
    )
    .unwrap();

    assert_eq!(hvp100.dim(), N100);
    assert_close_f64(hvp100.value, for100.value, 1e-14, "100D HVP value");

    for i in 0..N100 {
        let mut expected_hv = 0.0_f64;

        for (j, &vj) in v100.iter().enumerate() {
            expected_hv += for100.entry(i, j) * vj;
        }

        assert_close_f64(
            hvp100.gradient[i],
            for100.gradient[i],
            1e-13,
            &format!("100D HVP grad[{i}]"),
        );
        assert_close_f64(
            hvp100.product[i],
            expected_hv,
            1e-13,
            &format!("100D HVP[{i}]"),
        );
    }
}

#[test]
fn forward_over_reverse_error_paths_and_checked_traits() {
    // EmptySpace & length mismatch.
    assert_eq!(
        hessian_forward_over_reverse::<EmptySpace, f64>(|tape, _| tape.constant(1.0), EmptySpace),
        Err(DifferentiationError::EmptySpace)
    );
    assert_eq!(
        hessian_forward_over_reverse_dynamic::<f64>(|x| x[0], &[]),
        Err(DifferentiationError::EmptySpace)
    );
    assert_eq!(
        hvp::<EmptySpace, f64>(|tape, _| tape.constant(1.0), EmptySpace, EmptySpace),
        Err(DifferentiationError::EmptySpace)
    );
    assert_eq!(
        hvp_dynamic::<f64>(|x| x[0], &[], &[]),
        Err(DifferentiationError::EmptySpace)
    );
    assert_eq!(
        hvp_dynamic::<f64>(|x| x[0], &[1.0, 2.0], &[1.0]),
        Err(DifferentiationError::InvalidStep)
    );

    // Non-finite inputs, directions, outputs, and derivatives.
    assert_eq!(
        hessian_forward_over_reverse_dynamic(|x: &[DualRevVar<'_, f64>]| x[0].ln(), &[-1.0]),
        Err(DifferentiationError::NonFinite)
    );
    assert_eq!(
        hessian_forward_over_reverse_dynamic(|x: &[DualRevVar<'_, f64>]| x[0].sqrt(), &[0.0]),
        Err(DifferentiationError::NonFinite)
    );
    assert_eq!(
        hvp_dynamic(|x: &[DualRevVar<'_, f64>]| x[0] * x[0], &[1.0], &[f64::NAN]),
        Err(DifferentiationError::NonFinite)
    );

    // InconsistentModel across passes.
    let calls = Cell::new(0usize);
    assert_eq!(
        hessian_forward_over_reverse_dynamic(
            |x: &[DualRevVar<'_, f64>]| {
                let n = calls.get();
                calls.set(n + 1);
                x[0] * x[1] + (n as f64)
            },
            &[2.0, 3.0]
        ),
        Err(DifferentiationError::InconsistentModel)
    );

    // Fallible callbacks & CheckedBranch / SquareRoot / RealFunctions on DualRevVar.
    let ok_state: KineticState = KineticState {
        mass: 2.0 * kilogram,
        velocity: 3.0 * meter / second,
    };

    assert_eq!(
        try_hessian_forward_over_reverse::<KineticState, Energy, DifferentiationError>(
            |_tape, [m, _v]| (-m).try_sqrt(),
            ok_state,
        ),
        Err(LinearizationError::Model(
            DifferentiationError::OutsideDomain
        ))
    );
    assert_eq!(
        try_hessian_forward_over_reverse_dynamic::<f64, DifferentiationError>(
            |x| x[0].try_ln(),
            &[-2.0],
        ),
        Err(LinearizationError::Model(
            DifferentiationError::OutsideDomain
        ))
    );
    assert_eq!(
        try_hvp::<KineticState, Energy, &str>(|_tape, _| Err("hvp_typed_err"), ok_state, ok_state),
        Err(LinearizationError::Model("hvp_typed_err"))
    );
    assert_eq!(
        try_hvp_dynamic::<f64, DifferentiationError>(|x| x[0].try_abs(), &[0.0], &[1.0],),
        Err(LinearizationError::Model(
            DifferentiationError::Nondifferentiable
        ))
    );
}
