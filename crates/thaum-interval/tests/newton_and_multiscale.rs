//! Integration tests for newton and multiscale.

use thaum::Number;
use thaum::f32 as q32;
use thaum::f64 as q64;
use thaum_interval::{
    Enclosure, EnclosureError, IntervalNewtonOptions, RootCertification, interval_newton,
    interval_newton_all,
};

fn sample_points_f64(lo: f64, hi: f64, count: usize) -> Vec<f64> {
    let mut pts = Vec::with_capacity(count + 2);
    pts.push(lo);

    if lo < hi && lo.is_finite() && hi.is_finite() {
        for i in 1..=count {
            let t = (i as f64) / ((count + 1) as f64);
            let x = lo * (1.0 - t) + hi * t;

            if x >= lo && x <= hi {
                pts.push(x);
            }
        }
    }

    pts.push(hi);
    pts
}

fn sample_points_f32(lo: f32, hi: f32, count: usize) -> Vec<f32> {
    let mut pts = Vec::with_capacity(count + 2);
    pts.push(lo);

    if lo < hi && lo.is_finite() && hi.is_finite() {
        for i in 1..=count {
            let t = (i as f64) / ((count + 1) as f64);
            let x = (f64::from(lo) * (1.0 - t) + f64::from(hi) * t) as f32;

            if x >= lo && x <= hi {
                pts.push(x);
            }
        }
    }

    pts.push(hi);
    pts
}

#[test]
fn bisect_and_contains_zero_helpers() {
    let enc = Enclosure::from_bounds(-2.0_f64, 4.0_f64).unwrap();
    let (lo_half, hi_half) = enc.bisect().unwrap();

    assert_eq!(lo_half, Enclosure::from_bounds(-2.0, 1.0).unwrap());
    assert_eq!(hi_half, Enclosure::from_bounds(1.0, 4.0).unwrap());
    assert_eq!(lo_half.hull(hi_half), enc);

    let len = Enclosure::from_bounds(0.0 * q64::meter, 10.0 * q64::meter).unwrap();
    let (l1, l2) = len.bisect().unwrap();

    assert_eq!(
        l1,
        Enclosure::from_bounds(0.0 * q64::meter, 5.0 * q64::meter).unwrap()
    );
    assert_eq!(
        l2,
        Enclosure::from_bounds(5.0 * q64::meter, 10.0 * q64::meter).unwrap()
    );

    let f32_enc = Enclosure::from_bounds(-3.0_f32, 5.0_f32).unwrap();
    let (f1, f2) = f32_enc.bisect().unwrap();

    assert_eq!(f1, Enclosure::from_bounds(-3.0_f32, 1.0_f32).unwrap());
    assert_eq!(f2, Enclosure::from_bounds(1.0_f32, 5.0_f32).unwrap());

    assert!(Enclosure::<f64>::empty().bisect().is_none());
    assert!(Enclosure::<f64>::entire().bisect().is_none());
    assert!(
        Enclosure::from_bounds(f64::NEG_INFINITY, 1.0)
            .unwrap()
            .bisect()
            .is_none()
    );
    assert!(
        Enclosure::from_bounds(1.0, f64::INFINITY)
            .unwrap()
            .bisect()
            .is_none()
    );

    assert!(enc.contains_zero());
    assert!(
        Enclosure::from_bounds(0.0_f64, 2.0_f64)
            .unwrap()
            .contains_zero()
    );
    assert!(
        Enclosure::from_bounds(-2.0_f64, 0.0_f64)
            .unwrap()
            .contains_zero()
    );
    assert!(
        !Enclosure::from_bounds(1e-300_f64, 1.0_f64)
            .unwrap()
            .contains_zero()
    );
    assert!(
        !Enclosure::from_bounds(-1.0_f64, -1e-300_f64)
            .unwrap()
            .contains_zero()
    );
    assert!(!Enclosure::<f64>::empty().contains_zero());
    assert!(Enclosure::<f64>::entire().contains_zero());

    assert!(
        Enclosure::from_bounds(-1.0 * q64::volt, 2.0 * q64::volt)
            .unwrap()
            .contains_zero()
    );
    assert!(
        !Enclosure::from_bounds(0.1 * q32::meter, 2.0 * q32::meter)
            .unwrap()
            .contains_zero()
    );
}

#[test]
fn exp_m1_and_ln_1p_containment_tightness_and_domain_errors() {
    let exp_ranges_f64 = [
        (-100.0, -50.0),
        (-2.5, 2.5),
        (-0.5, 0.5),
        (-1e-12, 1e-12),
        (1e-12, 1e-12),
        (-1e-15, -1e-15),
        (0.0, 0.0),
        (0.5, 4.0),
    ];

    for (lo, hi) in exp_ranges_f64 {
        let enc = Enclosure::<f64>::from_bounds(lo, hi).unwrap();
        let out = enc.exp_m1();

        for x in sample_points_f64(lo, hi, 31) {
            assert!(
                out.contains(x.exp_m1()),
                "exp_m1([{lo}, {hi}]) missed exp_m1({x}) = {}",
                x.exp_m1()
            );
        }

        let num_out = Enclosure::from_bounds(Number::from(lo), Number::from(hi))
            .unwrap()
            .exp_m1();
        assert_eq!(num_out.into_inner(), out.into_inner());

        let ratio_out = Enclosure::from_bounds(lo * q64::one, hi * q64::one)
            .unwrap()
            .exp_m1();
        assert_eq!(ratio_out.into_inner(), out.into_inner());
    }

    // Tightness near zero: no catastrophic cancellation.
    let tiny_pos = Enclosure::point(1e-12_f64).unwrap().exp_m1();
    let tiny_neg = Enclosure::point(-1e-12_f64).unwrap().exp_m1();

    assert!(tiny_pos.contains(1e-12_f64.exp_m1()));
    assert!(tiny_pos.width().unwrap() < 1e-26);
    assert!(tiny_neg.contains((-1e-12_f64).exp_m1()));
    assert!(tiny_neg.width().unwrap() < 1e-26);

    assert!(Enclosure::<f64>::empty().exp_m1().is_empty());
    let entire_exp_m1 = Enclosure::<f64>::entire().exp_m1();
    assert_eq!(entire_exp_m1.bounds(), Some((-1.0, f64::INFINITY)));

    let exp_ranges_f32 = [(-20.0_f32, -1.0_f32), (-1e-6_f32, 1e-6_f32), (0.0, 3.0)];

    for (lo, hi) in exp_ranges_f32 {
        let enc = Enclosure::from_bounds(lo, hi).unwrap();
        let out = enc.exp_m1();

        for x in sample_points_f32(lo, hi, 25) {
            assert!(
                out.contains(x.exp_m1()),
                "f32 exp_m1([{lo}, {hi}]) missed exp_m1({x})"
            );
        }
    }

    let tiny_f32 = Enclosure::point(1e-6_f32).unwrap().exp_m1();
    assert!(tiny_f32.contains(1e-6_f32.exp_m1()));
    assert!(tiny_f32.width().unwrap() < 1e-11_f32);

    // ln_1p containment across (-1, +inf).
    let ln_ranges_f64 = [
        (-0.99, -0.5),
        (-0.49, 0.49),
        (-1e-12, 1e-12),
        (1e-12, 1e-12),
        (-1e-15, -1e-15),
        (0.0, 0.0),
        (1.0, 1e10),
        (1e305, f64::MAX),
    ];

    for (lo, hi) in ln_ranges_f64 {
        let enc = Enclosure::from_bounds(lo, hi).unwrap();
        let out = enc.ln_1p().unwrap();

        for x in sample_points_f64(lo, hi, 31) {
            assert!(
                out.contains(x.ln_1p()),
                "ln_1p([{lo}, {hi}]) missed ln_1p({x}) = {}",
                x.ln_1p()
            );
        }

        let num_out = Enclosure::from_bounds(Number::from(lo), Number::from(hi))
            .unwrap()
            .ln_1p()
            .unwrap();
        assert_eq!(num_out.into_inner(), out.into_inner());

        let ratio_out = Enclosure::from_bounds(lo * q64::one, hi * q64::one)
            .unwrap()
            .ln_1p()
            .unwrap();
        assert_eq!(ratio_out.into_inner(), out.into_inner());
    }

    // Tightness of ln_1p near zero: no catastrophic cancellation.
    let ln_tiny_pos = Enclosure::point(1e-12_f64).unwrap().ln_1p().unwrap();
    let ln_tiny_neg = Enclosure::point(-1e-12_f64).unwrap().ln_1p().unwrap();

    assert!(ln_tiny_pos.contains(1e-12_f64.ln_1p()));
    assert!(ln_tiny_pos.width().unwrap() < 1e-26);
    assert!(ln_tiny_neg.contains((-1e-12_f64).ln_1p()));
    assert!(ln_tiny_neg.width().unwrap() < 1e-26);

    assert!(Enclosure::<f64>::empty().ln_1p().unwrap().is_empty());

    let ln_f32 = Enclosure::from_bounds(-0.5_f32, 2.0_f32)
        .unwrap()
        .ln_1p()
        .unwrap();
    for x in sample_points_f32(-0.5_f32, 2.0_f32, 25) {
        assert!(ln_f32.contains(x.ln_1p()));
    }

    let ln_tiny_f32 = Enclosure::point(1e-6_f32).unwrap().ln_1p().unwrap();
    assert!(ln_tiny_f32.contains(1e-6_f32.ln_1p()));
    assert!(ln_tiny_f32.width().unwrap() < 1e-11_f32);

    // Domain errors for ln_1p.
    assert_eq!(
        Enclosure::from_bounds(-1.5_f64, 0.5_f64).unwrap().ln_1p(),
        Err(EnclosureError::OutsideDomain)
    );
    assert_eq!(
        Enclosure::point(-1.0_f64).unwrap().ln_1p(),
        Err(EnclosureError::OutsideDomain)
    );
    assert_eq!(
        Enclosure::from_bounds(-1.5_f32, 0.0_f32).unwrap().ln_1p(),
        Err(EnclosureError::OutsideDomain)
    );
}

#[test]
fn cbrt_and_inverse_hyperbolic_enclosures_and_domain_errors() {
    // cbrt exact points and wide intervals.
    assert_eq!(
        Enclosure::point(-8.0_f64).unwrap().cbrt().bounds(),
        Some((-2.0, -2.0))
    );
    assert_eq!(
        Enclosure::point(27.0_f64).unwrap().cbrt().bounds(),
        Some((3.0, 3.0))
    );
    assert_eq!(
        Enclosure::point(0.0_f64).unwrap().cbrt().bounds(),
        Some((0.0, 0.0))
    );
    assert!(Enclosure::<f64>::empty().cbrt().is_empty());
    assert_eq!(
        Enclosure::<f64>::entire().cbrt().bounds(),
        Some((f64::NEG_INFINITY, f64::INFINITY))
    );

    for (lo, hi) in [(-100.0_f64, 64.0), (-1e-20, 1e-20), (1e200, f64::MAX)] {
        let out = Enclosure::from_bounds(lo, hi).unwrap().cbrt();

        for x in sample_points_f64(lo, hi, 31) {
            assert!(
                out.contains(x.cbrt()),
                "cbrt([{lo}, {hi}]) missed cbrt({x}) = {}",
                x.cbrt()
            );
        }
    }

    let cbrt_f32 = Enclosure::from_bounds(-27.0_f32, 8.0_f32).unwrap().cbrt();
    for x in sample_points_f32(-27.0_f32, 8.0_f32, 25) {
        assert!(cbrt_f32.contains(x.cbrt()));
    }

    // asinh across R including near zero and extreme magnitudes.
    assert_eq!(
        Enclosure::point(0.0_f64).unwrap().asinh().bounds(),
        Some((0.0, 0.0))
    );
    assert!(Enclosure::<f64>::empty().asinh().is_empty());
    assert_eq!(
        Enclosure::<f64>::entire().asinh().bounds(),
        Some((f64::NEG_INFINITY, f64::INFINITY))
    );

    for (lo, hi) in [
        (-10.0_f64, 10.0),
        (-1e-12, 1e-12),
        (1e20, 1e100),
        (-f64::MAX, f64::MAX),
    ] {
        let out = Enclosure::from_bounds(lo, hi).unwrap().asinh();

        for x in sample_points_f64(lo, hi, 31) {
            assert!(
                out.contains(x.asinh()),
                "asinh([{lo}, {hi}]) missed asinh({x}) = {}",
                x.asinh()
            );
        }
    }

    let asinh_f32 = Enclosure::from_bounds(-5.0_f32, 5.0_f32).unwrap().asinh();
    for x in sample_points_f32(-5.0_f32, 5.0_f32, 25) {
        assert!(asinh_f32.contains(x.asinh()));
    }

    // acosh on [1, +inf).
    assert_eq!(
        Enclosure::point(1.0_f64).unwrap().acosh().unwrap().bounds(),
        Some((0.0, 0.0))
    );
    assert!(Enclosure::<f64>::empty().acosh().unwrap().is_empty());

    for (lo, hi) in [(1.0_f64, 10.0), (1.0 + 1e-12, 2.0), (1e20, f64::MAX)] {
        let out = Enclosure::from_bounds(lo, hi).unwrap().acosh().unwrap();

        for x in sample_points_f64(lo, hi, 31) {
            assert!(
                out.contains(x.acosh()),
                "acosh([{lo}, {hi}]) missed acosh({x}) = {}",
                x.acosh()
            );
        }
    }

    let acosh_f32 = Enclosure::from_bounds(1.0_f32, 20.0_f32)
        .unwrap()
        .acosh()
        .unwrap();
    for x in sample_points_f32(1.0_f32, 20.0_f32, 25) {
        assert!(acosh_f32.contains(x.acosh()));
    }

    assert_eq!(
        Enclosure::from_bounds(0.5_f64, 2.0_f64).unwrap().acosh(),
        Err(EnclosureError::OutsideDomain)
    );
    assert_eq!(
        Enclosure::point(0.5_f32).unwrap().acosh(),
        Err(EnclosureError::OutsideDomain)
    );

    // atanh on (-1, 1).
    assert_eq!(
        Enclosure::point(0.0_f64).unwrap().atanh().unwrap().bounds(),
        Some((0.0, 0.0))
    );
    assert!(Enclosure::<f64>::empty().atanh().unwrap().is_empty());

    for (lo, hi) in [(-0.99_f64, 0.99), (-1e-12, 1e-12), (0.5, 0.999999)] {
        let out = Enclosure::from_bounds(lo, hi).unwrap().atanh().unwrap();

        for x in sample_points_f64(lo, hi, 31) {
            assert!(
                out.contains(x.atanh()),
                "atanh([{lo}, {hi}]) missed atanh({x}) = {}",
                x.atanh()
            );
        }
    }

    let atanh_f32 = Enclosure::from_bounds(-0.9_f32, 0.9_f32)
        .unwrap()
        .atanh()
        .unwrap();
    for x in sample_points_f32(-0.9_f32, 0.9_f32, 25) {
        assert!(atanh_f32.contains(x.atanh()));
    }

    assert_eq!(
        Enclosure::from_bounds(-0.5_f64, 1.2_f64).unwrap().atanh(),
        Err(EnclosureError::OutsideDomain)
    );
    assert_eq!(
        Enclosure::point(1.0_f64).unwrap().atanh(),
        Err(EnclosureError::OutsideDomain)
    );
    assert_eq!(
        Enclosure::point(-1.0_f32).unwrap().atanh(),
        Err(EnclosureError::OutsideDomain)
    );

    // Check Ratio and Number wrappers on f32 and f64.
    let num_asinh = Enclosure::point(Number::from(2.0_f32)).unwrap().asinh();
    assert!(num_asinh.contains(Number::from(2.0_f32.asinh())));

    let ratio_cbrt = Enclosure::point(27.0_f32 * q32::one).unwrap().cbrt();
    assert!(ratio_cbrt.contains(3.0_f32 * q32::one));
}

#[test]
fn interval_newton_shockley_diode_resistor_circuit() {
    use q64::*;

    let i_s = Enclosure::point(1e-12 * ampere).unwrap();
    let v_t = Enclosure::point(0.02585 * volt).unwrap();
    let r = Enclosure::point(1_000.0 * ohm).unwrap();
    let i_src = Enclosure::point(0.01 * ampere).unwrap();
    let g_s = i_s.checked_div(v_t).unwrap();
    let g_r = r.recip().unwrap();

    let f = |v: Enclosure<Voltage>| -> Result<Enclosure<Current>, EnclosureError> {
        let ratio = v.checked_div(v_t)?;

        Ok(i_s * ratio.exp_m1() + v.checked_div(r)? - i_src)
    };

    let df = |v: Enclosure<Voltage>| -> Result<Enclosure<ElectricalConductance>, EnclosureError> {
        let ratio = v.checked_div(v_t)?;

        Ok(g_s * ratio.exp() + g_r)
    };

    let initial = Enclosure::from_bounds(0.0 * volt, 1.0 * volt).unwrap();
    let result = interval_newton(f, df, initial, IntervalNewtonOptions::default()).unwrap();

    assert_eq!(result.certification, RootCertification::Unique);
    assert!(result.iterations > 0);
    assert!(
        result.enclosure.width().unwrap() < 1e-13 * volt,
        "expected width < 1e-13 V, got {:?}",
        result.enclosure.width()
    );

    // Independent scalar Newton reference for exact diode voltage.
    let mut v_ref = 0.6_f64;

    for _ in 0..30 {
        let ratio = v_ref / 0.02585;
        let residual = 1e-12 * ratio.exp_m1() + v_ref / 1_000.0 - 0.01;
        let slope = (1e-12 / 0.02585) * ratio.exp() + 1e-3;
        v_ref -= residual / slope;
    }

    assert!(
        result.enclosure.contains(v_ref * volt),
        "diode voltage {v_ref} V not inside {:?}",
        result.enclosure
    );
    assert!(f(result.enclosure).unwrap().contains_zero());
}

#[test]
fn interval_newton_all_multi_root_mechanical_and_polynomial_equations() {
    use q64::*;

    // Trigonometric mechanical equilibrium on [-4 m, 4 m]:
    //   F(x) = F_0 * sin(x / L_0) - 0.5 * k * x = 0
    // with F_0 = 2 N, L_0 = 1 m, k = 1 N/m -> 3 simple roots in [-4 m, 4 m].
    let f0 = Enclosure::point(2.0 * newton).unwrap();
    let l0 = Enclosure::point(1.0 * meter).unwrap();
    let half_k = Enclosure::point(0.5 * newton / meter).unwrap();
    let k0 = f0.checked_div(l0).unwrap();

    let f_mech = |x: Enclosure<Length>| -> Result<Enclosure<Force>, EnclosureError> {
        let phase = x.checked_div(l0)?;

        Ok(f0 * phase.sin() - half_k * x)
    };

    let df_mech = |x: Enclosure<Length>| -> Result<Enclosure<Stiffness>, EnclosureError> {
        let phase = x.checked_div(l0)?;

        Ok(k0 * phase.cos() - half_k)
    };

    let domain = Enclosure::from_bounds(-4.0 * meter, 4.0 * meter).unwrap();
    let roots =
        interval_newton_all(f_mech, df_mech, domain, IntervalNewtonOptions::default()).unwrap();

    assert_eq!(roots.len(), 3, "expected 3 roots, found {roots:?}");

    for root in &roots {
        assert_eq!(root.certification, RootCertification::Unique);
        assert!(root.enclosure.width().unwrap() < 1e-12 * meter);
    }

    // Solve positive root 2 sin(x) - 0.5 x = 0 independently via scalar Newton.
    let mut x_pos = 2.5_f64;

    for _ in 0..25 {
        let res = 2.0 * x_pos.sin() - 0.5 * x_pos;
        let der = 2.0 * x_pos.cos() - 0.5;
        x_pos -= res / der;
    }

    assert!(roots[0].enclosure.contains(-x_pos * meter));
    assert!(roots[1].enclosure.contains(0.0 * meter));
    assert!(roots[2].enclosure.contains(x_pos * meter));

    // Cubic polynomial p(x) = (x + 2.5)(x - 0.5)(x - 3.0) = x^3 - x^2 - 7.25 x + 3.75 on [-4, 4].
    let f_poly = |x: Enclosure<f64>| -> Result<Enclosure<f64>, EnclosureError> {
        let x2 = x.square();
        let x3 = x.powi(3)?;

        Ok(x3 - x2 - Enclosure::point(7.25)? * x + Enclosure::point(3.75)?)
    };

    let df_poly = |x: Enclosure<f64>| -> Result<Enclosure<f64>, EnclosureError> {
        let x2 = x.square();

        Ok(Enclosure::point(3.0)? * x2 - Enclosure::point(2.0)? * x - Enclosure::point(7.25)?)
    };

    let poly_roots = interval_newton_all(
        f_poly,
        df_poly,
        Enclosure::from_bounds(-4.0, 4.0).unwrap(),
        IntervalNewtonOptions::default(),
    )
    .unwrap();

    assert_eq!(
        poly_roots.len(),
        3,
        "expected 3 cubic roots, found {poly_roots:?}"
    );

    for (root, expected) in poly_roots.iter().zip([-2.5_f64, 0.5_f64, 3.0_f64]) {
        assert_eq!(root.certification, RootCertification::Unique);
        assert!(root.enclosure.contains(expected));
        assert!(root.enclosure.width().unwrap() < 1e-12);
    }
}

#[test]
fn interval_newton_root_free_double_root_and_validation() {
    // Root-free strictly positive parabola x^2 + 1 on [-5, 5].
    let f_pos = |x: Enclosure<f64>| Ok(x.square() + Enclosure::point(1.0)?);
    let df_pos = |x: Enclosure<f64>| Ok(Enclosure::point(2.0)? * x);

    let domain = Enclosure::from_bounds(-5.0, 5.0).unwrap();
    let single = interval_newton(f_pos, df_pos, domain, IntervalNewtonOptions::default()).unwrap();
    let all = interval_newton_all(f_pos, df_pos, domain, IntervalNewtonOptions::default()).unwrap();

    assert_eq!(single.certification, RootCertification::Empty);
    assert!(single.enclosure.is_empty());
    assert!(all.is_empty());

    // Double root f(x) = (x - 1)^2 on [0, 2.5] and [0, 2.0].
    let f_dbl = |x: Enclosure<f64>| Ok((x - Enclosure::point(1.0)?).square());
    let df_dbl = |x: Enclosure<f64>| Ok(Enclosure::point(2.0)? * (x - Enclosure::point(1.0)?));

    let dbl_single = interval_newton(
        f_dbl,
        df_dbl,
        Enclosure::from_bounds(0.0, 2.5).unwrap(),
        IntervalNewtonOptions::default(),
    )
    .unwrap();

    assert_eq!(dbl_single.certification, RootCertification::Possible);
    assert!(dbl_single.enclosure.contains(1.0));

    let dbl_all = interval_newton_all(
        f_dbl,
        df_dbl,
        Enclosure::from_bounds(0.0, 2.0).unwrap(),
        IntervalNewtonOptions::default(),
    )
    .unwrap();

    assert_eq!(dbl_all.len(), 1);
    assert_eq!(dbl_all[0].certification, RootCertification::Possible);
    assert!(dbl_all[0].enclosure.contains(1.0));

    // Empty and unbounded initial intervals.
    let empty_single = interval_newton(
        f_pos,
        df_pos,
        Enclosure::empty(),
        IntervalNewtonOptions::default(),
    )
    .unwrap();
    assert_eq!(empty_single.certification, RootCertification::Empty);
    assert_eq!(empty_single.iterations, 0);

    assert!(
        interval_newton_all(
            f_pos,
            df_pos,
            Enclosure::empty(),
            IntervalNewtonOptions::default(),
        )
        .unwrap()
        .is_empty()
    );

    assert_eq!(
        interval_newton(
            f_pos,
            df_pos,
            Enclosure::entire(),
            IntervalNewtonOptions::default(),
        ),
        Err(EnclosureError::InfinitePoint)
    );
    assert_eq!(
        interval_newton_all(
            f_pos,
            df_pos,
            Enclosure::entire(),
            IntervalNewtonOptions::default(),
        ),
        Err(EnclosureError::InfinitePoint)
    );

    // Invalid option tolerances.
    let bad_neg = IntervalNewtonOptions {
        abs_tol_si: -1e-12,
        ..IntervalNewtonOptions::default()
    };
    let bad_nan = IntervalNewtonOptions {
        rel_tol: f64::NAN,
        ..IntervalNewtonOptions::default()
    };
    let bad_inf = IntervalNewtonOptions {
        abs_tol_si: f64::INFINITY,
        ..IntervalNewtonOptions::default()
    };

    assert_eq!(
        interval_newton(f_pos, df_pos, domain, bad_neg),
        Err(EnclosureError::OutsideDomain)
    );
    assert_eq!(
        interval_newton(f_pos, df_pos, domain, bad_nan),
        Err(EnclosureError::NaN)
    );
    assert_eq!(
        interval_newton(f_pos, df_pos, domain, bad_inf),
        Err(EnclosureError::InfinitePoint)
    );
}

#[cfg(feature = "linalg")]
#[test]
fn krawczyk_multiscale_rc_mna_18_orders_of_magnitude() {
    use thaum_arrays::{DynamicMatrix, DynamicVector};
    use thaum_interval::krawczyk_solve;

    // 3x3 MNA tableau for an RC circuit with voltage source and current bias:
    //   x = [v_0 (V), v_1 (V), i_R (A)]^T
    //   Row 0 (KVL source):       1 * v_0 + 0 * v_1 + 0 * i_R = V_s    (~1 V)
    //   Row 1 (Resistor branch):  1 * v_0 - 1 * v_1 - R * i_R = 0      (R ~ 1e6 ohm)
    //   Row 2 (Node 1 KCL):       0 * v_0 + (C / dt) * v_1 - 1 * i_R = I_src
    //                                                                  (C ~ 1e-12 F, I_src ~ 1e-6 A)
    // Matrix entries span 1e-12 to 1e6 (18 orders of magnitude at dt = 1 s) and
    // 1e-14 to 1e6 (20 orders of magnitude at dt = 100 s).
    for dt in [1.0_f64, 100.0_f64] {
        let r_lo = 0.995e6_f64;
        let r_hi = 1.005e6_f64;
        let c_lo = 0.995e-12_f64;
        let c_hi = 1.005e-12_f64;
        let v_lo = 0.995_f64;
        let v_hi = 1.005_f64;
        let i_lo = 0.995e-6_f64;
        let i_hi = 1.005e-6_f64;

        let r_enc = Enclosure::from_bounds(r_lo, r_hi).unwrap();
        let g_c = Enclosure::from_bounds(c_lo, c_hi)
            .unwrap()
            .checked_div(Enclosure::point(dt).unwrap())
            .unwrap();
        let v_s = Enclosure::from_bounds(v_lo, v_hi).unwrap();
        let i_src = Enclosure::from_bounds(i_lo, i_hi).unwrap();

        let zero = Enclosure::point(0.0_f64).unwrap();
        let one = Enclosure::point(1.0_f64).unwrap();
        let neg_one = Enclosure::point(-1.0_f64).unwrap();

        let a = DynamicMatrix::from_row_major_vec(
            3,
            3,
            vec![one, zero, zero, one, neg_one, -r_enc, zero, g_c, neg_one],
        )
        .unwrap();

        let b = DynamicVector::from(vec![v_s, zero, i_src]);
        let sol = krawczyk_solve(a.view(), b.view()).unwrap();

        let r_corners = [r_lo, r_hi];
        let c_corners = [c_lo, c_hi];
        let v_corners = [v_lo, v_hi];
        let i_corners = [i_lo, i_hi];

        for mask in 0..16_usize {
            let rv = r_corners[mask & 1];
            let cv = c_corners[(mask >> 1) & 1];
            let vv = v_corners[(mask >> 2) & 1];
            let iv = i_corners[(mask >> 3) & 1];

            let gc = cv / dt;
            let denom = 1.0 + rv * gc;
            let v0 = vv;
            let v1 = (vv + rv * iv) / denom;
            let ir = (vv * gc - iv) / denom;
            let corner = [v0, v1, ir];

            for idx in 0..3 {
                assert!(
                    sol[idx].contains(corner[idx]),
                    "dt={dt} mask={mask} coord={idx}: exact={} outside {:?}",
                    corner[idx],
                    sol[idx]
                );
            }
        }

        // Verify tight relative bounds around nominal solution (v0 ~ 1 V, v1 ~ 2 V, iR ~ -1 uA).
        assert!(sol[0].width().unwrap() < 0.02);
        assert!(sol[1].width().unwrap() < 0.05);
        assert!(sol[2].width().unwrap() < 5e-8);
    }
}

#[cfg(feature = "linalg")]
#[test]
fn krawczyk_multiscale_typed_rc_conductance_18_orders_of_magnitude() {
    use q64::*;
    use thaum_arrays::{DynamicMatrix, DynamicVector};
    use thaum_interval::krawczyk_solve;

    // 3-node Backward-Euler RC network (dt = 1 s) with typed ElectricalConductance / Current:
    //   Node 0: 1 V rail with 1 uOhm Norton source (G_0 ~ 1e6 S, I_0 ~ 1e6 A)
    //   Node 1: coupled via 1 MOhm resistor (G_01 ~ 1e-6 S), 1 MOhm shunt (G_1 ~ 1e-6 S), 1 uA bias
    //   Node 2: coupled via 1 pF capacitor (G_12 = C_12 / dt ~ 1e-12 S), 1 pF shunt (G_2 ~ 1e-12 S)
    // Conductance matrix spans 1e-12 S to 1e6 S (18 orders of magnitude).
    let dt = Enclosure::point(1.0 * second).unwrap();

    let g0_c = [0.995e6, 1.005e6];
    let g01_c = [0.995e-6, 1.005e-6];
    let g1_c = [0.995e-6, 1.005e-6];
    let c12_c = [0.995e-12, 1.005e-12];
    let c2_c = [0.995e-12, 1.005e-12];
    let i0_c = [0.995e6, 1.005e6];
    let i1_c = [0.995e-6, 1.005e-6];

    let g0 = Enclosure::from_bounds(g0_c[0] * siemens, g0_c[1] * siemens).unwrap();
    let g01 = Enclosure::from_bounds(g01_c[0] * siemens, g01_c[1] * siemens).unwrap();
    let g1 = Enclosure::from_bounds(g1_c[0] * siemens, g1_c[1] * siemens).unwrap();
    let g12 = Enclosure::from_bounds(c12_c[0] * farad, c12_c[1] * farad)
        .unwrap()
        .checked_div(dt)
        .unwrap();
    let g2 = Enclosure::from_bounds(c2_c[0] * farad, c2_c[1] * farad)
        .unwrap()
        .checked_div(dt)
        .unwrap();

    let zero_g = Enclosure::point(0.0 * siemens).unwrap();

    let g_mat = DynamicMatrix::from_row_major_vec(
        3,
        3,
        vec![
            g0 + g01,
            -g01,
            zero_g,
            -g01,
            g01 + g1 + g12,
            -g12,
            zero_g,
            -g12,
            g12 + g2,
        ],
    )
    .unwrap();

    let rhs = DynamicVector::from(vec![
        Enclosure::from_bounds(i0_c[0] * ampere, i0_c[1] * ampere).unwrap(),
        Enclosure::from_bounds(i1_c[0] * ampere, i1_c[1] * ampere).unwrap(),
        Enclosure::point(0.0 * ampere).unwrap(),
    ]);

    let v_bounds: DynamicVector<Enclosure<Voltage>> =
        krawczyk_solve(g_mat.view(), rhs.view()).unwrap();

    // Verify all 2^7 = 128 parameter corners lie inside the certified Voltage enclosures.
    for mask in 0..128_usize {
        let g0v = g0_c[mask & 1];
        let g01v = g01_c[(mask >> 1) & 1];
        let g1v = g1_c[(mask >> 2) & 1];
        let g12v = c12_c[(mask >> 3) & 1];
        let g2v = c2_c[(mask >> 4) & 1];
        let i0v = i0_c[(mask >> 5) & 1];
        let i1v = i1_c[(mask >> 6) & 1];

        let g_eq2 = (g12v * g2v) / (g12v + g2v);
        let d1 = g01v + g1v + g_eq2;
        let d0 = g0v + g01v - (g01v * g01v) / d1;
        let v0 = (i0v + (g01v / d1) * i1v) / d0;
        let v1 = (i1v + g01v * v0) / d1;
        let v2 = v1 * (g12v / (g12v + g2v));

        for (node, voltage) in [v0, v1, v2].into_iter().enumerate() {
            assert!(
                v_bounds[node].contains(voltage * volt),
                "mask={mask} node={node}: {voltage} V outside {:?}",
                v_bounds[node]
            );
        }
    }
}
