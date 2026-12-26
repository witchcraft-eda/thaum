//! Integration tests for taylor model.

use thaum::f64::*;
use thaum_interval::{
    Enclosure, EnclosureError, Interval, MultiTaylorDomain, MultiTaylorModel, TypedTaylorModel,
};

#[test]
fn univariate_exact_dependency_cancellation_and_quadratic_tightness() {
    let dom = Enclosure::from_bounds(0.0_f64, 1.0_f64).unwrap();
    let x = TypedTaylorModel::<f64, f64, 5>::variable(dom).unwrap();
    let unit_one = TypedTaylorModel::<f64, f64, 5>::constant(1.0_f64).unwrap();

    let diff = (x - x).enclosure();
    let quad = x * (unit_one - x);
    let quad_enc = quad.enclosure();
    let quad_naive = dom * (Enclosure::point(1.0_f64).unwrap() - dom);

    assert_eq!(diff.width().unwrap(), 0.0);
    assert!(diff.contains(0.0));
    assert_eq!(quad.domain(), Some(dom));

    for k in 0..=128 {
        let xv = (k as f64) / 128.0;
        let exact = xv * (1.0 - xv);
        let exact_enc = Enclosure::point(xv).unwrap()
            * (Enclosure::point(1.0_f64).unwrap() - Enclosure::point(xv).unwrap());
        let at_x = quad.eval_at(xv).unwrap();

        assert!(quad_enc.contains(exact), "missed global x={xv}");
        assert!(at_x.contains(exact), "missed eval_at x={xv}");
        assert!(
            at_x.overlaps(exact_enc),
            "eval_at disjoint from real x(1-x) at x={xv}"
        );
        assert!(at_x.width().unwrap() <= 1e-14);
    }

    for k in 0..=100 {
        let xv = ((k as f64) / 100.0).clamp(0.0, 1.0);
        let exact_enc = Enclosure::point(xv).unwrap()
            * (Enclosure::point(1.0_f64).unwrap() - Enclosure::point(xv).unwrap());
        let at_x = quad.eval_at(xv).unwrap();

        assert!(quad_enc.overlaps(exact_enc), "missed decimal x={xv}");
        assert!(at_x.overlaps(exact_enc), "missed decimal eval_at x={xv}");
        assert!(at_x.width().unwrap() <= 1e-14);
    }

    assert!(quad_enc.contains(0.0));
    assert!(quad_enc.contains(0.25));
    assert!(
        quad_enc.width().unwrap() < 0.26,
        "expected width < 0.26, got {}",
        quad_enc.width().unwrap()
    );
    assert!(quad_naive.width().unwrap() >= 1.0);
    assert!(quad_enc.width().unwrap() * 3.9 < quad_naive.width().unwrap());
}

#[test]
fn typed_univariate_voltage_divider_containment_and_tightness() {
    let r2_dom = Enclosure::from_bounds(950.0 * ohm, 1050.0 * ohm).unwrap();
    let r2 = TypedTaylorModel::<Resistance, Resistance, 6>::variable(r2_dom).unwrap();
    let r1 = TypedTaylorModel::<Resistance, Resistance, 6>::constant(500.0 * ohm).unwrap();
    let v_in = TypedTaylorModel::<Resistance, Voltage, 6>::constant(10.0 * volt).unwrap();

    let v_out: TypedTaylorModel<Resistance, Voltage, 6> = v_in * r2.checked_div(r1 + r2).unwrap();
    let tm_enc = v_out.enclosure();

    let r1_enc = Enclosure::point(500.0 * ohm).unwrap();
    let v_in_enc = Enclosure::point(10.0 * volt).unwrap();
    let naive_enc = v_in_enc * r2_dom.checked_div(r1_enc + r2_dom).unwrap();

    for k in 0..=1000 {
        let r2_val = (950.0 + 100.0 * (k as f64) / 1000.0).clamp(950.0, 1050.0);
        let exact_v = (10.0 * r2_val / (500.0 + r2_val)) * volt;
        let pt_enc = v_out.eval_at(r2_val * ohm).unwrap();

        assert!(
            tm_enc.contains(exact_v),
            "global enclosure missed r2={r2_val}: {exact_v:?} not in {tm_enc:?}"
        );
        assert!(
            pt_enc.contains(exact_v),
            "eval_at missed r2={r2_val}: {exact_v:?} not in {pt_enc:?}"
        );
    }

    let tm_width = tm_enc.width().unwrap().in_unit(volt);
    let naive_width = naive_enc.width().unwrap().in_unit(volt);

    assert!(
        tm_width * 3.0 < naive_width,
        "expected >= 3x tighter enclosure: tm_width={tm_width} V vs naive_width={naive_width} V"
    );
}

#[test]
fn typed_univariate_rc_step_and_damped_cosine() {
    // 1. RC step response: V(t) = V0 * (1 - exp(-t / (R * C))).
    let r_val = 1000.0 * ohm;
    let c_val = 1.0e-6 * farad;
    let tau: Time = r_val * c_val;
    let t_dom = Enclosure::from_bounds(0.0005 * second, 0.0015 * second).unwrap();

    let t = TypedTaylorModel::<Time, Time, 8>::variable(t_dom).unwrap();
    let tau_tm = TypedTaylorModel::<Time, Time, 8>::constant(tau).unwrap();
    let v0_rc = TypedTaylorModel::<Time, Voltage, 8>::constant(5.0 * volt).unwrap();
    let unit_one =
        TypedTaylorModel::<Time, thaum::Number<f64>, 8>::constant(thaum::Number::ONE).unwrap();

    let exp_term = (-(t.checked_div(tau_tm).unwrap())).exp().unwrap();
    let v_rc: TypedTaylorModel<Time, Voltage, 8> = v0_rc * (unit_one - exp_term);
    let rc_enc = v_rc.enclosure();
    let rc_sub = v_rc.enclosure_subdivided(8);

    let half_dom = Enclosure::from_bounds(0.0005 * second, 0.001 * second).unwrap();
    let rc_half = v_rc.eval_enclosure(half_dom).unwrap();
    let tau_s = tau.in_unit(second);

    for k in 0..=500 {
        let ts = (0.0005 + 0.001 * (k as f64) / 500.0).clamp(0.0005, 0.0015);
        let exact = (5.0 * (1.0 - (-ts / tau_s).exp())) * volt;
        let pt_enc = v_rc.eval_at(ts * second).unwrap();

        assert!(rc_enc.contains(exact), "RC enc missed t={ts}");
        assert!(rc_sub.contains(exact), "RC sub enc missed t={ts}");
        assert!(pt_enc.contains(exact), "RC eval_at missed t={ts}");

        if ts <= 0.001 {
            assert!(rc_half.contains(exact), "RC half enc missed t={ts}");
        }
    }

    assert!(rc_sub.width().unwrap() <= rc_enc.width().unwrap());
    assert!(rc_half.width().unwrap() < rc_enc.width().unwrap());

    // 2. Damped cosine: V(t) = V0 * exp(-t / tau_d) * cos(omega * t).
    let td_dom = Enclosure::from_bounds(0.0 * second, 0.5 * second).unwrap();
    let td = TypedTaylorModel::<Time, Time, 8>::variable(td_dom).unwrap();
    let tau_d = TypedTaylorModel::<Time, Time, 8>::constant(1.0 * second).unwrap();
    let omega =
        TypedTaylorModel::<Time, AngularVelocity, 8>::constant(2.0 * radian_per_second).unwrap();
    let v0_d = TypedTaylorModel::<Time, Voltage, 8>::constant(12.0 * volt).unwrap();

    let decay = (-(td.checked_div(tau_d).unwrap())).exp().unwrap();
    let phase: TypedTaylorModel<Time, Angle, 8> = omega * td;
    let osc: TypedTaylorModel<Time, thaum::Number<f64>, 8> = phase.cos().unwrap();
    let v_damped: TypedTaylorModel<Time, Voltage, 8> = v0_d * (decay * osc);

    let damped_enc = v_damped.enclosure();
    let damped_sub = v_damped.enclosure_subdivided(16);
    let sub_dom = Enclosure::from_bounds(0.1 * second, 0.3 * second).unwrap();
    let damped_slice = v_damped.eval_enclosure(sub_dom).unwrap();

    for k in 0..=500 {
        let ts = (0.5 * (k as f64) / 500.0).clamp(0.0, 0.5);
        let exact = (12.0 * (-ts).exp() * (2.0 * ts).cos()) * volt;
        let pt_enc = v_damped.eval_at(ts * second).unwrap();

        assert!(damped_enc.contains(exact), "damped enc missed t={ts}");
        assert!(damped_sub.contains(exact), "damped sub missed t={ts}");
        assert!(pt_enc.contains(exact), "damped eval_at missed t={ts}");

        if (0.1..=0.3).contains(&ts) {
            assert!(damped_slice.contains(exact), "damped slice missed t={ts}");
        }
    }

    assert!(damped_sub.width().unwrap() <= damped_enc.width().unwrap());
    assert!(damped_slice.width().unwrap() < damped_enc.width().unwrap());
}

#[test]
fn typed_univariate_integrate_velocity_to_length() {
    // Constant velocity over symmetric domain [-2 s, 2 s]: midpoint is 0 s,
    // so integrate() directly computes int_0^t v0 ds = v0 * t.
    let sym_dom = Enclosure::from_bounds(-2.0 * second, 2.0 * second).unwrap();
    let v_const =
        TypedTaylorModel::<Time, Velocity, 6>::constant_on(4.5 * meter_per_second, sym_dom)
            .unwrap();

    let disp_const: TypedTaylorModel<Time, Length, 6> = v_const.integrate().unwrap();

    for k in 0..=100 {
        let ts = (-2.0 + 4.0 * (k as f64) / 100.0).clamp(-2.0, 2.0);
        let exact = (4.5 * ts) * meter;
        let pt_enc = disp_const.eval_at(ts * second).unwrap();

        assert!(pt_enc.contains(exact), "const integrate missed t={ts}");
        assert!(pt_enc.width().unwrap().in_unit(meter) < 1e-12);
    }

    // Linear velocity v(t) = v0 + a * t over [0 s, 4 s]:
    // int_0^t (3 + 2 s) ds = 3 t + t^2.
    let t_dom = Enclosure::from_bounds(0.0 * second, 4.0 * second).unwrap();
    let t = TypedTaylorModel::<Time, Time, 6>::variable(t_dom).unwrap();
    let v0 = TypedTaylorModel::<Time, Velocity, 6>::constant(3.0 * meter_per_second).unwrap();
    let accel = TypedTaylorModel::<Time, Acceleration, 6>::constant(2.0 * meter_per_second_squared)
        .unwrap();

    let v_linear: TypedTaylorModel<Time, Velocity, 6> = v0 + accel * t;
    let centered_disp: TypedTaylorModel<Time, Length, 6> = v_linear.integrate().unwrap();
    let at_zero = TypedTaylorModel::from_enclosure(centered_disp.eval_at(0.0 * second).unwrap());
    let disp_from_zero: TypedTaylorModel<Time, Length, 6> = centered_disp - at_zero;

    for k in 0..=100 {
        let ts = (4.0 * (k as f64) / 100.0).clamp(0.0, 4.0);
        let exact = (3.0 * ts + ts * ts) * meter;
        let pt_enc = disp_from_zero.eval_at(ts * second).unwrap();

        assert!(pt_enc.contains(exact), "linear integrate missed t={ts}");
        assert!(pt_enc.width().unwrap().in_unit(meter) < 1e-12);
    }
}

#[test]
fn typed_angle_pythagorean_identity_and_area_sqrt() {
    let theta_dom = Enclosure::from_bounds(0.0 * radian, 0.5 * radian).unwrap();
    let theta = TypedTaylorModel::<Angle, Angle, 8>::variable(theta_dom).unwrap();

    let s: TypedTaylorModel<Angle, thaum::Number<f64>, 8> = theta.sin().unwrap();
    let c: TypedTaylorModel<Angle, thaum::Number<f64>, 8> = theta.cos().unwrap();
    let pyth = s.square() + c.square();
    let pyth_enc = pyth.enclosure();
    let naive_pyth = theta_dom.sin().square() + theta_dom.cos().square();

    assert!(pyth_enc.contains(thaum::Number::ONE));
    assert!(
        pyth_enc.width().unwrap().into_inner() < 1e-6,
        "pythagorean width too large: {}",
        pyth_enc.width().unwrap().into_inner()
    );
    assert!(
        pyth_enc.width().unwrap().into_inner() * 100_000.0
            < naive_pyth.width().unwrap().into_inner()
    );

    let area_dom = Enclosure::from_bounds(4.0 * square_meter, 9.0 * square_meter).unwrap();
    let area = TypedTaylorModel::<Area, Area, 8>::variable(area_dom).unwrap();

    let side: TypedTaylorModel<Area, Length, 8> = area.sqrt().unwrap();
    let residual = (side.square() - area).enclosure();
    let naive_residual = area_dom.sqrt().unwrap().square() - area_dom;

    assert!(residual.contains(0.0 * square_meter));
    assert!(
        residual.width().unwrap().in_unit(square_meter) < 1e-2,
        "sqrt residual width too large: {}",
        residual.width().unwrap().in_unit(square_meter)
    );
    assert!(
        residual.width().unwrap().in_unit(square_meter) * 1000.0
            < naive_residual.width().unwrap().in_unit(square_meter)
    );

    for k in 0..=100 {
        let a_val = (4.0 + 5.0 * (k as f64) / 100.0).clamp(4.0, 9.0);
        let exact_len = a_val.sqrt() * meter;
        let pt_enc = side.eval_at(a_val * square_meter).unwrap();

        assert!(side.enclosure().contains(exact_len));
        assert!(pt_enc.contains(exact_len));
    }
}

#[test]
fn multivariate_wca_voltage_divider_grid_containment_and_tightness() {
    let r1_enc = Enclosure::from_bounds(950.0 * ohm, 1050.0 * ohm).unwrap();
    let r2_enc = Enclosure::from_bounds(950.0 * ohm, 1050.0 * ohm).unwrap();
    let vin_enc = Enclosure::from_bounds(9.8 * volt, 10.2 * volt).unwrap();

    let mut dom = MultiTaylorDomain::<f64, 3>::new();
    let r1 = dom.variable(0, r1_enc).unwrap();
    let r2 = dom.variable(1, r2_enc).unwrap();
    let vin = dom.variable(2, vin_enc).unwrap();

    let v_out: MultiTaylorModel<Voltage, 3> = vin * r2.checked_div(r1 + r2).unwrap();
    let wca_enc = v_out.enclosure();
    let wca_sub = v_out.enclosure_subdivided(4);
    let naive_enc = vin_enc * r2_enc.checked_div(r1_enc + r2_enc).unwrap();

    for i in 0..=10 {
        let r1_v = (950.0 + 100.0 * (i as f64) / 10.0).clamp(950.0, 1050.0);
        let t0 = dom.normalize_axis(0, r1_v * ohm).unwrap();

        for j in 0..=10 {
            let r2_v = (950.0 + 100.0 * (j as f64) / 10.0).clamp(950.0, 1050.0);
            let t1 = dom.normalize_axis(1, r2_v * ohm).unwrap();

            for k in 0..=10 {
                let vin_v = (9.8 + 0.4 * (k as f64) / 10.0).clamp(9.8, 10.2);
                let t2 = dom.normalize_axis(2, vin_v * volt).unwrap();

                let exact = (vin_v * r2_v / (r1_v + r2_v)) * volt;
                let pt_enc = v_out.eval_normalized(&[t0, t1, t2]);

                assert!(
                    wca_enc.contains(exact),
                    "WCA enclosure missed ({r1_v}, {r2_v}, {vin_v}): {exact:?} not in {wca_enc:?}"
                );
                assert!(
                    wca_sub.contains(exact),
                    "WCA subdivided missed ({r1_v}, {r2_v}, {vin_v}): {exact:?} not in {wca_sub:?}"
                );
                assert!(
                    pt_enc.contains(exact),
                    "WCA eval_normalized missed ({r1_v}, {r2_v}, {vin_v}): {exact:?} not in {pt_enc:?}"
                );
            }
        }
    }

    let wca_width = wca_enc.width().unwrap().in_unit(volt);
    let sub_width = wca_sub.width().unwrap().in_unit(volt);
    let naive_width = naive_enc.width().unwrap().in_unit(volt);

    assert!(
        wca_width < naive_width,
        "expected WCA tighter than naive: wca={wca_width} V vs naive={naive_width} V"
    );
    assert!(sub_width <= wca_width);
    assert!(
        wca_width < 0.75,
        "expected WCA width < 0.75 V, got {wca_width} V"
    );
}

#[test]
fn multivariate_cancellation_elementary_f32_and_cross_term_soundness() {
    // 1. Exact x - x == 0.
    let x = MultiTaylorModel::<f64, 2>::variable(0, Enclosure::from_bounds(-3.0, 5.0).unwrap())
        .unwrap();
    let zero = (x - x).enclosure();

    assert_eq!(zero.width().unwrap(), 0.0);
    assert!(zero.contains(0.0));

    // 2. Opposite-sign degree-3 & degree-4 cross-terms soundness stress test:
    //    (t0 - t1) * (t0^2 + t1^2) = t0^3 - t0^2 t1 + t0 t1^2 - t1^3
    //    and (t0^2 + t0 t1 - t1^2) * (t0^2 - t0 t1 + t1^2).
    let unit_dom = Enclosure::from_bounds(-1.0_f64, 1.0_f64).unwrap();
    let t0 = MultiTaylorModel::<f64, 2>::variable(0, unit_dom).unwrap();
    let t1 = MultiTaylorModel::<f64, 2>::variable(1, unit_dom).unwrap();

    let deg3 = (t0 - t1) * (t0.square() + t1.square());
    let deg4 = (t0.square() + t0 * t1 - t1.square()) * (t0.square() - t0 * t1 + t1.square());

    let deg3_enc = deg3.enclosure();
    let deg4_enc = deg4.enclosure();

    for i in -10..=10_i32 {
        let a = f64::from(i) / 10.0;
        let ta = Interval::point(a).unwrap();

        for j in -10..=10_i32 {
            let b = f64::from(j) / 10.0;
            let tb = Interval::point(b).unwrap();

            let exact3 = (a - b) * (a * a + b * b);
            let exact4 = (a * a + a * b - b * b) * (a * a - a * b + b * b);

            assert!(
                deg3_enc.contains(exact3),
                "deg3 missed ({a}, {b}): {exact3}"
            );
            assert!(
                deg4_enc.contains(exact4),
                "deg4 missed ({a}, {b}): {exact4}"
            );
            assert!(deg3.eval_normalized(&[ta, tb]).contains(exact3));
            assert!(deg4.eval_normalized(&[ta, tb]).contains(exact4));
        }
    }

    // 3. exp(ln(u)) - u around positive bivariate domain.
    let u0 =
        MultiTaylorModel::<f64, 2>::variable(0, Enclosure::from_bounds(0.9, 1.1).unwrap()).unwrap();
    let u1 =
        MultiTaylorModel::<f64, 2>::variable(1, Enclosure::from_bounds(0.9, 1.1).unwrap()).unwrap();
    let u = u0 + u1;
    let roundtrip = (u.ln().unwrap().exp().unwrap() - u).enclosure();

    assert!(roundtrip.contains(0.0));
    assert!(roundtrip.width().unwrap() < 1e-2);

    // 4. Typed sqrt: Area -> Length.
    let w = MultiTaylorModel::<Length, 2>::variable(
        0,
        Enclosure::from_bounds(1.9 * meter, 2.1 * meter).unwrap(),
    )
    .unwrap();
    let h = MultiTaylorModel::<Length, 2>::variable(
        1,
        Enclosure::from_bounds(2.9 * meter, 3.1 * meter).unwrap(),
    )
    .unwrap();
    let area: MultiTaylorModel<Area, 2> = w * h;
    let geom_mean: MultiTaylorModel<Length, 2> = area.sqrt().unwrap();
    let sqrt_err = (geom_mean.square() - area).enclosure();

    assert!(sqrt_err.contains(0.0 * square_meter));
    assert!(geom_mean.enclosure().contains(6.0_f64.sqrt() * meter));

    // 5. Typed Angle sin^2(theta) + cos^2(theta) == 1.
    let th0 = MultiTaylorModel::<Angle, 2>::variable(
        0,
        Enclosure::from_bounds(0.1 * radian, 0.2 * radian).unwrap(),
    )
    .unwrap();
    let th1 = MultiTaylorModel::<Angle, 2>::variable(
        1,
        Enclosure::from_bounds(0.1 * radian, 0.2 * radian).unwrap(),
    )
    .unwrap();
    let th = th0 + th1;
    let pyth = th.sin().unwrap().square() + th.cos().unwrap().square();

    assert!(pyth.enclosure().contains(thaum::Number::ONE));
    assert!(pyth.enclosure().width().unwrap().into_inner() < 1e-2);

    // 6. f32 precision across both univariate and multivariate models.
    let r2_32_dom =
        Enclosure::from_bounds(950.0_f32 * thaum::f32::ohm, 1050.0_f32 * thaum::f32::ohm).unwrap();
    let r2_32 =
        TypedTaylorModel::<thaum::f32::Resistance, thaum::f32::Resistance, 5>::variable(r2_32_dom)
            .unwrap();
    let r1_32 = TypedTaylorModel::<thaum::f32::Resistance, thaum::f32::Resistance, 5>::constant(
        500.0_f32 * thaum::f32::ohm,
    )
    .unwrap();
    let v_32 = TypedTaylorModel::<thaum::f32::Resistance, thaum::f32::Voltage, 5>::constant(
        10.0_f32 * thaum::f32::volt,
    )
    .unwrap();
    let vout_32 = v_32 * r2_32.checked_div(r1_32 + r2_32).unwrap();

    assert!(
        vout_32
            .enclosure()
            .contains((10.0_f32 * 1000.0_f32 / 1500.0_f32) * thaum::f32::volt)
    );

    let m_r1_32 = MultiTaylorModel::<thaum::f32::Resistance, 2>::variable(0, r2_32_dom).unwrap();
    let m_r2_32 = MultiTaylorModel::<thaum::f32::Resistance, 2>::variable(1, r2_32_dom).unwrap();
    let m_v_32 =
        MultiTaylorModel::<thaum::f32::Voltage, 2>::constant(10.0_f32 * thaum::f32::volt).unwrap();
    let m_vout_32 = m_v_32 * m_r2_32.checked_div(m_r1_32 + m_r2_32).unwrap();

    assert!(m_vout_32.enclosure().contains(5.0_f32 * thaum::f32::volt));
}

#[test]
fn taylor_model_error_paths_and_domain_mismatch_fallback() {
    // Empty domains & empty models.
    assert_eq!(
        TypedTaylorModel::<f64, f64, 5>::variable(Enclosure::empty()),
        Err(EnclosureError::Empty)
    );
    assert_eq!(
        TypedTaylorModel::<f64, f64, 5>::constant_on(1.0, Enclosure::empty()),
        Err(EnclosureError::Empty)
    );
    assert_eq!(
        MultiTaylorModel::<f64, 2>::variable(0, Enclosure::empty()),
        Err(EnclosureError::Empty)
    );

    let empty_u = TypedTaylorModel::<f64, f64, 5>::from_enclosure(Enclosure::empty());
    let empty_m = MultiTaylorModel::<f64, 2>::from_enclosure(Enclosure::empty());

    assert_eq!(empty_u.exp(), Err(EnclosureError::Empty));
    assert_eq!(empty_u.ln(), Err(EnclosureError::Empty));
    assert_eq!(empty_u.sin(), Err(EnclosureError::Empty));
    assert_eq!(empty_u.cos(), Err(EnclosureError::Empty));
    assert_eq!(empty_u.sqrt(), Err(EnclosureError::Empty));
    assert_eq!(empty_u.recip(), Err(EnclosureError::Empty));

    assert_eq!(empty_m.exp(), Err(EnclosureError::Empty));
    assert_eq!(empty_m.ln(), Err(EnclosureError::Empty));
    assert_eq!(empty_m.sin(), Err(EnclosureError::Empty));
    assert_eq!(empty_m.cos(), Err(EnclosureError::Empty));
    assert_eq!(empty_m.sqrt(), Err(EnclosureError::Empty));
    assert_eq!(empty_m.recip(), Err(EnclosureError::Empty));

    // Unbounded domains & invalid indices.
    assert_eq!(
        TypedTaylorModel::<f64, f64, 5>::variable(Enclosure::entire()),
        Err(EnclosureError::OutsideDomain)
    );
    assert_eq!(
        MultiTaylorModel::<f64, 2>::variable(0, Enclosure::entire()),
        Err(EnclosureError::OutsideDomain)
    );
    assert_eq!(
        MultiTaylorModel::<f64, 2>::variable(2, Enclosure::from_bounds(0.0, 1.0).unwrap()),
        Err(EnclosureError::OutsideDomain)
    );

    // Division by zero & sqrt / ln outside strictly positive domain.
    let zero_cross = Enclosure::from_bounds(-1.0_f64, 1.0_f64).unwrap();
    let u_zero = TypedTaylorModel::<f64, f64, 5>::variable(zero_cross).unwrap();
    let m_zero = MultiTaylorModel::<f64, 2>::variable(0, zero_cross).unwrap();

    assert_eq!(u_zero.recip(), Err(EnclosureError::DivisionByZero));
    assert_eq!(
        u_zero.checked_div(u_zero),
        Err(EnclosureError::DivisionByZero)
    );
    assert_eq!(u_zero.sqrt(), Err(EnclosureError::OutsideDomain));
    assert_eq!(u_zero.ln(), Err(EnclosureError::OutsideDomain));

    assert_eq!(m_zero.recip(), Err(EnclosureError::DivisionByZero));
    assert_eq!(
        m_zero.checked_div(m_zero),
        Err(EnclosureError::DivisionByZero)
    );
    assert_eq!(m_zero.sqrt(), Err(EnclosureError::OutsideDomain));
    assert_eq!(m_zero.ln(), Err(EnclosureError::OutsideDomain));

    // Out-of-domain evaluation and integrate on domain-less constant.
    let dom1 = Enclosure::from_bounds(1.0_f64, 2.0_f64).unwrap();
    let dom2 = Enclosure::from_bounds(3.0_f64, 4.0_f64).unwrap();
    let a = TypedTaylorModel::<f64, f64, 5>::variable(dom1).unwrap();
    let b = TypedTaylorModel::<f64, f64, 5>::variable(dom2).unwrap();
    let c = TypedTaylorModel::<f64, f64, 5>::constant(5.0_f64).unwrap();

    assert_eq!(a.eval_at(2.5), Err(EnclosureError::OutsideDomain));
    assert_eq!(a.eval_enclosure(dom2), Err(EnclosureError::OutsideDomain));
    assert_eq!(c.integrate(), Err(EnclosureError::OutsideDomain));
    assert_eq!(c.eval_at(100.0).unwrap(), Enclosure::point(5.0).unwrap());

    // Strict try_* and checked_div reject mismatched domains; +, -, * fall back soundly.
    assert_eq!(a.try_add(b), Err(EnclosureError::OutsideDomain));
    assert_eq!(a.try_sub(b), Err(EnclosureError::OutsideDomain));
    assert_eq!(a.try_mul(b), Err(EnclosureError::OutsideDomain));
    assert_eq!(a.checked_div(b), Err(EnclosureError::OutsideDomain));

    let sum_fb = a + b;
    let sub_fb = a - b;
    let mul_fb = a * b;

    assert_eq!(sum_fb.domain(), None);
    assert_eq!(sub_fb.domain(), None);
    assert_eq!(mul_fb.domain(), None);
    assert!(sum_fb.enclosure().contains(4.0));
    assert!(sum_fb.enclosure().contains(6.0));
    assert!(sub_fb.enclosure().contains(-3.0));
    assert!(sub_fb.enclosure().contains(-1.0));
    assert!(mul_fb.enclosure().contains(3.0));
    assert!(mul_fb.enclosure().contains(8.0));

    // Reciprocal physical kind: Resistance -> ElectricalConductance.
    let r_dom = Enclosure::from_bounds(100.0 * ohm, 200.0 * ohm).unwrap();
    let r_u = TypedTaylorModel::<Resistance, Resistance, 6>::variable(r_dom).unwrap();
    let g_u: TypedTaylorModel<Resistance, ElectricalConductance, 6> = r_u.recip().unwrap();

    assert!(g_u.enclosure().contains(0.01 * siemens));
    assert!(g_u.enclosure().contains(0.005 * siemens));

    let r_m = MultiTaylorModel::<Resistance, 1>::variable(0, r_dom).unwrap();
    let g_m: MultiTaylorModel<ElectricalConductance, 1> = r_m.recip().unwrap();

    assert!(g_m.enclosure().contains(0.01 * siemens));
    assert!(g_m.enclosure().contains(0.005 * siemens));

    // Point-domain variable, scale, and powi sanity checks.
    let pt_dom = Enclosure::point(5.0_f64).unwrap();
    let pt_tm = TypedTaylorModel::<f64, f64, 4>::variable(pt_dom).unwrap();
    let cubed = pt_tm.powi(3);
    let scaled_u = pt_tm.scale(Enclosure::point(2.0_f64).unwrap());

    assert_eq!(pt_tm.eval_at(5.0).unwrap(), Enclosure::point(5.0).unwrap());
    assert_eq!(pt_tm.eval_at(5.1), Err(EnclosureError::OutsideDomain));
    assert!(cubed.enclosure().contains(125.0));
    assert!(scaled_u.enclosure().contains(10.0));

    let m_pt = MultiTaylorModel::<f64, 1>::variable(0, pt_dom).unwrap();
    let m_cubed = m_pt.powi(3);
    let m_scaled = m_pt.scale(Enclosure::point(2.0_f64).unwrap());

    assert!(m_cubed.enclosure().contains(125.0));
    assert!(m_scaled.enclosure().contains(10.0));
}

#[test]
fn multivariate_square_strictly_tighter_than_mul_and_sound() {
    let unit_dom = Enclosure::from_bounds(-1.0_f64, 1.0_f64).unwrap();
    let t0 = MultiTaylorModel::<f64, 3>::variable(0, unit_dom).unwrap();
    let t1 = MultiTaylorModel::<f64, 3>::variable(1, unit_dom).unwrap();
    let t2 = MultiTaylorModel::<f64, 3>::variable(2, unit_dom).unwrap();

    // Pure quadratic with opposing diagonal terms and coupling:
    // Q(t)^2 >= 0 everywhere, whereas generic Q * Q sweeps negative cross-terms.
    let q = t0.square() - t1.square() + t0 * t1 + t1 * t2;
    let via_square = q.square();
    let via_mul = q * q;

    let sq_enc = via_square.enclosure();
    let mul_enc = via_mul.enclosure();

    assert!(
        sq_enc.width().unwrap() < mul_enc.width().unwrap(),
        "expected square strictly tighter than mul: sq={sq_enc:?} vs mul={mul_enc:?}"
    );
    assert!(
        via_square.remainder_interval().lower().unwrap()
            > via_mul.remainder_interval().lower().unwrap(),
        "expected degree-4 square remainder lower bound strictly tighter"
    );

    // Exhaustive grid containment check over [-1, 1]^3.
    for i in -4..=4_i32 {
        let a = f64::from(i) / 4.0;
        let ta = Interval::point(a).unwrap();

        for j in -4..=4_i32 {
            let b = f64::from(j) / 4.0;
            let tb = Interval::point(b).unwrap();

            for k in -4..=4_i32 {
                let c = f64::from(k) / 4.0;
                let tc = Interval::point(c).unwrap();
                let q_val = a * a - b * b + a * b + b * c;
                let exact = q_val * q_val;

                assert!(sq_enc.contains(exact), "square missed ({a}, {b}, {c})");
                assert!(
                    via_square.eval_normalized(&[ta, tb, tc]).contains(exact),
                    "square eval_normalized missed ({a}, {b}, {c})"
                );
            }
        }
    }

    // Also verify non-zero remainder tightening from recip().square() vs recip() * recip().
    let r = MultiTaylorModel::<f64, 2>::variable(0, Enclosure::from_bounds(9.0, 11.0).unwrap())
        .unwrap()
        + MultiTaylorModel::<f64, 2>::variable(1, Enclosure::from_bounds(9.0, 11.0).unwrap())
            .unwrap();
    let inv = r.recip().unwrap();
    let inv_sq = inv.square();
    let inv_mul = inv * inv;

    assert!(inv_sq.enclosure().width().unwrap() <= inv_mul.enclosure().width().unwrap());

    for &x0 in &[9.0_f64, 10.0, 11.0] {
        for &x1 in &[9.0_f64, 10.0, 11.0] {
            let exact = 1.0 / ((x0 + x1) * (x0 + x1));
            assert!(inv_sq.enclosure().contains(exact));
        }
    }
}

#[test]
fn multivariate_monotonicity_reduction_tightness_and_non_monotone_subdivision() {
    let unit_dom = Enclosure::from_bounds(-1.0_f64, 1.0_f64).unwrap();

    // 1. Strongly monotone coupled 3-axis quadratic:
    //    p(t) = 10 t0 - 8 t1 + 6 t2 + 0.5 t0 t1 - 0.4 t1 t2 + 0.3 t0 t2 + 0.2 t0^2 - 0.1 t1^2.
    //    Exact min at (-1, +1, -1) = -23.7, exact max at (+1, -1, +1) = +24.3, exact width = 48.0.
    let t0 = MultiTaylorModel::<f64, 3>::variable(0, unit_dom).unwrap();
    let t1 = MultiTaylorModel::<f64, 3>::variable(1, unit_dom).unwrap();
    let t2 = MultiTaylorModel::<f64, 3>::variable(2, unit_dom).unwrap();

    let c10 = MultiTaylorModel::<f64, 3>::constant(10.0).unwrap();
    let c8 = MultiTaylorModel::<f64, 3>::constant(8.0).unwrap();
    let c6 = MultiTaylorModel::<f64, 3>::constant(6.0).unwrap();
    let c05 = MultiTaylorModel::<f64, 3>::constant(0.5).unwrap();
    let c04 = MultiTaylorModel::<f64, 3>::constant(0.4).unwrap();
    let c03 = MultiTaylorModel::<f64, 3>::constant(0.3).unwrap();
    let c02 = MultiTaylorModel::<f64, 3>::constant(0.2).unwrap();
    let c01 = MultiTaylorModel::<f64, 3>::constant(0.1).unwrap();

    let p = c10 * t0 - c8 * t1 + c6 * t2 + c05 * (t0 * t1) - c04 * (t1 * t2)
        + c03 * (t0 * t2)
        + c02 * t0.square()
        - c01 * t1.square();
    let enc = p.enclosure();

    assert!(enc.contains(-23.7));
    assert!(enc.contains(24.3));
    assert!(
        (enc.width().unwrap() - 48.0).abs() < 1e-11,
        "monotonicity reduction should eliminate cross-term wrapping; got width {}",
        enc.width().unwrap()
    );

    // 2. Secondary monotonicity unlocked after folding axis 0:
    //    q(t0, t1) = 10 t0 + 0.5 t1 + t0 t1.
    //    On [-1, 1]^2, dq/dt1 = 0.5 + t0 straddles zero, but once t0 is pinned to -1 or +1,
    //    q becomes monotone in t1 on both faces (exact range [-10.5, 11.5], width = 22.0).
    let u0 = MultiTaylorModel::<f64, 2>::variable(0, unit_dom).unwrap();
    let u1 = MultiTaylorModel::<f64, 2>::variable(1, unit_dom).unwrap();
    let q2 = MultiTaylorModel::<f64, 2>::constant(10.0).unwrap() * u0
        + MultiTaylorModel::<f64, 2>::constant(0.5).unwrap() * u1
        + u0 * u1;
    let q2_enc = q2.enclosure();

    assert!(q2_enc.contains(-10.5));
    assert!(q2_enc.contains(11.5));
    assert!(
        (q2_enc.width().unwrap() - 22.0).abs() < 1e-11,
        "expected exact width 22.0, got {}",
        q2_enc.width().unwrap()
    );

    // 3. Two coupled non-monotone axes embedded in V = 16 with 14 monotone axes:
    //    enclosure_subdivided(4) pins the 14 monotone axes and subdivides only the
    //    2 non-monotone axes (4^2 = 16 cells instead of failing 4^16 > 4096).
    let vars: [MultiTaylorModel<f64, 16>; 16] =
        core::array::from_fn(|i| MultiTaylorModel::<f64, 16>::variable(i, unit_dom).unwrap());
    let c08 = MultiTaylorModel::<f64, 16>::constant(0.8).unwrap();
    let c5 = MultiTaylorModel::<f64, 16>::constant(5.0).unwrap();
    let c005 = MultiTaylorModel::<f64, 16>::constant(0.05).unwrap();

    let mut m16 = vars[0].square() - vars[1].square() + c08 * (vars[0] * vars[1]);

    for i in 2..16 {
        let sign = if i % 2 == 0 { c5 } else { -c5 };
        m16 = m16 + sign * vars[i] + c005 * (vars[i] * vars[i - 2]);
    }

    let enc16 = m16.enclosure();
    let sub16 = m16.enclosure_subdivided(4);

    assert!(
        sub16.width().unwrap() < enc16.width().unwrap(),
        "expected non-monotone-only subdivision to strictly tighten V=16 model: sub={} vs base={}",
        sub16.width().unwrap(),
        enc16.width().unwrap()
    );

    // Verify containment across deterministic samples + corners.
    let eval_exact = |x: &[f64; 16]| -> f64 {
        let mut acc = x[0] * x[0] - x[1] * x[1] + 0.8 * x[0] * x[1];

        for i in 2..16 {
            let s = if i % 2 == 0 { 5.0 } else { -5.0 };
            acc += s * x[i] + 0.05 * x[i] * x[i - 2];
        }

        acc
    };

    let mut rng = 0x5EED_CAFE_1234_5678_u64;
    let mut next_u = || -> f64 {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = (rng >> 11) as f64 / ((1_u64 << 53) as f64);
        2.0 * bits - 1.0
    };

    for sample in 0..500 {
        let mut x = [0.0_f64; 16];

        if sample < 64 {
            for (k, slot) in x.iter_mut().enumerate() {
                *slot = if ((sample >> (k % 6)) & 1) == 0 {
                    -1.0
                } else {
                    1.0
                };
            }
        } else {
            for slot in &mut x {
                *slot = next_u();
            }
        }

        let exact = eval_exact(&x);

        assert!(
            enc16.contains(exact),
            "V=16 base enc missed sample {sample}"
        );
        assert!(sub16.contains(exact), "V=16 sub enc missed sample {sample}");
    }
}

#[test]
fn multivariate_wca_v4_v8_v16_circuits_containment_and_tightness() {
    let mut rng = 0xD1B5_4A32_D192_ED03_u64;
    let mut next_unit = || -> f64 {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (rng >> 11) as f64 / ((1_u64 << 53) as f64)
    };

    // ── V = 4: Loaded inverting amplifier + output divider ────────────────────
    // V_out = V_in * (R_f / R_1) * (R_L / (R_o + R_L)) with fixed R_o = 50 ohm.
    let v4_bounds = [
        (4.9_f64, 5.1_f64),       // V_in [V]
        (980.0_f64, 1020.0_f64),  // R_1 [ohm]
        (4900.0_f64, 5100.0_f64), // R_f [ohm]
        (950.0_f64, 1050.0_f64),  // R_L [ohm]
    ];
    let r_o_val = 50.0_f64;

    let mut dom4 = MultiTaylorDomain::<f64, 4>::new();
    let vin4 = dom4
        .variable(
            0,
            Enclosure::from_bounds(v4_bounds[0].0 * volt, v4_bounds[0].1 * volt).unwrap(),
        )
        .unwrap();
    let r1_4 = dom4
        .variable(
            1,
            Enclosure::from_bounds(v4_bounds[1].0 * ohm, v4_bounds[1].1 * ohm).unwrap(),
        )
        .unwrap();
    let rf_4 = dom4
        .variable(
            2,
            Enclosure::from_bounds(v4_bounds[2].0 * ohm, v4_bounds[2].1 * ohm).unwrap(),
        )
        .unwrap();
    let rl_4 = dom4
        .variable(
            3,
            Enclosure::from_bounds(v4_bounds[3].0 * ohm, v4_bounds[3].1 * ohm).unwrap(),
        )
        .unwrap();
    let ro_4 = dom4.constant(r_o_val * ohm).unwrap();

    let vout4: MultiTaylorModel<Voltage, 4> =
        vin4 * rf_4.checked_div(r1_4).unwrap() * rl_4.checked_div(ro_4 + rl_4).unwrap();
    let enc4 = vout4.enclosure();

    let naive4 = Enclosure::from_bounds(v4_bounds[0].0 * volt, v4_bounds[0].1 * volt).unwrap()
        * Enclosure::from_bounds(v4_bounds[2].0 * ohm, v4_bounds[2].1 * ohm)
            .unwrap()
            .checked_div(
                Enclosure::from_bounds(v4_bounds[1].0 * ohm, v4_bounds[1].1 * ohm).unwrap(),
            )
            .unwrap()
        * Enclosure::from_bounds(v4_bounds[3].0 * ohm, v4_bounds[3].1 * ohm)
            .unwrap()
            .checked_div(
                Enclosure::point(r_o_val * ohm).unwrap()
                    + Enclosure::from_bounds(v4_bounds[3].0 * ohm, v4_bounds[3].1 * ohm).unwrap(),
            )
            .unwrap();

    assert!(enc4.width().unwrap() < naive4.width().unwrap());

    // Check all 16 corners + 200 random interior points.
    for idx in 0..(16 + 200) {
        let mut p = [0.0_f64; 4];

        for k in 0..4 {
            let (lo, hi) = v4_bounds[k];
            p[k] = if idx < 16 {
                if ((idx >> k) & 1) == 0 { lo } else { hi }
            } else {
                (lo + (hi - lo) * next_unit()).clamp(lo, hi)
            };
        }

        let exact = (p[0] * (p[2] / p[1]) * (p[3] / (r_o_val + p[3]))) * volt;
        let t = [
            dom4.normalize_axis(0, p[0] * volt).unwrap(),
            dom4.normalize_axis(1, p[1] * ohm).unwrap(),
            dom4.normalize_axis(2, p[2] * ohm).unwrap(),
            dom4.normalize_axis(3, p[3] * ohm).unwrap(),
        ];

        assert!(enc4.contains(exact), "V=4 enc missed idx={idx}: {exact:?}");
        assert!(
            vout4.eval_normalized(&t).contains(exact),
            "V=4 eval_normalized missed idx={idx}"
        );
    }

    // ── V = 8: 2-stage buffered divider + non-inverting op-amp transfer ──────
    // V_out = V_in * (R2 / (R1 + R2)) * (1 + R4 / R3) * (R6 / (R5 + R6)) * (R7 / (R7 + 100))
    let v8_bounds = [
        (3.25_f64, 3.35_f64),      // V_in [V]
        (980.0_f64, 1020.0_f64),   // R1
        (1960.0_f64, 2040.0_f64),  // R2
        (990.0_f64, 1010.0_f64),   // R3
        (2970.0_f64, 3030.0_f64),  // R4
        (490.0_f64, 510.0_f64),    // R5
        (1470.0_f64, 1530.0_f64),  // R6
        (9800.0_f64, 10200.0_f64), // R7
    ];

    let mut dom8 = MultiTaylorDomain::<f64, 8>::new();
    let vin8 = dom8
        .variable(
            0,
            Enclosure::from_bounds(v8_bounds[0].0 * volt, v8_bounds[0].1 * volt).unwrap(),
        )
        .unwrap();
    let r8: [MultiTaylorModel<Resistance, 8>; 7] = core::array::from_fn(|k| {
        let (lo, hi) = v8_bounds[k + 1];
        dom8.variable(k + 1, Enclosure::from_bounds(lo * ohm, hi * ohm).unwrap())
            .unwrap()
    });
    let one8 = dom8.constant(thaum::Number::ONE).unwrap();
    let r_out8 = dom8.constant(100.0 * ohm).unwrap();

    let stage1 = vin8 * r8[1].checked_div(r8[0] + r8[1]).unwrap();
    let gain1 = one8 + r8[3].checked_div(r8[2]).unwrap();
    let stage2 = r8[5].checked_div(r8[4] + r8[5]).unwrap();
    let load = r8[6].checked_div(r_out8 + r8[6]).unwrap();
    let vout8: MultiTaylorModel<Voltage, 8> = stage1 * gain1 * stage2 * load;
    let enc8 = vout8.enclosure();

    let naive8 = Enclosure::from_bounds(v8_bounds[0].0 * volt, v8_bounds[0].1 * volt).unwrap()
        * Enclosure::from_bounds(v8_bounds[2].0 * ohm, v8_bounds[2].1 * ohm)
            .unwrap()
            .checked_div(
                Enclosure::from_bounds(v8_bounds[1].0 * ohm, v8_bounds[1].1 * ohm).unwrap()
                    + Enclosure::from_bounds(v8_bounds[2].0 * ohm, v8_bounds[2].1 * ohm).unwrap(),
            )
            .unwrap()
        * (Enclosure::point(thaum::Number::ONE).unwrap()
            + Enclosure::from_bounds(v8_bounds[4].0 * ohm, v8_bounds[4].1 * ohm)
                .unwrap()
                .checked_div(
                    Enclosure::from_bounds(v8_bounds[3].0 * ohm, v8_bounds[3].1 * ohm).unwrap(),
                )
                .unwrap())
        * Enclosure::from_bounds(v8_bounds[6].0 * ohm, v8_bounds[6].1 * ohm)
            .unwrap()
            .checked_div(
                Enclosure::from_bounds(v8_bounds[5].0 * ohm, v8_bounds[5].1 * ohm).unwrap()
                    + Enclosure::from_bounds(v8_bounds[6].0 * ohm, v8_bounds[6].1 * ohm).unwrap(),
            )
            .unwrap()
        * Enclosure::from_bounds(v8_bounds[7].0 * ohm, v8_bounds[7].1 * ohm)
            .unwrap()
            .checked_div(
                Enclosure::point(100.0 * ohm).unwrap()
                    + Enclosure::from_bounds(v8_bounds[7].0 * ohm, v8_bounds[7].1 * ohm).unwrap(),
            )
            .unwrap();

    assert!(
        enc8.width().unwrap() < naive8.width().unwrap(),
        "expected V=8 WCA tighter than naive: tm={:?} vs naive={:?}",
        enc8.width(),
        naive8.width()
    );

    // Check all 256 corners + 300 random interior points.
    for idx in 0..(256 + 300) {
        let mut p = [0.0_f64; 8];

        for k in 0..8 {
            let (lo, hi) = v8_bounds[k];
            p[k] = if idx < 256 {
                if ((idx >> k) & 1) == 0 { lo } else { hi }
            } else {
                (lo + (hi - lo) * next_unit()).clamp(lo, hi)
            };
        }

        let exact = (p[0]
            * (p[2] / (p[1] + p[2]))
            * (1.0 + p[4] / p[3])
            * (p[6] / (p[5] + p[6]))
            * (p[7] / (100.0 + p[7])))
            * volt;

        assert!(enc8.contains(exact), "V=8 enc missed idx={idx}: {exact:?}");

        if idx % 17 == 0 {
            let mut t = [Interval::<f64>::ZERO; 8];
            t[0] = dom8.normalize_axis(0, p[0] * volt).unwrap();

            for k in 1..8 {
                t[k] = dom8.normalize_axis(k, p[k] * ohm).unwrap();
            }

            assert!(vout8.eval_normalized(&t).contains(exact));
        }
    }

    // ── V = 16: 5-stage cascaded analog signal chain (16 physical parameters) ─
    // Axis 0: V_in; Axes 1..16: 5 stages of (R_a, R_b, R_c) forming
    //   V_out = V_in * prod_{s=0..5} (R_b / (R_a + R_b)) * (1 + R_c / 1000).
    let mut v16_bounds = [(0.0_f64, 0.0_f64); 16];
    v16_bounds[0] = (4.95, 5.05);

    for s in 0..5 {
        let base_a = 1000.0 + 150.0 * (s as f64);
        let base_b = 2000.0 + 200.0 * (s as f64);
        let base_c = 500.0 + 100.0 * (s as f64);
        v16_bounds[1 + 3 * s] = (0.985 * base_a, 1.015 * base_a);
        v16_bounds[2 + 3 * s] = (0.985 * base_b, 1.015 * base_b);
        v16_bounds[3 + 3 * s] = (0.985 * base_c, 1.015 * base_c);
    }

    let mut dom16 = MultiTaylorDomain::<f64, 16>::new();
    let vin16 = dom16
        .variable(
            0,
            Enclosure::from_bounds(v16_bounds[0].0 * volt, v16_bounds[0].1 * volt).unwrap(),
        )
        .unwrap();
    let r16: [MultiTaylorModel<Resistance, 16>; 15] = core::array::from_fn(|k| {
        let (lo, hi) = v16_bounds[k + 1];
        dom16
            .variable(k + 1, Enclosure::from_bounds(lo * ohm, hi * ohm).unwrap())
            .unwrap()
    });
    let one16 = dom16.constant(thaum::Number::ONE).unwrap();
    let ref_r16 = dom16.constant(1000.0 * ohm).unwrap();

    let mut vout16: MultiTaylorModel<Voltage, 16> = vin16;
    let mut naive16 =
        Enclosure::from_bounds(v16_bounds[0].0 * volt, v16_bounds[0].1 * volt).unwrap();

    for s in 0..5 {
        let ra = r16[3 * s];
        let rb = r16[3 * s + 1];
        let rc = r16[3 * s + 2];
        let div = rb.checked_div(ra + rb).unwrap();
        let gain = one16 + rc.checked_div(ref_r16).unwrap();
        vout16 = vout16 * (div * gain);

        let na =
            Enclosure::from_bounds(v16_bounds[1 + 3 * s].0 * ohm, v16_bounds[1 + 3 * s].1 * ohm)
                .unwrap();
        let nb =
            Enclosure::from_bounds(v16_bounds[2 + 3 * s].0 * ohm, v16_bounds[2 + 3 * s].1 * ohm)
                .unwrap();
        let nc =
            Enclosure::from_bounds(v16_bounds[3 + 3 * s].0 * ohm, v16_bounds[3 + 3 * s].1 * ohm)
                .unwrap();
        naive16 = naive16
            * nb.checked_div(na + nb).unwrap()
            * (Enclosure::point(thaum::Number::ONE).unwrap()
                + nc.checked_div(Enclosure::point(1000.0 * ohm).unwrap())
                    .unwrap());
    }

    let enc16 = vout16.enclosure();
    let sub16 = vout16.enclosure_subdivided(4);

    assert!(
        enc16.width().unwrap() < naive16.width().unwrap(),
        "expected V=16 WCA strictly tighter than naive: tm={:?} vs naive={:?}",
        enc16.width(),
        naive16.width()
    );
    assert!(sub16.width().unwrap() <= enc16.width().unwrap());

    // Check worst-case min/max corners + 500 sampled corners + 500 random interior points.
    let eval16 = |p: &[f64; 16]| -> Voltage {
        let mut v = p[0];

        for s in 0..5 {
            let ra = p[1 + 3 * s];
            let rb = p[2 + 3 * s];
            let rc = p[3 + 3 * s];
            v *= (rb / (ra + rb)) * (1.0 + rc / 1000.0);
        }

        v * volt
    };

    // Exact worst-case min corner (vin lo, ra hi, rb lo, rc lo) and max corner (vin hi, ra lo, rb hi, rc hi).
    let mut min_corner = [0.0_f64; 16];
    let mut max_corner = [0.0_f64; 16];
    min_corner[0] = v16_bounds[0].0;
    max_corner[0] = v16_bounds[0].1;

    for s in 0..5 {
        min_corner[1 + 3 * s] = v16_bounds[1 + 3 * s].1;
        min_corner[2 + 3 * s] = v16_bounds[2 + 3 * s].0;
        min_corner[3 + 3 * s] = v16_bounds[3 + 3 * s].0;

        max_corner[1 + 3 * s] = v16_bounds[1 + 3 * s].0;
        max_corner[2 + 3 * s] = v16_bounds[2 + 3 * s].1;
        max_corner[3 + 3 * s] = v16_bounds[3 + 3 * s].1;
    }

    assert!(enc16.contains(eval16(&min_corner)));
    assert!(enc16.contains(eval16(&max_corner)));
    assert!(sub16.contains(eval16(&min_corner)));
    assert!(sub16.contains(eval16(&max_corner)));

    for idx in 0..1000 {
        let mut p = [0.0_f64; 16];

        for k in 0..16 {
            let (lo, hi) = v16_bounds[k];
            p[k] = if idx < 500 {
                if next_unit() < 0.5 { lo } else { hi }
            } else {
                (lo + (hi - lo) * next_unit()).clamp(lo, hi)
            };
        }

        let exact = eval16(&p);

        assert!(enc16.contains(exact), "V=16 enc missed sample {idx}");
        assert!(sub16.contains(exact), "V=16 sub missed sample {idx}");

        if idx % 50 == 0 {
            let mut t = [Interval::<f64>::ZERO; 16];
            t[0] = dom16.normalize_axis(0, p[0] * volt).unwrap();

            for k in 1..16 {
                t[k] = dom16.normalize_axis(k, p[k] * ohm).unwrap();
            }

            assert!(vout16.eval_normalized(&t).contains(exact));
        }
    }
}
