//! Integration tests for reverse ad.

#[cfg(feature = "std")]
mod alloc_counter {
    use core::alloc::{GlobalAlloc, Layout};
    use core::cell::Cell;
    use std::alloc::System;

    thread_local! {
        static COUNTING: Cell<bool> = const { Cell::new(false) };
        static ALLOCS: Cell<usize> = const { Cell::new(0) };
    }

    struct CountingAlloc;

    #[global_allocator]
    static GLOBAL: CountingAlloc = CountingAlloc;

    unsafe impl GlobalAlloc for CountingAlloc {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            COUNTING.with(|active| {
                if active.get() {
                    ALLOCS.with(|n| n.set(n.get() + 1));
                }
            });

            unsafe { System.alloc(layout) }
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { System.dealloc(ptr, layout) }
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            COUNTING.with(|active| {
                if active.get() {
                    ALLOCS.with(|n| n.set(n.get() + 1));
                }
            });

            unsafe { System.alloc_zeroed(layout) }
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            COUNTING.with(|active| {
                if active.get() {
                    ALLOCS.with(|n| n.set(n.get() + 1));
                }
            });

            unsafe { System.realloc(ptr, layout, new_size) }
        }
    }

    pub fn count_allocs<R>(f: impl FnOnce() -> R) -> (R, usize) {
        ALLOCS.with(|n| n.set(0));
        COUNTING.with(|active| active.set(true));
        let result = f();
        COUNTING.with(|active| active.set(false));
        let count = ALLOCS.with(Cell::get);

        (result, count)
    }
}

use thaum::f64::*;
#[cfg(feature = "alloc")]
use thaum::{QuantityFamily, QuantitySpace, quantity_space};
#[cfg(feature = "alloc")]
use thaum_autodiff::{
    DifferentiationError, DynamicGradient, LinearizationError, ReverseWorkspace, Trig,
    TypedGradient, gradient_reverse, gradient_reverse_dynamic, linearize, try_gradient_reverse,
    try_gradient_reverse_dynamic,
};
use thaum_autodiff::{RevQuantity, ReverseError, TapeNode, TypedReverseTape};

fn assert_close_f64(actual: f64, expected: f64, tol: f64, label: &str) {
    let scale = expected.abs().max(1.0);
    let err = (actual - expected).abs();

    assert!(
        err <= tol * scale,
        "{label}: actual={actual:.17e}, expected={expected:.17e}, err={err:.3e}, limit={:.3e}",
        tol * scale
    );
}

#[cfg(feature = "alloc")]
fn assert_close_f32(actual: f32, expected: f32, tol: f32, label: &str) {
    let scale = expected.abs().max(1.0);
    let err = (actual - expected).abs();

    assert!(
        err <= tol * scale,
        "{label}: actual={actual:.9e}, expected={expected:.9e}, err={err:.3e}, limit={:.3e}",
        tol * scale
    );
}

#[cfg(feature = "alloc")]
quantity_space! {
    struct ElectroMechState {
        mass: Mass,
        velocity: Velocity,
        height: Length,
        angle: Angle,
        voltage: Voltage,
        resistance: Resistance,
    }
}

#[cfg(feature = "alloc")]
fn electro_mech_energy_fwd<Q: QuantityFamily>(s: ElectroMechState<Q>) -> Q::Energy {
    let half = Q::constant(Number::from(0.5));
    let g = Q::constant(9.80665 * meter_per_second_squared);
    let dt = Q::constant(2.5 * second);
    let (_sin, cos) = s.angle.sin_cos();

    let kinetic = (s.mass * s.velocity) * s.velocity * half;
    let potential = s.mass * (g * s.height) * (1.0 - cos);
    let current = s.voltage / s.resistance;
    let ohmic = (s.voltage * current) * dt;

    kinetic + potential + ohmic
}

#[cfg(feature = "alloc")]
#[test]
fn quantity_space_physical_model_matches_forward_linearize() {
    let state: ElectroMechState = ElectroMechState {
        mass: 3.2 * kilogram,
        velocity: 7.5 * meter_per_second,
        height: 4.4 * meter,
        angle: 35.0 * degree,
        voltage: 24.0 * volt,
        resistance: 12.0 * ohm,
    };

    let fwd = linearize(electro_mech_energy_fwd, state).unwrap();
    let rev: TypedGradient<ElectroMechState, Energy> = gradient_reverse(state, |tape, vars| {
        let m = RevQuantity::<Mass>::from_raw(vars[0]);
        let v = RevQuantity::<Velocity>::from_raw(vars[1]);
        let h = RevQuantity::<Length>::from_raw(vars[2]);
        let angle = RevQuantity::<Angle>::from_raw(vars[3]);
        let voltage = RevQuantity::<Voltage>::from_raw(vars[4]);
        let resistance = RevQuantity::<Resistance>::from_raw(vars[5]);

        let g = tape.constant(9.80665 * meter_per_second_squared);
        let dt = tape.constant(2.5 * second);
        let (_sin, cos) = angle.sin_cos();

        let kinetic = 0.5 * (m * v) * v;
        let potential = m * (g * h) * (1.0 - cos);
        let current = voltage / resistance;
        let ohmic = (voltage * current) * dt;

        kinetic + potential + ohmic
    })
    .unwrap();

    assert_close_f64(
        rev.value().in_unit(joule),
        fwd.value.in_unit(joule),
        1e-14,
        "electro-mech primal",
    );

    let fwd_row = &fwd.jacobian.si_rows()[0];

    for (i, &expected) in fwd_row.iter().enumerate() {
        assert_close_f64(
            rev.entry_si(i),
            expected,
            1e-13,
            &format!("electro-mech grad[{i}]"),
        );
        assert_eq!(rev.gradient_si()[i], rev.entry_si(i));
    }

    let dx: ElectroMechState = ElectroMechState {
        mass: 0.15 * kilogram,
        velocity: -0.4 * meter_per_second,
        height: 0.25 * meter,
        angle: 2.0 * degree,
        voltage: 0.5 * volt,
        resistance: -0.3 * ohm,
    };

    let d_fwd: Energy = fwd.jacobian * dx;
    let d_rev: Energy = rev.directional_derivative(dx);

    assert_close_f64(
        d_rev.in_unit(joule),
        d_fwd.in_unit(joule),
        1e-13,
        "electro-mech directional_derivative",
    );

    // TypedGradient implements Copy, Clone, PartialEq, and Debug.
    let copy = rev;

    assert_eq!(copy, rev);
    assert!(!format!("{rev:?}").is_empty());
}

#[cfg(feature = "alloc")]
#[test]
fn large_scale_1000d_voltage_to_power_network_and_workspace_reuse() {
    const N: usize = 1_000;
    let v_t = 0.5 * volt;
    let i_s = 0.02 * ampere;
    let g_c = 0.05 * siemens;

    let mut ws = ReverseWorkspace::<f64>::with_capacity(24_000);
    let initial_tape_cap = ws.tape_capacity();
    let initial_adj_cap = ws.adjoint_capacity();
    let mut grad = vec![0.0_f64; N];

    assert!(initial_tape_cap >= 24_000);
    assert!(initial_adj_cap >= 24_000);

    for iter in 0..5 {
        let voltages: Vec<Voltage> = (0..N)
            .map(|i| (0.1 + 0.0004 * (i as f64) + 0.02 * (iter as f64)) * volt)
            .collect();

        let power: Power = ws
            .gradient_dynamic_into(
                &voltages,
                |tape, vs| {
                    let vt = tape.constant(v_t);
                    let is_curr = tape.constant(i_s);
                    let gc = tape.constant(g_c);
                    let mut total = tape.constant(0.0 * watt);

                    for i in 0..vs.len() {
                        let vi = vs.at(i);
                        let r_i = tape.constant((10.0 + 0.05 * (i as f64)) * ohm);
                        let ohmic = (vi * vi) / r_i;
                        let diode_i = is_curr * (vi / vt).exp_m1();
                        let diode_p = vi * diode_i;

                        total += ohmic + diode_p;
                    }

                    for i in 0..(vs.len() - 1) {
                        let dv = vs.at(i + 1) - vs.at(i);

                        total += (dv * dv) * gc;
                    }

                    total
                },
                &mut grad,
            )
            .unwrap();

        // Warm iterations must never grow tape or adjoint capacity.
        assert_eq!(ws.tape_capacity(), initial_tape_cap);
        assert_eq!(ws.adjoint_capacity(), initial_adj_cap);

        let v_si: Vec<f64> = voltages.iter().map(|v| v.in_unit(volt)).collect();
        let vt_si = v_t.in_unit(volt);
        let is_si = i_s.in_unit(ampere);
        let gc_si = g_c.in_unit(siemens);

        let mut expected_power = 0.0_f64;

        for (i, &vi) in v_si.iter().enumerate() {
            let r_i = 10.0 + 0.05 * (i as f64);
            let ratio = vi / vt_si;

            expected_power += vi * vi / r_i + is_si * vi * ratio.exp_m1();

            if i + 1 < N {
                let dv = v_si[i + 1] - vi;
                expected_power += gc_si * dv * dv;
            }
        }

        assert_close_f64(
            power.in_unit(watt),
            expected_power,
            1e-13,
            &format!("iter={iter} total power"),
        );

        for i in 0..N {
            let vi = v_si[i];
            let r_i = 10.0 + 0.05 * (i as f64);
            let ratio = vi / vt_si;

            let mut exact = 2.0 * vi / r_i + is_si * (ratio.exp_m1() + ratio * ratio.exp());

            if i > 0 {
                exact += 2.0 * gc_si * (vi - v_si[i - 1]);
            }

            if i + 1 < N {
                exact -= 2.0 * gc_si * (v_si[i + 1] - vi);
            }

            assert_close_f64(grad[i], exact, 1e-13, &format!("iter={iter} dP/dV[{i}]"));
        }
    }

    // Verify self-sizing ReverseWorkspace::new() also stabilizes after first warm pass.
    let voltages: Vec<Voltage> = (0..N)
        .map(|i| (0.15 + 0.0003 * (i as f64)) * volt)
        .collect();
    let mut auto_ws = ReverseWorkspace::<f64>::new();
    let mut warm_tape_cap = 0_usize;
    let mut warm_adj_cap = 0_usize;

    for iter in 0..5 {
        auto_ws
            .gradient_dynamic_into(
                &voltages,
                |tape, vs| {
                    let gc = tape.constant(g_c);
                    let mut total = tape.constant(0.0 * watt);

                    for v in &vs {
                        total += (v * v) * gc;
                    }

                    total
                },
                &mut grad,
            )
            .unwrap();

        if iter == 0 {
            warm_tape_cap = auto_ws.tape_capacity();
            warm_adj_cap = auto_ws.adjoint_capacity();
        } else {
            assert_eq!(auto_ws.tape_capacity(), warm_tape_cap);
            assert_eq!(auto_ws.adjoint_capacity(), warm_adj_cap);
        }
    }

    // Verify one-shot gradient_reverse_dynamic, partial::<Current>, and directional_derivative.
    let dyn_grad: DynamicGradient<Voltage, Power> =
        gradient_reverse_dynamic(&voltages, |tape, vs| {
            let gc = tape.constant(g_c);
            let mut total = tape.constant(0.0 * watt);

            for i in 0..vs.len() {
                let vi = vs.at(i);
                let r_i = tape.constant((10.0 + 0.05 * (i as f64)) * ohm);
                total += (vi * vi) / r_i;
            }

            for i in 0..(vs.len() - 1) {
                let dv = vs.at(i + 1) - vs.at(i);
                total += (dv * dv) * gc;
            }

            total
        })
        .unwrap();

    assert_eq!(dyn_grad.len(), N);
    assert!(!dyn_grad.is_empty());
    assert!(dyn_grad.partial::<Current>(N).is_none());

    let p0: Current = dyn_grad.partial(0).unwrap();
    let v0 = voltages[0].in_unit(volt);
    let v1 = voltages[1].in_unit(volt);
    let expected_i0 = 2.0 * v0 / 10.0 - 2.0 * g_c.in_unit(siemens) * (v1 - v0);

    assert_close_f64(
        p0.in_unit(ampere),
        expected_i0,
        1e-13,
        "partial::<Current>(0)",
    );

    let dv: Vec<Voltage> = (0..N)
        .map(|i| (0.001 * if i % 2 == 0 { 1.0 } else { -1.0 }) * volt)
        .collect();
    let dir_p = dyn_grad.directional_derivative(&dv).unwrap();
    let expected_dir: f64 = dyn_grad
        .gradient_si()
        .iter()
        .zip(&dv)
        .map(|(&g, &d)| g * d.in_unit(volt))
        .sum();

    assert_close_f64(
        dir_p.in_unit(watt),
        expected_dir,
        1e-13,
        "dynamic directional_derivative",
    );
}

#[test]
fn scratch_zero_alloc_reverse_ad_and_capacity_exceeded() {
    let mut nodes = [TapeNode::<f64>::empty(); 64];
    let mut adjoints = [0.0_f64; 64];
    let tape = TypedReverseTape::from_scratch(&mut nodes);

    assert!(tape.is_empty());
    assert_eq!(tape.capacity(), 64);
    assert!(!tape.overflowed());

    // Push inputs into caller stack scratch via vars_into + var_scratch.
    let lengths = [3.0 * meter, -4.0 * meter];
    let mut var_buf = tape.var_scratch::<2>();
    let rev_lengths = tape.vars_into(&lengths, &mut var_buf).unwrap();

    assert_eq!(rev_lengths.len(), 2);
    assert!(!rev_lengths.is_empty());
    assert!(rev_lengths.get(2).is_none());

    let x = rev_lengths.get(0).unwrap();
    let y = rev_lengths.at(1);
    let area = x * x;
    let side: RevQuantity<'_, '_, Length> = area.sqrt();
    let diag = x.hypot(y);
    let combined = side + y.abs() + diag * 2.0 - (-x).div_scalar(4.0);

    // f(x, y) = |x| + |y| + 2 * hypot(x, y) + x / 4 at (3, -4):
    //   f = 3 + 4 + 10 + 0.75 = 17.75
    //   df/dx = 1 + 2 * (3/5) + 0.25 = 2.45
    //   df/dy = -1 + 2 * (-4/5) = -2.6
    let mut grad = [0.0_f64; 2];
    tape.gradient_with_scratch(rev_lengths.raw_vars(), combined, &mut adjoints, &mut grad)
        .unwrap();

    assert_close_f64(
        combined.value().in_unit(meter),
        17.75,
        1e-14,
        "scratch primal",
    );
    assert_close_f64(grad[0], 2.45, 1e-13, "scratch df/dx");
    assert_close_f64(grad[1], -2.6, 1e-13, "scratch df/dy");

    // Verify backward_into directly.
    tape.backward_into(combined, &mut adjoints).unwrap();
    assert_close_f64(adjoints[x.id()], 2.45, 1e-13, "backward_into x");
    assert_close_f64(adjoints[y.id()], -2.6, 1e-13, "backward_into y");

    // LengthMismatch on vars_into, backward_into, and gradient_with_scratch.
    let mut short_var_buf = tape.var_scratch::<1>();

    assert_eq!(
        tape.vars_into(&lengths, &mut short_var_buf).unwrap_err(),
        ReverseError::LengthMismatch {
            expected: 2,
            actual: 1,
        }
    );

    let mut short_adj = [0.0_f64; 2];

    assert_eq!(
        tape.backward_into(combined, &mut short_adj),
        Err(ReverseError::LengthMismatch {
            expected: tape.len(),
            actual: 2,
        })
    );

    let mut short_grad = [0.0_f64; 1];

    assert_eq!(
        tape.gradient_with_scratch(
            rev_lengths.raw_vars(),
            combined,
            &mut adjoints,
            &mut short_grad
        ),
        Err(ReverseError::LengthMismatch {
            expected: 2,
            actual: 1,
        })
    );

    // InvalidVariable after reset.
    tape.reset();
    assert!(tape.is_empty());
    assert_eq!(
        tape.backward_into(combined, &mut adjoints),
        Err(ReverseError::InvalidVariable {
            id: combined.id(),
            len: 0,
        })
    );

    // Overflowing tiny stack scratch returns CapacityExceeded without panicking.
    let mut tiny_nodes = [TapeNode::<f64>::empty(); 2];
    let small = TypedReverseTape::from_scratch(&mut tiny_nodes);
    let a = small.var(1.0 * meter);
    let b = small.var(2.0 * meter);
    let c = a + b;

    assert!(small.overflowed());
    assert_eq!(
        small.backward_into(c, &mut adjoints),
        Err(ReverseError::CapacityExceeded { capacity: 2 })
    );
    assert_eq!(
        small.gradient_with_scratch(&[a.raw(), b.raw()], c, &mut adjoints, &mut grad),
        Err(ReverseError::CapacityExceeded { capacity: 2 })
    );
}

#[cfg(feature = "alloc")]
quantity_space! {
    struct SinglePrecisionState {
        resistance: thaum::f32::Resistance,
        voltage: thaum::f32::Voltage,
        angle: thaum::f32::Angle,
    }
}

#[cfg(feature = "alloc")]
#[test]
fn f32_precision_angle_trig_recip_elementary_and_checkpoint_rewind() {
    // 1. f32 precision reverse AD with Angle trig and Resistance::recip -> ElectricalConductance.
    let state32: SinglePrecisionState = SinglePrecisionState {
        resistance: 5.0_f32 * thaum::f32::ohm,
        voltage: 10.0_f32 * thaum::f32::volt,
        angle: 30.0_f32 * thaum::f32::degree,
    };

    let grad32: TypedGradient<SinglePrecisionState, thaum::f32::Power> =
        gradient_reverse(state32, |_tape, vars| {
            let r = RevQuantity::<thaum::f32::Resistance>::from_raw(vars[0]);
            let v = RevQuantity::<thaum::f32::Voltage>::from_raw(vars[1]);
            let theta = RevQuantity::<thaum::f32::Angle>::from_raw(vars[2]);

            let g: RevQuantity<'_, '_, thaum::f32::ElectricalConductance> = r.recip();
            let (s, c) = theta.sin_cos();
            let t = theta.tan();
            let factor = s + c + 0.5_f32 * t;

            ((v * v) * g) * factor
        })
        .unwrap();

    let r0 = 5.0_f64;
    let v0 = 10.0_f64;
    let th = 30.0_f64.to_radians();
    let factor = th.sin() + th.cos() + 0.5 * th.tan();
    let dfactor = th.cos() - th.sin() + 0.5 / (th.cos() * th.cos());
    let p_base = (v0 * v0) / r0;

    assert_close_f32(
        grad32.value().in_unit(thaum::f32::watt),
        (p_base * factor) as f32,
        1e-5,
        "f32 primal power",
    );
    assert_close_f32(
        grad32.entry_si(0),
        (-(v0 * v0) / (r0 * r0) * factor) as f32,
        1e-5,
        "f32 dP/dR",
    );
    assert_close_f32(
        grad32.entry_si(1),
        ((2.0 * v0 / r0) * factor) as f32,
        1e-5,
        "f32 dP/dV",
    );
    assert_close_f32(
        grad32.entry_si(2),
        (p_base * dfactor) as f32,
        1e-5,
        "f32 dP/dtheta",
    );

    // 2. f64 Resistance::recip and scalar left division `1.0 / r` -> ElectricalConductance.
    let tape = TypedReverseTape::<f64>::with_capacity(256);
    let mut adj = Vec::with_capacity(256);
    let mut g1 = [0.0_f64; 1];

    let r_var = tape.var(8.0 * ohm);
    let cond: RevQuantity<'_, '_, ElectricalConductance> = r_var.recip();
    let cond_left: RevQuantity<'_, '_, ElectricalConductance> = tape.constant(1.0_f64) / r_var;

    tape.gradient_into(&[r_var.raw()], cond, &mut adj, &mut g1)
        .unwrap();
    assert_close_f64(cond.value().in_unit(siemens), 0.125, 1e-14, "recip value");
    assert_close_f64(g1[0], -1.0 / 64.0, 1e-14, "recip dG/dR");

    tape.gradient_into(&[r_var.raw()], cond_left, &mut adj, &mut g1)
        .unwrap();
    assert_close_f64(
        cond_left.value().in_unit(siemens),
        0.125,
        1e-14,
        "1/R value",
    );
    assert_close_f64(g1[0], -1.0 / 64.0, 1e-14, "1/R dG/dR");

    // 3. f64 Angle trig methods (sin, cos, sin_cos, tan).
    let angle_var = tape.var(40.0 * degree);
    let rad = 40.0_f64.to_radians();
    let (s_ang, c_ang) = angle_var.sin_cos();
    let trig_combo = angle_var.sin() + angle_var.cos() * 2.0 + s_ang - c_ang + angle_var.tan();

    tape.gradient_into(&[angle_var.raw()], trig_combo, &mut adj, &mut g1)
        .unwrap();

    let exact_trig_d = 2.0 * rad.cos() - rad.sin() + 1.0 / (rad.cos() * rad.cos());

    assert_close_f64(g1[0], exact_trig_d, 1e-13, "f64 angle trig derivative");

    // 4. Dimensionless elementary functions on Number<f64> and f64.
    let check_unary =
        |x_val: f64,
         f_num: for<'t> fn(
            RevQuantity<'t, 'static, Number>,
        ) -> RevQuantity<'t, 'static, Number>,
         f_f64: for<'t> fn(RevQuantity<'t, 'static, f64>) -> RevQuantity<'t, 'static, f64>,
         exact_deriv: f64,
         name: &str| {
            let local_tape = TypedReverseTape::<f64>::with_capacity(32);
            let mut local_adj = Vec::with_capacity(32);
            let mut dg = [0.0_f64; 1];

            let xn = local_tape.var(Number::from(x_val));
            let yn = f_num(xn);
            local_tape
                .gradient_into(&[xn.raw()], yn, &mut local_adj, &mut dg)
                .unwrap();
            assert_close_f64(dg[0], exact_deriv, 1e-13, &format!("Number {name}"));

            local_tape.reset();

            let xf = local_tape.var(x_val);
            let yf = f_f64(xf);
            local_tape
                .gradient_into(&[xf.raw()], yf, &mut local_adj, &mut dg)
                .unwrap();
            assert_close_f64(dg[0], exact_deriv, 1e-13, &format!("f64 {name}"));
        };

    let ln2 = core::f64::consts::LN_2;
    let ln10 = core::f64::consts::LN_10;
    let two_over_sqrt_pi = core::f64::consts::FRAC_2_SQRT_PI;

    let x = 0.6_f64;
    check_unary(x, |u| u.sqrt(), |u| u.sqrt(), 0.5 / x.sqrt(), "sqrt");
    check_unary(
        x,
        |u| u.cbrt(),
        |u| u.cbrt(),
        1.0 / (3.0 * x.cbrt().powi(2)),
        "cbrt",
    );
    check_unary(x, |u| u.powi(3), |u| u.powi(3), 3.0 * x * x, "powi(3)");
    check_unary(
        x,
        |u| u.powf(2.5),
        |u| u.powf(2.5),
        2.5 * x.powf(1.5),
        "powf(2.5)",
    );
    check_unary(x, |u| u.exp(), |u| u.exp(), x.exp(), "exp");
    check_unary(x, |u| u.exp2(), |u| u.exp2(), x.exp2() * ln2, "exp2");
    check_unary(x, |u| u.exp_m1(), |u| u.exp_m1(), x.exp(), "exp_m1");
    check_unary(x, |u| u.ln(), |u| u.ln(), 1.0 / x, "ln");
    check_unary(x, |u| u.ln_1p(), |u| u.ln_1p(), 1.0 / (1.0 + x), "ln_1p");
    check_unary(x, |u| u.log2(), |u| u.log2(), 1.0 / (x * ln2), "log2");
    check_unary(x, |u| u.log10(), |u| u.log10(), 1.0 / (x * ln10), "log10");
    check_unary(x, |u| u.sin(), |u| u.sin(), x.cos(), "sin");
    check_unary(x, |u| u.cos(), |u| u.cos(), -x.sin(), "cos");
    check_unary(
        x,
        |u| {
            let (s, c) = u.sin_cos();
            s + c
        },
        |u| {
            let (s, c) = u.sin_cos();
            s + c
        },
        x.cos() - x.sin(),
        "sin_cos",
    );
    check_unary(
        x,
        |u| u.tan(),
        |u| u.tan(),
        1.0 / (x.cos() * x.cos()),
        "tan",
    );
    check_unary(
        x,
        |u| u.asin(),
        |u| u.asin(),
        1.0 / (1.0 - x * x).sqrt(),
        "asin",
    );
    check_unary(
        x,
        |u| u.acos(),
        |u| u.acos(),
        -1.0 / (1.0 - x * x).sqrt(),
        "acos",
    );
    check_unary(x, |u| u.atan(), |u| u.atan(), 1.0 / (1.0 + x * x), "atan");
    check_unary(x, |u| u.sinh(), |u| u.sinh(), x.cosh(), "sinh");
    check_unary(x, |u| u.cosh(), |u| u.cosh(), x.sinh(), "cosh");
    check_unary(
        x,
        |u| u.tanh(),
        |u| u.tanh(),
        1.0 / (x.cosh() * x.cosh()),
        "tanh",
    );
    check_unary(
        x,
        |u| u.asinh(),
        |u| u.asinh(),
        1.0 / (1.0 + x * x).sqrt(),
        "asinh",
    );
    check_unary(
        1.8,
        |u| u.acosh(),
        |u| u.acosh(),
        1.0 / (1.8_f64 * 1.8 - 1.0).sqrt(),
        "acosh",
    );
    check_unary(
        x,
        |u| u.atanh(),
        |u| u.atanh(),
        1.0 / (1.0 - x * x),
        "atanh",
    );
    check_unary(
        x,
        |u| u.erf(),
        |u| u.erf(),
        two_over_sqrt_pi * (-x * x).exp(),
        "erf",
    );
    check_unary(
        x,
        |u| u.erfc(),
        |u| u.erfc(),
        -two_over_sqrt_pi * (-x * x).exp(),
        "erfc",
    );

    // Binary elementary ops: pow_var and atan2.
    let bin_grad =
        gradient_reverse_dynamic(&[Number::from(1.7_f64), Number::from(2.3_f64)], |_, xs| {
            let a = xs.at(0);
            let b = xs.at(1);

            a.pow_var(b) + a.atan2(b)
        })
        .unwrap();
    let (a0, b0) = (1.7_f64, 2.3_f64);
    let r2 = a0 * a0 + b0 * b0;
    let exact_da = b0 * a0.powf(b0 - 1.0) + b0 / r2;
    let exact_db = a0.powf(b0) * a0.ln() - a0 / r2;

    assert_close_f64(bin_grad.gradient_si[0], exact_da, 1e-13, "pow_var+atan2 da");
    assert_close_f64(bin_grad.gradient_si[1], exact_db, 1e-13, "pow_var+atan2 db");

    // 5. Checkpoint / rewind sharing input variables across multiple objectives.
    let cp_tape = TypedReverseTape::<f64>::with_capacity(64);
    let cp_cap = cp_tape.capacity();
    let mut cp_adj = Vec::with_capacity(64);
    let mut cp_grad = [0.0_f64; 3];

    let xs = cp_tape.vars_slice(&[2.0 * volt, 3.0 * volt, 5.0 * volt]);
    let cp = cp_tape.checkpoint();

    assert_eq!(cp.len(), 3);
    assert!(!cp.is_empty());

    let r_load = cp_tape.constant(2.0 * ohm);
    let obj1 = (xs.at(0) * xs.at(0) + xs.at(1) * xs.at(1) + xs.at(2) * xs.at(2)) / r_load;

    cp_tape
        .gradient_into(xs.raw_vars(), obj1, &mut cp_adj, &mut cp_grad)
        .unwrap();
    assert_close_f64(cp_grad[0], 2.0, 1e-14, "cp obj1 g0");
    assert_close_f64(cp_grad[1], 3.0, 1e-14, "cp obj1 g1");
    assert_close_f64(cp_grad[2], 5.0, 1e-14, "cp obj1 g2");

    cp_tape.rewind(cp);
    assert_eq!(cp_tape.len(), cp.len());

    let obj2 = xs.at(0) * 4.0 - xs.at(2) * 7.0;

    cp_tape
        .gradient_into(xs.raw_vars(), obj2, &mut cp_adj, &mut cp_grad)
        .unwrap();
    assert_eq!(cp_tape.capacity(), cp_cap);
    assert_close_f64(cp_grad[0], 4.0, 1e-14, "cp obj2 g0");
    assert_close_f64(cp_grad[1], 0.0, 1e-14, "cp obj2 g1");
    assert_close_f64(cp_grad[2], -7.0, 1e-14, "cp obj2 g2");
}

#[cfg(feature = "alloc")]
#[derive(Clone, Copy, Debug)]
struct EmptySpace;

#[cfg(feature = "alloc")]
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

#[cfg(feature = "alloc")]
#[test]
fn error_paths_nonfinite_empty_mismatch_and_fallible_try() {
    let mut ws = ReverseWorkspace::<f64>::new();

    // EmptySpace on space and dynamic entry points.
    assert_eq!(
        gradient_reverse::<EmptySpace, f64>(EmptySpace, |tape, _| tape.constant(1.0)),
        Err(DifferentiationError::EmptySpace)
    );
    assert_eq!(
        try_gradient_reverse::<EmptySpace, f64, &str>(EmptySpace, |tape, _| Ok(tape.constant(1.0))),
        Err(LinearizationError::Differentiation(
            DifferentiationError::EmptySpace
        ))
    );
    assert_eq!(
        gradient_reverse_dynamic::<Voltage, Power>(&[], |tape, _| tape.constant(0.0 * watt)),
        Err(DifferentiationError::EmptySpace)
    );
    assert_eq!(
        try_gradient_reverse_dynamic::<Voltage, Power, &str>(&[], |tape, _| {
            Ok(tape.constant(0.0 * watt))
        }),
        Err(LinearizationError::Differentiation(
            DifferentiationError::EmptySpace
        ))
    );
    assert_eq!(
        ws.gradient_dynamic_into::<Voltage, Power>(
            &[],
            |tape, _| tape.constant(0.0 * watt),
            &mut []
        ),
        Err(DifferentiationError::EmptySpace)
    );

    // NonFinite inputs, primal outputs, and derivatives leave grad_out untouched.
    let sentinel = [99.0_f64, -88.0_f64];
    let mut grad_buf = sentinel;

    assert_eq!(
        ws.gradient_dynamic_into(
            &[f64::NAN * volt, 2.0 * volt],
            |_, vs| vs.at(0) + vs.at(1),
            &mut grad_buf
        ),
        Err(DifferentiationError::NonFinite)
    );
    assert_eq!(grad_buf, sentinel);

    assert_eq!(
        ws.gradient_dynamic_into(
            &[f64::INFINITY * volt, 2.0 * volt],
            |_, vs| vs.at(0) + vs.at(1),
            &mut grad_buf
        ),
        Err(DifferentiationError::NonFinite)
    );
    assert_eq!(grad_buf, sentinel);

    // Non-finite primal output: ln(-1.0) = NaN.
    assert_eq!(
        ws.gradient_dynamic_into(
            &[-1.0_f64, 2.0_f64],
            |_, xs| xs.at(0).ln() + xs.at(1),
            &mut grad_buf
        ),
        Err(DifferentiationError::NonFinite)
    );
    assert_eq!(grad_buf, sentinel);

    // Finite primal with non-finite derivative: sqrt(0.0) has primal 0.0 and derivative +inf.
    assert_eq!(
        ws.gradient_dynamic_into(
            &[0.0_f64, 2.0_f64],
            |_, xs| xs.at(0).sqrt() + xs.at(1),
            &mut grad_buf
        ),
        Err(DifferentiationError::NonFinite)
    );
    assert_eq!(grad_buf, sentinel);

    // Mismatched grad_out length returns InvalidStep without modifying grad_out.
    let mut short_grad = [42.0_f64];

    assert_eq!(
        ws.gradient_dynamic_into(
            &[1.0 * volt, 2.0 * volt],
            |_, vs| vs.at(0) + vs.at(1),
            &mut short_grad
        ),
        Err(DifferentiationError::InvalidStep)
    );
    assert_eq!(short_grad, [42.0_f64]);

    // DynamicGradient::directional_derivative rejects length mismatch and non-finite steps.
    let dyn_g =
        gradient_reverse_dynamic(&[2.0 * volt, 3.0 * volt], |_, vs| vs.at(0) + vs.at(1)).unwrap();

    assert_eq!(
        dyn_g.directional_derivative(&[1.0 * volt]),
        Err(DifferentiationError::InvalidStep)
    );
    assert_eq!(
        dyn_g.directional_derivative(&[f64::NAN * volt, 1.0 * volt]),
        Err(DifferentiationError::NonFinite)
    );

    // Fallible try_* entry points preserve custom model errors.
    let state: ElectroMechState = ElectroMechState {
        mass: 1.0 * kilogram,
        velocity: 2.0 * meter_per_second,
        height: 3.0 * meter,
        angle: 10.0 * degree,
        voltage: 5.0 * volt,
        resistance: 10.0 * ohm,
    };

    assert_eq!(
        try_gradient_reverse::<ElectroMechState, Energy, &str>(state, |_, _| Err("domain_breach")),
        Err(LinearizationError::Model("domain_breach"))
    );
    assert_eq!(
        try_gradient_reverse_dynamic::<Voltage, Power, u32>(&[1.0 * volt], |_, _| Err(404)),
        Err(LinearizationError::Model(404))
    );
    assert_eq!(
        ws.try_gradient_space::<ElectroMechState, Energy, &str>(state, |_, _| Err("space_fail")),
        Err(LinearizationError::Model("space_fail"))
    );
    assert_eq!(
        ws.try_gradient_dynamic_into::<Voltage, Power, &str>(
            &[1.0 * volt, 2.0 * volt],
            |_, _| Err("dyn_fail"),
            &mut grad_buf
        ),
        Err(LinearizationError::Model("dyn_fail"))
    );
    assert_eq!(grad_buf, sentinel);
}

#[cfg(feature = "std")]
#[test]
fn warm_reverse_workspace_gradient_dynamic_into_performs_zero_heap_allocations() {
    for &n in &[16_usize, 200, 1_000] {
        let mut ws = ReverseWorkspace::<f64>::with_capacity(n * 8);
        let voltages: Vec<Voltage> = (0..n).map(|i| (0.5 + 0.001 * (i as f64)) * volt).collect();
        let mut grad = vec![0.0_f64; n];
        let g_c = 0.05 * siemens;

        // Warm-up call populates any initial adjoint buffer length.
        let p_warm: Power = ws
            .gradient_dynamic_into(
                &voltages,
                |tape, vs| {
                    let gc = tape.constant(g_c);
                    let mut total = tape.constant(0.0 * watt);

                    for v in &vs {
                        total += (v * v) * gc;
                    }

                    total
                },
                &mut grad,
            )
            .unwrap();

        // Subsequent warm calls must perform strictly 0 heap allocations.
        let (p_hot, allocs_hot) = alloc_counter::count_allocs(|| {
            ws.gradient_dynamic_into(
                &voltages,
                |tape, vs| {
                    let gc = tape.constant(g_c);
                    let mut total = tape.constant(0.0 * watt);

                    for v in &vs {
                        total += (v * v) * gc;
                    }

                    total
                },
                &mut grad,
            )
            .unwrap()
        });

        assert_eq!(
            allocs_hot, 0,
            "expected 0 heap allocations in warm gradient_dynamic_into (n={n}), observed {allocs_hot}"
        );
        assert_close_f64(
            p_hot.in_unit(watt),
            p_warm.in_unit(watt),
            1e-14,
            "zero-alloc primal match",
        );

        for (i, &v) in voltages.iter().enumerate() {
            assert_close_f64(
                grad[i],
                2.0 * g_c.in_unit(siemens) * v.in_unit(volt),
                1e-13,
                &format!("zero-alloc grad[{i}] (n={n})"),
            );
        }

        // Fallible try_gradient_dynamic_into must also perform strictly 0 heap allocations.
        let (p_try, allocs_try) = alloc_counter::count_allocs(|| {
            ws.try_gradient_dynamic_into::<Voltage, Power, core::convert::Infallible>(
                &voltages,
                |tape, vs| {
                    let gc = tape.constant(g_c);
                    let mut total = tape.constant(0.0 * watt);

                    for i in 0..vs.len() {
                        let vi = vs.at(i);
                        total += (vi * vi) * gc;
                    }

                    Ok(total)
                },
                &mut grad,
            )
            .unwrap()
        });

        assert_eq!(
            allocs_try, 0,
            "expected 0 heap allocations in warm try_gradient_dynamic_into (n={n}), observed {allocs_try}"
        );
        assert_close_f64(
            p_try.in_unit(watt),
            p_warm.in_unit(watt),
            1e-14,
            "zero-alloc try primal match",
        );
    }
}
