//! Integration tests for expr stl and pi.

use std::collections::BTreeMap;

use thaum::f64::*;
use thaum::parsing::Dimension;
use thaum::{DynQuantity, quantity_space};
use thaum_autodiff::{RevQuantity, TapeNode, TypedGradient, TypedReverseTape, gradient_reverse};
use thaum_expr::{
    CompareOp, DimEnv, Expr, ExprError, PiVariable, RationalExponent, StlFormula, StlPredicate,
    StlTrace, TimeInterval, TypedExpr, solve_buckingham_pi, solve_buckingham_pi_with_repeating,
};

fn assert_close(actual: f64, expected: f64, rel_tol: f64, label: &str) {
    let scale = expected.abs().max(1.0);
    let err = (actual - expected).abs();

    assert!(
        err <= rel_tol * scale,
        "{label}: actual={actual:.17e}, expected={expected:.17e}, err={err:.3e}, limit={:.3e}",
        rel_tol * scale
    );
}

fn dyn_map(entries: &[(&str, DynQuantity)]) -> BTreeMap<String, DynQuantity> {
    entries
        .iter()
        .map(|(k, v)| ((*k).to_owned(), v.clone()))
        .collect()
}

#[test]
fn compile_time_unit_mismatch_and_domain_type_rejections() {
    let env = DimEnv::new()
        .bind("V", Dimension::VOLTAGE)
        .bind("I", Dimension::CURRENT)
        .bind("R", Dimension::RESISTANCE)
        .bind("C", Dimension::CAPACITANCE);

    assert!(matches!(
        TypedExpr::compile("V + I", &env),
        Err(ExprError::DimensionMismatch {
            op: "+",
            lhs: Dimension::VOLTAGE,
            rhs: Dimension::CURRENT
        })
    ));

    assert!(matches!(
        TypedExpr::compile("R - C", &env),
        Err(ExprError::DimensionMismatch {
            op: "-",
            lhs: Dimension::RESISTANCE,
            rhs: Dimension::CAPACITANCE
        })
    ));

    assert!(matches!(
        TypedExpr::compile("sin(V)", &env),
        Err(ExprError::NonDimensionlessArgument {
            func: "sin",
            actual: Dimension::VOLTAGE
        })
    ));

    assert!(matches!(
        TypedExpr::compile("exp(R)", &env),
        Err(ExprError::NonDimensionlessArgument {
            func: "exp",
            actual: Dimension::RESISTANCE
        })
    ));

    assert!(matches!(
        TypedExpr::compile("db20(V)", &env),
        Err(ExprError::NonDimensionlessArgument {
            func: "db20",
            actual: Dimension::VOLTAGE
        })
    ));

    assert!(matches!(
        TypedExpr::compile("sqrt(V)", &env),
        Err(ExprError::FractionalDimensionExponent {
            dimension: Dimension::VOLTAGE,
            divisor: 2
        })
    ));

    assert!(matches!(
        TypedExpr::compile("V^I", &env),
        Err(ExprError::NonDimensionlessArgument {
            func: "^",
            actual: Dimension::CURRENT
        })
    ));

    assert!(matches!(
        TypedExpr::compile("V^0.5", &env),
        Err(ExprError::NonDimensionlessArgument {
            func: "^",
            actual: Dimension::VOLTAGE
        })
    ));

    assert!(matches!(
        TypedExpr::compile("unknown_var + V", &env),
        Err(ExprError::UnknownVariable(ref name)) if name == "unknown_var"
    ));
}

#[test]
fn compound_physical_expressions_and_si_spice_literals() {
    let env = DimEnv::new()
        .bind("V", Dimension::VOLTAGE)
        .bind("R", Dimension::RESISTANCE)
        .bind("L", Dimension::INDUCTANCE)
        .bind("C", Dimension::CAPACITANCE)
        .bind("V_out", Dimension::VOLTAGE)
        .bind("V_in", Dimension::VOLTAGE);

    let power = TypedExpr::compile("V^2 / R", &env).unwrap();
    assert_eq!(power.dimension(), Dimension::POWER);

    let f0 = TypedExpr::compile("1 / (2 * pi * sqrt(L * C))", &env).unwrap();
    assert_eq!(f0.dimension(), Dimension::INVERSE_TIME);

    let gain_db = TypedExpr::compile("db20(V_out / V_in)", &env).unwrap();
    assert_eq!(gain_db.dimension(), Dimension::DIMENSIONLESS);

    let values = dyn_map(&[
        ("V", DynQuantity::from(12.0 * volt)),
        ("R", DynQuantity::from(4.0 * ohm)),
        ("L", DynQuantity::from(10e-6 * henry)),
        ("C", DynQuantity::from(100e-12 * farad)),
        ("V_out", DynQuantity::from(10.0 * volt)),
        ("V_in", DynQuantity::from(1.0 * volt)),
    ]);

    assert_close(power.evaluate(&values).unwrap().si(), 36.0, 1e-14, "V^2/R");
    assert_close(
        f0.evaluate(&values).unwrap().si(),
        1.0 / (2.0 * std::f64::consts::PI * (10e-6_f64 * 100e-12_f64).sqrt()),
        1e-14,
        "LC resonance",
    );
    assert_close(
        gain_db.evaluate(&values).unwrap().si(),
        20.0,
        1e-14,
        "db20 gain",
    );

    // Physical literals (both spaced SI and attached SPICE spellings) and disambiguation vs variables.
    let lit_power = TypedExpr::compile("(3.3 V)^2 / 10kohm + 1 mW", &env).unwrap();
    assert_eq!(lit_power.dimension(), Dimension::POWER);
    assert_close(
        lit_power.evaluate(&BTreeMap::new()).unwrap().si(),
        3.3 * 3.3 / 10_000.0 + 1e-3,
        1e-14,
        "SPICE/SI power literal",
    );

    let rc_tau = TypedExpr::compile("10 kOhm * 4.7pF + 2 ns", &env).unwrap();
    assert_eq!(rc_tau.dimension(), Dimension::TIME);
    assert_close(
        rc_tau.evaluate(&BTreeMap::new()).unwrap().si(),
        10_000.0 * 4.7e-12 + 2e-9,
        1e-14,
        "RC literal tau",
    );

    let mixed_var_vs_lit = TypedExpr::compile("10 * V + 3.3 V", &env).unwrap();
    assert_eq!(mixed_var_vs_lit.dimension(), Dimension::VOLTAGE);
    assert_close(
        mixed_var_vs_lit.evaluate(&values).unwrap().si(),
        123.3,
        1e-14,
        "10 * V + 3.3 V",
    );

    let rf_period = TypedExpr::compile("1 / 100 MHz", &env).unwrap();
    assert_eq!(rf_period.dimension(), Dimension::TIME);
    assert_close(
        rf_period.evaluate(&BTreeMap::new()).unwrap().si(),
        1e-8,
        1e-14,
        "1 / 100 MHz",
    );

    let ohm_drop = TypedExpr::compile("1.2 mA * 50 ohm", &env).unwrap();
    assert_eq!(ohm_drop.dimension(), Dimension::VOLTAGE);
    assert_close(
        ohm_drop.evaluate(&BTreeMap::new()).unwrap().si(),
        0.06,
        1e-14,
        "1.2 mA * 50 ohm",
    );

    let len_lit = TypedExpr::compile("10 nm * 2", &env).unwrap();
    assert_eq!(len_lit.dimension(), Dimension::LENGTH);
    assert_close(
        len_lit.evaluate(&BTreeMap::new()).unwrap().si(),
        20e-9,
        1e-14,
        "10 nm * 2",
    );

    // Variable binding shadows built-in constant `e`.
    let env_charge = DimEnv::new().bind("e", Dimension::CHARGE);
    let q_expr = TypedExpr::compile("2 * e", &env_charge).unwrap();
    assert_eq!(q_expr.dimension(), Dimension::CHARGE);
}

#[test]
fn algebraic_simplification_preserves_dimensions_and_identities() {
    let env = DimEnv::new()
        .bind("V", Dimension::VOLTAGE)
        .bind("R", Dimension::RESISTANCE);

    let zero_sub = TypedExpr::compile("V - V", &env).unwrap().simplify();
    assert_eq!(zero_sub.dimension(), Dimension::VOLTAGE);
    assert!(
        matches!(zero_sub.expr(), Expr::Const(q) if q.si() == 0.0 && q.dimension() == Dimension::VOLTAGE)
    );

    let zero_mul = TypedExpr::compile("0 * V", &env).unwrap().simplify();
    assert_eq!(zero_mul.dimension(), Dimension::VOLTAGE);
    assert!(
        matches!(zero_mul.expr(), Expr::Const(q) if q.si() == 0.0 && q.dimension() == Dimension::VOLTAGE)
    );

    let zero_div = TypedExpr::compile("(0 V) / R", &env).unwrap().simplify();
    assert_eq!(zero_div.dimension(), Dimension::CURRENT);
    assert!(
        matches!(zero_div.expr(), Expr::Const(q) if q.si() == 0.0 && q.dimension() == Dimension::CURRENT)
    );

    let identities = TypedExpr::compile("--(V * 1 / 1 + 0 V)^1", &env)
        .unwrap()
        .simplify();
    assert_eq!(identities.dimension(), Dimension::VOLTAGE);
    assert_eq!(identities.expr(), &Expr::Var("V".to_owned()));

    let pow_zero = TypedExpr::compile("V^0", &env).unwrap().simplify();
    assert_eq!(pow_zero.dimension(), Dimension::DIMENSIONLESS);
    assert!(
        matches!(pow_zero.expr(), Expr::Const(q) if q.si() == 1.0 && q.dimension() == Dimension::DIMENSIONLESS)
    );

    // Multiplying by `1 m` must NOT drop the length dimension!
    let scaled = TypedExpr::compile("V * 1 m", &env).unwrap().simplify();
    assert_eq!(scaled.dimension(), Dimension::VOLTAGE_LENGTH);
}

quantity_space! {
    struct PowerDividerState {
        v_in: Voltage,
        r_top: Resistance,
        r_bot: Resistance,
    }
}

#[test]
fn symbolic_diff_matches_thaum_autodiff_gradient_reverse_power_divider() {
    let env = DimEnv::new()
        .bind("v_in", Dimension::VOLTAGE)
        .bind("r_top", Dimension::RESISTANCE)
        .bind("r_bot", Dimension::RESISTANCE);

    // Power dissipated in bottom resistor of a voltage divider:
    // P_bot = (v_in * r_bot / (r_top + r_bot))^2 / r_bot
    let expr = TypedExpr::compile("(v_in * r_bot / (r_top + r_bot))^2 / r_bot", &env).unwrap();
    assert_eq!(expr.dimension(), Dimension::POWER);

    let d_vin = expr.differentiate("v_in").unwrap();
    let d_rtop = expr.differentiate("r_top").unwrap();
    let d_rbot = expr.differentiate("r_bot").unwrap();

    assert_eq!(d_vin.dimension(), Dimension::CURRENT);
    assert_eq!(d_rtop.dimension(), Dimension::CURRENT_SQUARED);
    assert_eq!(d_rbot.dimension(), Dimension::CURRENT_SQUARED);

    let state: PowerDividerState = PowerDividerState {
        v_in: 12.0 * volt,
        r_top: 2_200.0 * ohm,
        r_bot: 3_300.0 * ohm,
    };

    let rev: TypedGradient<PowerDividerState, Power> = gradient_reverse(state, |_tape, vars| {
        let v_in = RevQuantity::<Voltage>::from_raw(vars[0]);
        let r_top = RevQuantity::<Resistance>::from_raw(vars[1]);
        let r_bot = RevQuantity::<Resistance>::from_raw(vars[2]);

        let current = v_in / (r_top + r_bot);
        let v_bot = current * r_bot;
        (v_bot * v_bot) / r_bot
    })
    .unwrap();

    let values = dyn_map(&[
        ("v_in", DynQuantity::from(state.v_in)),
        ("r_top", DynQuantity::from(state.r_top)),
        ("r_bot", DynQuantity::from(state.r_bot)),
    ]);

    assert_close(
        expr.evaluate(&values).unwrap().si(),
        rev.value().in_unit(watt),
        1e-13,
        "divider primal",
    );
    assert_close(
        d_vin.evaluate(&values).unwrap().si(),
        rev.entry_si(0),
        1e-13,
        "dP/dv_in vs gradient_reverse",
    );
    assert_close(
        d_rtop.evaluate(&values).unwrap().si(),
        rev.entry_si(1),
        1e-13,
        "dP/dr_top vs gradient_reverse",
    );
    assert_close(
        d_rbot.evaluate(&values).unwrap().si(),
        rev.entry_si(2),
        1e-13,
        "dP/dr_bot vs gradient_reverse",
    );
}

#[test]
fn symbolic_diff_matches_typed_reverse_tape_lc_resonance_and_mosfet() {
    // 1. LC resonant frequency: f0 = 1 / (2 * pi * sqrt(L * C))
    let lc_env = DimEnv::new()
        .bind("L", Dimension::INDUCTANCE)
        .bind("C", Dimension::CAPACITANCE);

    let f0 = TypedExpr::compile("1 / (2 * pi * sqrt(L * C))", &lc_env).unwrap();
    let df_dl = f0.differentiate("L").unwrap();
    let df_dc = f0.differentiate("C").unwrap();

    assert_eq!(f0.dimension(), Dimension::INVERSE_TIME);
    assert_eq!(
        df_dl.dimension(),
        Dimension::from_exponents([-2, 0, 1, -1, 0, 2, 0, 0])
    );
    assert_eq!(
        df_dc.dimension(),
        Dimension::from_exponents([2, 0, -5, 1, 0, -2, 0, 0])
    );

    let l_val = 4.7e-6;
    let c_val = 220e-12;

    let mut nodes = [TapeNode::<f64>::empty(); 64];
    let mut adjoints = [0.0_f64; 64];
    let tape = TypedReverseTape::from_scratch(&mut nodes);
    let l_var = tape.var(l_val);
    let c_var = tape.var(c_val);
    let out = (2.0 * std::f64::consts::PI * (l_var * c_var).sqrt()).recip();

    let mut grad = [0.0_f64; 2];
    tape.gradient_with_scratch(&[l_var.raw(), c_var.raw()], out, &mut adjoints, &mut grad)
        .unwrap();

    let lc_vals = dyn_map(&[
        ("L", DynQuantity::from(l_val * henry)),
        ("C", DynQuantity::from(c_val * farad)),
    ]);

    assert_close(
        f0.evaluate(&lc_vals).unwrap().si(),
        out.value(),
        1e-13,
        "f0",
    );
    assert_close(
        df_dl.evaluate(&lc_vals).unwrap().si(),
        grad[0],
        1e-13,
        "df0/dL vs TypedReverseTape",
    );
    assert_close(
        df_dc.evaluate(&lc_vals).unwrap().si(),
        grad[1],
        1e-13,
        "df0/dC vs TypedReverseTape",
    );

    // 2. MOSFET saturation power with channel-length modulation:
    //    P = 0.5 * mu_n * C_ox * (W / L) * (V_gs - V_th)^2 * (1 + lambda * V_ds) * V_ds
    let mos_env = DimEnv::new()
        .bind("mu_n", Dimension::CARRIER_MOBILITY)
        .bind("C_ox", Dimension::CAPACITANCE_PER_AREA)
        .bind("W", Dimension::LENGTH)
        .bind("L", Dimension::LENGTH)
        .bind("V_gs", Dimension::VOLTAGE)
        .bind("V_th", Dimension::VOLTAGE)
        .bind("V_ds", Dimension::VOLTAGE)
        .bind("lambda", Dimension::INVERSE_VOLTAGE);

    let p_mos = TypedExpr::compile(
        "0.5 * mu_n * C_ox * (W / L) * (V_gs - V_th)^2 * (1 + lambda * V_ds) * V_ds",
        &mos_env,
    )
    .unwrap();
    assert_eq!(p_mos.dimension(), Dimension::POWER);

    let dp_dvgs = p_mos.differentiate("V_gs").unwrap();
    let dp_dvds = p_mos.differentiate("V_ds").unwrap();
    let dp_dl = p_mos.differentiate("L").unwrap();
    assert_eq!(dp_dvgs.dimension(), Dimension::CURRENT);
    assert_eq!(dp_dvds.dimension(), Dimension::CURRENT);
    assert_eq!(
        dp_dl.dimension(),
        Dimension::from_exponents([1, 0, -3, 1, 0, 0, 0, 0])
    );

    let (mu_n_v, c_ox_v, w_v, l_ch_v, v_gs_v, v_th_v, v_ds_v, lam_v) =
        (0.045, 0.015, 2.0e-6, 100e-9, 0.9, 0.35, 1.1, 0.08);

    tape.reset();
    let r_mu = tape.var(mu_n_v);
    let r_cox = tape.var(c_ox_v);
    let r_w = tape.var(w_v);
    let r_l = tape.var(l_ch_v);
    let r_vgs = tape.var(v_gs_v);
    let r_vth = tape.var(v_th_v);
    let r_vds = tape.var(v_ds_v);
    let r_lam = tape.var(lam_v);

    let v_ov = r_vgs - r_vth;
    let id = 0.5 * r_mu * r_cox * (r_w / r_l) * (v_ov * v_ov) * (1.0 + r_lam * r_vds);
    let p_ad = id * r_vds;

    let mut mos_grad = [0.0_f64; 3];
    tape.gradient_with_scratch(
        &[r_vgs.raw(), r_vds.raw(), r_l.raw()],
        p_ad,
        &mut adjoints,
        &mut mos_grad,
    )
    .unwrap();

    let mos_vals = dyn_map(&[
        (
            "mu_n",
            DynQuantity::from_si(mu_n_v, Dimension::CARRIER_MOBILITY),
        ),
        (
            "C_ox",
            DynQuantity::from_si(c_ox_v, Dimension::CAPACITANCE_PER_AREA),
        ),
        ("W", DynQuantity::from(w_v * meter)),
        ("L", DynQuantity::from(l_ch_v * meter)),
        ("V_gs", DynQuantity::from(v_gs_v * volt)),
        ("V_th", DynQuantity::from(v_th_v * volt)),
        ("V_ds", DynQuantity::from(v_ds_v * volt)),
        (
            "lambda",
            DynQuantity::from_si(lam_v, Dimension::INVERSE_VOLTAGE),
        ),
    ]);

    assert_close(
        p_mos.evaluate(&mos_vals).unwrap().si(),
        p_ad.value(),
        1e-13,
        "MOSFET power primal",
    );
    assert_close(
        dp_dvgs.evaluate(&mos_vals).unwrap().si(),
        mos_grad[0],
        1e-13,
        "dP/dV_gs vs TypedReverseTape",
    );
    assert_close(
        dp_dvds.evaluate(&mos_vals).unwrap().si(),
        mos_grad[1],
        1e-13,
        "dP/dV_ds vs TypedReverseTape",
    );
    assert_close(
        dp_dl.evaluate(&mos_vals).unwrap().si(),
        mos_grad[2],
        1e-13,
        "dP/dL vs TypedReverseTape",
    );
}

#[test]
fn symbolic_diff_matches_reverse_ad_on_nonlinear_elementary_and_db_expression() {
    let env = DimEnv::new()
        .bind("a", Dimension::DIMENSIONLESS)
        .bind("b", Dimension::DIMENSIONLESS)
        .bind("c", Dimension::DIMENSIONLESS);

    let formula = "sin(a * b) + cos(a / b) + tan(0.2 * a) + exp(0.3 * a - 0.1 * c) \
                   + ln(a + 2 * b) + log10(b + c) + db20(a / b) + db10(b * c) \
                   + abs(a - 3 * c) + (a + 1)^(0.5 * b)";

    let expr = TypedExpr::compile(formula, &env).unwrap();
    let da = expr.differentiate("a").unwrap();
    let db = expr.differentiate("b").unwrap();
    let dc = expr.differentiate("c").unwrap();

    let (av, bv, cv) = (1.7, 0.85, 1.25);

    let mut nodes = [TapeNode::<f64>::empty(); 256];
    let mut adjoints = [0.0_f64; 256];
    let tape = TypedReverseTape::from_scratch(&mut nodes);
    let ra = tape.var(av);
    let rb = tape.var(bv);
    let rc = tape.var(cv);

    let ab: RevQuantity<'_, '_, f64> = ra * rb;
    let a_over_b: RevQuantity<'_, '_, f64> = ra / rb;
    let b_plus_c: RevQuantity<'_, '_, f64> = rb + rc;
    let bc: RevQuantity<'_, '_, f64> = rb * rc;
    let tan_arg: RevQuantity<'_, '_, f64> = 0.2 * ra;
    let exp_arg: RevQuantity<'_, '_, f64> = 0.3 * ra - 0.1 * rc;
    let ln_arg: RevQuantity<'_, '_, f64> = ra + 2.0 * rb;
    let abs_arg: RevQuantity<'_, '_, f64> = ra - 3.0 * rc;
    let pow_base: RevQuantity<'_, '_, f64> = ra + 1.0;
    let pow_exp: RevQuantity<'_, '_, f64> = 0.5 * rb;

    let y = ab.sin()
        + a_over_b.cos()
        + tan_arg.tan()
        + exp_arg.exp()
        + ln_arg.ln()
        + b_plus_c.log10()
        + 20.0 * a_over_b.log10()
        + 10.0 * bc.log10()
        + abs_arg.abs()
        + pow_base.pow_var(pow_exp);

    let mut grad = [0.0_f64; 3];
    tape.gradient_with_scratch(&[ra.raw(), rb.raw(), rc.raw()], y, &mut adjoints, &mut grad)
        .unwrap();

    let vals = dyn_map(&[
        ("a", DynQuantity::from_si(av, Dimension::DIMENSIONLESS)),
        ("b", DynQuantity::from_si(bv, Dimension::DIMENSIONLESS)),
        ("c", DynQuantity::from_si(cv, Dimension::DIMENSIONLESS)),
    ]);

    assert_close(
        expr.evaluate(&vals).unwrap().si(),
        y.value(),
        1e-13,
        "nonlinear primal",
    );
    assert_close(
        da.evaluate(&vals).unwrap().si(),
        grad[0],
        1e-13,
        "df/da vs TypedReverseTape",
    );
    assert_close(
        db.evaluate(&vals).unwrap().si(),
        grad[1],
        1e-13,
        "df/db vs TypedReverseTape",
    );
    assert_close(
        dc.evaluate(&vals).unwrap().si(),
        grad[2],
        1e-13,
        "df/dc vs TypedReverseTape",
    );
}

#[test]
fn stl_settling_overshoot_droop_until_and_duality() {
    // 21 samples from 0 ns to 20 ns in 1 ns steps.
    let times: Vec<Time> = (0..=20).map(|k| (k as f64) * nanosecond).collect();

    // Underdamped step response settling to 1.0 V with overshoot to 1.12 V at t = 4 ns,
    // ringing inside [0.995 V, 1.005 V] for t >= 10 ns.
    let v_out_vals = [
        0.000, 0.300, 0.720, 1.050, 1.120, 1.070, 0.960, 0.975, 1.020, 1.012, 1.004, 0.996, 1.003,
        0.998, 1.002, 0.999, 1.001, 1.000, 1.000, 1.000, 1.000,
    ];

    // Supply rail experiencing a droop below 1.15 V at t = 5..=7 ns and recovering by t = 9 ns.
    let v_dd_vals = [
        1.200, 1.200, 1.200, 1.190, 1.160, 1.120, 1.110, 1.140, 1.170, 1.190, 1.200, 1.200, 1.200,
        1.200, 1.200, 1.200, 1.200, 1.200, 1.200, 1.200, 1.200,
    ];

    // Enable strobe rising at t = 5 ns.
    let v_en_vals = [
        0.0, 0.0, 0.0, 0.0, 0.0, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2,
        1.2, 1.2, 1.2,
    ];

    let mut signals = BTreeMap::new();
    signals.insert(
        "V_out".to_owned(),
        v_out_vals
            .iter()
            .map(|&v| DynQuantity::from(v * volt))
            .collect(),
    );
    signals.insert(
        "V_dd".to_owned(),
        v_dd_vals
            .iter()
            .map(|&v| DynQuantity::from(v * volt))
            .collect(),
    );
    signals.insert(
        "V_en".to_owned(),
        v_en_vals
            .iter()
            .map(|&v| DynQuantity::from(v * volt))
            .collect(),
    );
    signals.insert(
        "I_load".to_owned(),
        vec![DynQuantity::from(10.0 * milliampere); times.len()],
    );

    let trace = StlTrace::new(times, signals).unwrap();
    let env = trace.env();

    // Unit-mismatch predicate must be rejected at construction time.
    let v_out_expr = TypedExpr::compile("V_out", env).unwrap();
    let i_load_expr = TypedExpr::compile("I_load", env).unwrap();
    assert!(matches!(
        StlPredicate::new(v_out_expr, CompareOp::Ge, i_load_expr),
        Err(ExprError::DimensionMismatch {
            op: ">=",
            lhs: Dimension::VOLTAGE,
            rhs: Dimension::CURRENT
        })
    ));

    // 1. Settling spec: G_[10 ns, 20 ns] (|V_out - 1.0 V| <= 10 mV)
    let settling_pred = StlPredicate::new(
        TypedExpr::compile("abs(V_out - 1.0 V)", env).unwrap(),
        CompareOp::Le,
        TypedExpr::compile("10 mV", env).unwrap(),
    )
    .unwrap();
    assert_eq!(settling_pred.dimension(), Dimension::VOLTAGE);

    let settling_interval = TimeInterval::new(10.0 * nanosecond, 20.0 * nanosecond).unwrap();
    let settling_spec =
        StlFormula::always(Some(settling_interval), StlFormula::atomic(settling_pred));

    // Worst error in [10 ns, 20 ns] is 4 mV at t = 10 ns and 11 ns -> margin = 6 mV = 0.006 V.
    assert!(settling_spec.is_satisfied(&trace).unwrap());
    assert_close(
        settling_spec.robustness(&trace).unwrap(),
        0.006,
        1e-12,
        "settling robustness margin",
    );

    // 2. Overshoot spec: G (V_out <= 1.15 V) -> peak is 1.12 V -> margin = +0.03 V.
    let overshoot_spec = StlFormula::always(
        None,
        StlFormula::atomic(
            StlPredicate::new(
                TypedExpr::compile("V_out", env).unwrap(),
                CompareOp::Le,
                TypedExpr::compile("1.15 V", env).unwrap(),
            )
            .unwrap(),
        ),
    );
    assert!(overshoot_spec.is_satisfied(&trace).unwrap());
    assert_close(
        overshoot_spec.robustness(&trace).unwrap(),
        0.03,
        1e-12,
        "overshoot margin",
    );

    // Stricter overshoot limit (1.10 V) is violated by 20 mV (-0.02 V).
    let tight_overshoot = StlFormula::always(
        None,
        StlFormula::atomic(
            StlPredicate::new(
                TypedExpr::compile("V_out", env).unwrap(),
                CompareOp::Le,
                TypedExpr::compile("1.10 V", env).unwrap(),
            )
            .unwrap(),
        ),
    );
    assert!(!tight_overshoot.is_satisfied(&trace).unwrap());
    assert_close(
        tight_overshoot.robustness(&trace).unwrap(),
        -0.02,
        1e-12,
        "violated overshoot margin",
    );

    // 3. Droop recovery spec: G (V_dd < 1.15 V -> F_[0 ns, 4 ns] (V_dd >= 1.18 V))
    let droop = StlFormula::atomic(
        StlPredicate::new(
            TypedExpr::compile("V_dd", env).unwrap(),
            CompareOp::Lt,
            TypedExpr::compile("1.15 V", env).unwrap(),
        )
        .unwrap(),
    );
    let recovered = StlFormula::atomic(
        StlPredicate::new(
            TypedExpr::compile("V_dd", env).unwrap(),
            CompareOp::Ge,
            TypedExpr::compile("1.18 V", env).unwrap(),
        )
        .unwrap(),
    );
    let recovery_window = TimeInterval::new(0.0 * nanosecond, 4.0 * nanosecond).unwrap();
    let droop_recovery = StlFormula::always(
        None,
        StlFormula::implies(
            droop.clone(),
            StlFormula::eventually(Some(recovery_window), recovered.clone()),
        ),
    );
    assert!(droop_recovery.is_satisfied(&trace).unwrap());
    assert_close(
        droop_recovery.robustness(&trace).unwrap(),
        0.01,
        1e-12,
        "droop recovery margin",
    );

    // 4. Until spec: (V_out <= 1.15 V) U_[3 ns, 6 ns] (V_en >= 1.0 V)
    let hold_safe = StlFormula::atomic(
        StlPredicate::new(
            TypedExpr::compile("V_out", env).unwrap(),
            CompareOp::Le,
            TypedExpr::compile("1.15 V", env).unwrap(),
        )
        .unwrap(),
    );
    let enable_high = StlFormula::atomic(
        StlPredicate::new(
            TypedExpr::compile("V_en", env).unwrap(),
            CompareOp::Ge,
            TypedExpr::compile("1.0 V", env).unwrap(),
        )
        .unwrap(),
    );
    let until_interval = TimeInterval::new(3.0 * nanosecond, 6.0 * nanosecond).unwrap();
    let until_spec =
        StlFormula::until(Some(until_interval), hold_safe.clone(), enable_high.clone());
    // At j = 5 ns: rhs = 1.2 - 1.0 = 0.2 V, min_{k=0..=5} lhs = 1.15 - 1.12 = 0.03 V -> min = 0.03 V.
    assert!(until_spec.is_satisfied(&trace).unwrap());
    assert_close(
        until_spec.robustness(&trace).unwrap(),
        0.03,
        1e-12,
        "until robustness",
    );

    // 5. Exact duality across every sample index:
    //    rho(Always(I, phi)) == -rho(Eventually(I, Not(phi)))
    //    rho(Not(And(a, b))) == rho(Or(Not(a), Not(b)))
    let g_series = settling_spec.robustness_series(&trace).unwrap();
    let dual_f = StlFormula::eventually(
        Some(settling_interval),
        !StlFormula::atomic(
            StlPredicate::new(
                TypedExpr::compile("abs(V_out - 1.0 V)", env).unwrap(),
                CompareOp::Le,
                TypedExpr::compile("10 mV", env).unwrap(),
            )
            .unwrap(),
        ),
    );
    let f_series = dual_f.robustness_series(&trace).unwrap();
    assert_eq!(g_series.len(), f_series.len());

    for (i, (&g, &f)) in g_series.iter().zip(&f_series).enumerate() {
        assert_eq!(
            g, -f,
            "temporal duality failed at sample {i}: G={g}, -F(not)={}",
            -f
        );
    }

    let de_morgan_lhs = (!StlFormula::and(droop.clone(), recovered.clone()))
        .robustness_series(&trace)
        .unwrap();
    let de_morgan_rhs = StlFormula::or(!droop, !recovered)
        .robustness_series(&trace)
        .unwrap();
    assert_eq!(de_morgan_lhs, de_morgan_rhs);
}

#[test]
fn parser_precedence_unicode_runtime_errors_and_edge_cases() {
    let env = DimEnv::new()
        .bind("V", Dimension::VOLTAGE)
        .bind("x", Dimension::DIMENSIONLESS)
        .bind("y", Dimension::DIMENSIONLESS);

    // Operator precedence: `-2^2 == -4`, `(-2)^2 == 4`, `2^3^2 == 512`, `2^-3 == 0.125`.
    assert_close(
        TypedExpr::compile("-2^2", &env)
            .unwrap()
            .evaluate(&BTreeMap::new())
            .unwrap()
            .si(),
        -4.0,
        1e-14,
        "-2^2",
    );
    assert_close(
        TypedExpr::compile("(-2)^2", &env)
            .unwrap()
            .evaluate(&BTreeMap::new())
            .unwrap()
            .si(),
        4.0,
        1e-14,
        "(-2)^2",
    );
    assert_close(
        TypedExpr::compile("2^3^2", &env)
            .unwrap()
            .evaluate(&BTreeMap::new())
            .unwrap()
            .si(),
        512.0,
        1e-14,
        "2^3^2",
    );
    assert_close(
        TypedExpr::compile("2^-3", &env)
            .unwrap()
            .evaluate(&BTreeMap::new())
            .unwrap()
            .si(),
        0.125,
        1e-14,
        "2^-3",
    );

    // Unicode SI/SPICE literals and constant-expression integer exponents.
    let rc_unicode = TypedExpr::compile("10 kΩ * 4.7 µF", &env).unwrap();
    assert_eq!(rc_unicode.dimension(), Dimension::TIME);
    assert_close(
        rc_unicode.evaluate(&BTreeMap::new()).unwrap().si(),
        4.7e-2,
        1e-14,
        "10 kΩ * 4.7 µF",
    );

    let v_pow_expr = TypedExpr::compile("sqrt(V^(1 + 1))", &env).unwrap();
    assert_eq!(v_pow_expr.dimension(), Dimension::VOLTAGE);

    // Dimension overflow on large exponent.
    assert!(matches!(
        TypedExpr::compile("V^20000", &env),
        Err(ExprError::DimensionOverflow)
    ));

    // Self-power `x^x` symbolic derivative vs reverse-mode AD.
    let xx = TypedExpr::compile("x^x", &env).unwrap();
    let dxx = xx.differentiate("x").unwrap();
    let x_val = 2.3;
    let vals = dyn_map(&[("x", DynQuantity::from_si(x_val, Dimension::DIMENSIONLESS))]);
    let expected_dxx = x_val.powf(x_val) * (x_val.ln() + 1.0);
    assert_close(
        dxx.evaluate(&vals).unwrap().si(),
        expected_dxx,
        1e-14,
        "d(x^x)/dx",
    );

    // Runtime value validation errors.
    let v_expr = TypedExpr::compile("V", &env).unwrap();
    assert!(matches!(
        v_expr.evaluate(&dyn_map(&[("V", DynQuantity::from(1.0 * ampere))])),
        Err(ExprError::DimensionMismatch {
            op: "var",
            lhs: Dimension::VOLTAGE,
            rhs: Dimension::CURRENT
        })
    ));
    assert!(matches!(
        v_expr.evaluate(&dyn_map(&[(
            "V",
            DynQuantity::from_si(f64::NAN, Dimension::VOLTAGE)
        )])),
        Err(ExprError::NonFiniteValue)
    ));

    let div_expr = TypedExpr::compile("x / y", &env).unwrap();
    assert!(matches!(
        div_expr.evaluate(&dyn_map(&[
            ("x", DynQuantity::from_si(1.0, Dimension::DIMENSIONLESS)),
            ("y", DynQuantity::from_si(0.0, Dimension::DIMENSIONLESS)),
        ])),
        Err(ExprError::DivisionByZero)
    ));

    let ln_expr = TypedExpr::compile("ln(x)", &env).unwrap();
    assert!(matches!(
        ln_expr.evaluate(&dyn_map(&[(
            "x",
            DynQuantity::from_si(-1.0, Dimension::DIMENSIONLESS)
        )])),
        Err(ExprError::DomainError(_))
    ));

    // Invalid STL trace and interval construction.
    assert!(matches!(
        StlTrace::new(vec![], BTreeMap::new()),
        Err(ExprError::EmptyTrace)
    ));
    assert!(matches!(
        StlTrace::new(vec![2.0 * nanosecond, 1.0 * nanosecond], BTreeMap::new()),
        Err(ExprError::InvalidTimeInterval)
    ));
    assert!(matches!(
        TimeInterval::new(-1.0 * nanosecond, 5.0 * nanosecond),
        Err(ExprError::InvalidTimeInterval)
    ));
    assert!(matches!(
        TimeInterval::new(5.0 * nanosecond, 2.0 * nanosecond),
        Err(ExprError::InvalidTimeInterval)
    ));

    // Buckingham Pi boundary cases: full-rank (0 groups) and dimensionless-only (rank 0).
    let base_vars = vec![
        PiVariable::new("m", Dimension::MASS),
        PiVariable::new("L", Dimension::LENGTH),
        PiVariable::new("t", Dimension::TIME),
    ];
    let full_rank = solve_buckingham_pi(&base_vars).unwrap();
    assert_eq!(full_rank.rank(), 3);
    assert!(full_rank.groups().is_empty());

    let dimless = solve_buckingham_pi(&[
        PiVariable::new("alpha", Dimension::DIMENSIONLESS),
        PiVariable::new("beta", Dimension::DIMENSIONLESS),
    ])
    .unwrap();
    assert_eq!(dimless.rank(), 0);
    assert_eq!(dimless.groups().len(), 2);
}

#[test]
fn buckingham_pi_fluid_mechanics_reynolds_froude_euler() {
    let vars = vec![
        PiVariable::new("rho", Dimension::MASS_DENSITY),
        PiVariable::new("v", Dimension::VELOCITY),
        PiVariable::new("L", Dimension::LENGTH),
        PiVariable::new("mu", Dimension::DYNAMIC_VISCOSITY),
        PiVariable::new("g", Dimension::ACCELERATION),
        PiVariable::new("delta_p", Dimension::PRESSURE),
    ];

    // Canonical fluid repeating basis: [rho, v, L].
    let res = solve_buckingham_pi_with_repeating(&vars, &[0, 1, 2]).unwrap();
    assert_eq!(res.rank(), 3);
    assert_eq!(res.repeating_variables(), &["rho", "v", "L"]);
    assert_eq!(res.groups().len(), 3);

    // Group 0: inverse Reynolds = mu / (rho * v * L)
    assert_eq!(
        res.groups[0].integer_terms(),
        &[
            ("rho".to_owned(), -1),
            ("v".to_owned(), -1),
            ("L".to_owned(), -1),
            ("mu".to_owned(), 1),
        ]
    );
    assert_eq!(res.groups[0].format_formula(), "mu / (rho * v * L)");

    // Group 1: inverse Froude squared = L * g / v^2
    assert_eq!(
        res.groups[1].integer_terms(),
        &[
            ("v".to_owned(), -2),
            ("L".to_owned(), 1),
            ("g".to_owned(), 1),
        ]
    );
    assert_eq!(res.groups[1].format_formula(), "L * g / v^2");

    // Group 2: Euler number = delta_p / (rho * v^2)
    assert_eq!(
        res.groups[2].integer_terms(),
        &[
            ("rho".to_owned(), -1),
            ("v".to_owned(), -2),
            ("delta_p".to_owned(), 1),
        ]
    );
    assert_eq!(res.groups[2].format_formula(), "delta_p / (rho * v^2)");

    // Direct Reynolds form with repeating [mu, v, L] and free rho:
    let re_vars = vec![
        PiVariable::new("rho", Dimension::MASS_DENSITY),
        PiVariable::new("v", Dimension::VELOCITY),
        PiVariable::new("L", Dimension::LENGTH),
        PiVariable::new("mu", Dimension::DYNAMIC_VISCOSITY),
    ];
    let re_res = solve_buckingham_pi_with_repeating(&re_vars, &[3, 1, 2]).unwrap();
    assert_eq!(re_res.groups.len(), 1);
    assert_eq!(re_res.groups[0].format_formula(), "rho * v * L / mu");

    let fluid_vals = dyn_map(&[
        ("rho", DynQuantity::from_si(1000.0, Dimension::MASS_DENSITY)),
        ("v", DynQuantity::from(2.0 * meter_per_second)),
        ("L", DynQuantity::from(0.05 * meter)),
        (
            "mu",
            DynQuantity::from_si(1.0e-3, Dimension::DYNAMIC_VISCOSITY),
        ),
        ("g", DynQuantity::from(9.81 * meter_per_second_squared)),
        ("delta_p", DynQuantity::from(500.0 * pascal)),
    ]);

    assert_close(
        re_res.groups[0].evaluate(&fluid_vals).unwrap(),
        100_000.0,
        1e-14,
        "Reynolds number",
    );
    assert_close(
        res.groups[0].evaluate(&fluid_vals).unwrap(),
        1.0 / 100_000.0,
        1e-14,
        "1 / Reynolds",
    );
    assert_close(
        res.groups[1].evaluate(&fluid_vals).unwrap(),
        0.05 * 9.81 / 4.0,
        1e-14,
        "1 / Froude^2",
    );
    assert_close(
        res.groups[2].evaluate(&fluid_vals).unwrap(),
        500.0 / (1000.0 * 4.0),
        1e-14,
        "Euler number",
    );
}

#[test]
fn buckingham_pi_electromagnetics_skin_depth_and_rc() {
    // 1. Skin depth: [f, mu, sigma, delta] -> f * mu * sigma * delta^2
    let em_vars = vec![
        PiVariable::new("f", Dimension::INVERSE_TIME),
        PiVariable::new("mu", Dimension::PERMEABILITY),
        PiVariable::new("sigma", Dimension::CONDUCTIVITY),
        PiVariable::new("delta", Dimension::LENGTH),
    ];

    let skin = solve_buckingham_pi(&em_vars).unwrap();
    assert_eq!(skin.rank(), 3);
    assert_eq!(skin.groups().len(), 1);

    let g = &skin.groups()[0];
    assert_eq!(
        g.terms(),
        &[
            ("f".to_owned(), RationalExponent::new(1, 2).unwrap()),
            ("mu".to_owned(), RationalExponent::new(1, 2).unwrap()),
            ("sigma".to_owned(), RationalExponent::new(1, 2).unwrap()),
            ("delta".to_owned(), RationalExponent::new(1, 1).unwrap()),
        ]
    );
    assert_eq!(
        g.integer_terms(),
        &[
            ("f".to_owned(), 1),
            ("mu".to_owned(), 1),
            ("sigma".to_owned(), 1),
            ("delta".to_owned(), 2),
        ]
    );
    assert_eq!(g.format_formula(), "f * mu * sigma * delta^2");

    // Copper at 1 MHz: delta = 1 / sqrt(pi * f * mu_0 * sigma) => f * mu_0 * sigma * delta^2 == 1 / pi.
    let freq = 1e6;
    let mu_0 = 4.0e-7 * std::f64::consts::PI;
    let sigma_cu = 5.96e7;
    let delta = 1.0 / (std::f64::consts::PI * freq * mu_0 * sigma_cu).sqrt();

    let em_vals = dyn_map(&[
        ("f", DynQuantity::from(freq * hertz)),
        ("mu", DynQuantity::from_si(mu_0, Dimension::PERMEABILITY)),
        (
            "sigma",
            DynQuantity::from_si(sigma_cu, Dimension::CONDUCTIVITY),
        ),
        ("delta", DynQuantity::from(delta * meter)),
    ]);

    assert_close(
        g.evaluate(&em_vals).unwrap(),
        1.0 / std::f64::consts::PI,
        1e-13,
        "skin depth invariant",
    );

    // 2. RC time constant: [f, R, C] -> f * R * C
    let rc_vars = vec![
        PiVariable::new("f", Dimension::INVERSE_TIME),
        PiVariable::new("R", Dimension::RESISTANCE),
        PiVariable::new("C", Dimension::CAPACITANCE),
    ];

    let rc = solve_buckingham_pi(&rc_vars).unwrap();
    assert_eq!(rc.rank(), 2);
    assert_eq!(rc.groups().len(), 1);
    assert_eq!(rc.groups()[0].format_formula(), "f * R * C");

    let rc_vals = dyn_map(&[
        ("f", DynQuantity::from(1.0e6 * hertz)),
        ("R", DynQuantity::from(1_000.0 * ohm)),
        ("C", DynQuantity::from(100e-12 * farad)),
    ]);
    assert_close(
        rc.groups()[0].evaluate(&rc_vals).unwrap(),
        0.1,
        1e-14,
        "fRC",
    );
}

#[test]
fn buckingham_pi_mosfet_analog_ic_groups_and_errors() {
    let mos_vars = vec![
        PiVariable::new("g_m", Dimension::ELECTRICAL_CONDUCTANCE),
        PiVariable::new("V_ov", Dimension::VOLTAGE),
        PiVariable::new("I_d", Dimension::CURRENT),
        PiVariable::new("W", Dimension::LENGTH),
        PiVariable::new("L", Dimension::LENGTH),
        PiVariable::new("mu_n", Dimension::CARRIER_MOBILITY),
        PiVariable::new("C_ox", Dimension::CAPACITANCE_PER_AREA),
    ];

    // Basis [L, V_ov, I_d, C_ox] yields g_m*V_ov/I_d, W/L, and mu_n*C_ox*V_ov^2/I_d.
    let res_a = solve_buckingham_pi_with_repeating(&mos_vars, &[4, 1, 2, 6]).unwrap();
    assert_eq!(res_a.rank(), 4);
    assert_eq!(res_a.groups().len(), 3);
    assert_eq!(res_a.groups()[0].format_formula(), "g_m * V_ov / I_d");
    assert_eq!(res_a.groups()[1].format_formula(), "W / L");
    assert_eq!(
        res_a.groups()[2].format_formula(),
        "V_ov^2 * mu_n * C_ox / I_d"
    );

    // Basis [L, V_ov, mu_n, C_ox] directly isolates I_d / (mu_n * C_ox * V_ov^2) and W / L.
    let res_b = solve_buckingham_pi_with_repeating(&mos_vars, &[4, 1, 5, 6]).unwrap();
    assert_eq!(res_b.rank(), 4);
    assert_eq!(res_b.groups().len(), 3);
    assert_eq!(
        res_b.groups()[1].format_formula(),
        "I_d / (V_ov^2 * mu_n * C_ox)"
    );
    assert_eq!(res_b.groups()[2].format_formula(), "W / L");

    // Verify exact square-law saturation evaluation.
    let mu_n = 0.04;
    let c_ox = 0.015;
    let w = 2.0e-6;
    let l = 100e-9;
    let v_ov = 0.25;
    let i_d = 0.5 * mu_n * c_ox * (w / l) * v_ov * v_ov;
    let g_m = 2.0 * i_d / v_ov;

    let vals = dyn_map(&[
        (
            "g_m",
            DynQuantity::from_si(g_m, Dimension::ELECTRICAL_CONDUCTANCE),
        ),
        ("V_ov", DynQuantity::from(v_ov * volt)),
        ("I_d", DynQuantity::from(i_d * ampere)),
        ("W", DynQuantity::from(w * meter)),
        ("L", DynQuantity::from(l * meter)),
        (
            "mu_n",
            DynQuantity::from_si(mu_n, Dimension::CARRIER_MOBILITY),
        ),
        (
            "C_ox",
            DynQuantity::from_si(c_ox, Dimension::CAPACITANCE_PER_AREA),
        ),
    ]);

    assert_close(
        res_a.groups()[0].evaluate(&vals).unwrap(),
        2.0,
        1e-14,
        "gm*Vov/Id",
    );
    assert_close(
        res_a.groups()[1].evaluate(&vals).unwrap(),
        20.0,
        1e-14,
        "W/L",
    );
    assert_close(
        res_b.groups()[1].evaluate(&vals).unwrap(),
        10.0,
        1e-14,
        "Id/(mu_n*C_ox*Vov^2)",
    );

    // Reject linearly dependent repeating basis (both W and L have Dimension::LENGTH).
    assert!(matches!(
        solve_buckingham_pi_with_repeating(&mos_vars, &[3, 4, 1, 2]),
        Err(ExprError::InvalidVariableSet(_))
    ));

    // Reject empty variable slice.
    assert!(matches!(
        solve_buckingham_pi(&[]),
        Err(ExprError::InvalidVariableSet(_))
    ));
}

#[cfg(feature = "serde")]
#[test]
fn serde_round_trip_for_expr_stl_and_buckingham() {
    let env = DimEnv::new()
        .bind("V", Dimension::VOLTAGE)
        .bind("R", Dimension::RESISTANCE);
    let expr = TypedExpr::compile("V^2 / R", &env).unwrap();

    let json = serde_json::to_string(&expr).unwrap();
    let back: TypedExpr = serde_json::from_str(&json).unwrap();
    assert_eq!(expr, back);

    let pred = StlPredicate::new(
        TypedExpr::compile("V", &env).unwrap(),
        CompareOp::Ge,
        TypedExpr::compile("1.0 V", &env).unwrap(),
    )
    .unwrap();
    let formula = StlFormula::always(
        Some(TimeInterval::new(1.0 * nanosecond, 5.0 * nanosecond).unwrap()),
        StlFormula::atomic(pred),
    );
    let stl_json = serde_json::to_string(&formula).unwrap();
    let stl_back: StlFormula = serde_json::from_str(&stl_json).unwrap();
    assert_eq!(formula, stl_back);

    let rc = solve_buckingham_pi(&[
        PiVariable::new("f", Dimension::INVERSE_TIME),
        PiVariable::new("R", Dimension::RESISTANCE),
        PiVariable::new("C", Dimension::CAPACITANCE),
    ])
    .unwrap();
    let pi_json = serde_json::to_string(&rc).unwrap();
    let pi_back: thaum_expr::BuckinghamPiResult = serde_json::from_str(&pi_json).unwrap();
    assert_eq!(rc, pi_back);
}
