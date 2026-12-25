//! Typed heterogeneous Modified Nodal Analysis (MNA) circuit simulation example:
//! 1. Float DC nonlinear resistor + Shockley diode circuit solved via Newton-Raphson
//!    using `PartitionedSpace`, `TypedCoo`, `TypedStampSlot`, `ScaleDescriptor`, and `TypedSparseLuWorkspace::factor`.
//! 2. Complex AC small-signal RLC + transconductance network solved at f = 1 kHz
//!    with `Complex<Voltage>`, `Complex<Current>`, `Complex<ElectricalConductance>`, and `Complex<Resistance>`.
use thaum_linalg::{PartitionedSpace, ScaleDescriptor, TypedCoo, TypedSparseLuWorkspace};
use thaum_linalg::{RefactorStatus, f64::*};

fn diode_iv_g(vd: Voltage, i_s: Current, v_t: Voltage) -> (Current, ElectricalConductance) {
    let ratio = (vd / v_t).into_inner().clamp(-40.0, 40.0);
    let e = ratio.exp();
    let id = i_s * (e - 1.0);
    let gd = (i_s / v_t) * e + 1e-12 * siemens;
    (id, gd)
}

/// Solve a nonlinear DC circuit:
/// - Ideal DC source `Vs = 5.0 V` at node 0
/// - Series resistor `R1 = 1.0 kOhm` between node 0 and node 1
/// - Shockley diode `D1` (`Is = 1 pA`, `Vt = 25.85 mV`) from node 1 to ground
/// - Parallel load resistor `R2 = 2.0 kOhm` from node 1 to ground
fn solve_dc_diode_circuit() -> (Voltage, Voltage, Current, usize) {
    let v_src = 5.0 * volt;
    let g1: ElectricalConductance = 1.0 / (1.0 * kiloohm);
    let g2: ElectricalConductance = 1.0 / (2.0 * kiloohm);
    let i_s = 1.0 * picoampere;
    let v_t = 25.85 * millivolt;

    // Unknowns x = [v0, v1 (Voltage); i_vs (Current)]
    let mut dom_b = PartitionedSpace::<f64>::builder();
    let v_blk = dom_b.push_block::<Voltage>("node_voltages", 2);
    let i_blk = dom_b.push_block::<Current>("branch_currents", 1);
    let domain = dom_b.build();

    // Equations b = [kcl_0, kcl_1 (Current); vsrc_eq (Voltage)]
    let mut cod_b = PartitionedSpace::<f64>::builder();
    let kcl_blk = cod_b.push_block::<Current>("kcl_residuals", 2);
    let vsrc_blk = cod_b.push_block::<Voltage>("branch_residuals", 1);
    let codomain = cod_b.build();

    // Assemble topology ONCE via TypedCoo (compile-time Q * Dom == Cod checked!).
    let mut coo = TypedCoo::<f64, u32>::new(domain.clone(), codomain.clone());
    let t_r1_00 = coo.push_block(&kcl_blk, 0, &v_blk, 0, g1).unwrap();
    let t_r1_01 = coo.push_block(&kcl_blk, 0, &v_blk, 1, -g1).unwrap();
    let t_r1_10 = coo.push_block(&kcl_blk, 1, &v_blk, 0, -g1).unwrap();
    let t_r1_11 = coo.push_block(&kcl_blk, 1, &v_blk, 1, g1).unwrap();
    let t_r2_11 = coo.push_block(&kcl_blk, 1, &v_blk, 1, g2).unwrap();
    let t_d1_11 = coo
        .push_block(&kcl_blk, 1, &v_blk, 1, 1.0 * millisiemens)
        .unwrap();
    let t_vs_0 = coo.push_block(&kcl_blk, 0, &i_blk, 0, 1.0_f64).unwrap();
    let t_vs_1 = coo.push_block(&vsrc_blk, 0, &v_blk, 0, 1.0_f64).unwrap();

    let (mut jac, map) = coo.compile_csc().unwrap();
    let s_r1_00 = map.slot(t_r1_00);
    let s_r1_01 = map.slot(t_r1_01);
    let s_r1_10 = map.slot(t_r1_10);
    let s_r1_11 = map.slot(t_r1_11);
    let s_r2_11 = map.slot(t_r2_11);
    let s_d1_11 = map.slot(t_d1_11);
    let s_vs_0 = map.slot(t_vs_0);
    let s_vs_1 = map.slot(t_vs_1);

    // Explicit typed D_x / D_b scales (display-unit invariant!).
    let scales = ScaleDescriptor::builder(&domain, &codomain)
        .domain_scale(&v_blk, 1.0 * volt)
        .unwrap()
        .domain_scale(&i_blk, 1.0 * milliampere)
        .unwrap()
        .codomain_scale(&kcl_blk, 1.0 * milliampere)
        .unwrap()
        .codomain_scale(&vsrc_blk, 1.0 * volt)
        .unwrap()
        .build()
        .unwrap();

    let mut workspace = TypedSparseLuWorkspace::analyze(&jac, scales).unwrap();

    let mut state = domain.zeros();
    state.block_mut(&v_blk)[0] = 5.0 * volt;
    state.block_mut(&v_blk)[1] = 0.65 * volt;
    state.block_mut(&i_blk)[0] = -4.0 * milliampere;

    let mut rhs = codomain.zeros();
    let mut dx = domain.zeros();
    let mut reused = 0usize;

    for _ in 0..25 {
        let v0 = state.block(&v_blk)[0];
        let v1 = state.block(&v_blk)[1];
        let i_vs = state.block(&i_blk)[0];
        let (id, gd) = diode_iv_g(v1, i_s, v_t);

        let f_kcl0 = g1 * (v0 - v1) + i_vs;
        let f_kcl1 = g1 * (v1 - v0) + g2 * v1 + id;
        let f_vsrc = v0 - v_src;

        if f_kcl0.abs() < 1e-13 * ampere
            && f_kcl1.abs() < 1e-13 * ampere
            && f_vsrc.abs() < 1e-13 * volt
        {
            break;
        }

        // Zero-allocation pattern-locked typed stamping!
        jac.fill_zero();
        jac.stamp(s_r1_00, g1);
        jac.stamp(s_r1_01, -g1);
        jac.stamp(s_r1_10, -g1);
        jac.stamp(s_r1_11, g1);
        jac.stamp(s_r2_11, g2);
        jac.stamp(s_d1_11, gd);
        jac.stamp(s_vs_0, 1.0_f64);
        jac.stamp(s_vs_1, 1.0_f64);

        let mut lu = workspace.factor(&jac).unwrap();
        if lu.status() == Some(RefactorStatus::Reused) {
            reused += 1;
        }

        rhs.block_mut(&kcl_blk)[0] = -f_kcl0;
        rhs.block_mut(&kcl_blk)[1] = -f_kcl1;
        rhs.block_mut(&vsrc_blk)[0] = -f_vsrc;

        lu.solve_into(&rhs, &mut dx).unwrap();

        let dv1 = dx.block(&v_blk)[1];
        let damp = if dv1.abs() > 0.2 * volt {
            (0.2 * volt / dv1.abs()).into_inner()
        } else {
            1.0
        };
        state.block_mut(&v_blk)[0] += damp * dx.block(&v_blk)[0];
        state.block_mut(&v_blk)[1] += damp * dx.block(&v_blk)[1];
        state.block_mut(&i_blk)[0] += damp * dx.block(&i_blk)[0];
    }

    (
        state.block(&v_blk)[0],
        state.block(&v_blk)[1],
        state.block(&i_blk)[0],
        reused,
    )
}

/// Solve an AC small-signal RLC low-pass circuit at `f = 1 kHz`:
/// - AC source `Vin = 1.0 + 0j V` at node 0
/// - Series `R = 100 Ohm` + `L = 10 mH` (branch current unknown `i_L`) from node 0 to node 1
/// - Shunt `C = 1 uF` + `R_load = 1 kOhm` from node 1 to ground
fn solve_ac_rlc_circuit() -> (Complex<Voltage>, Complex<Current>, f64) {
    let omega = (2.0 * std::f64::consts::PI * 1_000.0) / second;
    let r_series = 100.0 * ohm;
    let l_series = 10.0 * millihenry;
    let c_load = 1.0 * microfarad;
    let g_load: ElectricalConductance = 1.0 / (1.0 * kiloohm);

    let z_rl: Complex<Resistance> = Complex::new(r_series, omega * l_series);
    let y_load: Complex<ElectricalConductance> = Complex::new(g_load, omega * c_load);

    // Unknowns x = [v0, v1 (Complex<Voltage>); i_vs, i_l (Complex<Current>)]
    let mut dom_b = PartitionedSpace::<Complex<f64>>::builder();
    let v_blk = dom_b.push_block::<Complex<Voltage>>("ac_voltages", 2);
    let i_blk = dom_b.push_block::<Complex<Current>>("ac_currents", 2);
    let domain = dom_b.build();

    // Equations b = [kcl_0, kcl_1 (Complex<Current>); vs_eq, rl_eq (Complex<Voltage>)]
    let mut cod_b = PartitionedSpace::<Complex<f64>>::builder();
    let kcl_blk = cod_b.push_block::<Complex<Current>>("ac_kcl", 2);
    let br_blk = cod_b.push_block::<Complex<Voltage>>("ac_branches", 2);
    let codomain = cod_b.build();

    let one_c = Complex::new(1.0_f64, 0.0);
    let neg_one_c = Complex::new(-1.0_f64, 0.0);

    let mut coo = TypedCoo::<Complex<f64>, u32>::new(domain.clone(), codomain.clone());
    // KCL node 0: i_vs + i_l = 0
    coo.push_block(&kcl_blk, 0, &i_blk, 0, one_c).unwrap();
    coo.push_block(&kcl_blk, 0, &i_blk, 1, one_c).unwrap();
    // KCL node 1: -i_l + y_load * v1 = 0
    coo.push_block(&kcl_blk, 1, &i_blk, 1, neg_one_c).unwrap();
    coo.push_block(&kcl_blk, 1, &v_blk, 1, y_load).unwrap();
    // Voltage source eq: v0 = Vin
    coo.push_block(&br_blk, 0, &v_blk, 0, one_c).unwrap();
    // RL branch eq: v0 - v1 - z_rl * i_l = 0
    coo.push_block(&br_blk, 1, &v_blk, 0, one_c).unwrap();
    coo.push_block(&br_blk, 1, &v_blk, 1, neg_one_c).unwrap();
    coo.push_block(&br_blk, 1, &i_blk, 1, -z_rl).unwrap();

    let (mat, _) = coo.compile_csc().unwrap();
    let scales = ScaleDescriptor::builder(&domain, &codomain)
        .domain_scale(&v_blk, Complex::from_real(1.0 * volt))
        .unwrap()
        .domain_scale(&i_blk, Complex::from_real(1.0 * milliampere))
        .unwrap()
        .codomain_scale(&kcl_blk, Complex::from_real(1.0 * milliampere))
        .unwrap()
        .codomain_scale(&br_blk, Complex::from_real(1.0 * volt))
        .unwrap()
        .build()
        .unwrap();

    let mut workspace = TypedSparseLuWorkspace::analyze(&mat, scales).unwrap();
    let mut lu = workspace.factor(&mat).unwrap();

    let mut rhs = codomain.zeros();
    rhs.block_mut(&br_blk)[0] = Complex::from_real(1.0 * volt);
    let (sol, report) = lu.solve_with_report(&rhs).unwrap();

    (
        sol.block(&v_blk)[1],
        sol.block(&i_blk)[1],
        report.error.componentwise_backward().unwrap(),
    )
}

fn main() {
    let (v0, v1, i_vs, reused) = solve_dc_diode_circuit();
    println!(
        "DC diode circuit: v0={:.3} V, v1={:.4} V, i_vs={:.4} mA (reused={reused})",
        v0.in_unit(volt),
        v1.in_unit(volt),
        i_vs.in_unit(milliampere),
    );
    let (v_out, i_l, berr) = solve_ac_rlc_circuit();
    println!(
        "AC RLC @ 1kHz: |Vout|={:.4} V, phase={:.2} deg, |I_L|={:.4} mA, berr={berr:.2e}",
        v_out.magnitude().in_unit(volt),
        v_out.phase().in_unit(degree),
        i_l.magnitude().in_unit(milliampere),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dc_and_ac_mna_examples_match_analytic_physics() {
        let (v0, v1, i_vs, reused) = solve_dc_diode_circuit();
        assert!((v0 - 5.0 * volt).abs() < 1e-12 * volt);
        assert!(v1 > 0.5 * volt && v1 < 0.7 * volt);
        assert!(reused > 0);
        let g1 = 1.0 / (1.0 * kiloohm);
        let g2 = 1.0 / (2.0 * kiloohm);
        let (id, _) = diode_iv_g(v1, 1.0 * picoampere, 25.85 * millivolt);
        assert!((g1 * (v0 - v1) - (g2 * v1 + id)).abs() < 1e-12 * ampere);
        assert!((i_vs + g1 * (v0 - v1)).abs() < 1e-12 * ampere);

        // Compare AC MNA result against exact complex voltage divider Vout = Vin / (1 + Z_rl * Y_load)
        let (v_out, i_l, berr) = solve_ac_rlc_circuit();
        assert!(berr < 1e-14);
        let omega = (2.0 * std::f64::consts::PI * 1_000.0) / second;
        let z_rl = Complex::new(100.0 * ohm, omega * (10.0 * millihenry));
        let y_load = Complex::new(1.0 / (1.0 * kiloohm), omega * (1.0 * microfarad));
        let z_load = Complex::from_real(1.0) / y_load;
        let z_total = z_rl + z_load;
        let i_expected = Complex::from_real(1.0 * volt) / z_total;
        let v_expected = i_expected * z_load;
        assert!((v_out - v_expected).magnitude() < 1e-13 * volt);
        assert!((i_l - i_expected).magnitude() < 1e-13 * ampere);
    }
}
