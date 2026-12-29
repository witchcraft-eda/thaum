//! Parity, edge-case, and release benchmark tests for the TH20 SIMD register-bytecode
//! VM (`CompiledExpr`) and $O(N)$ monotonic-deque STL evaluator (`StlTraceSoA` /
//! `CompiledStlFormula`).

use std::collections::BTreeMap;
use std::ops::Range;
use std::time::Instant;

use thaum::f64::*;
use thaum::parsing::Dimension;
use thaum::{DynQuantity, Float, Magnitude};
use thaum_expr::{
    CompareOp, CompiledExpr, CompiledExprWorkspace, CompiledStlFormula, DimEnv, ExprError,
    StlFormula, StlPredicate, StlSignal, StlTrace, StlTraceSoA, StlWorkspace, TimeInterval,
    TypedExpr, VM_TILE_LEN,
};

struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1_u64 << 53) as f64))
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_unit()
    }
}

fn assert_close(actual: f64, expected: f64, rel_tol: f64, label: &str) {
    let scale = expected.abs().max(1.0);
    let err = (actual - expected).abs();

    assert!(
        err <= rel_tol * scale,
        "{label}: actual={actual:.17e}, expected={expected:.17e}, err={err:.3e}, limit={:.3e}",
        rel_tol * scale
    );
}

// ---------------------------------------------------------------------------
// Reference pre-TH20 legacy O(N * W) AST STL evaluator for exact parity checks
// ---------------------------------------------------------------------------

fn legacy_sample_window(
    times_si: &[f64],
    i: usize,
    bounds: Option<(f64, f64)>,
    span: f64,
) -> Range<usize> {
    let n = times_si.len();

    let Some((start, end)) = bounds else {
        return i..n;
    };

    let t_i = times_si[i];
    let lo = t_i + start;
    let hi = t_i + end;
    let tol = 1e-12 * span + 16.0 * f64::EPSILON * (Magnitude::abs(t_i) + end);

    let sub = &times_si[i..];
    let rel_start = sub.partition_point(|&t| t < lo - tol);
    let rel_end = sub.partition_point(|&t| t <= hi + tol);

    let j_start = i + rel_start;
    let j_end = i + rel_end;

    if j_start < j_end {
        return j_start..j_end;
    }

    if j_start >= n {
        return (n - 1)..n;
    }

    if j_start == i {
        return i..(i + 1);
    }

    let left = j_start - 1;
    let right = j_start;
    let dist_left = lo - times_si[left];
    let dist_right = times_si[right] - hi;

    if dist_left < dist_right {
        left..(left + 1)
    } else {
        right..(right + 1)
    }
}

fn legacy_eval_stl(
    formula: &StlFormula,
    trace: &StlTrace,
    times_si: &[f64],
    span: f64,
) -> Result<Vec<f64>, ExprError> {
    let n = times_si.len();

    match formula {
        StlFormula::Atomic(pred) => {
            let mut out = Vec::with_capacity(n);
            let mut snapshot = BTreeMap::new();

            for i in 0..n {
                for (name, samples) in trace.signals() {
                    if let Some(slot) = snapshot.get_mut(name) {
                        *slot = samples[i].clone();
                    } else {
                        snapshot.insert(name.clone(), samples[i].clone());
                    }
                }

                out.push(pred.robustness_at(&snapshot)?);
            }

            Ok(out)
        }
        StlFormula::Not(inner) => Ok(legacy_eval_stl(inner, trace, times_si, span)?
            .into_iter()
            .map(|v| -v)
            .collect()),
        StlFormula::And(lhs, rhs) => {
            let a = legacy_eval_stl(lhs, trace, times_si, span)?;
            let b = legacy_eval_stl(rhs, trace, times_si, span)?;

            Ok(a.into_iter()
                .zip(b)
                .map(|(x, y)| Float::min(x, y))
                .collect())
        }
        StlFormula::Or(lhs, rhs) => {
            let a = legacy_eval_stl(lhs, trace, times_si, span)?;
            let b = legacy_eval_stl(rhs, trace, times_si, span)?;

            Ok(a.into_iter()
                .zip(b)
                .map(|(x, y)| Float::max(x, y))
                .collect())
        }
        StlFormula::Implies(lhs, rhs) => {
            let a = legacy_eval_stl(lhs, trace, times_si, span)?;
            let b = legacy_eval_stl(rhs, trace, times_si, span)?;

            Ok(a.into_iter()
                .zip(b)
                .map(|(x, y)| Float::max(-x, y))
                .collect())
        }
        StlFormula::Always { interval, body } => {
            let bounds = interval.map(|iv| (iv.start.in_unit(second), iv.end.in_unit(second)));
            let body_rho = legacy_eval_stl(body, trace, times_si, span)?;
            let mut out = Vec::with_capacity(n);

            for i in 0..n {
                let window = legacy_sample_window(times_si, i, bounds, span);
                let mut acc = body_rho[window.start];

                for &v in &body_rho[(window.start + 1)..window.end] {
                    acc = Float::min(acc, v);
                }

                out.push(acc);
            }

            Ok(out)
        }
        StlFormula::Eventually { interval, body } => {
            let bounds = interval.map(|iv| (iv.start.in_unit(second), iv.end.in_unit(second)));
            let body_rho = legacy_eval_stl(body, trace, times_si, span)?;
            let mut out = Vec::with_capacity(n);

            for i in 0..n {
                let window = legacy_sample_window(times_si, i, bounds, span);
                let mut acc = body_rho[window.start];

                for &v in &body_rho[(window.start + 1)..window.end] {
                    acc = Float::max(acc, v);
                }

                out.push(acc);
            }

            Ok(out)
        }
        StlFormula::Until { interval, lhs, rhs } => {
            let bounds = interval.map(|iv| (iv.start.in_unit(second), iv.end.in_unit(second)));
            let lhs_rho = legacy_eval_stl(lhs, trace, times_si, span)?;
            let rhs_rho = legacy_eval_stl(rhs, trace, times_si, span)?;
            let mut out = Vec::with_capacity(n);

            for i in 0..n {
                let window = legacy_sample_window(times_si, i, bounds, span);

                let mut lhs_prefix_min = lhs_rho[i];
                if window.start > i + 1 {
                    for &v in &lhs_rho[(i + 1)..window.start] {
                        lhs_prefix_min = Float::min(lhs_prefix_min, v);
                    }
                }

                let mut best = f64::NEG_INFINITY;
                for j in window {
                    lhs_prefix_min = Float::min(lhs_prefix_min, lhs_rho[j]);
                    let candidate = Float::min(rhs_rho[j], lhs_prefix_min);
                    best = Float::max(best, candidate);
                }

                out.push(best);
            }

            Ok(out)
        }
    }
}

fn legacy_stl_series(formula: &StlFormula, trace: &StlTrace) -> Result<Vec<f64>, ExprError> {
    let times_si: Vec<f64> = trace.times().iter().map(|t| t.in_unit(second)).collect();
    let span = times_si[times_si.len() - 1] - times_si[0];

    legacy_eval_stl(formula, trace, &times_si, span)
}

#[test]
fn compiled_expr_exact_parity_across_ops_cse_fma_and_tile_boundaries() {
    let env = DimEnv::new()
        .bind("a", Dimension::DIMENSIONLESS)
        .bind("b", Dimension::DIMENSIONLESS)
        .bind("c", Dimension::DIMENSIONLESS)
        .bind("V", Dimension::VOLTAGE)
        .bind("I", Dimension::CURRENT)
        .bind("R", Dimension::RESISTANCE);

    let cases = [
        "42.5",
        "V",
        "-V",
        "abs(V - 1.25 V)",
        "V^2 / R + I * V",
        "(V * I + 3.0 * (V^2 / R)) + (V * I + 3.0 * (V^2 / R))",
        "2.5 * a + b",
        "3.25 * a - 1.75",
        "a * b + c",
        "(a + b) * (b + a) + sqrt((a + b)^2) + (a + 2)^3 + (b + 1)^(-2)",
        "sin(a * b) + cos(a / (b + 1.5)) + tan(0.2 * a) + exp(0.3 * a - 0.1 * c)",
        "ln(a + 2.5) + log10(b + 3.0) + db20((a + 2.0) / (b + 1.0)) + db10((b + 1.0) * (c + 2.0))",
        "(a + 2.0)^(0.5 * b + 0.25) + 1 / (a + 3.0) - (c + 1.0) / 4.0",
    ];

    let mut rng = XorShift64::new(0x5EED_C0DE_2026_0001);
    let mut workspace = CompiledExprWorkspace::new();

    for &src in &cases {
        let typed = TypedExpr::compile(src, &env).unwrap();
        let compiled = typed.compile_vm().unwrap();

        assert_eq!(compiled.dimension(), typed.dimension());

        // Test lengths spanning 0, partial tile, exact tile boundary, and multi-tile.
        for &len in &[
            0usize,
            1,
            7,
            VM_TILE_LEN - 1,
            VM_TILE_LEN,
            VM_TILE_LEN + 1,
            1300,
        ] {
            let mut raw_data: BTreeMap<&str, (Vec<f64>, Dimension)> = BTreeMap::new();
            raw_data.insert(
                "a",
                (
                    (0..len).map(|_| rng.range(0.1, 2.5)).collect(),
                    Dimension::DIMENSIONLESS,
                ),
            );
            raw_data.insert(
                "b",
                (
                    (0..len).map(|_| rng.range(0.1, 2.5)).collect(),
                    Dimension::DIMENSIONLESS,
                ),
            );
            raw_data.insert(
                "c",
                (
                    (0..len).map(|_| rng.range(-1.5, 1.5)).collect(),
                    Dimension::DIMENSIONLESS,
                ),
            );
            raw_data.insert(
                "V",
                (
                    (0..len).map(|_| rng.range(-5.0, 5.0)).collect(),
                    Dimension::VOLTAGE,
                ),
            );
            raw_data.insert(
                "I",
                (
                    (0..len).map(|_| rng.range(-0.5, 0.5)).collect(),
                    Dimension::CURRENT,
                ),
            );
            raw_data.insert(
                "R",
                (
                    (0..len).map(|_| rng.range(10.0, 1000.0)).collect(),
                    Dimension::RESISTANCE,
                ),
            );

            let mut slots = Vec::new();
            compiled
                .bind_slots(
                    |name| raw_data.get(name).map(|(v, d)| (v.as_slice(), *d)),
                    &mut slots,
                )
                .unwrap();

            let mut vm_out = vec![0.0_f64; len];
            compiled
                .eval_slice_into(&slots, &mut vm_out, &mut workspace)
                .unwrap();

            // Verify every sample against legacy AST evaluation (< 1e-14).
            let mut map = BTreeMap::new();

            for (i, &actual) in vm_out.iter().enumerate() {
                // Sample every point for small slices and dense strided coverage for large slices.
                if len > 64 && i > 16 && i + 16 < len && i % 17 != 0 {
                    continue;
                }

                for (&name, (vals, dim)) in &raw_data {
                    map.insert(name.to_owned(), DynQuantity::from_si(vals[i], *dim));
                }

                let expected = typed.evaluate(&map).unwrap().si();
                assert_close(
                    actual,
                    expected,
                    1e-14,
                    &format!("{src} [len={len}, i={i}]"),
                );
            }
        }
    }

    // CSE check: `(V * I + V^2 / R) + (I * V + V^2 / R)` deduplicates repeated products & quotients.
    let cse_expr = TypedExpr::compile("(V * I + V^2 / R) + (I * V + V^2 / R)", &env).unwrap();
    let compiled_cse = CompiledExpr::compile(&cse_expr).unwrap();
    assert!(
        compiled_cse.instruction_count() <= 6,
        "expected CSE to fold duplicated subexpressions, got {} instructions",
        compiled_cse.instruction_count()
    );
}

#[test]
fn compiled_expr_preserves_error_semantics() {
    let env = DimEnv::new()
        .bind("x", Dimension::DIMENSIONLESS)
        .bind("y", Dimension::DIMENSIONLESS);
    let mut ws = CompiledExprWorkspace::new();
    let mut out = [0.0_f64; 4];

    // Division by zero
    let div = TypedExpr::compile("x / y", &env)
        .unwrap()
        .compile_vm()
        .unwrap();
    assert!(matches!(
        div.eval_slice_into(
            &[&[1.0, 2.0, 3.0, 4.0], &[1.0, 0.0, 1.0, 1.0]],
            &mut out,
            &mut ws
        ),
        Err(ExprError::DivisionByZero)
    ));

    // Negative power of zero
    let inv_sq = TypedExpr::compile("x^(-2)", &env)
        .unwrap()
        .compile_vm()
        .unwrap();
    assert!(matches!(
        inv_sq.eval_slice_into(&[&[1.0, 2.0, 0.0, 4.0]], &mut out, &mut ws),
        Err(ExprError::DivisionByZero)
    ));

    // Domain errors: sqrt(< 0), ln(<= 0), log10(<= 0), db20(<= 0)
    let sq = TypedExpr::compile("sqrt(x)", &env)
        .unwrap()
        .compile_vm()
        .unwrap();
    assert!(matches!(
        sq.eval_slice_into(&[&[1.0, -0.5, 4.0, 9.0]], &mut out, &mut ws),
        Err(ExprError::DomainError(_))
    ));

    let ln = TypedExpr::compile("ln(x)", &env)
        .unwrap()
        .compile_vm()
        .unwrap();
    assert!(matches!(
        ln.eval_slice_into(&[&[1.0, 0.0, 2.0, 3.0]], &mut out, &mut ws),
        Err(ExprError::DomainError(_))
    ));

    let db20 = TypedExpr::compile("db20(x)", &env)
        .unwrap()
        .compile_vm()
        .unwrap();
    assert!(matches!(
        db20.eval_slice_into(&[&[1.0, -2.0, 2.0, 3.0]], &mut out, &mut ws),
        Err(ExprError::DomainError(_))
    ));

    // Non-finite inputs and overflow
    let add = TypedExpr::compile("x + y", &env)
        .unwrap()
        .compile_vm()
        .unwrap();
    assert!(matches!(
        add.eval_slice_into(&[&[1.0, f64::NAN, 3.0, 4.0], &[1.0; 4]], &mut out, &mut ws),
        Err(ExprError::NonFiniteValue)
    ));
    assert!(matches!(
        add.eval_slice_into(&[&[1e308; 4], &[1e308; 4]], &mut out, &mut ws),
        Err(ExprError::NonFiniteValue)
    ));

    // Shape mismatches
    assert!(matches!(
        add.eval_slice_into(&[&[1.0; 4]], &mut out, &mut ws),
        Err(ExprError::InvalidVariableSet(_))
    ));
    assert!(matches!(
        add.eval_slice_into(&[&[1.0; 3], &[1.0; 4]], &mut out, &mut ws),
        Err(ExprError::InvalidVariableSet(_))
    ));
}

#[test]
fn stl_monotonic_deque_exact_parity_uniform_nonuniform_nested_and_until() {
    let mut rng = XorShift64::new(0xA11C_E571_9988_7766);

    // Build 12 diverse traces: uniform, jittered non-uniform, bursty-with-huge-gaps, negative timestamps.
    for trial in 0..12usize {
        let n = 60 + (trial * 19) % 140;
        let mut times_si = Vec::with_capacity(n);
        let mut t = if trial % 3 == 0 { -25e-9 } else { 0.0 };

        for i in 0..n {
            times_si.push(t);

            let dt = match trial % 4 {
                0 => 1e-9,                                       // uniform
                1 => rng.range(0.15e-9, 3.5e-9),                 // jittered non-uniform
                2 if i % 11 == 5 => rng.range(12.0e-9, 25.0e-9), // huge sparse gap -> empty windows!
                2 => rng.range(0.2e-9, 0.8e-9),                  // dense burst
                _ => (1.0 + (i as f64) * 0.07) * 0.4e-9,         // expanding grid
            };

            t += dt;
        }

        let times: Vec<Time> = times_si.iter().map(|&ts| ts * second).collect();
        let v_out: Vec<f64> = (0..n).map(|_| rng.range(0.7, 1.3)).collect();
        let v_dd: Vec<f64> = (0..n).map(|_| rng.range(1.05, 1.25)).collect();
        let i_load: Vec<f64> = (0..n).map(|_| rng.range(0.001, 0.05)).collect();

        let mut dyn_signals = BTreeMap::new();
        dyn_signals.insert(
            "V_out".to_owned(),
            v_out.iter().map(|&v| DynQuantity::from(v * volt)).collect(),
        );
        dyn_signals.insert(
            "V_dd".to_owned(),
            v_dd.iter().map(|&v| DynQuantity::from(v * volt)).collect(),
        );
        dyn_signals.insert(
            "I_load".to_owned(),
            i_load
                .iter()
                .map(|&v| DynQuantity::from(v * ampere))
                .collect(),
        );

        let trace = StlTrace::new(times, dyn_signals).unwrap();
        let soa = trace.to_soa();
        let env = trace.env();

        // Also verify direct StlTraceSoA::from_si construction matches `to_soa`.
        let mut soa_map = BTreeMap::new();
        soa_map.insert(
            "V_out".to_owned(),
            StlSignal::new(v_out.clone(), Dimension::VOLTAGE).unwrap(),
        );
        soa_map.insert(
            "V_dd".to_owned(),
            StlSignal::new(v_dd.clone(), Dimension::VOLTAGE).unwrap(),
        );
        soa_map.insert(
            "I_load".to_owned(),
            StlSignal::new(i_load.clone(), Dimension::CURRENT).unwrap(),
        );
        let soa_direct = StlTraceSoA::from_si(times_si.clone(), soa_map).unwrap();
        assert_eq!(soa, soa_direct);

        let p_settled = StlFormula::atomic(
            StlPredicate::new(
                TypedExpr::compile("abs(V_out - 1.0 V)", env).unwrap(),
                CompareOp::Le,
                TypedExpr::compile("0.12 V", env).unwrap(),
            )
            .unwrap(),
        );
        let p_droop = StlFormula::atomic(
            StlPredicate::new(
                TypedExpr::compile("V_dd", env).unwrap(),
                CompareOp::Lt,
                TypedExpr::compile("1.14 V", env).unwrap(),
            )
            .unwrap(),
        );
        let p_recov = StlFormula::atomic(
            StlPredicate::new(
                TypedExpr::compile("V_dd", env).unwrap(),
                CompareOp::Ge,
                TypedExpr::compile("1.18 V", env).unwrap(),
            )
            .unwrap(),
        );
        let p_power = StlFormula::atomic(
            StlPredicate::new(
                TypedExpr::compile("V_out * I_load", env).unwrap(),
                CompareOp::Le,
                TypedExpr::compile("35 mW", env).unwrap(),
            )
            .unwrap(),
        );

        let iv_zero = TimeInterval::new(0.0 * nanosecond, 0.0 * nanosecond).unwrap();
        let iv_point = TimeInterval::new(3.0 * nanosecond, 3.0 * nanosecond).unwrap();
        let iv_short = TimeInterval::new(0.0 * nanosecond, 4.5 * nanosecond).unwrap();
        let iv_mid = TimeInterval::new(2.0 * nanosecond, 9.0 * nanosecond).unwrap();
        let iv_shifted = TimeInterval::new(5.0 * nanosecond, 18.0 * nanosecond).unwrap();
        let iv_huge = TimeInterval::new(500.0 * nanosecond, 600.0 * nanosecond).unwrap();

        let formulas = [
            // Pure state-level fused formula (And / Or / Not / Implies)
            StlFormula::and(p_settled.clone(), p_power.clone()),
            StlFormula::implies(
                p_droop.clone(),
                StlFormula::or(p_recov.clone(), !p_power.clone()),
            ),
            // Always across point, zero, bounded, shifted, tail-exceeding, and unbounded intervals
            StlFormula::always(None, p_settled.clone()),
            StlFormula::always(Some(iv_zero), p_settled.clone()),
            StlFormula::always(Some(iv_point), p_settled.clone()),
            StlFormula::always(Some(iv_mid), p_settled.clone()),
            StlFormula::always(Some(iv_huge), p_settled.clone()),
            // Eventually across intervals
            StlFormula::eventually(None, p_recov.clone()),
            StlFormula::eventually(Some(iv_short), p_recov.clone()),
            StlFormula::eventually(Some(iv_shifted), p_recov.clone()),
            // Nested Always(Eventually(...)) & Eventually(Always(...)) & Droop recovery
            StlFormula::always(
                Some(iv_mid),
                StlFormula::eventually(Some(iv_short), p_recov.clone()),
            ),
            StlFormula::eventually(
                Some(iv_mid),
                StlFormula::always(Some(iv_short), p_settled.clone()),
            ),
            StlFormula::always(
                None,
                StlFormula::implies(
                    p_droop.clone(),
                    StlFormula::eventually(Some(iv_short), p_recov.clone()),
                ),
            ),
            // Until: unbounded, [0, b], [a, b] with a > 0, point [a, a], tail-exceeding, nested!
            StlFormula::until(None, p_settled.clone(), p_recov.clone()),
            StlFormula::until(Some(iv_zero), p_settled.clone(), p_recov.clone()),
            StlFormula::until(Some(iv_point), p_settled.clone(), p_recov.clone()),
            StlFormula::until(Some(iv_short), p_settled.clone(), p_recov.clone()),
            StlFormula::until(Some(iv_mid), p_settled.clone(), p_recov.clone()),
            StlFormula::until(Some(iv_shifted), p_power.clone(), p_recov.clone()),
            StlFormula::until(Some(iv_huge), p_settled.clone(), p_recov.clone()),
            StlFormula::always(
                Some(iv_short),
                StlFormula::until(
                    Some(iv_mid),
                    StlFormula::and(p_settled.clone(), p_power.clone()),
                    StlFormula::eventually(Some(iv_short), p_recov.clone()),
                ),
            ),
        ];

        for (f_idx, formula) in formulas.iter().enumerate() {
            let legacy = legacy_stl_series(formula, &trace).unwrap();
            let fast_trace = formula.robustness_series(&trace).unwrap();
            let fast_soa = formula.robustness_series_soa(&soa).unwrap();

            let compiled = CompiledStlFormula::compile(formula).unwrap();
            let mut ws = StlWorkspace::for_formula(&compiled, n);
            let mut buf = vec![0.0_f64; n];
            compiled.eval_soa_into(&soa, &mut buf, &mut ws).unwrap();
            let rho0 = compiled.robustness_soa_with(&soa, &mut ws).unwrap();

            assert_eq!(fast_trace.len(), legacy.len());
            assert_eq!(fast_soa.len(), legacy.len());
            assert_eq!(buf, fast_soa);
            assert_eq!(rho0, fast_soa[0]);

            for i in 0..n {
                assert_close(
                    fast_trace[i],
                    legacy[i],
                    1e-14,
                    &format!("trial={trial}, formula={f_idx}, sample={i} (trace)"),
                );
                assert_close(
                    fast_soa[i],
                    legacy[i],
                    1e-14,
                    &format!("trial={trial}, formula={f_idx}, sample={i} (soa)"),
                );
            }
        }

        // Exact temporal duality on non-uniform traces: rho(G_I phi) == -rho(F_I !phi).
        let g = StlFormula::always(Some(iv_mid), p_settled.clone());
        let f_dual = StlFormula::eventually(Some(iv_mid), !p_settled);
        let g_s = g.robustness_series_soa(&soa).unwrap();
        let f_s = f_dual.robustness_series_soa(&soa).unwrap();

        for i in 0..n {
            assert_eq!(g_s[i], -f_s[i], "duality mismatch at trial={trial} i={i}");
        }
    }
}

/// Release-mode performance benchmark comparing pre-TH20 legacy AST + O(N*W) STL
/// against the TH20 SIMD bytecode VM + O(N) monotonic-deque SoA STL evaluator.
///
/// Run with:
/// `cargo test --release -p thaum-expr --test vm_and_stl_fast bench_th20 -- --ignored --nocapture`
#[test]
#[ignore]
fn bench_th20_vm_and_stl_speedup() {
    // 1. Expression VM benchmark on 1,000,000 samples.
    let n_expr = 1_000_000usize;
    let env = DimEnv::new()
        .bind("V", Dimension::VOLTAGE)
        .bind("I", Dimension::CURRENT)
        .bind("R", Dimension::RESISTANCE);

    let expr = TypedExpr::compile("V^2 / R + V * I + abs(V - 1.2 V) * (V / R)", &env).unwrap();
    let compiled_expr = expr.compile_vm().unwrap();
    let mut vm_ws = compiled_expr.workspace();

    let v_vals: Vec<f64> = (0..n_expr)
        .map(|i| 1.0 + 0.25 * ((i as f64) * 0.001).sin())
        .collect();
    let i_vals: Vec<f64> = (0..n_expr)
        .map(|i| 0.02 + 0.005 * ((i as f64) * 0.0013).cos())
        .collect();
    let r_vals: Vec<f64> = (0..n_expr)
        .map(|i| 50.0 + ((i % 100) as f64) * 0.1)
        .collect();

    // Legacy AST on 100,000 samples (extrapolate exact per-sample throughput for 1M).
    let n_legacy_expr = 100_000usize;
    let mut legacy_map = BTreeMap::new();
    let t0 = Instant::now();
    let mut legacy_sum = 0.0_f64;

    for i in 0..n_legacy_expr {
        legacy_map.insert("V".to_owned(), DynQuantity::from(v_vals[i] * volt));
        legacy_map.insert("I".to_owned(), DynQuantity::from(i_vals[i] * ampere));
        legacy_map.insert("R".to_owned(), DynQuantity::from(r_vals[i] * ohm));
        legacy_sum += expr.evaluate(&legacy_map).unwrap().si();
    }

    let legacy_expr_ns_per_sample = t0.elapsed().as_nanos() as f64 / n_legacy_expr as f64;

    // Compiled SIMD VM on 1,000,000 samples (warm).
    let mut vm_slots = Vec::new();
    compiled_expr
        .bind_slots(
            |name| match name {
                "V" => Some((v_vals.as_slice(), Dimension::VOLTAGE)),
                "I" => Some((i_vals.as_slice(), Dimension::CURRENT)),
                "R" => Some((r_vals.as_slice(), Dimension::RESISTANCE)),
                _ => None,
            },
            &mut vm_slots,
        )
        .unwrap();
    let mut vm_out = vec![0.0_f64; n_expr];
    compiled_expr
        .eval_slice_into(&vm_slots, &mut vm_out, &mut vm_ws)
        .unwrap();

    let t1 = Instant::now();
    compiled_expr
        .eval_slice_into(&vm_slots, &mut vm_out, &mut vm_ws)
        .unwrap();
    let vm_ms = t1.elapsed().as_secs_f64() * 1e3;
    let vm_ns_per_sample = t1.elapsed().as_nanos() as f64 / n_expr as f64;

    println!(
        "[TH20 Expr 1M] legacy={:.1} ns/sample (est 1M: {:.1} ms, sum={legacy_sum:.3}) | \
         compiled_vm={:.2} ns/sample (1M: {:.2} ms, sum={:.3}) | speedup={:.1}x",
        legacy_expr_ns_per_sample,
        legacy_expr_ns_per_sample * (n_expr as f64) / 1e6,
        vm_ns_per_sample,
        vm_ms,
        vm_out.iter().take(n_legacy_expr).sum::<f64>(),
        legacy_expr_ns_per_sample / vm_ns_per_sample,
    );

    // 2. Bounded-window STL benchmark: 100k samples, W = 2,000 samples, nested G_[0,2us](F_[0,0.5us](...)) + Until.
    let n_stl = 100_000usize;
    let times_si: Vec<f64> = (0..n_stl).map(|i| (i as f64) * 1e-9).collect();
    let times_q: Vec<Time> = times_si.iter().map(|&ts| ts * second).collect();
    let v_dd: Vec<f64> = (0..n_stl)
        .map(|i| 1.18 + 0.06 * ((i as f64) * 0.005).sin())
        .collect();
    let v_out: Vec<f64> = (0..n_stl)
        .map(|i| 1.0 + 0.08 * ((i as f64) * 0.003).cos())
        .collect();

    let mut dyn_sig = BTreeMap::new();
    dyn_sig.insert(
        "V_dd".to_owned(),
        v_dd.iter().map(|&v| DynQuantity::from(v * volt)).collect(),
    );
    dyn_sig.insert(
        "V_out".to_owned(),
        v_out.iter().map(|&v| DynQuantity::from(v * volt)).collect(),
    );
    let legacy_trace = StlTrace::new(times_q, dyn_sig).unwrap();
    let soa_trace = legacy_trace.to_soa();
    let stl_env = legacy_trace.env();

    let pred_a = StlFormula::atomic(
        StlPredicate::new(
            TypedExpr::compile("abs(V_out - 1.0 V)", stl_env).unwrap(),
            CompareOp::Le,
            TypedExpr::compile("0.10 V", stl_env).unwrap(),
        )
        .unwrap(),
    );
    let pred_b = StlFormula::atomic(
        StlPredicate::new(
            TypedExpr::compile("V_dd", stl_env).unwrap(),
            CompareOp::Ge,
            TypedExpr::compile("1.15 V", stl_env).unwrap(),
        )
        .unwrap(),
    );

    let win_w = TimeInterval::new(100.0 * nanosecond, 2_100.0 * nanosecond).unwrap();
    let stl_formula =
        StlFormula::always(Some(win_w), StlFormula::until(Some(win_w), pred_a, pred_b));

    let t_leg = Instant::now();
    let legacy_res = legacy_stl_series(&stl_formula, &legacy_trace).unwrap();
    let legacy_stl_ms = t_leg.elapsed().as_secs_f64() * 1e3;

    let compiled_stl = stl_formula.compile().unwrap();
    let mut stl_ws = compiled_stl.workspace(n_stl);
    let mut fast_res = vec![0.0_f64; n_stl];
    compiled_stl
        .eval_soa_into(&soa_trace, &mut fast_res, &mut stl_ws)
        .unwrap();

    let t_fast = Instant::now();
    compiled_stl
        .eval_soa_into(&soa_trace, &mut fast_res, &mut stl_ws)
        .unwrap();
    let fast_stl_ms = t_fast.elapsed().as_secs_f64() * 1e3;

    assert_close(fast_res[0], legacy_res[0], 1e-14, "bench stl parity [0]");
    assert_close(
        fast_res[n_stl / 2],
        legacy_res[n_stl / 2],
        1e-14,
        "bench stl parity [mid]",
    );

    println!(
        "[TH20 STL 100k, W=2000, G(Until)] legacy={legacy_stl_ms:.2} ms | \
         compiled_soa_o_n={fast_stl_ms:.3} ms | speedup={:.1}x",
        legacy_stl_ms / fast_stl_ms,
    );

    // 3. Also time 1,000,000-sample bounded-window STL (W = 10,000) on the O(N) engine.
    let n_1m = 1_000_000usize;
    let times_1m: Vec<f64> = (0..n_1m).map(|i| (i as f64) * 1e-9).collect();
    let mut map_1m = BTreeMap::new();
    map_1m.insert(
        "V_dd".to_owned(),
        StlSignal::new(
            (0..n_1m)
                .map(|i| 1.18 + 0.06 * ((i as f64) * 0.005).sin())
                .collect(),
            Dimension::VOLTAGE,
        )
        .unwrap(),
    );
    map_1m.insert(
        "V_out".to_owned(),
        StlSignal::new(
            (0..n_1m)
                .map(|i| 1.0 + 0.08 * ((i as f64) * 0.003).cos())
                .collect(),
            Dimension::VOLTAGE,
        )
        .unwrap(),
    );
    let soa_1m = StlTraceSoA::from_si(times_1m, map_1m).unwrap();
    let win_10k = TimeInterval::new(500.0 * nanosecond, 10_500.0 * nanosecond).unwrap();
    let pred_1m_a = StlFormula::atomic(
        StlPredicate::new(
            TypedExpr::compile("abs(V_out - 1.0 V)", soa_1m.env()).unwrap(),
            CompareOp::Le,
            TypedExpr::compile("0.10 V", soa_1m.env()).unwrap(),
        )
        .unwrap(),
    );
    let pred_1m_b = StlFormula::atomic(
        StlPredicate::new(
            TypedExpr::compile("V_dd", soa_1m.env()).unwrap(),
            CompareOp::Ge,
            TypedExpr::compile("1.15 V", soa_1m.env()).unwrap(),
        )
        .unwrap(),
    );
    let formula_1m = StlFormula::always(
        Some(win_10k),
        StlFormula::until(Some(win_10k), pred_1m_a, pred_1m_b),
    );
    let compiled_1m = formula_1m.compile().unwrap();
    let mut ws_1m = compiled_1m.workspace(n_1m);
    let mut out_1m = vec![0.0_f64; n_1m];
    compiled_1m
        .eval_soa_into(&soa_1m, &mut out_1m, &mut ws_1m)
        .unwrap();

    let t_1m = Instant::now();
    compiled_1m
        .eval_soa_into(&soa_1m, &mut out_1m, &mut ws_1m)
        .unwrap();
    let ms_1m = t_1m.elapsed().as_secs_f64() * 1e3;

    println!(
        "[TH20 STL 1M, W=10000, G(Until)] compiled_soa_o_n={ms_1m:.2} ms (rho0={:.6})",
        out_1m[0]
    );
}
