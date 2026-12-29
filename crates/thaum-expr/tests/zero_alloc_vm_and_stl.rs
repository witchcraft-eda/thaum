//! Counting-allocator zero-allocation proofs for warm `CompiledExpr` and
//! `CompiledStlFormula` evaluations.

use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};

use thaum::f64::*;
use thaum::parsing::Dimension;
use thaum_expr::{
    CompareOp, CompiledStlFormula, DimEnv, StlFormula, StlPredicate, StlSignal, StlTraceSoA,
    TimeInterval, TypedExpr,
};

struct CountingAlloc;

static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

// SAFETY: delegates directly to `std::alloc::System` while incrementing an atomic counter.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        // SAFETY: forwarded to `System::alloc` with identical layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarded to `System::dealloc` with identical pointer and layout.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        // SAFETY: forwarded to `System::realloc` with identical arguments.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let before = ALLOC_COUNT.load(Ordering::SeqCst);
    let result = f();
    let after = ALLOC_COUNT.load(Ordering::SeqCst);

    (result, after.saturating_sub(before))
}

#[test]
fn warm_compiled_expr_and_stl_evaluations_perform_zero_heap_allocations() {
    let n = 4096usize;
    let env = DimEnv::new()
        .bind("V", Dimension::VOLTAGE)
        .bind("I", Dimension::CURRENT)
        .bind("R", Dimension::RESISTANCE)
        .bind("x", Dimension::DIMENSIONLESS);

    // 1. Complex CompiledExpr including FMA, div, abs, sqrt, sin, cos, exp, ln.
    let expr = TypedExpr::compile(
        "V^2 / R + V * I + abs(V - 1.0 V) * (V / R) * (sin(x) + cos(x) + exp(0.1 * x) + ln(x + 2.0) + sqrt(x + 1.0))",
        &env,
    )
    .unwrap();
    let compiled = expr.compile_vm().unwrap();
    let mut vm_ws = compiled.workspace();

    let v: Vec<f64> = (0..n).map(|i| 1.0 + 0.1 * (i as f64 / n as f64)).collect();
    let i_sig: Vec<f64> = (0..n)
        .map(|i| 0.01 + 0.002 * (i as f64 / n as f64))
        .collect();
    let r: Vec<f64> = vec![100.0; n];
    let x: Vec<f64> = (0..n).map(|i| 0.25 + (i as f64 / n as f64)).collect();

    let mut slots = Vec::with_capacity(compiled.num_vars());
    compiled
        .bind_slots(
            |name| match name {
                "V" => Some((v.as_slice(), Dimension::VOLTAGE)),
                "I" => Some((i_sig.as_slice(), Dimension::CURRENT)),
                "R" => Some((r.as_slice(), Dimension::RESISTANCE)),
                "x" => Some((x.as_slice(), Dimension::DIMENSIONLESS)),
                _ => None,
            },
            &mut slots,
        )
        .unwrap();

    let mut out = vec![0.0_f64; n];

    // Warm-up call
    compiled
        .eval_slice_into(&slots, &mut out, &mut vm_ws)
        .unwrap();

    // Hot loop must perform strictly zero heap allocations.
    let ((), expr_allocs) = measure_allocs(|| {
        for _ in 0..8 {
            compiled
                .eval_slice_into(&slots, &mut out, &mut vm_ws)
                .unwrap();
        }
    });

    assert_eq!(
        expr_allocs, 0,
        "CompiledExpr::eval_slice_into allocated {expr_allocs} times in warm loop"
    );

    // 2. Complex CompiledStlFormula with nested Always, Eventually, Until, and Implies.
    let times_si: Vec<f64> = (0..n).map(|k| (k as f64) * 1e-9).collect();
    let mut signals = BTreeMap::new();
    signals.insert(
        "V".to_owned(),
        StlSignal::new(v, Dimension::VOLTAGE).unwrap(),
    );
    signals.insert(
        "I".to_owned(),
        StlSignal::new(i_sig, Dimension::CURRENT).unwrap(),
    );
    let trace = StlTraceSoA::from_si(times_si, signals).unwrap();

    let p_v = StlFormula::atomic(
        StlPredicate::new(
            TypedExpr::compile("abs(V - 1.05 V)", trace.env()).unwrap(),
            CompareOp::Le,
            TypedExpr::compile("0.10 V", trace.env()).unwrap(),
        )
        .unwrap(),
    );
    let p_p = StlFormula::atomic(
        StlPredicate::new(
            TypedExpr::compile("V * I", trace.env()).unwrap(),
            CompareOp::Le,
            TypedExpr::compile("20 mW", trace.env()).unwrap(),
        )
        .unwrap(),
    );
    let win_a = TimeInterval::new(10.0 * nanosecond, 200.0 * nanosecond).unwrap();
    let win_b = TimeInterval::new(0.0 * nanosecond, 80.0 * nanosecond).unwrap();

    let formula = StlFormula::always(
        Some(win_a),
        StlFormula::implies(
            p_v.clone(),
            StlFormula::until(
                Some(win_b),
                p_p.clone(),
                StlFormula::eventually(Some(win_b), p_v),
            ),
        ),
    );

    let compiled_stl = CompiledStlFormula::compile(&formula).unwrap();
    let mut stl_ws = compiled_stl.workspace(n);
    let mut stl_out = vec![0.0_f64; n];

    // Warm-up
    compiled_stl
        .eval_soa_into(&trace, &mut stl_out, &mut stl_ws)
        .unwrap();
    let _ = compiled_stl
        .robustness_soa_with(&trace, &mut stl_ws)
        .unwrap();

    // Hot loop must perform strictly zero heap allocations.
    let (rho0, stl_allocs) = measure_allocs(|| {
        let mut acc = 0.0_f64;

        for _ in 0..8 {
            compiled_stl
                .eval_soa_into(&trace, &mut stl_out, &mut stl_ws)
                .unwrap();
            acc += compiled_stl
                .robustness_soa_with(&trace, &mut stl_ws)
                .unwrap();
        }

        acc
    });

    assert!(rho0.is_finite());
    assert_eq!(
        stl_allocs, 0,
        "CompiledStlFormula allocated {stl_allocs} times in warm loop"
    );
}
