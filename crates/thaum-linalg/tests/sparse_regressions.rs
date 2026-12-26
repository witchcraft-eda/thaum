//! Integration tests for sparse regressions.

#![cfg(feature = "sparse")]

use gemmstone::{Executor::Seq, MemBuffer, MemStack, sparse::LuOptions};
use thaum::f64::{Current, Voltage, ohm, siemens};
use thaum_linalg::{PartitionedSpace, ScaleDescriptor, TypedCoo, TypedSparseLu};

fn check_new_couplings(n: usize) {
    let mut vb = PartitionedSpace::<f64>::builder();
    let v = vb.push_block::<Voltage>("node voltages", n);
    let vs = vb.build();
    let mut ib = PartitionedSpace::<f64>::builder();
    let i = ib.push_block::<Current>("KCL", n);
    let is = ib.build();
    let mut g = TypedCoo::<f64, u32>::new(vs.clone(), is.clone());
    let mut off = Vec::new();
    for j in 0..n {
        g.push_block(&i, j, &v, j, 4.0 * siemens).unwrap();
        if j > 0 {
            off.push(g.push_block(&i, j, &v, j - 1, 0.0 * siemens).unwrap());
            off.push(g.push_block(&i, j - 1, &v, j, 0.0 * siemens).unwrap());
        }
    }
    let (mut gm, map) = g.compile_csc().unwrap();
    let mut mem = MemBuffer::new(TypedSparseLu::<f64, u32>::factor_scratch_req(n, Seq));
    let factor = |gm: &thaum_linalg::TypedCompressedMat<f64, u32>, mem: &mut MemBuffer| {
        TypedSparseLu::analyze_and_factor(
            gm,
            ScaleDescriptor::uniform(n, n),
            LuOptions::default(),
            Seq,
            MemStack::new(mem),
        )
        .unwrap()
    };
    let mut lu = factor(&gm, &mut mem);
    // For the updated tridiagonal matrix, b = A * [1, ..., 1].
    let mut rhs = is.zeros();
    rhs.as_raw_mut().fill(2.);
    rhs.as_raw_mut()[0] = 3.;
    rhs.as_raw_mut()[n - 1] = 3.;
    for t in off {
        gm.set(map.slot(t), -1.0 * siemens);
    }
    lu = lu.refactor(&gm, Seq, MemStack::new(&mut mem)).unwrap();
    let stat = lu.status().unwrap();
    let mut sb = MemBuffer::new(lu.solve_into_with_report_scratch_req(Seq));
    let mut x = vs.zeros();
    let report = lu
        .solve_into_with_report(&gm, rhs.view(), x.view_mut(), Seq, MemStack::new(&mut sb))
        .unwrap();
    assert!(report.error.componentwise_backward().unwrap() < 1e-12);
    let fresh = factor(&gm, &mut mem);
    let mut expected = vs.zeros();
    fresh
        .solve_into(rhs.view(), expected.view_mut(), Seq, MemStack::new(&mut sb))
        .unwrap();
    assert!(expected.as_raw().iter().all(|v| (v - 1.0).abs() < 1e-12));
    assert!(
        x.as_raw().iter().all(|v| (v - 1.0).abs() < 1e-12),
        "n={n}, {stat:?}, x begins {:?}, expected ones, backward error {}",
        &x.as_raw()[..3],
        report.error.componentwise_backward().unwrap()
    );
}

#[test]
fn structural_zero_control_511() {
    check_new_couplings(511)
}

#[test]
fn structural_zero_activation_512() {
    check_new_couplings(512)
}

fn one_block<Q: thaum::PhysicalQuantity<f64>>() -> PartitionedSpace<f64> {
    let mut b = PartitionedSpace::<f64>::builder();
    b.push_block::<Q>("value", 1);
    b.build()
}

#[test]
fn foreign_slot_must_not_add_ohms_to_siemens() {
    let vs = one_block::<Voltage>();
    let is = one_block::<Current>();
    let mut g = TypedCoo::<f64>::new(vs.clone(), is.clone());
    g.push(0, 0, 2.0 * siemens).unwrap();
    let (mut gm, _) = g.compile_csc().unwrap();
    let mut r = TypedCoo::<f64>::new(is, vs);
    let rt = r.push(0, 0, 100.0 * ohm).unwrap();
    let (_, rmap) = r.compile_csc().unwrap();
    let rejected = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        gm.stamp(rmap.slot(rt), 3.0 * ohm)
    }));
    assert!(rejected.is_err());
    assert_eq!(gm.values(), &[2.0]);
}

#[test]
fn report_must_reject_reversed_physical_spaces() {
    let vs = one_block::<Voltage>();
    let is = one_block::<Current>();
    let mut g = TypedCoo::<f64>::new(vs.clone(), is.clone());
    g.push(0, 0, 2.0 * siemens).unwrap();
    let (gm, _) = g.compile_csc().unwrap();
    let mut r = TypedCoo::<f64>::new(is.clone(), vs.clone());
    r.push(0, 0, 2.0 * ohm).unwrap();
    let (rm, _) = r.compile_csc().unwrap();
    let mut mem = MemBuffer::new(TypedSparseLu::<f64>::factor_scratch_req(1, Seq));
    let lu = TypedSparseLu::analyze_and_factor(
        &gm,
        ScaleDescriptor::uniform(1, 1),
        LuOptions::default(),
        Seq,
        MemStack::new(&mut mem),
    )
    .unwrap();
    let mut sb = MemBuffer::new(lu.solve_into_with_report_scratch_req(Seq));
    let mut x = vs.zeros();
    let result = lu.solve_into_with_report(
        &rm,
        is.borrow(&[4.0]).unwrap(),
        x.view_mut(),
        Seq,
        MemStack::new(&mut sb),
    );
    assert_eq!(x.as_raw(), &[0.]);
    assert!(
        result.is_err(),
        "checked a conductance solve against resistance: {result:?}"
    );
}

#[test]
fn equal_scales_preserve_coefficient() {
    let mut g = TypedCoo::<f64>::new(one_block::<Voltage>(), one_block::<Current>());
    g.push(0, 0, 1e-23 * siemens).unwrap();
    let (gm, _) = g.compile_csc().unwrap();
    let scales = ScaleDescriptor::from_raw(vec![1e300], vec![1e300]).unwrap();
    let mut a = [0.0];
    scales.normalize_compressed(gm.raw(), &mut a).unwrap();
    assert!((a[0] / 1e-23 - 1.0).abs() < 1e-14, "1e-23 became {:?}", a);
}

#[test]
fn triplet_and_layout_ownership_survive_cloning() {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    let mut a = TypedCoo::<f64>::new(one_block::<Voltage>(), one_block::<Current>());
    let common = a.push(0, 0, 1. * siemens).unwrap();
    let mut b = a.clone();
    let left = a.push(0, 0, 2. * siemens).unwrap();
    let right = b.push(0, 0, 3. * siemens).unwrap();
    let (mat, map) = a.clone().compile_csc().unwrap();
    let (mut csr, csr_map) = a.compile_csr().unwrap();
    let (_, other) = b.compile_csc().unwrap();
    assert_ne!(left, right);
    assert!(catch_unwind(|| other.slot(left)).is_err());
    assert!(catch_unwind(|| map.slot(right)).is_err());
    let slot = map.slot(common);
    assert_ne!(slot, csr_map.slot(common));
    assert!(catch_unwind(AssertUnwindSafe(|| slot.set(&mut csr, 4. * siemens))).is_err());
    assert_eq!(csr.values(), &[3.]);
    let mut cloned = mat.clone();
    slot.set(&mut cloned, 10. * siemens);
    slot.stamp(&mut cloned, 1. * siemens);
    assert_eq!(cloned.values(), &[11.]);
    assert_eq!(mat.values(), &[3.]);
}

#[test]
fn extreme_scale_ratios_round_only_the_final_coefficient() {
    for (coefficient, dx, db, expected) in [
        (-1e-23, 2e300, 1e300, -2e-23),
        (1e300, 1e-300, 1e23, 1e-23),
        (1e-300, 1e300, 1e-23, 1e23),
    ] {
        let mut g = TypedCoo::<f64>::new(one_block::<Voltage>(), one_block::<Current>());
        g.push(0, 0, coefficient * siemens).unwrap();
        let (gm, _) = g.compile_csc().unwrap();
        let scales = ScaleDescriptor::from_raw(vec![dx], vec![db]).unwrap();
        let mut a = [0.0];
        scales.normalize_compressed(gm.raw(), &mut a).unwrap();
        assert!((a[0] / expected - 1.0).abs() < 1e-14, "{a:?} vs {expected}");
    }
}
