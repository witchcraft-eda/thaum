//! Dedicated single-test process verifying **zero heap allocations** inside the
//! typed MNA Newton-Raphson inner loop (`TypedStampSlot::stamp` + `TypedSparseLuWorkspace::factor`
//! + `TypedSparseLuRef::solve_into` + zero-copy `PartitionedVector::block_mut`).

#![cfg(feature = "sparse")]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use thaum::f64::*;
use thaum_linalg::RefactorStatus;
use thaum_linalg::{PartitionedSpace, ScaleDescriptor, TypedCoo, TypedSparseLuWorkspace};

struct Counter;
static TRACK: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static ALLOCATOR: Counter = Counter;

unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACK.load(SeqCst) {
            ALLOCATIONS.fetch_add(1, SeqCst);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if TRACK.load(SeqCst) {
            ALLOCATIONS.fetch_add(1, SeqCst);
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if TRACK.load(SeqCst) {
            ALLOCATIONS.fetch_add(1, SeqCst);
        }
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

fn diode_iv_g(vd: Voltage, i_s: Current, v_t: Voltage) -> (Current, ElectricalConductance) {
    let ratio = (vd / v_t).into_inner().clamp(-40.0, 40.0);
    let e = ratio.exp();
    (i_s * (e - 1.0), (i_s / v_t) * e + 1e-12 * siemens)
}

#[test]
fn typed_mna_newton_inner_loop_does_not_allocate() {
    let v_src = 5.0 * volt;
    let g1: ElectricalConductance = 1.0 / (1.0 * kiloohm);
    let g2: ElectricalConductance = 1.0 / (2.0 * kiloohm);
    let i_s = 1.0 * picoampere;
    let v_t = 25.85 * millivolt;

    let mut dom_b = PartitionedSpace::<f64>::builder();
    let v_blk = dom_b.push_block::<Voltage>("v", 2);
    let i_blk = dom_b.push_block::<Current>("i", 1);
    let domain = dom_b.build();

    let mut cod_b = PartitionedSpace::<f64>::builder();
    let kcl_blk = cod_b.push_block::<Current>("kcl", 2);
    let vsrc_blk = cod_b.push_block::<Voltage>("vsrc", 1);
    let codomain = cod_b.build();

    let mut coo = TypedCoo::<f64, u32>::new(domain.clone(), codomain.clone());
    let t00 = coo.push_block(&kcl_blk, 0, &v_blk, 0, g1).unwrap();
    let t01 = coo.push_block(&kcl_blk, 0, &v_blk, 1, -g1).unwrap();
    let t10 = coo.push_block(&kcl_blk, 1, &v_blk, 0, -g1).unwrap();
    let t11 = coo.push_block(&kcl_blk, 1, &v_blk, 1, g1).unwrap();
    let t_r2 = coo.push_block(&kcl_blk, 1, &v_blk, 1, g2).unwrap();
    let t_d1 = coo
        .push_block(&kcl_blk, 1, &v_blk, 1, 1.0 * millisiemens)
        .unwrap();
    let t_vs0 = coo.push_block(&kcl_blk, 0, &i_blk, 0, 1.0_f64).unwrap();
    let t_vs1 = coo.push_block(&vsrc_blk, 0, &v_blk, 0, 1.0_f64).unwrap();

    let (mut jac, map) = coo.compile_csc().unwrap();
    let s00 = map.slot(t00);
    let s01 = map.slot(t01);
    let s10 = map.slot(t10);
    let s11 = map.slot(t11);
    let s_r2 = map.slot(t_r2);
    let s_d1 = map.slot(t_d1);
    let s_vs0 = map.slot(t_vs0);
    let s_vs1 = map.slot(t_vs1);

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
    let mut converged = false;
    let mut reused = 0usize;

    // Initialize factor storage and solve scratch before measuring numeric updates.
    workspace
        .factor(&jac)
        .unwrap()
        .solve_into(&rhs, &mut dx)
        .unwrap();
    TRACK.store(true, SeqCst);
    for _ in 0..25 {
        let v0 = state.block(&v_blk)[0];
        let v1 = state.block(&v_blk)[1];
        let i_vs = state.block(&i_blk)[0];
        let (id, gd) = diode_iv_g(v1, i_s, v_t);

        let f0 = g1 * (v0 - v1) + i_vs;
        let f1 = g1 * (v1 - v0) + g2 * v1 + id;
        let f2 = v0 - v_src;
        if f0.abs() < 1e-13 * ampere && f1.abs() < 1e-13 * ampere && f2.abs() < 1e-13 * volt {
            converged = true;
            break;
        }

        jac.fill_zero();
        jac.stamp(s00, g1);
        jac.stamp(s01, -g1);
        jac.stamp(s10, -g1);
        jac.stamp(s11, g1);
        jac.stamp(s_r2, g2);
        jac.stamp(s_d1, gd);
        jac.stamp(s_vs0, 1.0_f64);
        jac.stamp(s_vs1, 1.0_f64);

        let mut lu = workspace.factor(&jac).unwrap();
        if lu.status() == Some(RefactorStatus::Reused) {
            reused += 1;
        }

        rhs.block_mut(&kcl_blk)[0] = -f0;
        rhs.block_mut(&kcl_blk)[1] = -f1;
        rhs.block_mut(&vsrc_blk)[0] = -f2;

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
    TRACK.store(false, SeqCst);

    assert_eq!(
        ALLOCATIONS.load(SeqCst),
        0,
        "typed MNA hot loop allocated on heap!"
    );
    assert!(converged);
    assert!(reused > 0);
}
