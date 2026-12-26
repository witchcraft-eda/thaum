//! Integration tests for f32 and scheduler.

#![cfg(all(feature = "dense", feature = "sparse"))]

use thaum_linalg::f32::*;
use thaum_linalg::prelude::*;
use thaum_linalg::{
    Executor, IdentityPreconditioner, IterativeOptions, KrylovMethod, MemBuffer, MemStack,
    iterative_solve_scratch_req, solve_partitioned_iterative,
};

#[test]
fn f32_dense_and_linear_map_solves_keep_types_and_accuracy() {
    let k = DynamicMatrix::from_rows(vec![
        vec![4.0 * newton / meter, 1.0 * newton / meter],
        vec![1.0 * newton / meter, 3.0 * newton / meter],
    ])
    .unwrap();
    let f = DynamicVector::from_vec(vec![9.0 * newton, 7.0 * newton]);

    let x = k.solve(&f).unwrap();
    assert!((x[0].in_unit(meter) - 20.0 / 11.0).abs() < 1e-5);
    assert!((x[1].in_unit(meter) - 19.0 / 11.0).abs() < 1e-5);

    let map = LinearMap::<Voltage, Current>::from_si_rows([[2.5]]);
    let scales = MapScales::new(1.0 * volt, 1.0 * ampere).unwrap();
    let solved = map.factor(scales).unwrap().solve(7.5 * ampere).unwrap();
    assert!((solved.in_unit(volt) - 3.0).abs() < 1e-6);
}

#[test]
fn f32_sparse_lu_and_gmres_solve_mixed_unit_mna_system() {
    let mut dom_b = PartitionedSpace::<f32>::builder();
    let v_blk = dom_b.push_block::<Voltage>("v", 2);
    let i_blk = dom_b.push_block::<Current>("i", 1);
    let domain = dom_b.build();

    let mut cod_b = PartitionedSpace::<f32>::builder();
    let kcl_blk = cod_b.push_block::<Current>("kcl", 2);
    let vsrc_blk = cod_b.push_block::<Voltage>("vsrc", 1);
    let codomain = cod_b.build();

    let g1 = 1.0 / (2.0 * kiloohm);
    let g2 = 1.0 / (3.0 * kiloohm);

    let mut coo = TypedCoo::<f32, u32>::new(domain.clone(), codomain.clone());
    coo.push_block(&kcl_blk, 0, &v_blk, 0, g1).unwrap();
    coo.push_block(&kcl_blk, 0, &v_blk, 1, -g1).unwrap();
    coo.push_block(&kcl_blk, 1, &v_blk, 0, -g1).unwrap();
    coo.push_block(&kcl_blk, 1, &v_blk, 1, g1 + g2).unwrap();
    coo.push_block(&kcl_blk, 0, &i_blk, 0, 1.0_f32).unwrap();
    coo.push_block(&vsrc_blk, 0, &v_blk, 0, 1.0_f32).unwrap();

    let (mat, _) = coo.compile_csc().unwrap();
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

    let mut rhs = codomain.zeros();
    rhs.block_mut(&vsrc_blk)[0] = 5.0 * volt;

    let mut ws = TypedSparseLuWorkspace::analyze(&mat, scales.clone()).unwrap();
    let sol = ws.factor(&mat).unwrap().solve(&rhs).unwrap();
    assert!((sol.block(&v_blk)[0].in_unit(volt) - 5.0).abs() < 1e-5);
    assert!((sol.block(&v_blk)[1].in_unit(volt) - 3.0).abs() < 1e-5);
    assert!((sol.block(&i_blk)[0].in_unit(milliampere) + 1.0).abs() < 1e-5);

    // Krylov GMRES in f32
    let pre = IdentityPreconditioner::new(3);
    let mut x_it = domain.zeros();
    let req = iterative_solve_scratch_req(
        &mat,
        &domain,
        &codomain,
        &scales,
        &pre,
        KrylovMethod::Gmres,
        3,
        Executor::Seq,
    );
    let mut buf = MemBuffer::new(req);

    let rep = solve_partitioned_iterative(
        &mat,
        &domain,
        &codomain,
        &scales,
        &pre,
        rhs.view(),
        x_it.view_mut(),
        KrylovMethod::Gmres,
        IterativeOptions {
            max_iterations: 20,
            rtol: 1e-5,
            atol: 0.0,
            restart: 3,
            ..Default::default()
        },
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();

    assert!(rep.normalized_residual.unwrap() < 1e-5);
    assert!((x_it.block(&v_blk)[1].in_unit(volt) - 3.0).abs() < 1e-4);
}

#[cfg(feature = "scheduler")]
#[test]
fn scheduler_parallel_executor_runs_typed_sparse_and_iterative_solves() {
    use thaum_linalg::f64 as q64;
    use thaum_linalg::{SchedulerPolicy, SparseLuOptions, TypedSparseLu, WorkScheduler};

    let mut policy = SchedulerPolicy::default_for_host().clone();
    policy.fast_lanes = 2;
    policy.use_ecores_for_coarse_batch = false;

    let scheduler = WorkScheduler::with_policy(policy);
    let exec = Executor::Backend(&scheduler);

    let mut dom_b = PartitionedSpace::<f64>::builder();
    let v_blk = dom_b.push_block::<q64::Voltage>("v", 4);
    let domain = dom_b.build();

    let mut cod_b = PartitionedSpace::<f64>::builder();
    let i_blk = cod_b.push_block::<q64::Current>("i", 4);
    let codomain = cod_b.build();

    let mut coo = TypedCoo::<f64, u32>::new(domain.clone(), codomain.clone());
    for k in 0..4 {
        coo.push_block(&i_blk, k, &v_blk, k, 4.0 * q64::siemens)
            .unwrap();
        if k + 1 < 4 {
            coo.push_block(&i_blk, k, &v_blk, k + 1, -1.0 * q64::siemens)
                .unwrap();
            coo.push_block(&i_blk, k + 1, &v_blk, k, -1.0 * q64::siemens)
                .unwrap();
        }
    }

    let (mat, _) = coo.compile_csc().unwrap();
    let scales = ScaleDescriptor::builder(&domain, &codomain)
        .domain_scale(&v_blk, 1.0 * q64::volt)
        .unwrap()
        .codomain_scale(&i_blk, 1.0 * q64::ampere)
        .unwrap()
        .build()
        .unwrap();

    let mut rhs = codomain.zeros();
    for k in 0..4 {
        rhs.block_mut(&i_blk)[k] = (k as f64 + 1.0) * q64::ampere;
    }

    let mut fbuf = MemBuffer::new(TypedSparseLu::<f64, u32>::factor_scratch_req(4, exec));
    let lu = TypedSparseLu::analyze_and_factor(
        &mat,
        scales.clone(),
        SparseLuOptions::default(),
        exec,
        MemStack::new(&mut fbuf),
    )
    .unwrap();

    let mut sol = domain.zeros();
    let mut sbuf = MemBuffer::new(lu.solve_into_with_report_scratch_req(exec));
    let report = lu
        .solve_into_with_report(
            &mat,
            rhs.view(),
            sol.view_mut(),
            exec,
            MemStack::new(&mut sbuf),
        )
        .unwrap();

    assert!(report.normalized_residual.unwrap() < 1e-13);

    // Confirm parallel solution matches serial solve.
    let mut sol_seq = domain.zeros();
    let mut sbuf_seq = MemBuffer::new(lu.solve_scratch_req(Executor::Seq));
    lu.solve_into(
        rhs.view(),
        sol_seq.view_mut(),
        Executor::Seq,
        MemStack::new(&mut sbuf_seq),
    )
    .unwrap();

    for k in 0..4 {
        assert!(
            (sol.block(&v_blk)[k] - sol_seq.block(&v_blk)[k])
                .in_unit(q64::volt)
                .abs()
                < 1e-13
        );
    }
}
