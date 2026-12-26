//! Integration tests for solver workspace.

#![cfg(feature = "sparse")]

use gemmstone::iterative::IterativeOptions;
use gemmstone::sparse::{LuOptions, NumericLuOptions, SymbolicLuOptions};
use gemmstone::{
    Accum, Executor::Seq, IdentityPreconditioner, LinOp, MemBuffer, MemStack, VectorView,
    VectorViewMut,
};
use thaum::f64::{Current, Voltage, siemens, volt};
use thaum_linalg::{
    IterativeSolveError, IterativeSolvePlan, KrylovMethod, OperatorError, PartitionedSpace,
    PhysicalQuantity, ScaleDescriptor, SolveError, StackReq, TypedCoo, TypedSparseLu,
    iterative_solve_scratch_req, solve_partitioned_iterative,
};

fn space<Q: PhysicalQuantity<f64>>(n: usize) -> PartitionedSpace<f64> {
    let mut builder = PartitionedSpace::builder();
    builder.push_block::<Q>("block", n);
    builder.build()
}

fn diagonal(n: usize) -> TypedCoo<f64> {
    let mut a = TypedCoo::new(space::<Voltage>(n), space::<Current>(n));
    for i in 0..n {
        a.push(i, i, 2. * siemens).unwrap();
    }
    a
}

#[test]
fn direct_solvers_reject_short_scratch_before_mutation() {
    let mut coo = diagonal(2);
    coo.push(1, 0, -1. * siemens).unwrap();
    coo.push(0, 1, -1. * siemens).unwrap();
    let (a, _) = coo.compile_csc().unwrap();
    let mut mem = MemBuffer::new(TypedSparseLu::<f64>::factor_scratch_req(2, Seq));
    let mut small = MemBuffer::new(StackReq::new::<u8>(1));
    let stack = MemStack::new(&mut small);
    let short = |req: StackReq| SolveError::InsufficientScratch {
        required_bytes: req.size_bytes(),
        available_bytes: 1,
    };
    let analysis = TypedSparseLu::analyze(
        &a,
        SymbolicLuOptions::default(),
        Seq,
        MemStack::new(&mut mem),
    )
    .unwrap();
    let req = analysis.factor_scratch_req(Seq);
    assert_eq!(
        analysis
            .factor(
                ScaleDescriptor::uniform(2, 2),
                NumericLuOptions::default(),
                Seq,
                stack
            )
            .unwrap_err(),
        short(req),
    );
    let lu = TypedSparseLu::analyze_and_factor(
        &a,
        ScaleDescriptor::uniform(2, 2),
        LuOptions::default(),
        Seq,
        MemStack::new(&mut mem),
    )
    .unwrap();
    let req = lu.refactor_scratch_req(Seq);
    assert_eq!(lu.refactor(&a, Seq, stack).unwrap_err(), short(req));
    let lu = TypedSparseLu::analyze_and_factor(
        &a,
        ScaleDescriptor::uniform(2, 2),
        LuOptions::default(),
        Seq,
        MemStack::new(&mut mem),
    )
    .unwrap();
    let b = a.codomain().borrow(&[1., 1.]).unwrap();
    let mut x = a.domain().zeros();
    x.as_raw_mut().fill(-5.);
    assert_eq!(
        lu.solve_into(b, x.view_mut(), Seq, stack),
        Err(short(lu.solve_scratch_req(Seq)))
    );
    assert_eq!(
        lu.refine_in_place(&a, b, x.view_mut(), 1, Seq, stack)
            .unwrap_err(),
        short(lu.refine_scratch_req(Seq))
    );
    assert_eq!(
        lu.report(&a, b, x.view(), stack),
        Err(short(lu.report_scratch_req()))
    );
    assert_eq!(x.as_raw(), &[-5.; 2]);
    // A failed scratch preflight leaves the completed factor usable.
    let mut mem = MemBuffer::new(lu.solve_scratch_req(Seq));
    lu.solve_into(b, x.view_mut(), Seq, MemStack::new(&mut mem))
        .unwrap();
    assert_eq!(x.as_raw(), &[1.; 2]);
}

#[test]
fn failed_report_preserves_the_previous_solution() {
    const N: usize = 16;
    let (a, _) = diagonal(N).compile_csc().unwrap();
    let mut mem = MemBuffer::new(TypedSparseLu::<f64>::factor_scratch_req(N, Seq));
    let lu = TypedSparseLu::analyze_and_factor(
        &a,
        ScaleDescriptor::uniform(N, N),
        LuOptions::default(),
        Seq,
        MemStack::new(&mut mem),
    )
    .unwrap();
    let b = a.codomain().borrow(&[1.; N]).unwrap();
    let mut x = a.domain().zeros();
    x.as_raw_mut().fill(-5.);
    // Enough to solve, but too little to finish the report.
    let mut mem = MemBuffer::new(lu.solve_scratch_req(Seq));
    let stack = MemStack::new(&mut mem);
    assert_eq!(
        lu.solve_into_with_report(&a, b, x.view_mut(), Seq, stack),
        Err(SolveError::InsufficientScratch {
            required_bytes: lu.solve_into_with_report_scratch_req(Seq).size_bytes(),
            available_bytes: stack.len_bytes(),
        })
    );
    assert_eq!(x.as_raw(), &[-5.; N]);

    let mut mem = MemBuffer::new(lu.solve_into_with_report_scratch_req(Seq));
    let stack = MemStack::new(&mut mem);
    let mut invalid = a.clone();
    invalid.values_mut()[0] = f64::NAN;
    assert_eq!(
        lu.solve_into_with_report(&invalid, b, x.view_mut(), Seq, stack),
        Err(SolveError::Backend(gemmstone_core::SolveError::NonFinite)),
    );
    assert_eq!(x.as_raw(), &[-5.; N]);
}

#[test]
fn exact_lu_scratch_handles_singletons_and_blocks_and_reports_existing_solutions() {
    for block in [1, 2, 512] {
        let n = 512;
        let mut coo = diagonal(n);
        for i in 1..n {
            if i % block != 0 {
                coo.push(i, i - 1, -0.25 * siemens).unwrap();
                coo.push(i - 1, i, -0.25 * siemens).unwrap();
            }
        }
        let (a, _) = coo.compile_csc().unwrap();
        let mut mem = MemBuffer::new(TypedSparseLu::<f64>::analyze_scratch_req(n, Seq));
        let analysis = TypedSparseLu::analyze(
            &a,
            SymbolicLuOptions::default(),
            Seq,
            MemStack::new(&mut mem),
        )
        .unwrap();
        let req = analysis.factor_scratch_req(Seq);
        if block == 1 {
            assert_eq!(req.size_bytes(), 0);
        }
        if block < n {
            assert!(
                req.size_bytes() < TypedSparseLu::<f64>::factor_scratch_req(n, Seq).size_bytes()
            );
        }
        let mut mem = MemBuffer::new(req);
        let lu = analysis
            .factor(
                ScaleDescriptor::uniform(n, n),
                NumericLuOptions::default(),
                Seq,
                MemStack::new(&mut mem),
            )
            .unwrap();
        let mut x = a.domain().zeros();
        let b = vec![1.; n];
        let rhs = a.codomain().borrow(&b).unwrap();
        let mut mem = MemBuffer::new(lu.solve_into_with_report_scratch_req(Seq));
        let report = lu
            .solve_into_with_report(&a, rhs, x.view_mut(), Seq, MemStack::new(&mut mem))
            .unwrap();
        let mut mem = MemBuffer::new(lu.report_scratch_req());
        assert_eq!(
            lu.report(&a, rhs, x.view(), MemStack::new(&mut mem))
                .unwrap(),
            report
        );
        assert!(
            lu.report(
                &a,
                rhs,
                space::<Voltage>(n).zeros().view(),
                MemStack::new(&mut mem)
            )
            .is_err()
        );
        x.as_raw_mut()[0] += 1.;
        assert!(
            lu.report(&a, rhs, x.view(), MemStack::new(&mut mem))
                .unwrap()
                .error
                .componentwise_backward()
                .unwrap()
                > 0.1
        );
    }
}

#[test]
fn prepared_sparse_preserves_normalization_and_can_refresh_after_restamping() {
    for csr in [true, false] {
        let mut coo = diagonal(2);
        coo.push(1, 0, -0.5 * siemens).unwrap();
        let (mut a, _) = if csr {
            coo.compile_csr()
        } else {
            coo.compile_csc()
        }
        .unwrap();
        let scales = ScaleDescriptor::from_raw(vec![0.5, 2.], vec![2., 1.]).unwrap();
        let id = IdentityPreconditioner::new(2);
        let opts = IterativeOptions::default();
        let mut storage = vec![0.; a.nnz()];
        for diagonal in [2., 4.] {
            a.values_mut()[0] = diagonal;
            let plan = IterativeSolvePlan::new(
                &a,
                a.domain(),
                a.codomain(),
                &scales,
                &id,
                KrylovMethod::Gmres,
                opts,
                Seq,
            )
            .unwrap();
            let apply = |op: &dyn LinOp<f64>| {
                let mut out = [1.; 2];
                let mut mem = MemBuffer::new(op.apply_scratch_req(Seq));
                op.apply(
                    VectorView::from_slice(&[4., 2.]),
                    VectorViewMut::from_slice(&mut out),
                    Accum::Add,
                    2.,
                    Seq,
                    MemStack::new(&mut mem),
                )
                .unwrap();
                out
            };
            let expected = apply(plan.normalized_operator());
            let prepared = plan.prepare_sparse(&mut storage).unwrap();
            assert_eq!(apply(prepared.normalized_operator()), expected);
            let mut mem = MemBuffer::new(prepared.scratch_req());
            let mut x = [0.; 2];
            let out = prepared
                .solve_into(
                    a.codomain().borrow(&[4., 3.]).unwrap(),
                    a.domain().borrow_mut(&mut x).unwrap(),
                    MemStack::new(&mut mem),
                )
                .unwrap();
            assert!(out.error.componentwise_backward().unwrap() < 1e-12);
            assert!((x[0] - 4. / diagonal).abs() < 1e-12);
        }
    }
}

#[test]
fn restart_only_sizing_covers_budgets_larger_than_the_default() {
    let n = 1024;
    let (a, _) = diagonal(n).compile_csc().unwrap();
    let scales = ScaleDescriptor::uniform(n, n);
    let id = IdentityPreconditioner::new(n);
    let options = IterativeOptions {
        restart: n,
        max_iterations: n,
        ..Default::default()
    };
    let (domain, codomain) = (a.domain(), a.codomain());
    let method = KrylovMethod::Gmres;
    let plan =
        IterativeSolvePlan::new(&a, domain, codomain, &scales, &id, method, options, Seq).unwrap();
    let req = iterative_solve_scratch_req(&a, domain, codomain, &scales, &id, method, n, Seq);
    assert_eq!(req.size_bytes(), plan.scratch_req().size_bytes());
}

#[test]
fn gmres_rejects_mismatched_restart_sizing_before_writes() {
    let n = 64;
    let (a, _) = diagonal(n).compile_csc().unwrap();
    let scales = ScaleDescriptor::uniform(n, n);
    let id = IdentityPreconditioner::new(n);
    let opts = IterativeOptions {
        restart: 30,
        ..Default::default()
    };
    let method = KrylovMethod::Gmres;
    let (v, i) = (a.domain(), a.codomain());
    let plan = IterativeSolvePlan::new(&a, v, i, &scales, &id, method, opts, Seq).unwrap();
    let mut small = MemBuffer::new(iterative_solve_scratch_req(
        &a, v, i, &scales, &id, method, 1, Seq,
    ));
    let mut x = vec![3.; n];
    let b = vec![2.; n];
    let rhs = i.borrow(&b).unwrap();
    let err = solve_partitioned_iterative(
        &a,
        v,
        i,
        &scales,
        &id,
        rhs,
        v.borrow_mut(&mut x).unwrap(),
        method,
        opts,
        Seq,
        MemStack::new(&mut small),
    )
    .unwrap_err();
    assert!(
        matches!(err,IterativeSolveError::InsufficientScratch{required_bytes,..} if required_bytes==plan.scratch_req().size_bytes())
    );
    assert_eq!(x, vec![3.; n]);
    let mut mem = MemBuffer::new(plan.scratch_req());
    plan.solve_into(rhs, v.borrow_mut(&mut x).unwrap(), MemStack::new(&mut mem))
        .unwrap();
    assert!(x.iter().all(|v| (v - 1.).abs() < 1e-12));
}

#[test]
fn checked_handles_reject_foreign_layouts_before_writes_and_allow_clones() {
    let mut b = PartitionedSpace::builder();
    let id = b.push_block::<Voltage>("v", 1);
    let v = b.build();
    let mut values = [2.];
    assert_eq!(
        v.borrow_mut(&mut values).unwrap().try_block(&id).unwrap(),
        &[2. * volt]
    );
    assert!(
        space::<Voltage>(1)
            .borrow_mut(&mut values)
            .unwrap()
            .try_block(&id)
            .is_err()
    );
    let mut a = TypedCoo::<f64>::new(v, space::<Current>(1));
    let entry = a.push(0, 0, 1. * siemens).unwrap();
    let (a, map) = a.compile_csc().unwrap();
    let slot = map.try_slot(entry).unwrap();
    let mut clone = a.clone();
    clone.try_stamp(slot, 2. * siemens).unwrap();
    assert_eq!(clone.values(), &[3.]);
    clone.try_set(slot, 4. * siemens).unwrap();
    assert_eq!(clone.values(), &[4.]);
    let (mut other, other_map) = diagonal(1).compile_csc().unwrap();
    assert!(matches!(
        other_map.try_slot(entry),
        Err(OperatorError::ForeignTriplet)
    ));
    assert_eq!(
        other.try_stamp(slot, 1. * siemens),
        Err(OperatorError::ForeignStampSlot)
    );
    assert_eq!(
        other.try_set(slot, 1. * siemens),
        Err(OperatorError::ForeignStampSlot)
    );
    assert_eq!(other.values(), &[2.]);
}

#[test]
fn complex_prepared_product_retains_phase_and_scaling() {
    use thaum::Complex;
    let mut domain = PartitionedSpace::<Complex<f64>>::builder();
    domain.push_block::<Complex<Voltage>>("v", 1);
    let mut codomain = PartitionedSpace::<Complex<f64>>::builder();
    codomain.push_block::<Complex<Current>>("i", 1);
    let mut coo = TypedCoo::<Complex<f64>>::new(domain.build(), codomain.build());
    coo.push(0, 0, Complex::from_cartesian(3. * siemens, 4. * siemens))
        .unwrap();
    let (a, _) = coo.compile_csc().unwrap();
    let scales = ScaleDescriptor::from_raw(vec![2.0], vec![4.0]).unwrap();
    let id = IdentityPreconditioner::new(1);
    let mut storage = [Complex::from_cartesian(0., 0.)];
    let prepared = IterativeSolvePlan::new(
        &a,
        a.domain(),
        a.codomain(),
        &scales,
        &id,
        KrylovMethod::Gmres,
        IterativeOptions::default(),
        Seq,
    )
    .unwrap()
    .prepare_sparse(&mut storage)
    .unwrap();
    let mut y = [Complex::from_cartesian(0., 0.)];
    prepared
        .normalized_operator()
        .apply(
            VectorView::from_slice(&[Complex::from_cartesian(0., 2.)]),
            VectorViewMut::from_slice(&mut y),
            Accum::Replace,
            Complex::from_cartesian(1., 0.),
            Seq,
            MemStack::new(&mut []),
        )
        .unwrap();
    assert_eq!(y[0], Complex::from_cartesian(-4., 3.));
}

#[test]
fn scales_belong_to_the_spaces_that_created_them() {
    let (a, _) = diagonal(1).compile_csc().unwrap();
    let scales = ScaleDescriptor::builder(&space::<Voltage>(1), a.codomain())
        .build()
        .unwrap();
    let mut scratch = MemBuffer::new(TypedSparseLu::<f64>::factor_scratch_req(1, Seq));

    assert_eq!(
        TypedSparseLu::analyze_and_factor(
            &a,
            scales.clone(),
            LuOptions::default(),
            Seq,
            MemStack::new(&mut scratch)
        )
        .unwrap_err(),
        SolveError::SpaceMismatch
    );
    assert!(matches!(
        thaum_linalg::NormalizedPartitionedLinOp::new(&a, a.domain(), a.codomain(), &scales),
        Err(SolveError::SpaceMismatch)
    ));
}

#[test]
fn power_gradient_uses_dual_units() {
    use thaum::f64::{Power, ampere};

    let mut domain = PartitionedSpace::<f64>::builder();
    let v = domain.try_push_block::<Voltage>("node", 1).unwrap();
    let mut codomain = PartitionedSpace::builder();
    let i = codomain.try_push_block::<Current>("balance", 1).unwrap();
    let mut coo = TypedCoo::<f64>::new(domain.build(), codomain.build());
    coo.push_block(&i, 0, &v, 0, 2. * siemens).unwrap();
    let (a, _) = coo.compile_csc().unwrap();

    let mut scratch = MemBuffer::new(TypedSparseLu::<f64>::factor_scratch_req(1, Seq));
    let lu = TypedSparseLu::analyze_and_factor(
        &a,
        ScaleDescriptor::uniform(1, 1),
        LuOptions::default(),
        Seq,
        MemStack::new(&mut scratch),
    )
    .unwrap();
    let mut rhs = a.domain().dual_zeros::<Power>().unwrap();
    let mut sol = a.codomain().dual_zeros::<Power>().unwrap();
    rhs.try_block_mut(&v).unwrap()[0] = 4.0 * ampere;
    let mut scratch = MemBuffer::new(lu.solve_scratch_req(Seq));
    lu.solve_adjoint_into(&rhs, &mut sol, Seq, MemStack::new(&mut scratch))
        .unwrap();
    assert_eq!(sol.try_block(&i).unwrap(), &[2.0 * volt]);
}
