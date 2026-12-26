//! Regression coverage for physical diagnostics and typed solver failures.

#![cfg(all(feature = "dense", feature = "sparse"))]

use gemmstone::iterative::{IterativeOptions, TerminationReason};
use gemmstone::{Executor::Seq, sparse::*};
use thaum::LinearMap;
use thaum::f64::{Current, Vector2, Voltage, siemens, volt};
use thaum_linalg::SolveError;
use thaum_linalg::{
    DenseLuOptions, ErrorMeasure, IterativeSolveError, IterativeSolvePlan, KrylovMethod,
    LinearMapExt, LinearMapFactorizationExt, PartitionedSpace, ResidualNorm, ScaleDescriptor,
    TypedCoo, TypedSparseLu, iterative_solve_scratch_req, solve_partitioned_iterative,
};

fn space<Q: thaum::PhysicalQuantity<f64>>(n: usize) -> PartitionedSpace<f64> {
    let mut b = PartitionedSpace::builder();
    b.push_block::<Q>("block", n);
    b.build()
}

#[test]
fn gmres_checks_original_rows_even_when_the_rounded_product_matches_the_rhs() {
    let mut coo = TypedCoo::<f64>::new(space::<Voltage>(3), space::<Current>(3));
    for (i, j, g) in [
        (0, 0, 1e16),
        (0, 1, 1.),
        (0, 2, -1e16),
        (1, 1, 1.),
        (2, 2, 1.),
    ] {
        coo.push(i, j, g * siemens).unwrap();
    }
    let scales = ScaleDescriptor::uniform(3, 3);
    let id = IdentityPreconditioner::new(3);
    for a in [
        coo.clone().compile_csr().unwrap().0,
        coo.compile_csc().unwrap().0,
    ] {
        for atol in [0., 2.] {
            let plan = IterativeSolvePlan::new(
                &a,
                a.domain(),
                a.codomain(),
                &scales,
                &id,
                KrylovMethod::Gmres,
                IterativeOptions {
                    atol,
                    ..Default::default()
                },
                Seq,
            )
            .unwrap();
            let rhs = a.codomain().borrow(&[0., 1., 1.]).unwrap();
            let mut x = [1.; 3];
            let mut mem = MemBuffer::new(plan.scratch_req());
            let result = plan.solve_into(
                rhs,
                a.domain().borrow_mut(&mut x).unwrap(),
                MemStack::new(&mut mem),
            );
            let mut storage = vec![0.; a.nnz()];
            let prepared = plan.prepare_sparse(&mut storage).unwrap();
            let mut mem = MemBuffer::new(prepared.scratch_req());
            let prepared_result = prepared.solve_into(
                rhs,
                a.domain().borrow_mut(&mut [1.; 3]).unwrap(),
                MemStack::new(&mut mem),
            );
            assert_eq!(result, prepared_result);
            if atol == 0. {
                assert_eq!(
                    result,
                    Err(IterativeSolveError::Solve(SolveError::Inaccurate))
                );
            } else {
                let report = result.unwrap();
                assert_eq!(report.iterations, Some(0));
                assert_eq!(report.physical_residuals[0].max_abs_si, 1.);
                assert_eq!(report.normalized_residual.unwrap(), 1. / 2f64.sqrt());
                assert_eq!(report.error.componentwise_backward().unwrap(), 5e-17);
            }
        }
    }
}

#[test]
fn sparse_report_accumulates_the_rhs_with_cancelling_products() {
    let mut coo = TypedCoo::<f64>::new(space::<Voltage>(2), space::<Current>(2));
    for (i, j, g) in [(0, 0, 1e16), (0, 1, -1e16), (1, 1, 1.)] {
        coo.push(i, j, g * siemens).unwrap();
    }
    let a = coo.compile_csc().unwrap().0;
    let mut mem = MemBuffer::new(TypedSparseLu::<f64>::factor_scratch_req(2, Seq));
    let lu = TypedSparseLu::analyze_and_factor(
        &a,
        ScaleDescriptor::uniform(2, 2),
        LuOptions::default(),
        Seq,
        MemStack::new(&mut mem),
    )
    .unwrap();
    let mut mem = MemBuffer::new(lu.report_scratch_req());
    let report = lu
        .report(
            &a,
            a.codomain().borrow(&[1., 1.]).unwrap(),
            a.domain().borrow(&[1., 1.]).unwrap(),
            MemStack::new(&mut mem),
        )
        .unwrap();
    assert_eq!(report.physical_residuals[0].l2_si, 1.);
    assert_eq!(report.normalized_residual.unwrap(), 1. / 2f64.sqrt());
}

#[test]
fn normalized_residual_is_scaled_before_rounding_the_physical_product() {
    let a = conductance(1e-300);
    let mut mem = MemBuffer::new(TypedSparseLu::<f64>::factor_scratch_req(1, Seq));
    let lu = TypedSparseLu::analyze_and_factor(
        &a,
        ScaleDescriptor::from_raw(vec![1.], vec![1e-300]).unwrap(),
        LuOptions::default(),
        Seq,
        MemStack::new(&mut mem),
    )
    .unwrap();
    let mut mem = MemBuffer::new(lu.report_scratch_req());
    let report = lu
        .report(
            &a,
            a.codomain().borrow(&[0.]).unwrap(),
            a.domain().borrow(&[1e-24]).unwrap(),
            MemStack::new(&mut mem),
        )
        .unwrap();
    assert_eq!(report.normalized_residual.unwrap(), 1e-24);
    assert_eq!(report.error.componentwise_backward().unwrap(), 1.);
}

#[test]
fn dense_residual_survives_cancelling_overflowing_products() {
    type Pair = Vector2<Voltage>;
    let map = LinearMap::<Pair, Pair>::from_si_rows([[1e308, -1e308], [0., 1.]]);
    let lu = map
        .factor_with_scratch(
            DenseLuOptions::default().equilibrate(false),
            thaum_linalg::MapScales::new(
                Pair::from_array([1. * volt; 2]),
                Pair::from_array([1e308 * volt, 1. * volt]),
            )
            .unwrap(),
            Seq,
            MemStack::new(&mut []),
        )
        .unwrap();
    let mut mem = MemBuffer::new(lu.solve_scratch_req(Seq));
    let (_, report) = lu
        .solve_with_report(
            Pair::from_array([0. * volt, 2. * volt]),
            Seq,
            MemStack::new(&mut mem),
        )
        .unwrap();
    assert_eq!(report.physical_residuals[0].max_abs_si, 0.);
    assert_eq!(report.normalized_residual.unwrap(), 0.);
    assert_eq!(report.error.componentwise_backward().unwrap(), 0.);
}

#[test]
fn dense_pivot_underflow_cannot_be_hidden_by_an_rhs_retry() {
    let map = LinearMap::<Voltage, Voltage>::from_si_rows([[1.]]);
    // Use 1e306 so gemmstone 0.3.0 disables its cached-reciprocal fast path
    // (`div_diag_cached`, which currently skips subnormal precision checks when
    // `inv_diag >= 1024 * MIN_POSITIVE`) and exercises `checked_div_field` for
    // both zero-underflow (1e-18) and subnormal-precision-loss (3e-18) cases.
    let lu = map
        .factor_with_scratch(
            DenseLuOptions::default().equilibrate(false),
            thaum_linalg::MapScales::new(1e306 * volt, 1. * volt).unwrap(),
            Seq,
            MemStack::new(&mut []),
        )
        .unwrap();
    let mut mem = MemBuffer::new(lu.solve_scratch_req(Seq));
    for rhs in [1e-18, 3e-18] {
        let result = lu.solve_with_report(rhs * volt, Seq, MemStack::new(&mut mem));
        assert_eq!(
            result.unwrap_err(),
            SolveError::Backend(gemmstone_core::SolveError::OutOfRange)
        );
    }
}

#[test]
fn pivot_underflow_preserves_the_output_in_all_direct_solve_modes() {
    let a = conductance(1.);
    for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        // Scale 1e306 exercises `checked_div_field` in gemmstone 0.3.0 for both
        // zero-underflow (1e-18) and subnormal-precision-loss (3e-18) inputs.
        let scales = if mode == ConjTrans::NoTrans {
            ScaleDescriptor::from_raw(vec![1e306], vec![1.])
        } else {
            ScaleDescriptor::from_raw(vec![1.], vec![1e-306])
        }
        .unwrap();
        let mut mem = MemBuffer::new(TypedSparseLu::<f64>::factor_scratch_req(1, Seq));
        let lu = TypedSparseLu::analyze_and_factor(
            &a,
            scales,
            LuOptions::default(),
            Seq,
            MemStack::new(&mut mem),
        )
        .unwrap();
        let mut mem = MemBuffer::new(lu.solve_into_with_report_scratch_req(Seq));
        for rhs in [[1e-18], [3e-18]] {
            let mut x = [-5.];
            let result = lu.solve_si_into(mode, &rhs, &mut x, Seq, MemStack::new(&mut mem));
            assert_eq!(
                result,
                Err(SolveError::Backend(gemmstone_core::SolveError::OutOfRange))
            );
            assert_eq!(x, [-5.]);
            if mode == ConjTrans::NoTrans {
                let result = lu.solve_into_with_report(
                    &a,
                    a.codomain().borrow(&rhs).unwrap(),
                    a.domain().borrow_mut(&mut x).unwrap(),
                    Seq,
                    MemStack::new(&mut mem),
                );
                assert_eq!(
                    result,
                    Err(SolveError::Backend(gemmstone_core::SolveError::OutOfRange))
                );
                assert_eq!(x, [-5.]);
            }
        }
    }
}

#[test]
fn a_nonzero_real_solution_cannot_mask_an_underflowed_imaginary_component() {
    let mut domain = PartitionedSpace::<Complex<f64>>::builder();
    domain.push_block::<Complex<Voltage>>("v", 1);
    let mut codomain = PartitionedSpace::<Complex<f64>>::builder();
    codomain.push_block::<Complex<Current>>("i", 1);
    let mut coo = TypedCoo::<Complex<f64>>::new(domain.build(), codomain.build());
    coo.push(0, 0, Complex::from_cartesian(1. * siemens, 0. * siemens))
        .unwrap();
    let a = coo.compile_csc().unwrap().0;
    let mut mem = MemBuffer::new(TypedSparseLu::<Complex<f64>>::factor_scratch_req(1, Seq));
    // Scale 1e306 routes through gemmstone 0.3.0's `checked_div_field` rather
    // than `div_diag_cached` (whose `m != T::ZERO` check can miss single-component
    // complex imaginary underflow when the real component is nonzero).
    let lu = TypedSparseLu::analyze_and_factor(
        &a,
        ScaleDescriptor::from_raw(vec![1e306], vec![1.]).unwrap(),
        LuOptions::default(),
        Seq,
        MemStack::new(&mut mem),
    )
    .unwrap();
    let mut mem = MemBuffer::new(lu.solve_scratch_req(Seq));
    let mut x = [Complex::from_cartesian(-5., -5.)];

    let underflow_rhs = [Complex::from_cartesian(1e306, 2.0e-18)];
    let result = lu.solve_si_into(
        ConjTrans::NoTrans,
        &underflow_rhs,
        &mut x,
        Seq,
        MemStack::new(&mut mem),
    );
    assert_eq!(
        result,
        Err(SolveError::Backend(gemmstone_core::SolveError::OutOfRange))
    );
    assert_eq!(x, [Complex::from_cartesian(-5., -5.)]);

    let representable_rhs = [Complex::from_cartesian(1e306, 1.0)];
    lu.solve_si_into(
        ConjTrans::NoTrans,
        &representable_rhs,
        &mut x,
        Seq,
        MemStack::new(&mut mem),
    )
    .unwrap();
    assert_eq!(x, representable_rhs);
}

#[test]
fn dense_residual_survives_overflow_of_the_scaled_rhs_norm() {
    let map = LinearMap::<Voltage, Voltage>::from_si_rows([[49.]]);
    let rhs = 1. * volt;
    let scales = thaum_linalg::MapScales::new(1. * volt, 1e-310 * volt).unwrap();
    let (_, report) = map
        .factorize()
        .unwrap()
        .solve_with_report(map, rhs, &scales)
        .unwrap();
    // The common scale cancels in the ratio even though 1 / 1e-310 overflows.
    let residual = report.physical_residuals[0].max_abs_si;
    assert!(residual > 0.);
    assert!((report.normalized_residual.unwrap() / residual - 1.).abs() <= f64::EPSILON);
}

#[test]
fn accelerated_residual_survives_overflow_of_the_scaled_rhs_norm() {
    type Pair = Vector2<Voltage>;
    let map = LinearMap::<Pair, Pair>::from_si_rows([[49., 0.], [0., 49.]]);
    let rhs = Pair::from_array([1. * volt; 2]);
    // Both normalized entries are finite, but their Euclidean norm overflows.
    let scales = thaum_linalg::MapScales::new(
        Pair::from_array([7e-309 * volt; 2]),
        Pair::from_array([7e-309 * volt; 2]),
    )
    .unwrap();
    let lu = map
        .factor_with_scratch(
            DenseLuOptions::default().equilibrate(false),
            scales,
            Seq,
            MemStack::new(&mut []),
        )
        .unwrap();
    assert_eq!(
        lu.solve_with_report(rhs, Seq, MemStack::new(&mut []))
            .unwrap_err(),
        SolveError::InsufficientScratch {
            required_bytes: lu.solve_scratch_req(Seq).size_bytes(),
            available_bytes: 0,
        }
    );
    let mut mem = MemBuffer::new(lu.solve_scratch_req(Seq));
    let (_, report) = lu
        .solve_with_report(rhs, Seq, MemStack::new(&mut mem))
        .unwrap();
    let residual = report.physical_residuals[0].max_abs_si;
    assert!(residual > 0.);
    assert_eq!(report.physical_residuals[1].max_abs_si, residual);
    assert!((report.normalized_residual.unwrap() / residual - 1.).abs() <= f64::EPSILON);
}

#[test]
fn direct_solve_preserves_output_when_the_last_coordinate_overflows() {
    let mut coo = TypedCoo::<f64>::new(space::<Voltage>(2), space::<Current>(2));
    coo.push(0, 0, 1. * siemens).unwrap();
    coo.push(1, 1, 1e-308 * siemens).unwrap();
    let (a, _) = coo.compile_csc().unwrap();
    for trans in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        let scales = if trans == ConjTrans::NoTrans {
            ScaleDescriptor::from_raw(vec![1., 1e308], vec![1., 1.])
        } else {
            ScaleDescriptor::from_raw(vec![1., 1.], vec![1., 1e-308])
        }
        .unwrap();
        let mut mem = MemBuffer::new(TypedSparseLu::<f64>::factor_scratch_req(2, Seq));
        let lu = TypedSparseLu::analyze_and_factor(
            &a,
            scales,
            LuOptions::default(),
            Seq,
            MemStack::new(&mut mem),
        )
        .unwrap();
        let mut mem = MemBuffer::new(lu.solve_scratch_req(Seq));
        let mut x = [-5.; 2];
        let result = lu.solve_si_into(trans, &[10., 2.], &mut x, Seq, MemStack::new(&mut mem));
        assert_eq!(
            result,
            Err(SolveError::Backend(gemmstone_core::SolveError::OutOfRange))
        );
        assert_eq!(x, [-5.; 2], "{trans:?}");

        if trans == ConjTrans::NoTrans {
            let mut mem = MemBuffer::new(lu.refine_scratch_req(Seq));
            let result = lu.refine_in_place(
                &a,
                a.codomain().borrow(&[10., 2.]).unwrap(),
                a.domain().borrow_mut(&mut x).unwrap(),
                1,
                Seq,
                MemStack::new(&mut mem),
            );
            assert_eq!(
                result.unwrap_err(),
                SolveError::Backend(gemmstone_core::SolveError::OutOfRange)
            );
            assert_eq!(x, [-5.; 2]);
        }
    }
}

fn check_identity_report(
    op: &impl thaum_linalg::Operator<thaum_linalg::Partitioned<f64>, thaum_linalg::Partitioned<f64>>,
    v: &PartitionedSpace<f64>,
    i: &PartitionedSpace<f64>,
) -> thaum_linalg::SolveReport<f64> {
    let scales = ScaleDescriptor::uniform(2, 2);
    let id = IdentityPreconditioner::new(2);
    let method = KrylovMethod::Cg;
    let opts = IterativeOptions::default();
    let mut mem = MemBuffer::new(iterative_solve_scratch_req(
        op,
        v,
        i,
        &scales,
        &id,
        method,
        opts.restart,
        Seq,
    ));
    let mut x = [1., 0.];
    let b = [1., 1e-10];
    solve_partitioned_iterative(
        op,
        v,
        i,
        &scales,
        &id,
        i.borrow(&b).unwrap(),
        v.borrow_mut(&mut x).unwrap(),
        method,
        opts,
        Seq,
        MemStack::new(&mut mem),
    )
    .unwrap()
}

#[test]
fn matrix_free_report_labels_its_normwise_estimate() {
    struct Identity;
    impl thaum_linalg::Operator<thaum_linalg::Partitioned<f64>, thaum_linalg::Partitioned<f64>>
        for Identity
    {
        type Error = std::convert::Infallible;
        fn apply_into(
            &self,
            x: thaum_linalg::PartitionedVectorView<'_, f64>,
            mut y: thaum_linalg::PartitionedVectorViewMut<'_, f64>,
            _: Executor<'_>,
            _: &mut MemStack,
        ) -> Result<(), Self::Error> {
            y.as_raw_mut().copy_from_slice(x.as_raw());
            Ok(())
        }
        fn apply_add_into(
            &self,
            x: thaum_linalg::PartitionedVectorView<'_, f64>,
            mut y: thaum_linalg::PartitionedVectorViewMut<'_, f64>,
            _: Executor<'_>,
            _: &mut MemStack,
        ) -> Result<(), Self::Error> {
            for (dst, src) in y.as_raw_mut().iter_mut().zip(x.as_raw()) {
                *dst += src;
            }
            Ok(())
        }
    }
    let report = check_identity_report(&Identity, &space::<Voltage>(2), &space::<Current>(2));
    assert_eq!(report.error.componentwise_backward(), None);
    let relative = report.error.relative_residual(ResidualNorm::L2).unwrap();
    assert!((relative - 5e-11).abs() < 1e-22);
}

#[test]
fn iterative_report_is_componentwise() {
    let v = space::<Voltage>(2);
    let i = space::<Current>(2);
    let mut g = TypedCoo::<f64>::new(v.clone(), i.clone());
    for k in 0..2 {
        g.push(k, k, 1. * siemens).unwrap();
    }
    let a = g.compile_csc().unwrap().0;
    let report = check_identity_report(&a, &v, &i);
    assert_eq!(report.error.componentwise_backward().unwrap(), 1.0);
}

#[test]
fn normalized_operator_does_not_report_impossible_shape() {
    let v = space::<Voltage>(1);
    let i = space::<Current>(1);
    let mut g = TypedCoo::<f64>::new(v, i.clone());
    g.push(0, 0, 1. * siemens).unwrap();
    let a = g.compile_csc().unwrap().0;
    let other_v = space::<Voltage>(1);
    let scales = ScaleDescriptor::uniform(1, 1);
    let op = thaum_linalg::NormalizedPartitionedLinOp::new(&a, &other_v, &i, &scales).unwrap();
    let mut mem = MemBuffer::new(op.apply_scratch_req(Seq));
    let result = op.apply(
        VectorView::from_slice(&[1.]),
        VectorViewMut::from_slice(&mut [0.]),
        Accum::Replace,
        1.,
        Seq,
        MemStack::new(&mut mem),
    );
    assert!(
        matches!(result,Err(gemmstone_core::SolveError::Operator(ref message)) if message.contains("partitioned space")),
        "{result:?}"
    );
}

#[test]
fn square_csr_factors_and_solves_accurately() {
    let v = space::<Voltage>(2);
    let i = space::<Current>(2);
    let mut g = TypedCoo::<f64>::new(v.clone(), i.clone());
    g.push(0, 0, 2. * siemens).unwrap();
    g.push(0, 1, -1. * siemens).unwrap();
    g.push(1, 0, 1. * siemens).unwrap();
    g.push(1, 1, 3. * siemens).unwrap();

    let a = g.compile_csr().unwrap().0;
    let req = thaum_linalg::TypedSparseLu::<f64>::factor_scratch_req(2, Seq);
    let mut mem = MemBuffer::new(req);
    let lu = thaum_linalg::TypedSparseLu::analyze_and_factor(
        &a,
        ScaleDescriptor::uniform(2, 2),
        LuOptions::default(),
        Seq,
        MemStack::new(&mut mem),
    )
    .unwrap();

    let b = [1.0, 7.0];
    let mut x = [0.0, 0.0];
    let mut solve_mem = MemBuffer::new(lu.solve_scratch_req(Seq));
    lu.solve_into(
        i.borrow(&b).unwrap(),
        v.borrow_mut(&mut x).unwrap(),
        Seq,
        MemStack::new(&mut solve_mem),
    )
    .unwrap();

    // 2*v0 - v1 = 1, v0 + 3*v1 = 7  =>  v0 = 10/7 V, v1 = 13/7 V.
    assert!((x[0] - 10.0 / 7.0).abs() < 1e-13);
    assert!((x[1] - 13.0 / 7.0).abs() < 1e-13);
}

#[test]
fn fallback_does_not_invent_physical_residuals() {
    let v = space::<Voltage>(2);
    let i = space::<Current>(2);
    let mut g = TypedCoo::<f64>::new(v.clone(), i.clone());
    for k in 0..2 {
        g.push(k, k, [0.5e-308, 1e-308][k] * siemens).unwrap();
    }
    let a = g.compile_csc().unwrap().0;
    let scales = ScaleDescriptor::from_raw(vec![1e308; 2], vec![2.; 2]).unwrap();
    let id = IdentityPreconditioner::new(2);
    let method = KrylovMethod::Cg;
    let opts = IterativeOptions {
        max_iterations: 1,
        ..Default::default()
    };
    let mut mem = MemBuffer::new(iterative_solve_scratch_req(
        &a,
        &v,
        &i,
        &scales,
        &id,
        method,
        opts.restart,
        Seq,
    ));
    let mut x = [0., 0.];
    let b = [2., 2.];
    let result = solve_partitioned_iterative(
        &a,
        &v,
        &i,
        &scales,
        &id,
        i.borrow(&b).unwrap(),
        v.borrow_mut(&mut x).unwrap(),
        method,
        opts,
        Seq,
        MemStack::new(&mut mem),
    );
    // x_hat = [8/3, 8/3] cannot be unscaled. Its normalized residual is
    // meaningful to the solver, but is neither a maximum nor an L2 norm in amps.
    let Err(thaum_linalg::IterativeSolveError::NotConverged {
        reason,
        last_residual,
        report,
    }) = result
    else {
        panic!("expected failed solve, got {result:?}");
    };
    assert_eq!(reason, TerminationReason::MaxIterations);
    assert!((last_residual - 2f64.sqrt() / 3.).abs() < 1e-12);
    assert_eq!(report.error, ErrorMeasure::Unavailable);
    assert!(report.physical_residuals.is_empty());
    assert_eq!(report.normalized_residual, None);
    assert_eq!(x, [0., 0.]);
}

#[test]
fn negative_real_reference_is_rejected_by_both_builders() {
    let mut vb = PartitionedSpace::<f64>::builder();
    let v = vb.push_block::<Voltage>("v", 1);
    let vs = vb.build();
    let amps = space::<Current>(1);
    assert_eq!(
        ScaleDescriptor::from_raw(vec![-2.], vec![1.]),
        Err(SolveError::InvalidScale {
            axis: "domain",
            index: 0
        })
    );
    assert!(matches!(
        ScaleDescriptor::builder(&vs, &amps).domain_scale(&v, -2. * volt),
        Err(thaum_linalg::OperatorError::InvalidScale)
    ));
}

#[test]
fn raw_dual_coordinates_have_independent_domain_and_codomain_scales() {
    let v = space::<Voltage>(1);
    let i = space::<Current>(1);
    let mut g = TypedCoo::<f64>::new(v, i);
    g.push(0, 0, 2. * siemens).unwrap();
    let a = g.compile_csc().unwrap().0;
    let mut buf = MemBuffer::new(thaum_linalg::TypedSparseLu::<f64>::factor_scratch_req(
        1, Seq,
    ));
    let lu = thaum_linalg::TypedSparseLu::analyze_and_factor(
        &a,
        ScaleDescriptor::from_raw(vec![2.], vec![8.]).unwrap(),
        LuOptions::default(),
        Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    let mut buf = MemBuffer::new(lu.solve_scratch_req(Seq));
    let mut dual = [0.];
    lu.solve_si_into(
        ConjTrans::Trans,
        &[4.],
        &mut dual,
        Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    assert_eq!(dual, [2.]);
}

#[test]
fn huge_local_index_returns_none_even_for_a_nonzero_block_start() {
    let mut b = PartitionedSpace::<f64>::builder();
    b.push_block::<Voltage>("v", 1);
    let id = b.push_block::<Current>("i", 1);
    assert_eq!(id.global_index(0), Some(1));
    assert_eq!(id.global_index(usize::MAX), None);
}

fn conductance(value: f64) -> thaum_linalg::TypedCompressedMat<f64> {
    let mut g = TypedCoo::new(space::<Voltage>(1), space::<Current>(1));
    g.push(0, 0, value * siemens).unwrap();
    g.compile_csc().unwrap().0
}

#[test]
fn operator_scaling_matches_materialized_coefficients() {
    for (coefficient, x, scale) in [(1e-20, 1., 1e-305), (1., 1e-20, 1e-305), (1e20, 1., 1e305)] {
        let a = conductance(coefficient);
        let scales = ScaleDescriptor::from_raw(vec![scale], vec![scale]).unwrap();
        let mut materialized = [0.];
        scales
            .normalize_compressed(a.raw(), &mut materialized)
            .unwrap();
        let partitioned =
            thaum_linalg::NormalizedPartitionedLinOp::new(&a, a.domain(), a.codomain(), &scales)
                .unwrap();
        let op = thaum_linalg::MatrixFreeOperator::<Voltage, Current, _>::new(
            1,
            1,
            |input, mut output, add| {
                let term = input[0] * (coefficient * siemens);
                if add {
                    output[0] += term;
                } else {
                    output[0] = term;
                }
                Ok(())
            },
        );
        let dynamic = thaum_linalg::NormalizedDynamicLinOp::new(&op, &scales, 1, 1).unwrap();
        let precond = IdentityPreconditioner::new(1);
        let mut buffer = [0.];
        let plan = thaum_linalg::IterativeSolvePlan::new(
            &a,
            a.domain(),
            a.codomain(),
            &scales,
            &precond,
            KrylovMethod::Gmres,
            IterativeOptions::default(),
            Seq,
        )
        .unwrap()
        .prepare_sparse(&mut buffer)
        .unwrap();
        for operator in [
            &partitioned as &dyn LinOp<f64>,
            &dynamic,
            plan.normalized_operator(),
        ] {
            let mut mem = MemBuffer::new(operator.apply_scratch_req(Seq));
            let mut y = [0.];
            for (accum, expected) in [(Accum::Replace, 1.), (Accum::Add, 2.)] {
                operator
                    .apply(
                        VectorView::from_slice(&[x]),
                        VectorViewMut::from_slice(&mut y),
                        accum,
                        1.,
                        Seq,
                        MemStack::new(&mut mem),
                    )
                    .unwrap();
                assert_eq!(y[0], expected * materialized[0] * x);
            }
        }
    }
}

#[test]
fn lossy_nonzero_subnormal_rhs_is_rejected_by_direct_and_iterative_solvers() {
    let a = conductance(1.);
    let scales = ScaleDescriptor::from_raw(vec![1e300], vec![1e300]).unwrap();
    let mut mem = MemBuffer::new(thaum_linalg::TypedSparseLu::<f64>::factor_scratch_req(
        1, Seq,
    ));
    let lu = thaum_linalg::TypedSparseLu::analyze_and_factor(
        &a,
        scales.clone(),
        LuOptions::default(),
        Seq,
        MemStack::new(&mut mem),
    )
    .unwrap();
    let v = a.domain();
    let i = a.codomain();
    let mut x = [0.];
    let b = [3e-24];
    let mut mem = MemBuffer::new(lu.solve_into_with_report_scratch_req(Seq));
    let report = lu.solve_into_with_report(
        &a,
        i.borrow(&b).unwrap(),
        v.borrow_mut(&mut x).unwrap(),
        Seq,
        MemStack::new(&mut mem),
    );
    assert_eq!(
        report,
        Err(SolveError::Backend(gemmstone_core::SolveError::OutOfRange))
    );
    let id = IdentityPreconditioner::new(1);
    let method = KrylovMethod::Cg;
    let opts = IterativeOptions {
        atol: 0.,
        rtol: 1e-8,
        ..Default::default()
    };
    let mut mem = MemBuffer::new(iterative_solve_scratch_req(
        &a,
        v,
        i,
        &scales,
        &id,
        method,
        opts.restart,
        Seq,
    ));
    let result = solve_partitioned_iterative(
        &a,
        v,
        i,
        &scales,
        &id,
        i.borrow(&b).unwrap(),
        v.borrow_mut(&mut x).unwrap(),
        method,
        opts,
        Seq,
        MemStack::new(&mut mem),
    );
    assert!(matches!(
        result,
        Err(thaum_linalg::IterativeSolveError::Solve(
            SolveError::Backend(gemmstone_core::SolveError::OutOfRange)
        ))
    ));
    assert_eq!(x, [0.]);
    let tiny = f64::from_bits(1);
    let mut out = [0.];
    ScaleDescriptor::uniform(1, 1)
        .scale_rhs(&[tiny], &mut out)
        .unwrap();
    assert_eq!(out, [tiny]);
}

#[test]
fn sparse_operator_scales_each_entry_even_with_unrelated_large_blocks() {
    let v = space::<Voltage>(2);
    let i = space::<Current>(2);
    let scales = ScaleDescriptor::from_raw(vec![1e-305, 1e305], vec![1e305, 1e-305]).unwrap();
    for csr in [true, false] {
        let mut g = TypedCoo::<f64>::new(v.clone(), i.clone());
        g.push(1, 0, 1e-20 * siemens).unwrap();
        g.push(0, 1, 1e20 * siemens).unwrap();
        let a = if csr {
            g.compile_csr()
        } else {
            g.compile_csc()
        }
        .unwrap()
        .0;
        let op = thaum_linalg::NormalizedPartitionedLinOp::new(&a, &v, &i, &scales).unwrap();
        let mut mem = MemBuffer::new(op.apply_scratch_req(Seq));
        let mut y = [0.; 2];
        op.apply(
            VectorView::from_slice(&[1., 2.]),
            VectorViewMut::from_slice(&mut y),
            Accum::Replace,
            1.,
            Seq,
            MemStack::new(&mut mem),
        )
        .unwrap();
        assert_eq!(y, [2e20, 1e-20]);
    }
}
