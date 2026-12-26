//! M2/M3 integration tests:
//! - General R×C matrix blocks in `LinearMapBuilder::block`
//! - `Operator<Domain, Codomain>` for `LinearMap`, `DynamicMatrix`, `TypedCompressedMat`, and matrix-free PDE stencils
//! - Display-unit invariance (`kOhm`/`mV`/`uA` vs `Ohm`/`V`/`A`)
//! - `ScaleDescriptor` + `SolveReport` + `NormalizedDynamicLinOp` + Krylov (`Cg` / `Gmres`) + non-convergence diagnostics

#![cfg(all(feature = "dense", feature = "sparse"))]

use gemmstone::iterative::{Cg, Gmres, IterativeOptions, TerminationReason};
use gemmstone::sparse::{IdentityPreconditioner, LuOptions};
use thaum::{LinearMap, QuantitySpace};
use thaum_arrays::f64::*;
use thaum_linalg::{
    DenseLuOptions, DynamicSpace, Executor, FixedSpace, IterativeSolveError, KrylovMethod,
    LinearMapExt, MatrixFreeOperator, MemBuffer, MemStack, NormalizedDynamicLinOp, Operator,
    OperatorError, PartitionedSpace, ScaleDescriptor, TypedCoo, TypedSparseLu,
    iterative_solve_scratch_req, solve_partitioned_iterative,
};

#[test]
fn linear_map_general_rectangular_and_cross_coupled_blocks() {
    #[derive(Clone, Copy, Debug, QuantitySpace)]
    struct Disp3 {
        position: Vector3<Length>,
    }
    #[derive(Clone, Copy, Debug, QuantitySpace)]
    struct Force3 {
        force: Vector3<Force>,
    }
    #[derive(Clone, Copy, Debug, QuantitySpace)]
    struct Force2 {
        force: Vector2<Force>,
    }

    // 3x3 cross-coupled stiffness matrix
    let k_mat = Matrix3::from_array([
        [
            10.0 * newton / meter,
            2.0 * newton / meter,
            -1.0 * newton / meter,
        ],
        [
            2.0 * newton / meter,
            12.0 * newton / meter,
            3.0 * newton / meter,
        ],
        [
            -1.0 * newton / meter,
            3.0 * newton / meter,
            8.0 * newton / meter,
        ],
    ]);
    let spring = LinearMap::<Disp3, Force3>::builder()
        .block(Force3::force, Disp3::position, k_mat)
        .build();

    let d = Disp3 {
        position: Vector3::new(1.0 * centimeter, -2.0 * centimeter, 3.0 * centimeter),
    };
    let mut f = Force3 {
        force: Vector3::new(Force::ZERO, Force::ZERO, Force::ZERO),
    };
    // Apply via M2 Operator trait (overwrite + accumulate)
    Operator::<FixedSpace<Disp3>, FixedSpace<Force3>>::apply_into(
        &spring,
        &d,
        &mut f,
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .unwrap();
    let expected = k_mat * d.position;
    assert_eq!(f.force, expected);

    Operator::<FixedSpace<Disp3>, FixedSpace<Force3>>::apply_add_into(
        &spring,
        &d,
        &mut f,
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .unwrap();
    assert_eq!(f.force, expected * 2.0);

    // Rectangular 2x3 block changes field dimension cleanly
    let rect_k = Matrix::from_array([
        [
            4.0 * newton / meter,
            1.0 * newton / meter,
            -2.0 * newton / meter,
        ],
        [
            0.0 * newton / meter,
            5.0 * newton / meter,
            3.0 * newton / meter,
        ],
    ]);
    let rect_map = LinearMap::<Disp3, Force2>::builder()
        .block(Force2::force, Disp3::position, rect_k)
        .build();
    let out2 = rect_map * d;
    assert_eq!(out2.force, rect_k * d.position);

    // Dimensionless orthogonal 90-degree Z-rotation block
    {
        #[derive(Clone, Copy, Debug, QuantitySpace)]
        struct VelState {
            velocity: Vector3<Velocity>,
        }

        let rot_z_90 = Matrix3::from_array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]);
        let rotated_map = LinearMap::<VelState, VelState>::builder()
            .block(VelState::velocity, VelState::velocity, rot_z_90)
            .build();
        let v_in = VelState {
            velocity: Vector3::new(
                3.0 * meter / second,
                0.0 * meter / second,
                1.0 * meter / second,
            ),
        };
        let v_out = rotated_map * v_in;
        assert!(v_out.velocity[0].abs() < 1e-14 * meter / second);
        assert!((v_out.velocity[1] - 3.0 * meter / second).abs() < 1e-14 * meter / second);
        assert!((v_out.velocity[2] - 1.0 * meter / second).abs() < 1e-14 * meter / second);
    }

    // Opt-in `factor_with_scratch` + `solve_with_report` on LinearMap
    let scales = thaum_linalg::MapScales::new(
        Disp3 {
            position: Vector3::new(1.0 * centimeter, 1.0 * centimeter, 1.0 * centimeter),
        },
        Force3 {
            force: Vector3::new(1.0 * newton, 1.0 * newton, 1.0 * newton),
        },
    )
    .unwrap();
    let mut mem = MemBuffer::new(thaum_linalg::StackReq::new_aligned::<u8>(4096, 128));
    let fact = spring
        .factor_with_scratch(
            DenseLuOptions::default(),
            scales,
            Executor::Seq,
            MemStack::new(&mut mem),
        )
        .unwrap();
    let (solved, report) = fact
        .solve_with_report(
            Force3 { force: expected },
            Executor::Seq,
            MemStack::new(&mut mem),
        )
        .unwrap();
    for i in 0..3 {
        assert!((solved.position[i] - d.position[i]).abs() < 1e-14 * meter);
    }
    assert!(report.error.componentwise_backward().unwrap() < 1e-14);
    assert!(report.normalized_residual.unwrap() < 1e-14);
    assert_eq!(report.condition_estimate, None);
}

#[test]
fn display_unit_invariance_for_mna_solution_and_normalized_report() {
    // Solve the EXACT same MNA circuit constructed once in (Ohm, V, A) and once in (kOhm, mV, uA).
    fn run_circuit(
        r1: Resistance,
        r2: Resistance,
        v_src: Voltage,
        v_scale: Voltage,
        i_scale: Current,
    ) -> (Voltage, Voltage, Current, thaum_linalg::SolveReport<f64>) {
        let mut dom_b = PartitionedSpace::<f64>::builder();
        let v_blk = dom_b.push_block::<Voltage>("v", 2);
        let i_blk = dom_b.push_block::<Current>("i", 1);
        let domain = dom_b.build();

        let mut cod_b = PartitionedSpace::<f64>::builder();
        let kcl_blk = cod_b.push_block::<Current>("kcl", 2);
        let vsrc_blk = cod_b.push_block::<Voltage>("vsrc", 1);
        let codomain = cod_b.build();

        let g1 = 1.0 / r1;
        let g2 = 1.0 / r2;
        let mut coo = TypedCoo::<f64, u32>::new(domain.clone(), codomain.clone());
        coo.push_block(&kcl_blk, 0, &v_blk, 0, g1).unwrap();
        coo.push_block(&kcl_blk, 0, &v_blk, 1, -g1).unwrap();
        coo.push_block(&kcl_blk, 1, &v_blk, 0, -g1).unwrap();
        coo.push_block(&kcl_blk, 1, &v_blk, 1, g1 + g2).unwrap();
        coo.push_block(&kcl_blk, 0, &i_blk, 0, 1.0_f64).unwrap();
        coo.push_block(&vsrc_blk, 0, &v_blk, 0, 1.0_f64).unwrap();

        let (mat, _) = coo.compile_csc().unwrap();
        let scales = ScaleDescriptor::builder(&domain, &codomain)
            .domain_scale(&v_blk, v_scale)
            .unwrap()
            .domain_scale(&i_blk, i_scale)
            .unwrap()
            .codomain_scale(&kcl_blk, i_scale)
            .unwrap()
            .codomain_scale(&vsrc_blk, v_scale)
            .unwrap()
            .build()
            .unwrap();

        let mut mem = MemBuffer::new(thaum_linalg::StackReq::new_aligned::<u8>(8192, 128));
        let lu = TypedSparseLu::analyze_and_factor(
            &mat,
            scales,
            LuOptions::default(),
            Executor::Seq,
            MemStack::new(&mut mem),
        )
        .unwrap();

        let mut rhs = codomain.zeros();
        rhs.block_mut(&vsrc_blk)[0] = v_src;
        let mut sol = domain.zeros();
        let report = lu
            .solve_into_with_report(
                &mat,
                rhs.view(),
                sol.view_mut(),
                Executor::Seq,
                MemStack::new(&mut mem),
            )
            .unwrap();
        (
            sol.block(&v_blk)[0],
            sol.block(&v_blk)[1],
            sol.block(&i_blk)[0],
            report,
        )
    }

    let (v0_a, v1_a, i_a, rep_a) = run_circuit(
        2_000.0 * ohm,
        3_000.0 * ohm,
        5.0 * volt,
        1.0 * volt,
        1e-3 * ampere,
    );
    let (v0_b, v1_b, i_b, rep_b) = run_circuit(
        2.0 * kiloohm,
        3.0 * kiloohm,
        5_000.0 * millivolt,
        1_000.0 * millivolt,
        1_000.0 * microampere,
    );

    // Physical results are bit-identical (canonical SI); normalized reports are bit-identical natively
    // (under Miri, `f64::hypot` receives deliberate random ULP perturbation).
    assert_eq!(v0_a, v0_b);
    assert_eq!(v1_a, v1_b);
    assert_eq!(i_a, i_b);
    #[cfg(not(miri))]
    assert_eq!(rep_a, rep_b);
    assert_eq!(rep_a.error, rep_b.error);
    assert!(
        (rep_a.normalized_residual.unwrap() - rep_b.normalized_residual.unwrap()).abs() <= 1e-15
    );
    assert!((v1_a - 3.0 * volt).abs() < 1e-14 * volt);
    assert!((i_a + 1.0 * milliampere).abs() < 1e-15 * ampere);
    assert_eq!(rep_a.physical_residuals.len(), 2);
    assert_eq!(rep_a.physical_residuals[0].kind_name, "current");
    assert_eq!(rep_a.physical_residuals[1].kind_name, "voltage");
}

#[test]
fn typed_coo_rejects_mismatched_dimensions_at_setup() {
    let mut dom_b = PartitionedSpace::<f64>::builder();
    let _v = dom_b.push_block::<Voltage>("v", 2);
    let domain = dom_b.build();

    let mut cod_b = PartitionedSpace::<f64>::builder();
    let _i = cod_b.push_block::<Current>("i", 2);
    let codomain = cod_b.build();

    let mut coo = TypedCoo::<f64, u32>::new(domain, codomain);
    // Valid: Conductance * Voltage == Current
    assert!(coo.push(0, 0, 1.0 * siemens).is_ok());
    // Invalid: Resistance * Voltage != Current
    let err = coo.push(0, 1, 10.0 * ohm).unwrap_err();
    assert!(matches!(err, OperatorError::DimensionMismatch { .. }));
}

#[test]
fn matrix_free_pde_stencil_runs_through_normalized_linop_and_krylov() {
    // 1D steady-state thermal conduction stencil: (-d^2/dx^2) * T_diff -> Power/Area flux
    // Using Stiffness-like conductance `k = 10 W/K` between nodes -> maps TemperatureDifference to Power!
    let n = 16;
    let g = 10.0 * watt / delta_kelvin;

    let stencil = MatrixFreeOperator::<TemperatureDifference, Power, _>::new(
        n,
        n,
        move |input, mut output, accumulate| {
            for i in 0..n {
                let mut val = (2.0 * g) * input[i];
                if i > 0 {
                    val -= g * input[i - 1];
                }
                if i + 1 < n {
                    val -= g * input[i + 1];
                }
                if accumulate {
                    output[i] += val;
                } else {
                    output[i] = val;
                }
            }
            Ok(())
        },
    );

    let scales = ScaleDescriptor::from_raw(vec![10.0; n], vec![100.0; n]).unwrap();
    let norm_op = NormalizedDynamicLinOp::new(&stencil, &scales, n, n).unwrap();
    let id = IdentityPreconditioner::new(n);

    // True temperature profile
    let x_true: Vec<TemperatureDifference> = (0..n)
        .map(|i| ((i + 1) as f64 * 0.5) * delta_kelvin)
        .collect();
    let mut rhs = vec![Power::ZERO; n];
    Operator::<DynamicSpace<TemperatureDifference>, DynamicSpace<Power>>::apply_into(
        &stencil,
        thaum_arrays::VectorView::from_slice(&x_true),
        thaum_arrays::VectorViewMut::from_slice(&mut rhs),
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .unwrap();

    // Normalize RHS and solve via CG without ever materializing a dense matrix!
    let rhs_si: Vec<f64> = rhs.iter().map(|q| q.in_unit(watt)).collect();
    let mut b_hat = vec![0.0_f64; n];
    scales.scale_rhs(&rhs_si, &mut b_hat).unwrap();
    let mut x_hat = vec![0.0_f64; n];

    let req = Cg::scratch_req(&norm_op, &id, Executor::Seq).or(Gmres::scratch_req(
        &norm_op,
        &id,
        16,
        Executor::Seq,
    ));
    let mut buf = MemBuffer::new(req);

    let out = Cg::solve_in_place(
        &norm_op,
        &id,
        thaum_arrays::VectorView::from_slice(&b_hat),
        thaum_arrays::VectorViewMut::from_slice(&mut x_hat),
        IterativeOptions {
            max_iterations: 100,
            rtol: 1e-12,
            atol: 0.0,
            restart: 16,
            ..Default::default()
        },
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    assert!(
        out.is_converged(),
        "CG on matrix-free stencil failed: {out:?}"
    );

    let mut x_si = vec![0.0_f64; n];
    scales.unscale_solution(&x_hat, &mut x_si).unwrap();
    for i in 0..n {
        let got = x_si[i] * delta_kelvin;
        assert!((got - x_true[i]).abs() < 1e-10 * delta_kelvin);
    }

    // Also test partitioned Krylov wrapper + observable non-convergence when max_iterations = 1!
    let mut dom_b = PartitionedSpace::<f64>::builder();
    let v_blk = dom_b.push_block::<Voltage>("v", 4);
    let domain = dom_b.build();
    let mut cod_b = PartitionedSpace::<f64>::builder();
    let i_blk = cod_b.push_block::<Current>("i", 4);
    let codomain = cod_b.build();

    let mut coo = TypedCoo::<f64, u32>::new(domain.clone(), codomain.clone());
    for k in 0..4 {
        coo.push_block(&i_blk, k, &v_blk, k, 4.0 * siemens).unwrap();
        if k + 1 < 4 {
            coo.push_block(&i_blk, k, &v_blk, k + 1, -1.0 * siemens)
                .unwrap();
            coo.push_block(&i_blk, k + 1, &v_blk, k, -1.0 * siemens)
                .unwrap();
        }
    }
    let (mat, _) = coo.compile_csc().unwrap();
    let p_scales = ScaleDescriptor::builder(&domain, &codomain)
        .domain_scale(&v_blk, 1.0 * volt)
        .unwrap()
        .codomain_scale(&i_blk, 1.0 * ampere)
        .unwrap()
        .build()
        .unwrap();
    let id4 = IdentityPreconditioner::new(4);

    let mut p_rhs = codomain.zeros();
    for k in 0..4 {
        p_rhs.block_mut(&i_blk)[k] = (k as f64 + 1.0) * ampere;
    }
    let mut p_sol = domain.zeros();
    let p_req = iterative_solve_scratch_req(
        &mat,
        &domain,
        &codomain,
        &p_scales,
        &id4,
        KrylovMethod::Gmres,
        4,
        Executor::Seq,
    );
    let mut p_buf = MemBuffer::new(p_req);

    // Non-convergence MUST return Err(IterativeSolveError::NotConverged), never Ok!
    let fail = solve_partitioned_iterative(
        &mat,
        &domain,
        &codomain,
        &p_scales,
        &id4,
        p_rhs.view(),
        p_sol.view_mut(),
        KrylovMethod::Gmres,
        IterativeOptions {
            max_iterations: 1,
            rtol: 1e-14,
            atol: 0.0,
            restart: 1,
            ..Default::default()
        },
        Executor::Seq,
        MemStack::new(&mut p_buf),
    );
    assert!(matches!(
        fail,
        Err(IterativeSolveError::NotConverged {
            reason: TerminationReason::MaxIterations,
            ..
        })
    ));

    // With sufficient iterations, converges cleanly and returns SolveReport!
    p_sol.fill_zero();
    let rep = solve_partitioned_iterative(
        &mat,
        &domain,
        &codomain,
        &p_scales,
        &id4,
        p_rhs.view(),
        p_sol.view_mut(),
        KrylovMethod::Gmres,
        IterativeOptions {
            max_iterations: 20,
            rtol: 1e-12,
            atol: 0.0,
            restart: 4,
            ..Default::default()
        },
        Executor::Seq,
        MemStack::new(&mut p_buf),
    )
    .unwrap();
    assert!(rep.normalized_residual.unwrap() < 1e-12);
    assert_eq!(rep.termination_reason, None);
    assert!(rep.iterations.unwrap() <= 4);

    // Operator composition: Voltage -> Current (conductance) -> Voltage (resistance)
    let g_op = DynamicMatrix::from_rows(vec![
        vec![2.0 * siemens, 0.0 * siemens],
        vec![0.0 * siemens, 4.0 * siemens],
    ])
    .unwrap();
    let r_op =
        DynamicMatrix::from_rows(vec![vec![5.0 * ohm, 1.0 * ohm], vec![1.0 * ohm, 3.0 * ohm]])
            .unwrap();
    let composed = thaum_linalg::ComposedDynamicOperator::<_, _, Voltage, Current, Voltage>::new(
        r_op, g_op, 2,
    );
    let mut comp_buf = MemBuffer::new(
        Operator::<DynamicSpace<Voltage>, DynamicSpace<Voltage>>::apply_scratch_req(
            &composed,
            Executor::Seq,
        ),
    );
    let vin = [1.0 * volt, 2.0 * volt];
    let mut vout = [Voltage::ZERO; 2];
    Operator::<DynamicSpace<Voltage>, DynamicSpace<Voltage>>::apply_into(
        &composed,
        thaum_arrays::VectorView::from_slice(&vin),
        thaum_arrays::VectorViewMut::from_slice(&mut vout),
        Executor::Seq,
        MemStack::new(&mut comp_buf),
    )
    .unwrap();
    // g_op * [1V, 2V] = [2A, 8A]; r_op * [2A, 8A] = [18V, 26V]
    assert_eq!(vout, [18.0 * volt, 26.0 * volt]);

    // ScaleDescriptor overflow-safe associative normalization + InvalidScale rejection.
    let mut c_ext = gemmstone::sparse::Coo::<f64, u32>::new(1, 1);
    c_ext.push(0, 0, 1e-200);
    let (m_ext, _) = c_ext.compile_csc().unwrap();
    let s_ext = ScaleDescriptor::from_raw(vec![1e200], vec![1e-200]).unwrap();
    let mut dst_vals = [0.0_f64];
    s_ext
        .normalize_compressed(m_ext.as_view(), &mut dst_vals)
        .unwrap();
    assert!((dst_vals[0] / 1e200 - 1.0).abs() < 1e-14);

    assert_eq!(
        ScaleDescriptor::builder(&domain, &codomain)
            .domain_scale(&v_blk, 0.0 * volt)
            .err(),
        Some(OperatorError::InvalidScale)
    );
}

#[test]
fn typed_sparse_lu_adjoint_refine_normalized_jacobi_and_invalid_tolerance() {
    use gemmstone::sparse::ConjTrans;
    use thaum_linalg::normalized_jacobi_preconditioner;

    // 3x3 mixed-unit MNA system with zero diagonal on row 2 (voltage-source branch) and
    // distinct domain/codomain scales (d_x != d_b).
    let mut dom_b = PartitionedSpace::<f64>::builder();
    let v_blk = dom_b.push_block::<Voltage>("node_v", 2);
    let ib_blk = dom_b.push_block::<Current>("vsrc_i", 1);
    let domain = dom_b.build();

    let mut cod_b = PartitionedSpace::<f64>::builder();
    let kcl_blk = cod_b.push_block::<Current>("kcl", 2);
    let kvl_blk = cod_b.push_block::<Voltage>("kvl", 1);
    let codomain = cod_b.build();

    let mut coo = TypedCoo::<f64, u32>::new(domain.clone(), codomain.clone());
    coo.push_block(&kcl_blk, 0, &v_blk, 0, 2.0e-3 * siemens)
        .unwrap();
    coo.push_block(&kcl_blk, 0, &v_blk, 1, -1.0e-3 * siemens)
        .unwrap();
    coo.push_block(&kcl_blk, 0, &ib_blk, 0, 1.0_f64).unwrap();
    coo.push_block(&kcl_blk, 1, &v_blk, 0, -1.0e-3 * siemens)
        .unwrap();
    coo.push_block(&kcl_blk, 1, &v_blk, 1, 3.0e-3 * siemens)
        .unwrap();
    coo.push_block(&kvl_blk, 0, &v_blk, 0, 1.0_f64).unwrap();
    // Note (kvl[0], ib[0]) = 0 (zero diagonal!)
    let (mat, _) = coo.compile_csc().unwrap();

    let scales = ScaleDescriptor::builder(&domain, &codomain)
        .domain_scale(&v_blk, 1.0 * volt)
        .unwrap()
        .domain_scale(&ib_blk, 2.0 * milliampere)
        .unwrap()
        .codomain_scale(&kcl_blk, 5.0 * milliampere)
        .unwrap()
        .codomain_scale(&kvl_blk, 0.5 * volt)
        .unwrap()
        .build()
        .unwrap();

    let mut buf = MemBuffer::new(TypedSparseLu::<f64, u32>::factor_scratch_req(
        3,
        Executor::Seq,
    ));
    let lu = TypedSparseLu::analyze_and_factor(
        &mat,
        scales.clone(),
        LuOptions::default(),
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();

    // 1. Adjoint solve A^T y = c with distinct D_x != D_b.
    let mut adj_rhs = domain.dual_zeros::<Power>().unwrap();
    adj_rhs.try_block_mut(&v_blk).unwrap()[0] = 3.0 * ampere;
    adj_rhs.try_block_mut(&v_blk).unwrap()[1] = -2.0 * ampere;
    adj_rhs.try_block_mut(&ib_blk).unwrap()[0] = 4.0 * volt;
    let mut adj_sol = codomain.dual_zeros::<Power>().unwrap();
    let mut sbuf = MemBuffer::new(
        lu.solve_scratch_req(Executor::Seq)
            .or(lu.refine_scratch_req(Executor::Seq)),
    );
    lu.solve_transpose_into(
        &adj_rhs,
        &mut adj_sol,
        Executor::Seq,
        MemStack::new(&mut sbuf),
    )
    .unwrap();
    // Verify A^T * adj_sol == adj_rhs in raw SI coordinates.
    let mut check = [0.0_f64; 3];
    gemmstone::sparse::spmv(
        mat.raw(),
        ConjTrans::Trans,
        thaum_arrays::VectorView::from_slice(adj_sol.as_si()),
        thaum_arrays::VectorViewMut::from_slice(&mut check),
        gemmstone::sparse::Accum::Replace,
        1.0,
    )
    .unwrap();
    for (i, (&actual, &expected)) in check.iter().zip(adj_rhs.as_si()).enumerate() {
        assert!(
            (actual - expected).abs() < 1e-12,
            "adjoint residual mismatch at {i}: {actual} vs {expected}",
        );
    }

    // 2. Refine in place on perturbed solution improves backward error.
    let mut rhs = codomain.zeros();
    rhs.block_mut(&kcl_blk)[0] = 0.0 * ampere;
    rhs.block_mut(&kcl_blk)[1] = 1.0 * milliampere;
    rhs.block_mut(&kvl_blk)[0] = 5.0 * volt;
    let mut sol = domain.zeros();
    lu.solve_into(
        rhs.view(),
        sol.view_mut(),
        Executor::Seq,
        MemStack::new(&mut sbuf),
    )
    .unwrap();
    // Perturb solution slightly and verify iterative refinement restores machine accuracy.
    sol.as_raw_mut()[1] *= 1.0 + 1e-5;
    let ref_rep = lu
        .refine_in_place(
            &mat,
            rhs.view(),
            sol.view_mut(),
            5,
            Executor::Seq,
            MemStack::new(&mut sbuf),
        )
        .unwrap();
    assert!(ref_rep.final_backward_error < 1e-13, "{ref_rep:?}");

    // 3. Zero-diagonal-safe normalized Jacobi + TypedSparseLu::as_preconditioner in GMRES.
    let jac = normalized_jacobi_preconditioner(&mat, &scales, 1.0).unwrap();
    let lu_pre = lu.as_preconditioner();
    let mut x_jac = domain.zeros();
    let mut gbuf = MemBuffer::new(
        iterative_solve_scratch_req(
            &mat,
            &domain,
            &codomain,
            &scales,
            &jac,
            KrylovMethod::Gmres,
            3,
            Executor::Seq,
        )
        .or(iterative_solve_scratch_req(
            &mat,
            &domain,
            &codomain,
            &scales,
            &lu_pre,
            KrylovMethod::Gmres,
            3,
            Executor::Seq,
        )),
    );
    let rep_jac = solve_partitioned_iterative(
        &mat,
        &domain,
        &codomain,
        &scales,
        &jac,
        rhs.view(),
        x_jac.view_mut(),
        KrylovMethod::Gmres,
        IterativeOptions {
            max_iterations: 20,
            rtol: 1e-12,
            atol: 0.0,
            restart: 3,
            ..Default::default()
        },
        Executor::Seq,
        MemStack::new(&mut gbuf),
    )
    .unwrap();
    assert!(
        rep_jac.error.componentwise_backward().unwrap() < 1e-11,
        "{rep_jac:?}"
    );

    let mut x_lu = domain.zeros();
    let rep_lu = solve_partitioned_iterative(
        &mat,
        &domain,
        &codomain,
        &scales,
        &lu_pre,
        rhs.view(),
        x_lu.view_mut(),
        KrylovMethod::Gmres,
        IterativeOptions {
            max_iterations: 20,
            rtol: 1e-12,
            atol: 0.0,
            restart: 3,
            ..Default::default()
        },
        Executor::Seq,
        MemStack::new(&mut gbuf),
    )
    .unwrap();
    assert!(rep_lu.iterations.unwrap() <= 1, "{rep_lu:?}");

    // Reject a NaN tolerance before running GMRES.
    let mut x_bad = domain.zeros();
    let nonfin = solve_partitioned_iterative(
        &mat,
        &domain,
        &codomain,
        &scales,
        &jac,
        rhs.view(),
        x_bad.view_mut(),
        KrylovMethod::Gmres,
        IterativeOptions {
            max_iterations: 10,
            rtol: f64::NAN,
            atol: 0.0,
            restart: 3,
            ..Default::default()
        },
        Executor::Seq,
        MemStack::new(&mut gbuf),
    );
    assert!(
        matches!(
            nonfin,
            Err(IterativeSolveError::Solve(
                thaum_linalg::SolveError::Backend(gemmstone::SolveError::InvalidOption {
                    name: "rtol",
                    ..
                })
            ))
        ),
        "expected an invalid rtol error, got {nonfin:?}"
    );
}
