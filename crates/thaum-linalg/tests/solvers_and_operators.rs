//! Integration tests for solvers and operators.

#![cfg(all(feature = "dense", feature = "sparse"))]

use thaum::assert_close;
use thaum::f64::*;
use thaum_arrays::f64::{DynamicMatrix, DynamicMatrixConstructor, DynamicVector};
use thaum_linalg::{
    CholeskyOptions, DynamicIterativeSolvePlan, DynamicSolve, Executor, IdentityPreconditioner,
    IlutOptions, IterativeOptions, IterativeSolvePlan, KrylovMethod, MatrixFreeOperator, MemBuffer,
    MemStack, MixedPcgPreconditioner, Operator, OperatorError, PartitionedSpace, ScaleDescriptor,
    SolveError, TypedBandLuWorkspace, TypedCompressedMat, TypedCoo, TypedIlu0Workspace,
    TypedIlutWorkspace, TypedKronWorkspace, TypedMixedPcgWorkspace, TypedSparseCholeskyWorkspace,
    TypedSparseLdltWorkspace, TypedSparseLuWorkspace,
};

#[test]
fn sparse_cholesky_ldlt_and_congruence_scaling() {
    // 3-node SPD resistor ladder: G V = I
    let mut dom_b = PartitionedSpace::<f64>::builder();
    let v_blk = dom_b.push_block::<Voltage>("v", 3);
    let dom = dom_b.build();

    let mut cod_b = PartitionedSpace::<f64>::builder();
    let i_blk = cod_b.push_block::<Current>("i", 3);
    let cod = cod_b.build();

    let mut coo = TypedCoo::<f64, u32>::new(dom.clone(), cod.clone());
    for (r, c, g) in [
        (0, 0, 2.0),
        (0, 1, -1.0),
        (1, 0, -1.0),
        (1, 1, 2.0),
        (1, 2, -1.0),
        (2, 1, -1.0),
        (2, 2, 2.0),
    ] {
        coo.push_block(&i_blk, r, &v_blk, c, g * siemens).unwrap();
    }
    let (mat, _) = coo.compile_csc().unwrap();

    // Congruence scaling: V_ref = 1 mV, I_ref = 1 uA -> product constant across all DOFs
    let scales = ScaleDescriptor::builder(&dom, &cod)
        .domain_scale(&v_blk, 1.0 * millivolt)
        .unwrap()
        .codomain_scale(&i_blk, 1.0 * microampere)
        .unwrap()
        .build()
        .unwrap();

    let mut rhs = cod.zeros();
    rhs.block_mut(&i_blk)[0] = 1.0 * ampere;
    rhs.block_mut(&i_blk)[2] = 1.0 * ampere;

    let mut chol_ws = TypedSparseCholeskyWorkspace::analyze(&mat, scales.clone()).unwrap();
    let mut chol = chol_ws.factor(&mat).unwrap();
    let (sol, report) = chol.solve_with_report(&rhs).unwrap();
    let tol = Tolerance::from_absolute(1e-12 * volt).unwrap();
    assert_close!(sol.block(&v_blk)[0], 1.0 * volt, tol);
    assert_close!(sol.block(&v_blk)[1], 1.0 * volt, tol);
    assert_close!(sol.block(&v_blk)[2], 1.0 * volt, tol);
    assert!(report.normalized_residual.unwrap() < 1e-14);
    let rcond = chol.estimate_rcond_1().unwrap();
    assert!(rcond > 0.05 && rcond <= 1.0);

    // Multi-RHS solve through Cholesky
    let rhs_multi = [1.0, 0.0, 1.0, 2.0, -1.0, 0.0];
    let mut sol_multi = [0.0; 6];
    chol.solve_multi_into(
        gemmstone_core::MatrixView::from_col_major(&rhs_multi, 3, 2).unwrap(),
        gemmstone_core::MatrixViewMut::from_col_major(&mut sol_multi, 3, 2).unwrap(),
    )
    .unwrap();
    assert!((sol_multi[0] - 1.0).abs() < 1e-12);
    assert!((sol_multi[1] - 1.0).abs() < 1e-12);
    assert!((sol_multi[2] - 1.0).abs() < 1e-12);

    // Non-congruence scales must be rejected for symmetric solvers
    let bad_scales = ScaleDescriptor::from_raw(vec![1.0, 2.0, 1.0], vec![1.0, 1.0, 1.0]).unwrap();
    assert!(matches!(
        TypedSparseCholeskyWorkspace::analyze(&mat, bad_scales),
        Err(SolveError::InvalidScale {
            axis: "congruence",
            ..
        })
    ));

    // Quasi-definite saddle-point MNA system (node voltage + branch current) via LDLT
    let mut s_dom_b = PartitionedSpace::<f64>::builder();
    let sv = s_dom_b.push_block::<Voltage>("v", 2);
    let si = s_dom_b.push_block::<Current>("ib", 1);
    let s_dom = s_dom_b.build();

    let mut s_cod_b = PartitionedSpace::<f64>::builder();
    let skcl = s_cod_b.push_block::<Current>("kcl", 2);
    let skvl = s_cod_b.push_block::<Voltage>("kvl", 1);
    let s_cod = s_cod_b.build();

    // [ 2  -1   1 ] [v0]   [0]
    // [-1   2   0 ] [v1] = [0]
    // [ 1   0   0 ] [ib]   [5 V]
    // Note: MNA voltage source branch: v0 = 5 V -> v1 = 2.5 V, ib = -(2*5 - 2.5) = -7.5 A
    let mut scoo = TypedCoo::<f64, u32>::new(s_dom.clone(), s_cod.clone());
    scoo.push_block(&skcl, 0, &sv, 0, 2.0 * siemens).unwrap();
    scoo.push_block(&skcl, 0, &sv, 1, -1.0 * siemens).unwrap();
    scoo.push_block(&skcl, 1, &sv, 0, -1.0 * siemens).unwrap();
    scoo.push_block(&skcl, 1, &sv, 1, 2.0 * siemens).unwrap();
    scoo.push_block(&skcl, 0, &si, 0, 1.0_f64).unwrap();
    scoo.push_block(&skvl, 0, &sv, 0, 1.0_f64).unwrap();
    let (smat, _) = scoo.compile_csc().unwrap();

    // Congruence scaling works naturally for mixed-unit saddle-point systems!
    // V_ref * I_ref == I_ref * V_ref!
    let s_scales = ScaleDescriptor::builder(&s_dom, &s_cod)
        .domain_scale(&sv, 5.0 * volt)
        .unwrap()
        .domain_scale(&si, 10.0 * milliampere)
        .unwrap()
        .codomain_scale(&skcl, 10.0 * milliampere)
        .unwrap()
        .codomain_scale(&skvl, 5.0 * volt)
        .unwrap()
        .build()
        .unwrap();

    let mut ldlt_ws =
        TypedSparseLdltWorkspace::analyze_matrix(&smat, s_scales, CholeskyOptions::default())
            .unwrap();
    let mut ldlt = ldlt_ws.factor(&smat).unwrap();
    assert_eq!(ldlt.inertia(), (2, 1, 0));
    assert!(!ldlt.is_positive_definite());

    let mut srhs = s_cod.zeros();
    srhs.block_mut(&skvl)[0] = 5.0 * volt;
    let ssol = ldlt.solve(&srhs).unwrap();
    assert_close!(ssol.block(&sv)[0], 5.0 * volt, tol);
    assert_close!(ssol.block(&sv)[1], 2.5 * volt, tol);
    assert_close!(
        ssol.block(&si)[0],
        -7.5 * ampere,
        Tolerance::from_absolute(1e-12 * ampere).unwrap()
    );
}

#[test]
fn banded_tridiagonal_ilu0_ilut_mixed_pcg_and_kron() {
    // 1. Typed tridiagonal band LU: 1D resistor chain
    let mut band_ws = TypedBandLuWorkspace::<ElectricalConductance>::new();
    let lower = [-1.0 * siemens; 3];
    let diag = [2.0 * siemens; 4];
    let upper = [-1.0 * siemens; 3];
    let band_lu = band_ws.tridiagonal(&lower, &diag, &upper).unwrap();
    let rhs_i = [1.0 * ampere, 0.0 * ampere, 0.0 * ampere, 1.0 * ampere];
    let v_sol: DynamicVector<Voltage> = band_lu.solve(&rhs_i).unwrap();
    for i in 0..4 {
        assert_close!(
            v_sol[i],
            1.0 * volt,
            Tolerance::from_absolute(1e-12 * volt).unwrap()
        );
    }

    // 2. ILU(0), ILUT, and MixedPcg (AMG + IC0) on an 8x8 2D resistor grid (64 nodes)
    let side = 8usize;
    let n = side * side;
    let mut dom_b = PartitionedSpace::<f64>::builder();
    let v_blk = dom_b.push_block::<Voltage>("v", n);
    let dom = dom_b.build();
    let mut cod_b = PartitionedSpace::<f64>::builder();
    let i_blk = cod_b.push_block::<Current>("i", n);
    let cod = cod_b.build();

    let mut coo = TypedCoo::<f64, u32>::new(dom.clone(), cod.clone());
    for y in 0..side {
        for x in 0..side {
            let idx = y * side + x;
            let mut diag_g = 0.5; // shunt to ground -> SPD
            for (nx, ny) in [
                (x.wrapping_sub(1), y),
                (x + 1, y),
                (x, y.wrapping_sub(1)),
                (x, y + 1),
            ] {
                if nx < side && ny < side {
                    let nb = ny * side + nx;
                    coo.push_block(&i_blk, idx, &v_blk, nb, -1.0 * siemens)
                        .unwrap();
                    diag_g += 1.0;
                }
            }
            coo.push_block(&i_blk, idx, &v_blk, idx, diag_g * siemens)
                .unwrap();
        }
    }
    let (mat, _) = coo.compile_csc().unwrap();
    let scales = ScaleDescriptor::builder(&dom, &cod)
        .domain_scale(&v_blk, 1.0 * volt)
        .unwrap()
        .codomain_scale(&i_blk, 1.0 * ampere)
        .unwrap()
        .build()
        .unwrap();

    let mut rhs = cod.zeros();
    for k in 0..n {
        rhs.block_mut(&i_blk)[k] = ((k % 5) as f64 + 0.5) * ampere;
    }

    // Exact reference via SparseLuWorkspace
    let mut lu_ws = TypedSparseLuWorkspace::analyze(&mat, scales.clone()).unwrap();
    let mut lu_ref = lu_ws.factor(&mat).unwrap();
    let (v_exact, full_report) = lu_ref.solve_with_full_report(&rhs).unwrap();
    assert!(full_report.condition_estimate.unwrap() > 0.0);

    // ILU(0) + GMRES
    let mut ilu0_ws = TypedIlu0Workspace::analyze(&mat, scales.clone()).unwrap();
    let ilu0 = ilu0_ws.factor(&mat).unwrap();
    let plan = IterativeSolvePlan::new(
        &mat,
        &dom,
        &cod,
        &scales,
        ilu0,
        KrylovMethod::Gmres,
        IterativeOptions {
            rtol: 1e-12,
            atol: 1e-14,
            ..Default::default()
        },
        Executor::Seq,
    )
    .unwrap();
    let mut mem = MemBuffer::new(plan.scratch_req());
    let mut v_ilu0 = dom.zeros();
    let rep_ilu0 = plan
        .solve_into(rhs.view(), v_ilu0.view_mut(), MemStack::new(&mut mem))
        .unwrap();
    assert!(rep_ilu0.iterations.unwrap() < 20);
    for k in 0..n {
        assert_close!(
            v_ilu0.block(&v_blk)[k],
            v_exact.block(&v_blk)[k],
            Tolerance::from_absolute(1e-9 * volt).unwrap()
        );
    }

    // ILUT + BiCGSTAB
    let mut ilut_ws = TypedIlutWorkspace::new(&dom, &cod, scales.clone()).unwrap();
    let ilut = ilut_ws.factor(&mat, IlutOptions::default()).unwrap();
    let plan_ilut = IterativeSolvePlan::new(
        &mat,
        &dom,
        &cod,
        &scales,
        ilut,
        KrylovMethod::BiCgStab,
        IterativeOptions {
            rtol: 1e-12,
            atol: 1e-14,
            ..Default::default()
        },
        Executor::Seq,
    )
    .unwrap();
    let mut mem = MemBuffer::new(plan_ilut.scratch_req());
    let mut v_ilut = dom.zeros();
    let _ = plan_ilut
        .solve_into(rhs.view(), v_ilut.view_mut(), MemStack::new(&mut mem))
        .unwrap();
    for k in 0..n {
        assert_close!(
            v_ilut.block(&v_blk)[k],
            v_exact.block(&v_blk)[k],
            Tolerance::from_absolute(1e-9 * volt).unwrap()
        );
    }

    // MixedPcg (AMG and IC0)
    let mut pcg_ws = TypedMixedPcgWorkspace::new(&dom, &cod, scales.clone()).unwrap();
    for kind in [MixedPcgPreconditioner::Amg, MixedPcgPreconditioner::Ic0] {
        let mut prepared = pcg_ws.prepare(&mat, kind).unwrap();
        let (v_pcg, rep_pcg) = prepared
            .solve(
                &rhs,
                IterativeOptions {
                    rtol: 1e-12,
                    atol: 1e-14,
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(rep_pcg.normalized_residual.unwrap() < 1e-10);
        for k in 0..n {
            assert_close!(
                v_pcg.block(&v_blk)[k],
                v_exact.block(&v_blk)[k],
                Tolerance::from_absolute(1e-9 * volt).unwrap()
            );
        }
    }

    // 3. Kron condensation onto corner ports (0, 7, 56, 63)
    let ports = [0usize, 7, 56, 63];
    let mut kron_ws = TypedKronWorkspace::analyze(&mat, &ports).unwrap();
    let mut kron = kron_ws.condense(&mat).unwrap();
    let y_port: DynamicMatrix<ElectricalConductance> = kron.schur_typed().unwrap();
    assert_eq!(y_port.shape(), (4, 4));
    let mut b_port_si = [0.0_f64; 4];
    kron.reduce_rhs(rhs.view(), &mut b_port_si).unwrap();
    let b_port = DynamicVector::from(b_port_si.map(|i| i * ampere).to_vec());
    let v_port: DynamicVector<Voltage> = y_port.solve(&b_port).unwrap();
    let v_port_si: Vec<f64> = v_port.as_slice().iter().map(|v| v.in_unit(volt)).collect();
    let mut v_recovered = dom.zeros();
    kron.recover(rhs.view(), &v_port_si, v_recovered.view_mut())
        .unwrap();
    for k in 0..n {
        assert_close!(
            v_recovered.block(&v_blk)[k],
            v_exact.block(&v_blk)[k],
            Tolerance::from_absolute(1e-10 * volt).unwrap()
        );
    }
}

#[test]
fn ac_complex_assembly_workspace_parity_dynamic_iterative_and_bugfixes() {
    // 1. AC G + j*omega*C assembly & zero-alloc frequency sweep
    let mut r_dom_b = PartitionedSpace::<f64>::builder();
    let rv = r_dom_b.push_block::<Voltage>("v", 2);
    let r_dom = r_dom_b.build();
    let mut r_cod_b = PartitionedSpace::<f64>::builder();
    let ri = r_cod_b.push_block::<Current>("i", 2);
    let r_cod = r_cod_b.build();

    let mut g_coo = TypedCoo::<f64, u32>::new(r_dom.clone(), r_cod.clone());
    g_coo.push_block(&ri, 0, &rv, 0, 2.0 * siemens).unwrap();
    g_coo.push_block(&ri, 0, &rv, 1, -1.0 * siemens).unwrap();
    g_coo.push_block(&ri, 1, &rv, 0, -1.0 * siemens).unwrap();
    g_coo.push_block(&ri, 1, &rv, 1, 2.0 * siemens).unwrap();
    let (g_mat, _) = g_coo.compile_csc().unwrap();

    let mut c_coo = TypedCoo::<f64, u32>::new(r_dom.clone(), r_cod.clone());
    c_coo.push_block(&ri, 0, &rv, 0, 1.0 * siemens).unwrap(); // omega * C = 1 S at omega=1
    c_coo.push_block(&ri, 1, &rv, 1, 0.5 * siemens).unwrap();
    let (c_mat, _) = c_coo.compile_csc().unwrap();

    let mut c_dom_b = PartitionedSpace::<Complex<f64>>::builder();
    let cv = c_dom_b.push_block::<Complex<Voltage>>("v", 2);
    let c_dom = c_dom_b.build();
    let mut c_cod_b = PartitionedSpace::<Complex<f64>>::builder();
    let ci = c_cod_b.push_block::<Complex<Current>>("i", 2);
    let c_cod = c_cod_b.build();

    let y_ac =
        TypedCompressedMat::combine_ac_complex(&g_mat, &c_mat, 10.0, c_dom.clone(), c_cod.clone())
            .unwrap();
    assert_eq!(y_ac.nnz(), 4);

    let scales = ScaleDescriptor::uniform(2, 2);
    let mut ws = TypedSparseLuWorkspace::analyze(&y_ac, scales).unwrap();
    let mut lu = ws.factor(&y_ac).unwrap();
    let mut rhs = c_cod.zeros();
    rhs.block_mut(&ci)[0] = Complex::new(1.0 * ampere, 0.0 * ampere);
    let (mut sol, rep) = lu.solve_with_full_report(&rhs).unwrap();
    assert!(rep.condition_estimate.unwrap() > 0.0);
    let refine_rep = lu.refine_in_place(&rhs, &mut sol, 2).unwrap();
    assert!(refine_rep.final_backward_error < 1e-14);

    // Adjoint solve parity on TypedSparseLuRef
    let mut adj_rhs = c_dom.dual_zeros::<Complex<Power>>().unwrap();
    adj_rhs.try_block_mut(&cv).unwrap()[0] = Complex::new(1.0 * ampere, 0.0 * ampere);
    let mut adj_sol = c_cod.dual_zeros::<Complex<Power>>().unwrap();
    lu.solve_adjoint_into(&adj_rhs, &mut adj_sol).unwrap();
    assert!(adj_sol.as_si()[0].re.is_finite());

    // Update scales without re-analyzing
    let new_scales = ScaleDescriptor::builder(&c_dom, &c_cod)
        .domain_scale(&cv, Complex::from_real(2.0 * volt))
        .unwrap()
        .codomain_scale(&ci, Complex::from_real(2.0 * ampere))
        .unwrap()
        .build()
        .unwrap();
    ws.set_scales(&c_dom, &c_cod, new_scales).unwrap();
    assert_eq!(ws.scales().d_x(), &[2.0, 2.0]);

    // 2. PartitionedVector arithmetic
    let mut a = r_dom.zeros();
    let mut b = r_dom.zeros();
    a.block_mut(&rv)[0] = 2.0 * volt;
    a.block_mut(&rv)[1] = 3.0 * volt;
    b.block_mut(&rv)[0] = 1.0 * volt;
    b.block_mut(&rv)[1] = -1.0 * volt;
    let sum = a.try_add(&b).unwrap();
    assert_eq!(sum.block(&rv)[0], 3.0 * volt);
    assert_eq!(sum.block(&rv)[1], 2.0 * volt);
    a.axpy(2.0, &b).unwrap();
    assert_eq!(a.block(&rv)[0], 4.0 * volt);
    assert_eq!(a.block(&rv)[1], 1.0 * volt);
    a.scale(0.5);
    assert_eq!(a.block(&rv)[0], 2.0 * volt);

    // 3. DynamicLu multi-RHS solve
    let k = DynamicMatrix::from_rows(vec![
        vec![2.0 * newton / meter, 0.0 * newton / meter],
        vec![0.0 * newton / meter, 4.0 * newton / meter],
    ])
    .unwrap();
    let lu_dense = k.factor().unwrap();
    let f_mat = DynamicMatrix::from_rows(vec![
        vec![6.0 * newton, 2.0 * newton],
        vec![8.0 * newton, 12.0 * newton],
    ])
    .unwrap();
    let x_mat: DynamicMatrix<Length> = lu_dense.solve_multi(&f_mat).unwrap();
    assert_close!(
        x_mat[(0, 0)],
        3.0 * meter,
        Tolerance::from_absolute(1e-12 * meter).unwrap()
    );
    assert_close!(
        x_mat[(1, 1)],
        3.0 * meter,
        Tolerance::from_absolute(1e-12 * meter).unwrap()
    );

    // 4. DynamicIterativeSolvePlan on MatrixFreeOperator
    let stencil = MatrixFreeOperator::<Voltage, Current, _>::new(4, 4, |x, mut y, accum| {
        for i in 0..4 {
            let mut val = (3.0 * siemens) * x[i];
            if i > 0 {
                val -= (1.0 * siemens) * x[i - 1];
            }
            if i + 1 < 4 {
                val -= (1.0 * siemens) * x[i + 1];
            }
            y[i] = if accum { y[i] + val } else { val };
        }
        Ok(())
    });
    let dyn_scales = ScaleDescriptor::uniform(4, 4);
    let id = IdentityPreconditioner::new(4);
    let dyn_plan = DynamicIterativeSolvePlan::new(
        &stencil,
        4,
        &dyn_scales,
        &id,
        KrylovMethod::Cg,
        IterativeOptions {
            rtol: 1e-12,
            atol: 1e-14,
            ..Default::default()
        },
        Executor::Seq,
    )
    .unwrap();
    let mut mem = MemBuffer::new(dyn_plan.scratch_req());
    let dyn_rhs = DynamicVector::from(vec![2.0 * ampere, 1.0 * ampere, 1.0 * ampere, 2.0 * ampere]);
    let mut dyn_sol = DynamicVector::<Voltage>::zeros(4);
    let dyn_rep = dyn_plan
        .solve_into(dyn_rhs.view(), dyn_sol.view_mut(), MemStack::new(&mut mem))
        .unwrap();
    assert!(dyn_rep.normalized_residual.unwrap() < 1e-11);
    for i in 0..4 {
        assert_close!(
            dyn_sol[i],
            1.0 * volt,
            Tolerance::from_absolute(1e-10 * volt).unwrap()
        );
    }

    // 5. Bugfix regression: apply_normalized_into distinguishes NonFinite from InvalidScale
    let mut nan_mat = g_mat.clone();
    nan_mat.values_mut()[0] = f64::NAN;
    let x_vec = r_dom.zeros();
    let mut y_vec = r_cod.zeros();
    let err = nan_mat
        .apply_normalized_into(
            x_vec.view(),
            y_vec.view_mut(),
            &ScaleDescriptor::<f64>::uniform(2, 2),
        )
        .unwrap_err();
    assert_eq!(
        err,
        OperatorError::Sparse(gemmstone_core::SolveError::NonFinite)
    );
}
