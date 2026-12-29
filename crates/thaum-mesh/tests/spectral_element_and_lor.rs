#![forbid(unsafe_code)]

//! Verification suite for TH21: high-order spectral-element `p`-FEM sum-factorization (`p = 1..=6`),
//! Low-Order-Refined (`LOR`) $p$-independent preconditioning, and opt-in `gemmstone` AMG/AMS bridge.

use core::f64::consts::PI;

use thaum::f64::*;
use thaum_geometry::f64::*;
use thaum_mesh::fem::{
    GllRule1D, HexSpectralMesh, JacobiSpectralPreconditioner, LorBackend, LorPreconditioner2D,
    LorPreconditioner3D, QuadSpectralMesh, SpdPreconditioner, SpectralElementOperator2D,
    SpectralElementOperator3D, SumFactorWorkspace, assemble_spectral_load_2d,
    assemble_spectral_load_3d, solve_spd_pcg, solve_spectral_pcg, spectral_solution_errors_2d,
    spectral_solution_errors_3d,
};
use thaum_mesh::{RegionId, StructuredGrid2D, StructuredGrid3D};

struct DomainFrame;
impl Frame for DomainFrame {}

#[test]
fn gll_rules_integrate_and_differentiate_polynomials_exactly_for_orders_1_to_6() {
    for p in 1..=6 {
        let rule = GllRule1D::new(p).unwrap();
        let n = rule.node_count();
        assert_eq!(n, p + 1);
        assert!((rule.nodes()[0] + 1.0).abs() < 1e-15);
        assert!((rule.nodes()[p] - 1.0).abs() < 1e-15);

        // Exact symmetry of nodes and weights.
        for i in 0..n {
            assert!((rule.nodes()[i] + rule.nodes()[p - i]).abs() < 1e-15);
            assert!((rule.weights()[i] - rule.weights()[p - i]).abs() < 1e-15);
            assert!(rule.weights()[i] > 0.0);
        }

        // Exact quadrature of monomials x^k for k = 0..=2p-1 on [-1, 1].
        for deg in 0..=(2 * p - 1) {
            let exact = if deg % 2 == 1 {
                0.0
            } else {
                2.0 / ((deg + 1) as f64)
            };
            let approx: f64 = rule
                .nodes()
                .iter()
                .zip(rule.weights().iter())
                .map(|(&x, &w)| w * x.powi(deg as i32))
                .sum();

            assert!(
                (approx - exact).abs() < 1e-14,
                "GLL p={p} quadrature failed on x^{deg}: approx={approx}, exact={exact}"
            );
        }

        // Exact differentiation of monomials x^k for k = 0..=p.
        let d = rule.diff_matrix();

        for deg in 0..=p {
            for i in 0..n {
                let xi = rule.nodes()[i];
                let exact_df = if deg == 0 {
                    0.0
                } else {
                    (deg as f64) * xi.powi((deg - 1) as i32)
                };
                let approx_df: f64 = (0..n)
                    .map(|j| d[i * n + j] * rule.nodes()[j].powi(deg as i32))
                    .sum();

                assert!(
                    (approx_df - exact_df).abs() < 1e-12 * exact_df.abs().max(1.0),
                    "GLL p={p} diff failed on x^{deg} at node {i}: approx={approx_df}, exact={exact_df}"
                );
            }
        }

        // Kronecker-delta and partition of unity for Lagrange evaluation.
        let mut vals = vec![0.0_f64; n];
        let mut derivs = vec![0.0_f64; n];

        for i in 0..n {
            rule.eval_lagrange_and_deriv_into(rule.nodes()[i], &mut vals, &mut derivs)
                .unwrap();

            for j in 0..n {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((vals[j] - expected).abs() < 1e-14);
                assert!((derivs[j] - d[i * n + j]).abs() < 1e-12);
            }
        }

        rule.eval_lagrange_into(0.37, &mut vals).unwrap();
        let sum_l: f64 = vals.iter().sum();
        assert!((sum_l - 1.0).abs() < 1e-14);
    }
}

#[test]
fn sum_factorization_2d_matches_assembled_csr_to_machine_precision_on_curved_mesh() {
    let grid = StructuredGrid2D::<DomainFrame>::uniform(
        Point3::origin(),
        0.25 * meter,
        0.25 * meter,
        4,
        3,
    )
    .unwrap();

    for p in 1..=6 {
        let mut mesh = QuadSpectralMesh::from_structured_grid_2d(&grid, p, RegionId(0)).unwrap();

        // Smooth nonlinear isoparametric distortion producing non-zero cross metric g01.
        mesh.map_coordinates(|[x, y]| {
            [
                x + 0.08 * (PI * y).sin() + 0.04 * x * y,
                y + 0.06 * (PI * x).sin() - 0.03 * x * y,
            ]
        })
        .unwrap();

        let op_free = SpectralElementOperator2D::new(&mesh, |_| 1.7, |_| 0.85).unwrap();
        let op_bc = op_free
            .with_homogeneous_dirichlet(mesh.boundary_dofs())
            .unwrap();

        for (label, op) in [("free", &op_free), ("dirichlet", &op_bc)] {
            let csr = op.assemble_csr().unwrap();
            let n = op.num_dofs();
            let x: Vec<f64> = (0..n)
                .map(|i| ((i as f64) * 0.731 + 0.2).sin() + 0.1 * ((i % 7) as f64))
                .collect();

            let y_csr = csr.matvec(&x).unwrap();
            let mut y_mf = vec![0.0_f64; n];
            let mut ws = SumFactorWorkspace::for_operator_2d(op);
            op.apply_into(&x, &mut y_mf, &mut ws).unwrap();

            let max_diff = y_csr
                .iter()
                .zip(y_mf.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let scale = y_csr.iter().map(|v| v.abs()).fold(1.0_f64, f64::max);

            assert!(
                max_diff / scale < 1e-13,
                "2D p={p} ({label}) sum-factor vs CSR mismatch: rel={:.3e}",
                max_diff / scale
            );

            let diag_mf = op.diagonal();
            let diag_csr = csr.diagonal();
            let diag_diff = diag_mf
                .iter()
                .zip(diag_csr.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);

            assert!(
                diag_diff / scale < 1e-13,
                "2D p={p} ({label}) diagonal mismatch: {diag_diff:.3e}"
            );
        }
    }
}

#[test]
fn sum_factorization_3d_matches_assembled_csr_to_machine_precision_on_curved_and_rotated_hexes() {
    let grid = StructuredGrid3D::<DomainFrame>::uniform(
        Point3::origin(),
        0.5 * meter,
        0.5 * meter,
        0.5 * meter,
        2,
        2,
        2,
    )
    .unwrap();

    for p in 1..=6 {
        let mut mesh = HexSpectralMesh::from_structured_grid_3d(&grid, p, RegionId(0)).unwrap();

        mesh.map_coordinates(|[x, y, z]| {
            [
                x + 0.05 * (PI * y).sin() * (PI * z).cos(),
                y + 0.04 * (PI * z).sin() + 0.03 * x * z,
                z + 0.05 * (PI * x).sin() * (PI * y).cos(),
            ]
        })
        .unwrap();

        let op = SpectralElementOperator3D::new(&mesh, |_| 1.3, |_| 0.7)
            .unwrap()
            .with_homogeneous_dirichlet(mesh.boundary_dofs())
            .unwrap();

        let csr = op.assemble_csr().unwrap();
        let n = op.num_dofs();
        let x: Vec<f64> = (0..n)
            .map(|i| ((i as f64) * 0.419 - 0.3).cos() + 0.07 * ((i % 11) as f64))
            .collect();

        let y_csr = csr.matvec(&x).unwrap();
        let mut y_mf = vec![0.0_f64; n];
        let mut ws = SumFactorWorkspace::for_operator_3d(&op);
        op.apply_into(&x, &mut y_mf, &mut ws).unwrap();

        let max_diff = y_csr
            .iter()
            .zip(y_mf.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let scale = y_csr.iter().map(|v| v.abs()).fold(1.0_f64, f64::max);

        assert!(
            max_diff / scale < 1e-13,
            "3D p={p} sum-factor vs CSR mismatch: rel={:.3e}",
            max_diff / scale
        );

        let diag_mf = op.diagonal();
        let diag_csr = csr.diagonal();
        let diag_diff = diag_mf
            .iter()
            .zip(diag_csr.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);

        assert!(
            diag_diff / scale < 1e-13,
            "3D p={p} diagonal mismatch: {diag_diff:.3e}"
        );
    }

    // Two adjacent hexes whose shared face has a non-identity 90-degree rotated local numbering!
    let verts = vec![
        [0.0, 0.0, 0.0], // 0
        [1.0, 0.0, 0.0], // 1
        [1.0, 1.0, 0.0], // 2
        [0.0, 1.0, 0.0], // 3
        [0.0, 0.0, 1.0], // 4
        [1.0, 0.0, 1.0], // 5
        [1.0, 1.0, 1.0], // 6
        [0.0, 1.0, 1.0], // 7
        [2.0, 0.0, 0.0], // 8
        [2.0, 1.0, 0.0], // 9
        [2.0, 1.0, 1.0], // 10
        [2.0, 0.0, 1.0], // 11
    ];
    // Hex 0 standard; Hex 1 rotated around x-axis by 90 degrees so shared face [1, 2, 6, 5] maps to [2, 6, 5, 1]!
    let hexes = vec![[0, 1, 2, 3, 4, 5, 6, 7], [2, 9, 10, 6, 1, 8, 11, 5]];
    let mesh = HexSpectralMesh::from_raw_hexes(verts, hexes, vec![RegionId(0); 2], 4).unwrap();
    // 2 hexes at p=4 sharing one face: 2 * 5^3 - 5^2 = 225 unique DOFs.
    assert_eq!(mesh.num_dofs(), 225);

    let op = SpectralElementOperator3D::new(&mesh, |_| 1.0, |_| 1.0).unwrap();
    let csr = op.assemble_csr().unwrap();
    let x: Vec<f64> = (0..mesh.num_dofs())
        .map(|i| (i as f64 * 0.27).sin())
        .collect();
    let y_csr = csr.matvec(&x).unwrap();
    let mut y_mf = vec![0.0_f64; mesh.num_dofs()];
    let mut ws = SumFactorWorkspace::for_operator_3d(&op);
    op.apply_into(&x, &mut y_mf, &mut ws).unwrap();

    let max_diff = y_csr
        .iter()
        .zip(y_mf.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_diff < 1e-12,
        "rotated shared-face 3D hex mismatch: {max_diff:.3e}"
    );
}

#[test]
fn spectral_2d_poisson_mms_parity_exponential_convergence_and_lor_p_independence() {
    // Smooth 2D Poisson-Helmholtz MMS on [0, 1]^2:
    //   u(x, y) = sin(pi x) * sin(pi y)
    //   -Delta u + 2 u = (2 pi^2 + 2) u, u|_{dOmega} = 0
    let exact_u = |[x, y]: [f64; 2]| (PI * x).sin() * (PI * y).sin();
    let exact_grad = |[x, y]: [f64; 2]| {
        [
            PI * (PI * x).cos() * (PI * y).sin(),
            PI * (PI * x).sin() * (PI * y).cos(),
        ]
    };
    let rhs_fn = |pt: [f64; 2], _| (2.0 * PI * PI + 2.0) * exact_u(pt);

    let grid = StructuredGrid2D::<DomainFrame>::uniform(
        Point3::origin(),
        0.25 * meter,
        0.25 * meter,
        4,
        4,
    )
    .unwrap();

    let mut l2_errors = Vec::new();
    let mut lor_amg_iters = Vec::new();
    let mut lor_exact_iters = Vec::new();
    let mut jacobi_iters = Vec::new();

    for p in 2..=6 {
        let mesh = QuadSpectralMesh::from_structured_grid_2d(&grid, p, RegionId(0)).unwrap();
        let op = SpectralElementOperator2D::new(&mesh, |_| 1.0, |_| 2.0)
            .unwrap()
            .with_homogeneous_dirichlet(mesh.boundary_dofs())
            .unwrap();
        let rhs = assemble_spectral_load_2d(&mesh, &op, rhs_fn).unwrap();

        // 1. Default LOR (AMG V-cycle) PCG solve.
        let lor_amg =
            LorPreconditioner2D::new(&mesh, |_| 1.0, |_| 2.0, mesh.boundary_dofs()).unwrap();
        let (u_mf, rep_amg) = solve_spectral_pcg(&op, &lor_amg, &rhs, 1e-13, 200).unwrap();
        assert!(rep_amg.converged, "2D p={p} LOR AMG PCG did not converge");

        // 2. Exact-inner LOR PCG (Orszag spectral equivalence bound).
        let lor_exact = LorPreconditioner2D::with_backend(
            &mesh,
            |_| 1.0,
            |_| 2.0,
            mesh.boundary_dofs(),
            LorBackend::ExactInner {
                tol: 1e-10,
                max_iters: 64,
            },
        )
        .unwrap();
        let (u_exact_lor, rep_exact) =
            solve_spectral_pcg(&op, &lor_exact, &rhs, 1e-13, 200).unwrap();
        assert!(rep_exact.converged);

        // 3. Multi-frequency (non-eigenmode) RHS comparison: LOR stays O(1) while Jacobi grows with p.
        let mut rhs_multi: Vec<f64> = (0..op.num_dofs())
            .map(|i| ((i as f64) * 1.37 + 0.1).sin() + 0.5 * ((i as f64) * 0.29).cos())
            .collect();

        for &d in mesh.boundary_dofs() {
            rhs_multi[d] = 0.0;
        }

        let (_, rep_lor_multi) = solve_spectral_pcg(&op, &lor_amg, &rhs_multi, 1e-12, 200).unwrap();
        assert!(rep_lor_multi.converged);

        let jacobi = JacobiSpectralPreconditioner::from_diagonal(&op.diagonal()).unwrap();
        let (_, rep_jac) = solve_spectral_pcg(&op, &jacobi, &rhs_multi, 1e-12, 2000).unwrap();
        assert!(rep_jac.converged);

        // 4. Explicit assembled CSR reference solve (< 1e-12 parity!).
        let csr = op.assemble_csr().unwrap();
        let (u_csr, rep_csr) =
            solve_spd_pcg(&csr, &rhs, SpdPreconditioner::Ic0, 1e-13, 1000).unwrap();
        assert!(rep_csr.converged);

        let max_parity_err = u_mf
            .iter()
            .zip(u_csr.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let max_exact_lor_err = u_exact_lor
            .iter()
            .zip(u_csr.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);

        assert!(
            max_parity_err < 1e-12,
            "2D p={p} matrix-free vs CSR solution parity failed: {max_parity_err:.3e}"
        );
        assert!(max_exact_lor_err < 1e-12);

        let (l2, h1) = spectral_solution_errors_2d(&mesh, &u_mf, exact_u, exact_grad).unwrap();
        assert!(l2.is_finite() && h1.is_finite());

        l2_errors.push(l2);
        lor_amg_iters.push(rep_lor_multi.iterations);
        lor_exact_iters.push(rep_exact.iterations);
        jacobi_iters.push(rep_jac.iterations);
    }

    // Exponential spectral convergence: L2 error drops by > 10^5 from p=2 to p=6!
    assert!(
        l2_errors[4] < 1e-8 && l2_errors[4] < l2_errors[0] * 1e-5,
        "2D spectral L2 errors did not decay exponentially: {l2_errors:?}"
    );

    // LOR p-independence: iteration count remains O(1) across p = 2..=6!
    let max_lor_amg = *lor_amg_iters.iter().max().unwrap();
    let max_lor_exact = *lor_exact_iters.iter().max().unwrap();
    assert!(
        max_lor_exact <= 18,
        "2D LOR ExactInner iterations should be O(1) <= 18 across p=2..=6, got {lor_exact_iters:?}"
    );
    assert!(
        max_lor_amg <= 28,
        "2D LOR AMG iterations should be O(1) <= 28 across p=2..=6, got {lor_amg_iters:?}"
    );
    // Jacobi iterations grow sharply with p on general RHS, so LOR beats Jacobi handily at p=6.
    assert!(
        lor_amg_iters[4] * 3 < jacobi_iters[4],
        "expected LOR ({}) * 3 < Jacobi ({}) at p=6 (LOR={lor_amg_iters:?}, Jacobi={jacobi_iters:?})",
        lor_amg_iters[4],
        jacobi_iters[4]
    );
}

#[test]
fn spectral_3d_poisson_mms_parity_and_lor_p_independence() {
    let exact_u = |[x, y, z]: [f64; 3]| (PI * x).sin() * (PI * y).sin() * (PI * z).sin();
    let exact_grad = |[x, y, z]: [f64; 3]| {
        [
            PI * (PI * x).cos() * (PI * y).sin() * (PI * z).sin(),
            PI * (PI * x).sin() * (PI * y).cos() * (PI * z).sin(),
            PI * (PI * x).sin() * (PI * y).sin() * (PI * z).cos(),
        ]
    };
    let rhs_fn = |pt: [f64; 3], _| (3.0 * PI * PI + 1.0) * exact_u(pt);

    let grid = StructuredGrid3D::<DomainFrame>::uniform(
        Point3::origin(),
        0.5 * meter,
        0.5 * meter,
        0.5 * meter,
        2,
        2,
        2,
    )
    .unwrap();

    let mut l2_errors = Vec::new();
    let mut lor_amg_iters = Vec::new();
    let mut lor_exact_iters = Vec::new();

    for p in 2..=6 {
        let mesh = HexSpectralMesh::from_structured_grid_3d(&grid, p, RegionId(0)).unwrap();
        let op = SpectralElementOperator3D::new(&mesh, |_| 1.0, |_| 1.0)
            .unwrap()
            .with_homogeneous_dirichlet(mesh.boundary_dofs())
            .unwrap();
        let rhs = assemble_spectral_load_3d(&mesh, &op, rhs_fn).unwrap();

        let lor_amg =
            LorPreconditioner3D::new(&mesh, |_| 1.0, |_| 1.0, mesh.boundary_dofs()).unwrap();
        let (u_mf, rep_amg) = solve_spectral_pcg(&op, &lor_amg, &rhs, 1e-12, 200).unwrap();
        assert!(rep_amg.converged, "3D p={p} LOR AMG PCG did not converge");

        let lor_exact = LorPreconditioner3D::with_backend(
            &mesh,
            |_| 1.0,
            |_| 1.0,
            mesh.boundary_dofs(),
            LorBackend::ExactInner {
                tol: 1e-10,
                max_iters: 64,
            },
        )
        .unwrap();
        let (_, rep_exact) = solve_spectral_pcg(&op, &lor_exact, &rhs, 1e-12, 200).unwrap();
        assert!(rep_exact.converged);

        // Verify < 1e-12 parity against assembled CSR for p = 2, 3, 4.
        if p <= 4 {
            let csr = op.assemble_csr().unwrap();
            let (u_csr, rep_csr) =
                solve_spd_pcg(&csr, &rhs, SpdPreconditioner::Ic0, 1e-13, 1000).unwrap();
            assert!(rep_csr.converged);

            let max_err = u_mf
                .iter()
                .zip(u_csr.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_err < 1e-11,
                "3D p={p} matrix-free vs CSR solution parity failed: {max_err:.3e}"
            );
        }

        let (l2, _) = spectral_solution_errors_3d(&mesh, &u_mf, exact_u, exact_grad).unwrap();
        l2_errors.push(l2);
        lor_amg_iters.push(rep_amg.iterations);
        lor_exact_iters.push(rep_exact.iterations);
    }

    assert!(
        l2_errors[4] < 1e-6 && l2_errors[4] < l2_errors[0] * 1e-4,
        "3D spectral L2 errors did not decay exponentially: {l2_errors:?}"
    );
    assert!(
        *lor_exact_iters.iter().max().unwrap() <= 22,
        "3D LOR ExactInner iterations should be O(1) <= 22 across p=2..=6, got {lor_exact_iters:?}"
    );
    assert!(
        *lor_amg_iters.iter().max().unwrap() <= 35,
        "3D LOR AMG iterations should be O(1) <= 35 across p=2..=6, got {lor_amg_iters:?}"
    );
}

#[cfg(feature = "linalg")]
#[test]
fn gemmstone_bridge_solves_3d_h1_amg_and_live_hiptmair_xu_ams_curl_curl_end_to_end() {
    use thaum_mesh::SimplicialComplex;
    use thaum_mesh::fem::{
        H1Order, NedelecOrder, TetQuadratureOrder, assemble_h1_load,
        assemble_h1_stiffness_and_mass, assemble_nedelec_curl_curl_and_mass, assemble_nedelec_load,
        build_ams_operator_data, gemmstone_to_sparse_csr, h1_boundary_dofs, h1_solution_errors,
        nedelec_solution_errors, solve_curl_curl_gemmstone_ams, solve_spd_gemmstone_amg,
        sparse_csr_to_gemmstone,
    };

    let n = 4_usize;
    let h = (1.0 / (n as f64)) * meter;
    let grid =
        StructuredGrid3D::<DomainFrame>::uniform(Point3::origin(), h, h, h, n, n, n).unwrap();
    let mesh = grid.into_tetrahedral_mesh(RegionId(0));
    let complex = SimplicialComplex::from_tetrahedral_mesh(&mesh).unwrap();

    // 1. SparseCsrMatrix <-> gemmstone::sparse::CompressedMat exact round-trip + AMG solve.
    let exact_u = |[x, y, z]: [f64; 3]| (PI * x).sin() * (PI * y).sin() * (PI * z).sin();
    let exact_grad = |[x, y, z]: [f64; 3]| {
        [
            PI * (PI * x).cos() * (PI * y).sin() * (PI * z).sin(),
            PI * (PI * x).sin() * (PI * y).cos() * (PI * z).sin(),
            PI * (PI * x).sin() * (PI * y).sin() * (PI * z).cos(),
        ]
    };

    let (s, m) =
        assemble_h1_stiffness_and_mass(&mesh, &complex, H1Order::Second, |_| 1.0, |_| 1.0).unwrap();
    let a_raw = s.add_scaled(1.0, &m, 1.0).unwrap();
    let mut b_h1 = assemble_h1_load(
        &mesh,
        &complex,
        H1Order::Second,
        TetQuadratureOrder::Order4,
        |p, _| (3.0 * PI * PI + 1.0) * exact_u(p),
    )
    .unwrap();
    let bnd_h1 = h1_boundary_dofs(&complex, H1Order::Second);
    let a_h1 = a_raw
        .apply_homogeneous_dirichlet(&mut b_h1, &bnd_h1)
        .unwrap();

    let gm_mat = sparse_csr_to_gemmstone(&a_h1).unwrap();
    let roundtrip = gemmstone_to_sparse_csr(&gm_mat).unwrap();
    assert_eq!(roundtrip, a_h1);

    let (u_amg, rep_amg) = solve_spd_gemmstone_amg(&a_h1, &b_h1, 1e-11, 200).unwrap();
    assert!(
        rep_amg.converged,
        "gemmstone AMG solve did not converge: {rep_amg:?}"
    );

    let (u_ref, _) = solve_spd_pcg(&a_h1, &b_h1, SpdPreconditioner::Ic0, 1e-12, 500).unwrap();
    let diff_h1 = u_amg
        .iter()
        .zip(u_ref.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        diff_h1 < 1e-9,
        "gemmstone AMG vs internal IC0-PCG mismatch: {diff_h1:.3e}"
    );

    let (l2_h1, _) = h1_solution_errors(
        &mesh,
        &complex,
        H1Order::Second,
        &u_amg,
        TetQuadratureOrder::Order4,
        exact_u,
        exact_grad,
    )
    .unwrap();
    assert!(l2_h1 < 2e-2, "P2 AMG MMS L2 error too large: {l2_h1:.3e}");

    // 2. Live Hiptmair-Xu AMS solve on 3D Nedelec 1st-order curl-curl + beta * M with PEC BCs!
    let ams1 = build_ams_operator_data(&complex, NedelecOrder::First).unwrap();
    let beta = 1e-3_f64;
    let exact_e = |[x, y, z]: [f64; 3]| {
        [
            (PI * y).sin() * (PI * z).sin(),
            (PI * z).sin() * (PI * x).sin(),
            (PI * x).sin() * (PI * y).sin(),
        ]
    };
    let exact_curl_e = |[x, y, z]: [f64; 3]| {
        [
            PI * ((PI * x).sin() * (PI * y).cos() - (PI * z).cos() * (PI * x).sin()),
            PI * ((PI * y).sin() * (PI * z).cos() - (PI * x).cos() * (PI * y).sin()),
            PI * ((PI * z).sin() * (PI * x).cos() - (PI * y).cos() * (PI * z).sin()),
        ]
    };
    let rhs_e = |p: [f64; 3], _| {
        let e = exact_e(p);
        let factor = 2.0 * PI * PI + beta;
        [factor * e[0], factor * e[1], factor * e[2]]
    };

    let (k_curl, m_edge) = assemble_nedelec_curl_curl_and_mass(
        &mesh,
        &complex,
        NedelecOrder::First,
        |_| 1.0,
        |_| beta,
    )
    .unwrap();
    let a_maxwell_raw = k_curl.add_scaled(1.0, &m_edge, 1.0).unwrap();
    let mut b_maxwell = assemble_nedelec_load(
        &mesh,
        &complex,
        NedelecOrder::First,
        TetQuadratureOrder::Order4,
        rhs_e,
    )
    .unwrap();
    let a_maxwell_pec = a_maxwell_raw
        .apply_homogeneous_dirichlet(&mut b_maxwell, &ams1.boundary_edge_dofs)
        .unwrap();

    let (e_ams, rep_ams) =
        solve_curl_curl_gemmstone_ams(&a_maxwell_pec, &b_maxwell, &ams1, 1e-10, 100).unwrap();
    assert!(
        rep_ams.converged,
        "gemmstone AMS PEC solve did not converge: {rep_ams:?}"
    );
    assert!(
        rep_ams.iterations <= 30,
        "Hiptmair-Xu AMS should converge rapidly even at beta=1e-3, took {} iters",
        rep_ams.iterations
    );
    assert!(rep_ams.stats.has_potential_subspace);

    let (e_ref, rep_ref) = solve_spd_pcg(
        &a_maxwell_pec,
        &b_maxwell,
        SpdPreconditioner::Ic0,
        1e-11,
        2000,
    )
    .unwrap();
    assert!(rep_ref.converged);
    let e_alg_diff = e_ams
        .iter()
        .zip(e_ref.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        e_alg_diff < 1e-8,
        "gemmstone AMS vs IC0-PCG solution mismatch: {e_alg_diff:.3e}"
    );

    let (e_l2, e_curl_err) = nedelec_solution_errors(
        &mesh,
        &complex,
        NedelecOrder::First,
        &e_ams,
        TetQuadratureOrder::Order4,
        exact_e,
        exact_curl_e,
    )
    .unwrap();
    assert!(
        e_l2 < 0.35 && e_curl_err < 1.2,
        "AMS PEC Maxwell MMS errors too large: l2={e_l2:.3e}, curl={e_curl_err:.3e}"
    );

    // 3. Live Hiptmair-Xu AMS solve with natural (PMC) boundary conditions at beta = 1e-2!
    let (k_pmc, m_pmc) = assemble_nedelec_curl_curl_and_mass(
        &mesh,
        &complex,
        NedelecOrder::First,
        |_| 1.0,
        |_| 1e-2,
    )
    .unwrap();
    let a_pmc = k_pmc.add_scaled(1.0, &m_pmc, 1.0).unwrap();
    let b_pmc: Vec<f64> = (0..a_pmc.nrows())
        .map(|i| ((i as f64) * 0.37).sin())
        .collect();
    let (e_pmc, rep_pmc) =
        solve_curl_curl_gemmstone_ams(&a_pmc, &b_pmc, &ams1, 1e-10, 100).unwrap();
    assert!(
        rep_pmc.converged,
        "gemmstone AMS PMC solve did not converge: {rep_pmc:?}"
    );
    assert!(
        rep_pmc.iterations <= 35,
        "Hiptmair-Xu AMS PMC should converge rapidly, took {} iters",
        rep_pmc.iterations
    );
    assert_eq!(e_pmc.len(), a_pmc.nrows());

    // 4. Live Hiptmair-Xu AMS solve on 2nd-order Nedelec PEC system!
    let ams2 = build_ams_operator_data(&complex, NedelecOrder::Second).unwrap();
    let (k2, m2) = assemble_nedelec_curl_curl_and_mass(
        &mesh,
        &complex,
        NedelecOrder::Second,
        |_| 1.0,
        |_| 1e-2,
    )
    .unwrap();
    let a2_raw = k2.add_scaled(1.0, &m2, 1.0).unwrap();
    let mut b2 = assemble_nedelec_load(
        &mesh,
        &complex,
        NedelecOrder::Second,
        TetQuadratureOrder::Order4,
        rhs_e,
    )
    .unwrap();
    let a2_pec = a2_raw
        .apply_homogeneous_dirichlet(&mut b2, &ams2.boundary_edge_dofs)
        .unwrap();
    let (e2_ams, rep2) = solve_curl_curl_gemmstone_ams(&a2_pec, &b2, &ams2, 1e-9, 150).unwrap();
    assert!(
        rep2.converged,
        "gemmstone AMS 2nd-order Nedelec PEC solve did not converge: {rep2:?}"
    );
    assert_eq!(e2_ams.len(), a2_pec.nrows());
}
