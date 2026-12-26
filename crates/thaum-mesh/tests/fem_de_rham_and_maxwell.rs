#![forbid(unsafe_code)]

//! Integration tests for fem de rham and maxwell.

use core::f64::consts::PI;
use std::collections::BTreeMap;

use thaum::f64::*;
use thaum_geometry::f64::*;
use thaum_mesh::fem::{
    CooBuilder, H1Order, LobpcgOptions, NedelecOrder, SpdPreconditioner, TET_LOCAL_EDGES,
    TET_LOCAL_FACES, TetGeometry, TetQuadratureOrder, assemble_dec_hodge_stars, assemble_h1_load,
    assemble_h1_stiffness_and_mass, assemble_nedelec_curl_curl_and_mass, assemble_nedelec_load,
    assemble_raviart_thomas_div_and_mass, assemble_raviart_thomas_load, build_ams_operator_data,
    h1_basis_gradients, h1_basis_values, h1_boundary_dofs, h1_dof_count, h1_solution_errors,
    nedelec_basis_values_and_curls, nedelec_boundary_dofs, nedelec_dof_count,
    nedelec_solution_errors, raviart_thomas_basis_values_and_divs, raviart_thomas_boundary_dofs,
    raviart_thomas_dof_count, raviart_thomas_solution_errors, simplex_monomial_integral,
    solve_generalized_spd_eigen, solve_generalized_spd_lobpcg, solve_spd_cg, solve_spd_pcg,
    tet_quadrature_rule,
};
use thaum_mesh::{CellVertices, RegionId, SimplicialComplex, StructuredGrid3D, orient3d_exact};

struct CavityFrame;
impl Frame for CavityFrame {}

fn unit_cube_tet_mesh(
    n: usize,
) -> (
    thaum_mesh::Mesh<CavityFrame>,
    SimplicialComplex<CavityFrame>,
) {
    let h = (1.0 / (n as f64)) * meter;
    let grid =
        StructuredGrid3D::<CavityFrame>::uniform(Point3::origin(), h, h, h, n, n, n).unwrap();
    let mesh = grid.into_tetrahedral_mesh(RegionId(0));
    let complex = SimplicialComplex::from_tetrahedral_mesh(&mesh).unwrap();

    (mesh, complex)
}

#[test]
fn tetrahedral_quadrature_rules_integrate_all_monomials_up_to_exact_degree() {
    let rules = [
        (TetQuadratureOrder::Order1, 1_usize),
        (TetQuadratureOrder::Order2, 2_usize),
        (TetQuadratureOrder::Order4, 4_usize),
        (TetQuadratureOrder::Order5, 5_usize),
    ];

    let vol = 1.0 / 6.0;

    for (order, max_deg) in rules {
        let qpts = tet_quadrature_rule(order);
        let weight_sum: f64 = qpts.iter().map(|q| q.weight).sum();

        assert!((weight_sum - 1.0).abs() < 1e-14);

        for a in 0..=max_deg {
            for b in 0..=(max_deg - a) {
                for c in 0..=(max_deg - a - b) {
                    let d = max_deg - a - b - c;
                    let exact = simplex_monomial_integral(vol, [a, b, c, d]);
                    let approx: f64 = qpts
                        .iter()
                        .map(|q| {
                            vol * q.weight
                                * q.bary[0].powi(a as i32)
                                * q.bary[1].powi(b as i32)
                                * q.bary[2].powi(c as i32)
                                * q.bary[3].powi(d as i32)
                        })
                        .sum();

                    assert!(
                        (approx - exact).abs() < 1e-13 * exact.max(1e-6),
                        "quadrature {order:?} failed on monomial [{a},{b},{c},{d}]: approx={approx}, exact={exact}"
                    );
                }
            }
        }
    }
}

#[test]
fn exact_de_rham_complex_hodge_stars_and_hiptmair_xu_ams_identities() {
    let (mesh, complex) = unit_cube_tet_mesh(3);

    // 1. Lowest-order exact de Rham complex: C * G = 0, D * C = 0, K_curl * G = 0, K_div * C = 0.
    let ams1 = build_ams_operator_data(&complex, NedelecOrder::First).unwrap();
    let (k_curl_1, m_edge_1) =
        assemble_nedelec_curl_curl_and_mass(&mesh, &complex, NedelecOrder::First, |_| 1.0, |_| 1.0)
            .unwrap();
    let (k_div, _) =
        assemble_raviart_thomas_div_and_mass(&mesh, &complex, |_| 1.0, |_| 1.0).unwrap();

    let cg = ams1.discrete_curl.matmat(&ams1.discrete_gradient).unwrap();
    let dc = ams1.discrete_div.matmat(&ams1.discrete_curl).unwrap();
    let kg1 = k_curl_1.matmat(&ams1.discrete_gradient).unwrap();
    let kd_c = k_div.matmat(&ams1.discrete_curl).unwrap();

    assert_eq!(cg.max_abs_entry(), 0.0, "C * G must vanish identically");
    assert_eq!(dc.max_abs_entry(), 0.0, "D * C must vanish identically");
    assert!(
        kg1.max_abs_entry() < 1e-12,
        "K_curl_1 * G_1 must vanish to machine precision, got {}",
        kg1.max_abs_entry()
    );
    assert!(
        kd_c.max_abs_entry() < 1e-12,
        "K_div * C (div(curl(E))) must vanish to machine precision, got {}",
        kd_c.max_abs_entry()
    );

    // 2. Second-order exact de Rham gradient: K_curl_2 * G_2 = 0 to machine precision!
    let ams2 = build_ams_operator_data(&complex, NedelecOrder::Second).unwrap();
    let (k_curl_2, _) = assemble_nedelec_curl_curl_and_mass(
        &mesh,
        &complex,
        NedelecOrder::Second,
        |_| 1.0,
        |_| 1.0,
    )
    .unwrap();
    let kg2 = k_curl_2.matmat(&ams2.discrete_gradient).unwrap();

    assert!(
        kg2.max_abs_entry() < 1e-11,
        "K_curl_2 * G_2 must vanish to machine precision, got {}",
        kg2.max_abs_entry()
    );

    // 3. Hiptmair-Xu Pi prolongation exact reproduction of arbitrary constant vector fields!
    let n_verts = complex.vertices().len();
    let e_const = [2.5_f64, -1.75, 4.25];
    let ux = vec![e_const[0]; n_verts];
    let uy = vec![e_const[1]; n_verts];
    let uz = vec![e_const[2]; n_verts];

    let px = ams1.pi_x.matvec(&ux).unwrap();
    let py = ams1.pi_y.matvec(&uy).unwrap();
    let pz = ams1.pi_z.matvec(&uz).unwrap();
    let edge_dofs: Vec<f64> = (0..complex.edges().len())
        .map(|e| px[e] + py[e] + pz[e])
        .collect();

    let (l2_err, curl_err) = nedelec_solution_errors(
        &mesh,
        &complex,
        NedelecOrder::First,
        &edge_dofs,
        TetQuadratureOrder::Order2,
        |_| e_const,
        |_| [0.0, 0.0, 0.0],
    )
    .unwrap();

    assert!(
        l2_err < 1e-13,
        "Hiptmair-Xu Pi must reproduce constant E exactly, L2={l2_err}"
    );
    assert!(
        curl_err < 1e-13,
        "curl of constant field must vanish, curl_err={curl_err}"
    );

    // 4. DEC Hodge stars strictly positive definite and total dual volume == 1.0 m^3!
    let hodge = assemble_dec_hodge_stars(&mesh, &complex).unwrap();
    let total_dual_vol: f64 = hodge.star0_lumped.iter().sum();

    assert!((total_dual_vol - 1.0).abs() < 1e-13);
    assert!(hodge.star0_lumped.iter().all(|&v| v > 0.0));
    assert!(hodge.star1_lumped.iter().all(|&v| v > 0.0));
    assert!(hodge.star2_lumped.iter().all(|&v| v > 0.0));
    assert!(hodge.star3_exact.iter().all(|&v| v > 0.0));
    assert_eq!(hodge.star1_galerkin, m_edge_1);
}

#[test]
fn h1_p1_and_p2_manufactured_solutions_achieve_exact_theoretical_convergence_rates() {
    // Smooth manufactured solution with homogeneous Dirichlet BC on unit cube [0, 1]^3:
    //   u(x, y, z) = sin(pi*x) * sin(pi*y) * sin(pi*z)
    //   -Delta u + u = (3*pi^2 + 1) * u
    let exact_u = |[x, y, z]: [f64; 3]| (PI * x).sin() * (PI * y).sin() * (PI * z).sin();
    let exact_grad = |[x, y, z]: [f64; 3]| {
        [
            PI * (PI * x).cos() * (PI * y).sin() * (PI * z).sin(),
            PI * (PI * x).sin() * (PI * y).cos() * (PI * z).sin(),
            PI * (PI * x).sin() * (PI * y).sin() * (PI * z).cos(),
        ]
    };
    let rhs = |p: [f64; 3], _| (3.0 * PI * PI + 1.0) * exact_u(p);

    // 1. P1: O(h^2) in L2 and O(h^1) in H1 seminorm across n = 5 -> 10.
    let mut p1_errs = Vec::new();

    for n in [5_usize, 10] {
        let (mesh, complex) = unit_cube_tet_mesh(n);
        let (s, m) =
            assemble_h1_stiffness_and_mass(&mesh, &complex, H1Order::First, |_| 1.0, |_| 1.0)
                .unwrap();
        let a = s.add_scaled(1.0, &m, 1.0).unwrap();
        let mut b = assemble_h1_load(
            &mesh,
            &complex,
            H1Order::First,
            TetQuadratureOrder::Order4,
            rhs,
        )
        .unwrap();
        let bnd = h1_boundary_dofs(&complex, H1Order::First);
        let a_bc = a.apply_homogeneous_dirichlet(&mut b, &bnd).unwrap();
        let (sol, rep) = solve_spd_cg(&a_bc, &b, 1e-12, 2_000).unwrap();

        assert!(rep.converged);

        let errs = h1_solution_errors(
            &mesh,
            &complex,
            H1Order::First,
            &sol,
            TetQuadratureOrder::Order4,
            exact_u,
            exact_grad,
        )
        .unwrap();
        p1_errs.push(errs);
    }

    let p1_l2_rate = (p1_errs[0].0 / p1_errs[1].0).log2();
    let p1_h1_rate = (p1_errs[0].1 / p1_errs[1].1).log2();

    assert!(
        p1_l2_rate > 1.85,
        "H^1 P1 L2 convergence rate must be ~2.0, got {p1_l2_rate:.3} ({p1_errs:?})"
    );
    assert!(
        p1_h1_rate > 0.90,
        "H^1 P1 H1 convergence rate must be ~1.0, got {p1_h1_rate:.3} ({p1_errs:?})"
    );

    // 2. P2: O(h^3) in L2 and O(h^2) in H1 seminorm across n = 3 -> 6.
    let mut p2_errs = Vec::new();

    for n in [3_usize, 6] {
        let (mesh, complex) = unit_cube_tet_mesh(n);
        let (s, m) =
            assemble_h1_stiffness_and_mass(&mesh, &complex, H1Order::Second, |_| 1.0, |_| 1.0)
                .unwrap();
        let a = s.add_scaled(1.0, &m, 1.0).unwrap();
        let mut b = assemble_h1_load(
            &mesh,
            &complex,
            H1Order::Second,
            TetQuadratureOrder::Order5,
            rhs,
        )
        .unwrap();
        let bnd = h1_boundary_dofs(&complex, H1Order::Second);
        let a_bc = a.apply_homogeneous_dirichlet(&mut b, &bnd).unwrap();
        let (sol, rep) = solve_spd_cg(&a_bc, &b, 1e-12, 4_000).unwrap();

        assert!(rep.converged);

        let errs = h1_solution_errors(
            &mesh,
            &complex,
            H1Order::Second,
            &sol,
            TetQuadratureOrder::Order5,
            exact_u,
            exact_grad,
        )
        .unwrap();
        p2_errs.push(errs);
    }

    let p2_l2_rate = (p2_errs[0].0 / p2_errs[1].0).log2();
    let p2_h1_rate = (p2_errs[0].1 / p2_errs[1].1).log2();

    assert!(
        p2_l2_rate > 2.70,
        "H^1 P2 L2 convergence rate must be ~3.0, got {p2_l2_rate:.3} ({p2_errs:?})"
    );
    assert!(
        p2_h1_rate > 1.80,
        "H^1 P2 H1 convergence rate must be ~2.0, got {p2_h1_rate:.3} ({p2_errs:?})"
    );
}

#[test]
fn hcurl_nedelec_first_and_second_order_achieve_exact_theoretical_convergence_rates() {
    // Divergence-free manufactured Maxwell field with homogeneous PEC tangential BC (E x n = 0
    // on all 6 faces of [0, 1]^3):
    //   E(x, y, z) = (sin(pi*y)*sin(pi*z), sin(pi*z)*sin(pi*x), sin(pi*x)*sin(pi*y))
    // Since div(E) = 0 identically:
    //   curl(curl(E)) = -Delta E = 2*pi^2 * E
    //   curl(curl(E)) + E = (2*pi^2 + 1) * E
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
    let rhs = |p: [f64; 3], _| {
        let e = exact_e(p);
        let c = 2.0 * PI * PI + 1.0;
        [c * e[0], c * e[1], c * e[2]]
    };

    // 1. 1st-order Nedelec: O(h^1) in L2 and O(h^1) in curl seminorm across n = 3 -> 6.
    let mut n1_errs = Vec::new();

    for n in [3_usize, 6] {
        let (mesh, complex) = unit_cube_tet_mesh(n);
        let (k, m) = assemble_nedelec_curl_curl_and_mass(
            &mesh,
            &complex,
            NedelecOrder::First,
            |_| 1.0,
            |_| 1.0,
        )
        .unwrap();
        let a = k.add_scaled(1.0, &m, 1.0).unwrap();
        let mut b = assemble_nedelec_load(
            &mesh,
            &complex,
            NedelecOrder::First,
            TetQuadratureOrder::Order4,
            rhs,
        )
        .unwrap();
        let bnd = nedelec_boundary_dofs(&complex, NedelecOrder::First);
        let a_bc = a.apply_homogeneous_dirichlet(&mut b, &bnd).unwrap();
        let (sol, rep) = solve_spd_cg(&a_bc, &b, 1e-12, 4_000).unwrap();

        assert!(rep.converged);

        let errs = nedelec_solution_errors(
            &mesh,
            &complex,
            NedelecOrder::First,
            &sol,
            TetQuadratureOrder::Order4,
            exact_e,
            exact_curl_e,
        )
        .unwrap();
        n1_errs.push(errs);
    }

    let n1_l2_rate = (n1_errs[0].0 / n1_errs[1].0).log2();
    let n1_curl_rate = (n1_errs[0].1 / n1_errs[1].1).log2();

    assert!(
        n1_l2_rate > 0.90,
        "Nedelec 1st-order L2 rate must be ~1.0, got {n1_l2_rate:.3} ({n1_errs:?})"
    );
    assert!(
        n1_curl_rate > 0.90,
        "Nedelec 1st-order curl rate must be ~1.0, got {n1_curl_rate:.3} ({n1_errs:?})"
    );

    // 2. 2nd-order Nedelec: O(h^2) in L2 and O(h^2) in curl seminorm across n = 2 -> 4.
    let mut n2_errs = Vec::new();

    for n in [2_usize, 4] {
        let (mesh, complex) = unit_cube_tet_mesh(n);
        let (k, m) = assemble_nedelec_curl_curl_and_mass(
            &mesh,
            &complex,
            NedelecOrder::Second,
            |_| 1.0,
            |_| 1.0,
        )
        .unwrap();
        let a = k.add_scaled(1.0, &m, 1.0).unwrap();
        let mut b = assemble_nedelec_load(
            &mesh,
            &complex,
            NedelecOrder::Second,
            TetQuadratureOrder::Order5,
            rhs,
        )
        .unwrap();
        let bnd = nedelec_boundary_dofs(&complex, NedelecOrder::Second);
        let a_bc = a.apply_homogeneous_dirichlet(&mut b, &bnd).unwrap();
        let (sol, rep) = solve_spd_cg(&a_bc, &b, 1e-12, 8_000).unwrap();

        assert!(rep.converged);

        let errs = nedelec_solution_errors(
            &mesh,
            &complex,
            NedelecOrder::Second,
            &sol,
            TetQuadratureOrder::Order5,
            exact_e,
            exact_curl_e,
        )
        .unwrap();
        n2_errs.push(errs);
    }

    let n2_l2_rate = (n2_errs[0].0 / n2_errs[1].0).log2();
    let n2_curl_rate = (n2_errs[0].1 / n2_errs[1].1).log2();

    assert!(
        n2_l2_rate > 1.85,
        "Nedelec 2nd-order L2 rate must be ~2.0, got {n2_l2_rate:.3} ({n2_errs:?})"
    );
    assert!(
        n2_curl_rate > 1.80,
        "Nedelec 2nd-order curl rate must be ~2.0, got {n2_curl_rate:.3} ({n2_errs:?})"
    );
}

#[test]
fn hdiv_raviart_thomas_manufactured_solution_achieves_exact_theoretical_convergence_rate() {
    // Smooth vector field with homogeneous zero normal flux (u . n = 0 on all 6 faces of [0, 1]^3):
    //   u = (sin(pi*x)*cos(pi*y)*cos(pi*z), cos(pi*x)*sin(pi*y)*cos(pi*z), cos(pi*x)*cos(pi*y)*sin(pi*z))
    //   div(u) = 3*pi * cos(pi*x)*cos(pi*y)*cos(pi*z)
    //   -grad(div(u)) = 3*pi^2 * u
    //   -grad(div(u)) + u = (3*pi^2 + 1) * u
    let exact_u = |[x, y, z]: [f64; 3]| {
        [
            (PI * x).sin() * (PI * y).cos() * (PI * z).cos(),
            (PI * x).cos() * (PI * y).sin() * (PI * z).cos(),
            (PI * x).cos() * (PI * y).cos() * (PI * z).sin(),
        ]
    };
    let exact_div =
        |[x, y, z]: [f64; 3]| 3.0 * PI * (PI * x).cos() * (PI * y).cos() * (PI * z).cos();
    let rhs = |p: [f64; 3], _| {
        let u = exact_u(p);
        let c = 3.0 * PI * PI + 1.0;
        [c * u[0], c * u[1], c * u[2]]
    };

    let mut rt_errs = Vec::new();

    for n in [3_usize, 6] {
        let (mesh, complex) = unit_cube_tet_mesh(n);
        let (k_div, m_face) =
            assemble_raviart_thomas_div_and_mass(&mesh, &complex, |_| 1.0, |_| 1.0).unwrap();
        let a = k_div.add_scaled(1.0, &m_face, 1.0).unwrap();
        let mut b =
            assemble_raviart_thomas_load(&mesh, &complex, TetQuadratureOrder::Order4, rhs).unwrap();
        let bnd = raviart_thomas_boundary_dofs(&complex);
        let a_bc = a.apply_homogeneous_dirichlet(&mut b, &bnd).unwrap();
        let (sol, rep) = solve_spd_cg(&a_bc, &b, 1e-12, 4_000).unwrap();

        assert!(rep.converged);

        let errs = raviart_thomas_solution_errors(
            &mesh,
            &complex,
            &sol,
            TetQuadratureOrder::Order4,
            exact_u,
            exact_div,
        )
        .unwrap();
        rt_errs.push(errs);
    }

    let rt_l2_rate = (rt_errs[0].0 / rt_errs[1].0).log2();
    let rt_div_rate = (rt_errs[0].1 / rt_errs[1].1).log2();

    assert!(
        rt_l2_rate > 0.90,
        "Raviart-Thomas RT_0 L2 rate must be ~1.0, got {rt_l2_rate:.3} ({rt_errs:?})"
    );
    assert!(
        rt_div_rate > 0.90,
        "Raviart-Thomas RT_0 div rate must be ~1.0, got {rt_div_rate:.3} ({rt_errs:?})"
    );
}

#[test]
fn pec_maxwell_cavity_eigenmodes_are_spurious_mode_free_and_satisfy_div_curl_zero() {
    // 3x3x3 unit-cube PEC resonant cavity [0, 1]^3:
    // Exact analytical eigenvalues of curl(curl(E)) = k^2 E with E x n = 0 on boundary:
    //   - Zero-frequency gradient nullspace: dimension == number of interior vertices (2^3 = 8)
    //   - Fundamental physical resonant triplet (1,1,0), (1,0,1), (0,1,1): k^2 = 2 * pi^2 ≈ 19.7392
    //   - Next physical doublet (1,1,1): k^2 = 3 * pi^2 ≈ 29.6088
    let (mesh, complex) = unit_cube_tet_mesh(3);
    let ams = build_ams_operator_data(&complex, NedelecOrder::First).unwrap();
    let (k_full, m_full) =
        assemble_nedelec_curl_curl_and_mass(&mesh, &complex, NedelecOrder::First, |_| 1.0, |_| 1.0)
            .unwrap();

    let bnd_edges = &ams.boundary_edge_dofs;
    let bnd_verts = &ams.boundary_h1_dofs;

    let free_edges: Vec<usize> = (0..complex.edges().len())
        .filter(|e| bnd_edges.binary_search(e).is_err())
        .collect();
    let free_verts: Vec<usize> = (0..complex.vertices().len())
        .filter(|v| bnd_verts.binary_search(v).is_err())
        .collect();

    assert_eq!(
        free_verts.len(),
        8,
        "3x3x3 cube has exactly 2^3 = 8 interior vertices"
    );

    let k_int = k_full.extract_submatrix(&free_edges, &free_edges).unwrap();
    let m_int = m_full.extract_submatrix(&free_edges, &free_edges).unwrap();
    let g_int = ams
        .discrete_gradient
        .extract_submatrix(&free_edges, &free_verts)
        .unwrap();

    let (evals, evecs) = solve_generalized_spd_eigen(&k_int, &m_int, 1e-11).unwrap();

    // 1. Exact nullspace count: first 8 eigenvalues must be ~0 (exact gradient kernel) and the
    //    9th eigenvalue must jump cleanly to the fundamental physical cavity mode (NO spurious
    //    nonzero modes below 2*pi^2!).
    let n_zero = evals.iter().filter(|&&lam| lam.abs() < 1e-8).count();

    assert_eq!(
        n_zero,
        free_verts.len(),
        "gradient nullspace dimension must equal interior vertex count (spurious-mode-free!); lowest 12 evals = {:?}",
        &evals[..12.min(evals.len())]
    );

    let fundamental_exact = 2.0 * PI * PI; // 19.7392088...
    let phys = &evals[n_zero..];

    // All three fundamental degenerate modes (1,1,0), (1,0,1), (0,1,1) cluster tightly near 2*pi^2.
    for (idx, &lam) in phys[..3].iter().enumerate() {
        let rel_err = (lam - fundamental_exact).abs() / fundamental_exact;

        assert!(
            rel_err < 0.08,
            "fundamental cavity mode #{idx} = {lam:.4} drifted from 2*pi^2 ({fundamental_exact:.4}), rel_err={rel_err:.4}"
        );
    }

    // 2. Verify every fundamental physical cavity eigenmode satisfies:
    //    (a) discrete weak divergence-free orthogonality G^T M E = 0 to machine precision, and
    //    (b) exact strong discrete de Rham identity D * (C * E_full) = div(curl(E)) = 0!
    let gt = g_int.transpose();

    for offset in 0..3 {
        let mode = n_zero + offset;
        let e_int: Vec<f64> = evecs.iter().map(|row| row[mode]).collect();
        let me = m_int.matvec(&e_int).unwrap();
        let weak_div = gt.matvec(&me).unwrap();
        let max_weak_div = weak_div.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);

        assert!(
            max_weak_div < 1e-9,
            "physical cavity mode {mode} must be weakly divergence-free (G^T M E = 0), got {max_weak_div}"
        );

        let mut e_full = vec![0.0_f64; complex.edges().len()];

        for (loc, &ge) in free_edges.iter().enumerate() {
            e_full[ge] = e_int[loc];
        }

        let curl_e = ams.discrete_curl.matvec(&e_full).unwrap();
        let div_curl_e = ams.discrete_div.matvec(&curl_e).unwrap();
        let max_div_curl = div_curl_e.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);

        assert!(
            max_div_curl < 1e-12,
            "physical cavity mode {mode} must satisfy div(curl(E)) == 0 to machine precision, got {max_div_curl}"
        );
    }
}

#[test]
fn fem_assembly_zero_alloc_parity_against_reference_order5_quadrature() {
    let (mesh, complex) = unit_cube_tet_mesh(3);

    // Build explicit BTreeMap + orient3d_exact + Order5 quadrature reference matrices to verify
    // < 1e-14 entry-wise parity with the zero-alloc analytical & direct-indexing assemblers.
    let mut edge_map = BTreeMap::new();

    for (idx, &e) in complex.edges().iter().enumerate() {
        edge_map.insert(e, idx);
    }

    let mut face_map = BTreeMap::new();

    for (idx, &f) in complex.faces().iter().enumerate() {
        face_map.insert(f, idx);
    }

    let q5 = tet_quadrature_rule(TetQuadratureOrder::Order5);
    let verts = mesh.vertices();
    let n_verts = complex.vertices().len();
    let n_edges = complex.edges().len();

    let pt = |v: usize| -> [f64; 3] {
        let [x, y, z] = verts[v].coordinates().into_array();
        [x.in_unit(meter), y.in_unit(meter), z.in_unit(meter)]
    };

    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

    let max_diff = |a: &thaum_mesh::SparseCsrMatrix, b: &thaum_mesh::SparseCsrMatrix| {
        a.add_scaled(1.0, b, -1.0).unwrap().max_abs_entry()
    };

    // 1. H1 P1 and P2 parity.
    for order in [H1Order::First, H1Order::Second] {
        let n_dofs = h1_dof_count(&complex, order);
        let n_loc = match order {
            H1Order::First => 4,
            H1Order::Second => 10,
        };
        let mut s_ref = CooBuilder::new(n_dofs, n_dofs);
        let mut m_ref = CooBuilder::new(n_dofs, n_dofs);

        for (cell_index, cell) in mesh.cells().iter().enumerate() {
            let CellVertices::Tetrahedron(tv) = cell.vertices else {
                unreachable!();
            };
            let geom = TetGeometry::from_vertices(
                [pt(tv[0]), pt(tv[1]), pt(tv[2]), pt(tv[3])],
                cell_index,
            )
            .unwrap();

            let mut dofs = tv.to_vec();

            if order == H1Order::Second {
                for [li, lj] in TET_LOCAL_EDGES {
                    let (gi, gj) = (tv[li], tv[lj]);
                    let key = if gi < gj { [gi, gj] } else { [gj, gi] };
                    dofs.push(n_verts + edge_map[&key]);
                }
            }

            let mut ls = vec![0.0; n_loc * n_loc];
            let mut lm = vec![0.0; n_loc * n_loc];

            for qp in q5 {
                let vw = geom.volume * qp.weight;
                let vals = h1_basis_values(order, qp.bary);
                let grads = h1_basis_gradients(&geom, order, qp.bary);

                for i in 0..n_loc {
                    for j in 0..n_loc {
                        ls[i * n_loc + j] += vw * dot(grads[i], grads[j]);
                        lm[i * n_loc + j] += vw * vals[i] * vals[j];
                    }
                }
            }

            s_ref.add_local_matrix(&dofs, &ls);
            m_ref.add_local_matrix(&dofs, &lm);
        }

        let (s_fast, m_fast) =
            assemble_h1_stiffness_and_mass(&mesh, &complex, order, |_| 1.0, |_| 1.0).unwrap();
        let s_ref = s_ref.build().unwrap();
        let m_ref = m_ref.build().unwrap();

        assert!(max_diff(&s_fast, &s_ref) < 1e-14, "H1 {order:?} S parity");
        assert!(max_diff(&m_fast, &m_ref) < 1e-14, "H1 {order:?} M parity");
    }

    // 2. Nedelec First and Second parity.
    for order in [NedelecOrder::First, NedelecOrder::Second] {
        let n_dofs = nedelec_dof_count(&complex, order);
        let n_loc = match order {
            NedelecOrder::First => 6,
            NedelecOrder::Second => 20,
        };
        let mut k_ref = CooBuilder::new(n_dofs, n_dofs);
        let mut m_ref = CooBuilder::new(n_dofs, n_dofs);

        for (cell_index, cell) in mesh.cells().iter().enumerate() {
            let CellVertices::Tetrahedron(tv) = cell.vertices else {
                unreachable!();
            };
            let geom = TetGeometry::from_vertices(
                [pt(tv[0]), pt(tv[1]), pt(tv[2]), pt(tv[3])],
                cell_index,
            )
            .unwrap();

            let mut edge_ids = [0_usize; 6];
            let mut edge_signs = [1.0_f64; 6];

            for (slot, [li, lj]) in TET_LOCAL_EDGES.into_iter().enumerate() {
                let (gi, gj) = (tv[li], tv[lj]);
                let key = if gi < gj { [gi, gj] } else { [gj, gi] };
                edge_ids[slot] = edge_map[&key];
                edge_signs[slot] = if gi < gj { 1.0 } else { -1.0 };
            }

            let mut face_ids = [0_usize; 4];
            let mut face_perms = [[0_usize; 3]; 4];

            for (slot, [la, lb, lc]) in TET_LOCAL_FACES.into_iter().enumerate() {
                let mut local_sorted = [la, lb, lc];
                local_sorted.sort_unstable_by_key(|&l| tv[l]);
                let g_face = [
                    tv[local_sorted[0]],
                    tv[local_sorted[1]],
                    tv[local_sorted[2]],
                ];
                face_ids[slot] = face_map[&g_face];
                face_perms[slot] = local_sorted;
            }

            let dofs: Vec<usize> = match order {
                NedelecOrder::First => edge_ids.to_vec(),
                NedelecOrder::Second => {
                    let mut d = edge_ids.to_vec();

                    for e in edge_ids {
                        d.push(n_edges + e);
                    }

                    for f in face_ids {
                        d.push(2 * n_edges + 2 * f);
                        d.push(2 * n_edges + 2 * f + 1);
                    }

                    d
                }
            };

            let mut lk = vec![0.0; n_loc * n_loc];
            let mut lm = vec![0.0; n_loc * n_loc];

            for qp in q5 {
                let vw = geom.volume * qp.weight;
                let (vals, curls) =
                    nedelec_basis_values_and_curls(&geom, order, edge_signs, face_perms, qp.bary);

                for i in 0..n_loc {
                    for j in 0..n_loc {
                        lk[i * n_loc + j] += vw * dot(curls[i], curls[j]);
                        lm[i * n_loc + j] += vw * dot(vals[i], vals[j]);
                    }
                }
            }

            k_ref.add_local_matrix(&dofs, &lk);
            m_ref.add_local_matrix(&dofs, &lm);
        }

        let (k_fast, m_fast) =
            assemble_nedelec_curl_curl_and_mass(&mesh, &complex, order, |_| 1.0, |_| 1.0).unwrap();
        let k_ref = k_ref.build().unwrap();
        let m_ref = m_ref.build().unwrap();

        assert!(
            max_diff(&k_fast, &k_ref) < 1e-14,
            "Nedelec {order:?} K parity: {}",
            max_diff(&k_fast, &k_ref)
        );
        assert!(
            max_diff(&m_fast, &m_ref) < 1e-14,
            "Nedelec {order:?} M parity: {}",
            max_diff(&m_fast, &m_ref)
        );
    }

    // 3. Raviart-Thomas RT0 parity (including orient3d_exact face signs) and DEC Hodge star parity.
    let n_faces = raviart_thomas_dof_count(&complex);
    let mut k_rt_ref = CooBuilder::new(n_faces, n_faces);
    let mut m_rt_ref = CooBuilder::new(n_faces, n_faces);

    for (cell_index, cell) in mesh.cells().iter().enumerate() {
        let CellVertices::Tetrahedron(tv) = cell.vertices else {
            unreachable!();
        };
        let geom =
            TetGeometry::from_vertices([pt(tv[0]), pt(tv[1]), pt(tv[2]), pt(tv[3])], cell_index)
                .unwrap();

        let mut face_ids = [0_usize; 4];
        let mut face_signs = [1.0_f64; 4];

        for (slot, [la, lb, lc]) in TET_LOCAL_FACES.into_iter().enumerate() {
            let mut local_sorted = [la, lb, lc];
            local_sorted.sort_unstable_by_key(|&l| tv[l]);
            let g_face = [
                tv[local_sorted[0]],
                tv[local_sorted[1]],
                tv[local_sorted[2]],
            ];
            face_ids[slot] = face_map[&g_face];

            let ori = orient3d_exact(pt(g_face[0]), pt(g_face[1]), pt(g_face[2]), pt(tv[slot]));
            face_signs[slot] = if ori < 0.0 { 1.0 } else { -1.0 };
        }

        let mut lk = [0.0; 16];
        let mut lm = [0.0; 16];

        for qp in q5 {
            let vw = geom.volume * qp.weight;
            let (vals, divs) = raviart_thomas_basis_values_and_divs(&geom, face_signs, qp.bary);

            for i in 0..4 {
                for j in 0..4 {
                    lk[i * 4 + j] += vw * divs[i] * divs[j];
                    lm[i * 4 + j] += vw * dot(vals[i], vals[j]);
                }
            }
        }

        k_rt_ref.add_local_matrix(&face_ids, &lk);
        m_rt_ref.add_local_matrix(&face_ids, &lm);
    }

    let (k_rt_fast, m_rt_fast) =
        assemble_raviart_thomas_div_and_mass(&mesh, &complex, |_| 1.0, |_| 1.0).unwrap();
    let k_rt_ref = k_rt_ref.build().unwrap();
    let m_rt_ref = m_rt_ref.build().unwrap();

    let k_rt_diff = max_diff(&k_rt_fast, &k_rt_ref);
    let k_rt_scale = k_rt_ref.max_abs_entry();
    let m_rt_diff = max_diff(&m_rt_fast, &m_rt_ref);

    assert!(
        k_rt_diff <= 1e-14 * k_rt_scale.max(1.0),
        "RT0 K_div parity: abs_diff={k_rt_diff:.3e}, scale={k_rt_scale:.3e}, rel={:.3e}",
        k_rt_diff / k_rt_scale.max(1.0)
    );
    assert!(
        m_rt_diff < 1e-14,
        "RT0 M_face parity: abs_diff={m_rt_diff:.3e}"
    );

    let (_, m_h1_fast) =
        assemble_h1_stiffness_and_mass(&mesh, &complex, H1Order::First, |_| 1.0, |_| 1.0).unwrap();
    let (_, m_ned_fast) =
        assemble_nedelec_curl_curl_and_mass(&mesh, &complex, NedelecOrder::First, |_| 1.0, |_| 1.0)
            .unwrap();
    let hodge = assemble_dec_hodge_stars(&mesh, &complex).unwrap();

    assert!(max_diff(&hodge.star0_galerkin, &m_h1_fast) < 1e-14);
    assert!(max_diff(&hodge.star1_galerkin, &m_ned_fast) < 1e-14);
    assert!(max_diff(&hodge.star2_galerkin, &m_rt_fast) < 1e-14);
}

#[test]
fn ssor_and_ic0_pcg_achieve_3x_to_6x_fewer_iterations_on_3d_h1_and_nedelec() {
    // 1. 3D H^1 P1 Poisson on a 12x12x12 anisotropic 3D layer-stack mesh (1m x 1m x 0.2m, 10,368 tets):
    //    realistic IC/MEMS aspect ratio where Jacobi CG struggles while SSOR and IC(0) excel.
    let grid_h1 = StructuredGrid3D::<CavityFrame>::uniform(
        Point3::origin(),
        (1.0 / 12.0) * meter,
        (1.0 / 12.0) * meter,
        (0.2 / 12.0) * meter,
        12,
        12,
        12,
    )
    .unwrap();
    let mesh_h1 = grid_h1.into_tetrahedral_mesh(RegionId(0));
    let complex_h1 = SimplicialComplex::from_tetrahedral_mesh(&mesh_h1).unwrap();
    let (s, _) =
        assemble_h1_stiffness_and_mass(&mesh_h1, &complex_h1, H1Order::First, |_| 1.0, |_| 0.0)
            .unwrap();
    let mut b_h1 = assemble_h1_load(
        &mesh_h1,
        &complex_h1,
        H1Order::First,
        TetQuadratureOrder::Order2,
        |[x, y, z], _| 1.0 + 3.0 * x - 2.0 * y * y + (5.0 * PI * z).sin(),
    )
    .unwrap();
    let bnd_h1 = h1_boundary_dofs(&complex_h1, H1Order::First);
    let a_h1_bc = s.apply_homogeneous_dirichlet(&mut b_h1, &bnd_h1).unwrap();

    let (u_jac, rep_h1_jac) = solve_spd_cg(&a_h1_bc, &b_h1, 1e-12, 4_000).unwrap();
    let (u_ssor, rep_h1_ssor) = solve_spd_pcg(
        &a_h1_bc,
        &b_h1,
        SpdPreconditioner::Ssor { omega: 1.65 },
        1e-12,
        4_000,
    )
    .unwrap();
    let (u_ic0, rep_h1_ic0) =
        solve_spd_pcg(&a_h1_bc, &b_h1, SpdPreconditioner::Ic0, 1e-12, 4_000).unwrap();

    assert!(rep_h1_jac.converged);
    assert!(rep_h1_ssor.converged);
    assert!(rep_h1_ic0.converged);

    for i in 0..u_jac.len() {
        assert!((u_ssor[i] - u_jac[i]).abs() < 1e-9);
        assert!((u_ic0[i] - u_jac[i]).abs() < 1e-9);
    }

    let h1_ssor_ratio = (rep_h1_jac.iterations as f64) / (rep_h1_ssor.iterations as f64);
    let h1_ic0_ratio = (rep_h1_jac.iterations as f64) / (rep_h1_ic0.iterations as f64);

    // 2. 3D regularized H(curl) Nedelec (1st order) curl(curl(E)) + beta * E = f on a 6x6x6
    //    anisotropic slab (1m x 1m x 0.25m, 1,296 tets) with beta = 1.0 (and also check unit cube).
    let grid_em = StructuredGrid3D::<CavityFrame>::uniform(
        Point3::origin(),
        (1.0 / 6.0) * meter,
        (1.0 / 6.0) * meter,
        (0.25 / 6.0) * meter,
        6,
        6,
        6,
    )
    .unwrap();
    let mesh_em = grid_em.into_tetrahedral_mesh(RegionId(0));
    let complex_em = SimplicialComplex::from_tetrahedral_mesh(&mesh_em).unwrap();
    let (k_em, m_em) = assemble_nedelec_curl_curl_and_mass(
        &mesh_em,
        &complex_em,
        NedelecOrder::First,
        |_| 1.0,
        |_| 1.0,
    )
    .unwrap();
    let a_em = k_em.add_scaled(1.0, &m_em, 1.0).unwrap();
    let mut b_em = assemble_nedelec_load(
        &mesh_em,
        &complex_em,
        NedelecOrder::First,
        TetQuadratureOrder::Order2,
        |[x, y, z], _| {
            [
                1.0 + (PI * y).sin() * (PI * z).sin(),
                -0.5 + (2.0 * PI * z).sin() * (PI * x).sin(),
                0.75 + (PI * x).sin() * (3.0 * PI * y).sin(),
            ]
        },
    )
    .unwrap();
    let bnd_em = nedelec_boundary_dofs(&complex_em, NedelecOrder::First);
    let a_em_bc = a_em
        .apply_homogeneous_dirichlet(&mut b_em, &bnd_em)
        .unwrap();

    let (e_jac, rep_em_jac) = solve_spd_cg(&a_em_bc, &b_em, 1e-12, 6_000).unwrap();
    let (e_ssor, rep_em_ssor) = solve_spd_pcg(
        &a_em_bc,
        &b_em,
        SpdPreconditioner::Ssor { omega: 1.2 },
        1e-12,
        6_000,
    )
    .unwrap();
    let (e_ic0, rep_em_ic0) =
        solve_spd_pcg(&a_em_bc, &b_em, SpdPreconditioner::Ic0, 1e-12, 6_000).unwrap();

    assert!(rep_em_jac.converged);
    assert!(rep_em_ssor.converged);
    assert!(rep_em_ic0.converged);

    for i in 0..e_jac.len() {
        assert!((e_ssor[i] - e_jac[i]).abs() < 1e-8);
        assert!((e_ic0[i] - e_jac[i]).abs() < 1e-8);
    }

    let em_ssor_ratio = (rep_em_jac.iterations as f64) / (rep_em_ssor.iterations as f64);
    let em_ic0_ratio = (rep_em_jac.iterations as f64) / (rep_em_ic0.iterations as f64);

    assert!(
        h1_ssor_ratio >= 3.0,
        "3D H^1 Poisson SSOR-PCG must cut iterations >= 3x vs Jacobi CG: jacobi={}, ssor={} ({h1_ssor_ratio:.2}x)",
        rep_h1_jac.iterations,
        rep_h1_ssor.iterations
    );
    assert!(
        h1_ic0_ratio >= 3.0,
        "3D H^1 Poisson IC(0)-PCG must cut iterations >= 3x vs Jacobi CG: jacobi={}, ic0={} ({h1_ic0_ratio:.2}x)",
        rep_h1_jac.iterations,
        rep_h1_ic0.iterations
    );
    assert!(
        em_ssor_ratio >= 3.0,
        "3D Nedelec SSOR-PCG must cut iterations >= 3x vs Jacobi CG: jacobi={}, ssor={} ({em_ssor_ratio:.2}x)",
        rep_em_jac.iterations,
        rep_em_ssor.iterations
    );
    assert!(
        em_ic0_ratio >= 3.0,
        "3D Nedelec IC(0)-PCG must cut iterations >= 3x vs Jacobi CG: jacobi={}, ic0={} ({em_ic0_ratio:.2}x)",
        rep_em_jac.iterations,
        rep_em_ic0.iterations
    );
}

#[test]
fn lobpcg_and_dense_generalized_eigen_match_on_maxwell_cavity_and_3d_laplacian() {
    // 1. 3x3x3 PEC Maxwell resonant cavity: 8 zero gradient modes + 3 fundamental modes near 2*pi^2.
    let (mesh, complex) = unit_cube_tet_mesh(3);
    let ams = build_ams_operator_data(&complex, NedelecOrder::First).unwrap();
    let (k_full, m_full) =
        assemble_nedelec_curl_curl_and_mass(&mesh, &complex, NedelecOrder::First, |_| 1.0, |_| 1.0)
            .unwrap();

    let free_edges: Vec<usize> = (0..complex.edges().len())
        .filter(|e| ams.boundary_edge_dofs.binary_search(e).is_err())
        .collect();
    let k_int = k_full.extract_submatrix(&free_edges, &free_edges).unwrap();
    let m_int = m_full.extract_submatrix(&free_edges, &free_edges).unwrap();

    let (dense_evals, dense_vecs) = solve_generalized_spd_eigen(&k_int, &m_int, 1e-12).unwrap();
    let num_modes = 12;

    // Verify dense Householder-QL residual < 1e-11 and B-orthonormality on lowest 12 modes.
    for mode in 0..num_modes {
        let x_m: Vec<f64> = dense_vecs.iter().map(|row| row[mode]).collect();
        let ax = k_int.matvec(&x_m).unwrap();
        let bx = m_int.matvec(&x_m).unwrap();
        let res_norm = ax
            .iter()
            .zip(bx.iter())
            .map(|(&a, &b)| {
                let d = a - dense_evals[mode] * b;
                d * d
            })
            .sum::<f64>()
            .sqrt();

        assert!(
            res_norm < 1e-11,
            "dense generalized eigen residual for Maxwell mode {mode} = {res_norm}"
        );
    }

    // Verify sparse preconditioned LOBPCG matches dense solver to machine accuracy.
    for prec in [
        Some(SpdPreconditioner::Ic0),
        Some(SpdPreconditioner::Ssor { omega: 1.2 }),
    ] {
        let mut opts = LobpcgOptions::new(num_modes);
        opts.tol = 1e-13;
        opts.max_iters = 500;
        opts.preconditioner = prec;
        opts.extra_block_size = 4;

        let (lob_evals, lob_vecs, report) =
            solve_generalized_spd_lobpcg(&k_int, &m_int, &opts).unwrap();

        assert!(
            report.converged,
            "Maxwell LOBPCG did not converge with prec={prec:?}: iters={}, max_rel={}",
            report.iterations, report.max_relative_residual
        );

        let cols: Vec<Vec<f64>> = (0..num_modes)
            .map(|m| lob_vecs.iter().map(|row| row[m]).collect())
            .collect();

        for mode in 0..num_modes {
            assert!(
                (lob_evals[mode] - dense_evals[mode]).abs()
                    < 1e-10 * dense_evals[mode].abs().max(1.0),
                "Maxwell mode {mode} mismatch (prec={prec:?}): lobpcg={}, dense={}",
                lob_evals[mode],
                dense_evals[mode]
            );

            let ax = k_int.matvec(&cols[mode]).unwrap();
            let bx = m_int.matvec(&cols[mode]).unwrap();
            let res_norm = ax
                .iter()
                .zip(bx.iter())
                .map(|(&a, &b)| {
                    let d = a - lob_evals[mode] * b;
                    d * d
                })
                .sum::<f64>()
                .sqrt();

            assert!(
                res_norm < 1e-11,
                "Maxwell LOBPCG residual for mode {mode} = {res_norm} (prec={prec:?})"
            );

            for (other, col_other) in cols.iter().enumerate() {
                let ip: f64 = col_other.iter().zip(bx.iter()).map(|(&u, &v)| u * v).sum();
                let expected = if mode == other { 1.0 } else { 0.0 };
                assert!(
                    (ip - expected).abs() < 1e-11,
                    "Maxwell LOBPCG B-orthogonality error ({mode}, {other}) = {}",
                    (ip - expected).abs()
                );
            }
        }
    }

    // 2. 3D H^1 P1 Dirichlet Laplacian on 6x6x6 unit cube (125 interior DOFs): lowest 5 modes.
    let (mesh_l, complex_l) = unit_cube_tet_mesh(6);
    let (s_l, m_l) =
        assemble_h1_stiffness_and_mass(&mesh_l, &complex_l, H1Order::First, |_| 1.0, |_| 1.0)
            .unwrap();
    let bnd_l = h1_boundary_dofs(&complex_l, H1Order::First);
    let free_l: Vec<usize> = (0..complex_l.vertices().len())
        .filter(|v| bnd_l.binary_search(v).is_err())
        .collect();
    let s_int = s_l.extract_submatrix(&free_l, &free_l).unwrap();
    let m_int_l = m_l.extract_submatrix(&free_l, &free_l).unwrap();

    let (dense_l, _) = solve_generalized_spd_eigen(&s_int, &m_int_l, 1e-12).unwrap();
    let mut lap_opts = LobpcgOptions::new(5);
    lap_opts.tol = 1e-13;
    lap_opts.max_iters = 300;
    lap_opts.preconditioner = Some(SpdPreconditioner::Ic0);
    lap_opts.extra_block_size = 3;

    let (lob_l, lob_l_vecs, lap_rep) =
        solve_generalized_spd_lobpcg(&s_int, &m_int_l, &lap_opts).unwrap();

    assert!(lap_rep.converged);

    // Exact lowest 3D Dirichlet Laplacian mode is 3*pi^2 ≈ 29.6088 (P1 on 6x6x6 overestimates by ~10%).
    let exact_3d_lap = 3.0 * PI * PI;
    assert!((lob_l[0] - exact_3d_lap).abs() / exact_3d_lap < 0.12);

    for mode in 0..5 {
        assert!((lob_l[mode] - dense_l[mode]).abs() / dense_l[mode] < 1e-11);

        let x_m: Vec<f64> = lob_l_vecs.iter().map(|row| row[mode]).collect();
        let ax = s_int.matvec(&x_m).unwrap();
        let bx = m_int_l.matvec(&x_m).unwrap();
        let res_norm = ax
            .iter()
            .zip(bx.iter())
            .map(|(&a, &b)| {
                let d = a - lob_l[mode] * b;
                d * d
            })
            .sum::<f64>()
            .sqrt();
        assert!(res_norm < 1e-11);
    }
}
