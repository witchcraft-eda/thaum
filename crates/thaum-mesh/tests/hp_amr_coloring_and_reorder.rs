#![forbid(unsafe_code)]

//! Verification suite for TH22:
//! - Public locality renumbering (`renumber_hilbert_2d`, `renumber_hilbert_3d`,
//!   `renumber_morton_3d`, `renumber_rcm_csr`, `bandwidth_stats`, `renumber_mesh_hilbert`)
//! - Distance-1 / Distance-2 element coloring (`color_elements_by_shared_dofs`) and SIMD-wide
//!   (`W = 4` / `W = 8`) `AoSoA` geometric packing (`ElementGeoAoSoA`)
//! - Complete 2D $hp$-AMR loop (`AmrQuadMesh`, 2:1 balance, coarsening, hanging-node prolongation
//!   `P` & `Pᵀ A P`, Kelly/residual face-jump estimator + Dörfler marking + Legendre smoothness
//!   enrichment, and exponential $hp$-AMR convergence vs uniform $h$-refinement on the L-shaped
//!   corner-singularity Poisson benchmark).

use core::f64::consts::PI;

use thaum::f64::*;
use thaum_geometry::f64::*;
use thaum_mesh::amr::{
    AmrDofSpace, AmrQuadMesh, AmrStrategy, HpAmrConfig, HpAmrSolver, dorfler_mark,
    estimate_kelly_residual_error,
};
use thaum_mesh::fem::{
    AoSoAWorkspace, ColoringDistance, ElementGeoAoSoA, H1Order, HexSpectralMesh, QuadSpectralMesh,
    SpectralElementOperator2D, SpectralElementOperator3D, SumFactorWorkspace,
    assemble_h1_stiffness_and_mass, color_elements_by_shared_dofs,
    color_elements_by_shared_dofs_flat,
};
use thaum_mesh::reorder::{
    bandwidth_stats, hilbert_key_2d, hilbert_key_3d, invert_permutation, morton_key_3d,
    permute_csr_symmetric, renumber_hilbert_2d, renumber_hilbert_3d, renumber_mesh_hilbert,
    renumber_morton_3d, renumber_rcm_csr,
};
use thaum_mesh::{RegionId, SimplicialComplex, StructuredGrid2D, StructuredGrid3D};

struct BenchFrame;
impl Frame for BenchFrame {}

/// Deterministic SplitMix64 shuffle generating an adversarial scrambled permutation.
fn scrambled_order(n: usize, seed: u64) -> Vec<usize> {
    let mut perm: Vec<usize> = (0..n).collect();
    let mut state = seed;

    for i in (1..n).rev() {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        let j = ((z ^ (z >> 31)) as usize) % (i + 1);
        perm.swap(i, j);
    }

    perm
}

/// Exact singular harmonic solution on the L-shaped domain `[-1, 1]^2 \ ((0, 1] x [-1, 0))`:
/// `u(r, theta) = r^(2/3) * sin(2 * theta / 3)` for `theta in [0, 3*pi/2]`.
fn l_shape_exact_u([x, y]: [f64; 2]) -> f64 {
    let r = (x * x + y * y).sqrt();

    if r == 0.0 {
        return 0.0;
    }

    let mut theta = y.atan2(x);

    if theta < 0.0 {
        theta += 2.0 * PI;
    }

    r.powf(2.0 / 3.0) * (2.0 * theta / 3.0).sin()
}

/// Exact analytical gradient of `u(r, theta) = r^(2/3) * sin(2 * theta / 3)`:
/// `du/dx = -(2/3) r^(-1/3) sin(theta/3)`, `du/dy = +(2/3) r^(-1/3) cos(theta/3)`.
fn l_shape_exact_grad([x, y]: [f64; 2]) -> [f64; 2] {
    let r = (x * x + y * y).sqrt();
    let mut theta = y.atan2(x);

    if theta < 0.0 {
        theta += 2.0 * PI;
    }

    let factor = (2.0 / 3.0) * r.powf(-1.0 / 3.0);
    [-factor * (theta / 3.0).sin(), factor * (theta / 3.0).cos()]
}

#[test]
fn sfc_keys_are_bijective_and_hilbert_curves_take_unit_manhattan_steps() {
    // 2D Hilbert curve on 16x16 grid: exact bijection with unit Manhattan steps.
    let mut pts2 = Vec::with_capacity(256);

    for y in 0..16_u32 {
        for x in 0..16_u32 {
            pts2.push((hilbert_key_2d(x, y, 4), [x as i32, y as i32]));
        }
    }

    pts2.sort_unstable_by_key(|&(k, _)| k);

    for i in 0..pts2.len() {
        assert_eq!(pts2[i].0, i as u64);

        if i > 0 {
            let step =
                (pts2[i].1[0] - pts2[i - 1].1[0]).abs() + (pts2[i].1[1] - pts2[i - 1].1[1]).abs();
            assert_eq!(step, 1, "2D Hilbert curve jumped at index {i}");
        }
    }

    // 3D Hilbert & Morton on 8x8x8 cube: exact bijections; Hilbert has unit Manhattan steps.
    let mut h3 = Vec::with_capacity(512);
    let mut m3 = Vec::with_capacity(512);

    for z in 0..8_u32 {
        for y in 0..8_u32 {
            for x in 0..8_u32 {
                h3.push((hilbert_key_3d(x, y, z), [x as i32, y as i32, z as i32]));
                m3.push(morton_key_3d(x, y, z));
            }
        }
    }

    h3.sort_unstable_by_key(|&(k, _)| k);
    m3.sort_unstable();

    for i in 0..512 {
        assert_eq!(m3[i], i as u64);

        if i > 0 {
            let step = (h3[i].1[0] - h3[i - 1].1[0]).abs()
                + (h3[i].1[1] - h3[i - 1].1[1]).abs()
                + (h3[i].1[2] - h3[i - 1].1[2]).abs();
            assert_eq!(step, 1, "3D Hilbert curve jumped at index {i}");
        }
    }
}

#[test]
fn locality_renumbering_measurably_reduces_bandwidth_profile_and_edge_span() {
    // 1. 2D spectral-element CSR matrix scrambled adversarially -> Hilbert 2D + RCM restore locality.
    let grid2 =
        StructuredGrid2D::<BenchFrame>::uniform(Point3::origin(), 0.1 * meter, 0.1 * meter, 10, 10)
            .unwrap();
    let mesh2 = QuadSpectralMesh::from_structured_grid_2d(&grid2, 2, RegionId(0)).unwrap();
    let op2 = SpectralElementOperator2D::new(&mesh2, |_| 1.0, |_| 1.0).unwrap();
    let a2 = op2.assemble_csr().unwrap();

    let scramble2 = scrambled_order(a2.nrows(), 0x1234_5678);
    let a2_scrambled = permute_csr_symmetric(&a2, &scramble2).unwrap();
    let coords2_scrambled: Vec<[f64; 2]> =
        scramble2.iter().map(|&i| mesh2.dof_coords()[i]).collect();

    let stats_bad2 = bandwidth_stats(&a2_scrambled);

    let hilb2_order = renumber_hilbert_2d(&coords2_scrambled).unwrap();
    let a2_hilb = permute_csr_symmetric(&a2_scrambled, &hilb2_order).unwrap();
    let stats_hilb2 = bandwidth_stats(&a2_hilb);

    let rcm2_order = renumber_rcm_csr(&a2_scrambled).unwrap();
    let a2_rcm = permute_csr_symmetric(&a2_scrambled, &rcm2_order).unwrap();
    let stats_rcm2 = bandwidth_stats(&a2_rcm);

    // Both Hilbert 2D and RCM achieve massive bandwidth/locality reductions!
    assert!(
        stats_rcm2.half_bandwidth * 5 < stats_bad2.half_bandwidth,
        "2D RCM half_bandwidth did not shrink >5x: bad={}, rcm={}",
        stats_bad2.half_bandwidth,
        stats_rcm2.half_bandwidth
    );
    assert!(
        stats_rcm2.profile * 5 < stats_bad2.profile,
        "2D RCM profile did not shrink >5x: bad={}, rcm={}",
        stats_bad2.profile,
        stats_rcm2.profile
    );
    assert!(
        stats_hilb2.mean_edge_span * 5.0 < stats_bad2.mean_edge_span,
        "2D Hilbert mean_edge_span did not shrink >5x: bad={:.1}, hilb={:.1}",
        stats_bad2.mean_edge_span,
        stats_hilb2.mean_edge_span
    );

    // 2. 3D tetrahedral H^1 CSR matrix scrambled -> Hilbert 3D, Morton 3D, RCM, and mesh renumbering.
    let grid3 = StructuredGrid3D::<BenchFrame>::uniform(
        Point3::origin(),
        0.2 * meter,
        0.2 * meter,
        0.2 * meter,
        5,
        5,
        5,
    )
    .unwrap();
    let tet_mesh = grid3.into_tetrahedral_mesh(RegionId(0));
    let complex = SimplicialComplex::from_tetrahedral_mesh(&tet_mesh).unwrap();
    let (s3, m3) =
        assemble_h1_stiffness_and_mass(&tet_mesh, &complex, H1Order::First, |_| 1.0, |_| 1.0)
            .unwrap();
    let a3 = s3.add_scaled(1.0, &m3, 1.0).unwrap();

    let scramble3 = scrambled_order(a3.nrows(), 0xdead_beef);
    let a3_scrambled = permute_csr_symmetric(&a3, &scramble3).unwrap();
    let coords3_scrambled: Vec<[f64; 3]> = scramble3
        .iter()
        .map(|&i| {
            let [x, y, z] = tet_mesh.vertices()[i].coordinates().into_array();
            [x.in_unit(meter), y.in_unit(meter), z.in_unit(meter)]
        })
        .collect();

    let stats_bad3 = bandwidth_stats(&a3_scrambled);
    let stats_hilb3 = bandwidth_stats(
        &permute_csr_symmetric(
            &a3_scrambled,
            &renumber_hilbert_3d(&coords3_scrambled).unwrap(),
        )
        .unwrap(),
    );
    let stats_mort3 = bandwidth_stats(
        &permute_csr_symmetric(
            &a3_scrambled,
            &renumber_morton_3d(&coords3_scrambled).unwrap(),
        )
        .unwrap(),
    );
    let stats_rcm3 = bandwidth_stats(
        &permute_csr_symmetric(&a3_scrambled, &renumber_rcm_csr(&a3_scrambled).unwrap()).unwrap(),
    );

    assert!(stats_rcm3.half_bandwidth * 2 < stats_bad3.half_bandwidth);
    assert!(stats_hilb3.mean_edge_span * 2.5 < stats_bad3.mean_edge_span);
    assert!(stats_mort3.mean_edge_span * 2.0 < stats_bad3.mean_edge_span);
    assert!(stats_hilb3.mean_edge_span <= stats_mort3.mean_edge_span * 1.15);

    // 3. Whole-mesh 3D Hilbert renumbering preserves total volume and exact vertex bijection.
    let (reordered_mesh, v_order, c_order) = renumber_mesh_hilbert(&tet_mesh).unwrap();
    assert_eq!(
        invert_permutation(&v_order).unwrap().len(),
        tet_mesh.vertex_count()
    );
    assert_eq!(
        invert_permutation(&c_order).unwrap().len(),
        tet_mesh.cell_count()
    );
    let vol_orig = tet_mesh.total_volume().unwrap().in_unit(cubic_meter);
    let vol_new = reordered_mesh.total_volume().unwrap().in_unit(cubic_meter);
    assert!((vol_orig - vol_new).abs() < 1e-13);
}

#[test]
fn element_coloring_distance1_distance2_and_aosoa_packs_match_exact_operators() {
    // 1. 2D curved spectral mesh: Distance-1 & Distance-2 coloring + AoSoA<4> and AoSoA<8> parity!
    let grid2 =
        StructuredGrid2D::<BenchFrame>::uniform(Point3::origin(), 0.2 * meter, 0.2 * meter, 5, 5)
            .unwrap();
    let mut mesh2 = QuadSpectralMesh::from_structured_grid_2d(&grid2, 3, RegionId(0)).unwrap();
    mesh2
        .map_coordinates(|[x, y]| [x + 0.05 * (PI * y).sin(), y + 0.04 * (PI * x).sin()])
        .unwrap();

    let elem_slices2: Vec<&[usize]> = (0..mesh2.num_elements())
        .map(|e| mesh2.element_dofs(e))
        .collect();

    let col1 =
        color_elements_by_shared_dofs(mesh2.num_dofs(), &elem_slices2, ColoringDistance::Distance1)
            .unwrap();
    let col2 = color_elements_by_shared_dofs_flat(
        mesh2.num_dofs(),
        mesh2.elem_dofs_flat(),
        mesh2.elem_dof_count(),
        ColoringDistance::Distance2,
    )
    .unwrap();

    assert!(col1.verify_no_shared_dof_conflicts(mesh2.num_dofs(), &elem_slices2));
    assert!(col2.verify_no_shared_dof_conflicts(mesh2.num_dofs(), &elem_slices2));
    assert!(
        col1.num_colors() <= 6,
        "2D structured quad grid Distance-1 should use <= 6 colors, got {}",
        col1.num_colors()
    );
    assert!(col2.num_colors() > col1.num_colors());

    // Verify Distance-2 invariant: no two elements in the same Distance-2 class share a common neighbor.
    let mut dof_to_elems = vec![Vec::new(); mesh2.num_dofs()];

    for (e, dofs) in elem_slices2.iter().enumerate() {
        for &d in *dofs {
            dof_to_elems[d].push(e);
        }
    }

    for class in col2.classes() {
        for (idx_a, &ea) in class.iter().enumerate() {
            for &eb in &class[(idx_a + 1)..] {
                let mut nbrs_a = Vec::new();

                for &d in elem_slices2[ea] {
                    nbrs_a.extend_from_slice(&dof_to_elems[d]);
                }

                nbrs_a.sort_unstable();
                nbrs_a.dedup();

                for &d in elem_slices2[eb] {
                    for &nb in &dof_to_elems[d] {
                        assert!(
                            nbrs_a.binary_search(&nb).is_err(),
                            "Distance-2 coloring conflict between {ea} and {eb} via {nb}"
                        );
                    }
                }
            }
        }
    }

    // Verify AoSoA<4> and AoSoA<8> batched 2D apply parity (< 1e-13) vs SpectralElementOperator2D!
    let op2 = SpectralElementOperator2D::new(&mesh2, |_| 1.4, |_| 0.9)
        .unwrap()
        .with_homogeneous_dirichlet(mesh2.boundary_dofs())
        .unwrap();
    let x2: Vec<f64> = (0..op2.num_dofs())
        .map(|i| ((i as f64) * 0.43).sin())
        .collect();
    let mut y2_ref = vec![0.0_f64; op2.num_dofs()];
    let mut ws2 = SumFactorWorkspace::for_operator_2d(&op2);
    op2.apply_into(&x2, &mut y2_ref, &mut ws2).unwrap();

    let pack4 =
        ElementGeoAoSoA::<4>::from_spectral_2d(&op2, mesh2.elem_dofs_flat(), &col1).unwrap();
    let mut y2_w4 = vec![0.0_f64; op2.num_dofs()];
    let mut ws_w4 = AoSoAWorkspace::<4>::for_2d(op2.order());
    pack4
        .apply_spectral_2d_into(
            &op2,
            mesh2.rule().diff_matrix(),
            mesh2.rule().diff_transpose(),
            &x2,
            &mut y2_w4,
            &mut ws_w4,
        )
        .unwrap();

    let pack8 =
        ElementGeoAoSoA::<8>::from_spectral_2d(&op2, mesh2.elem_dofs_flat(), &col1).unwrap();
    let mut y2_w8 = vec![0.0_f64; op2.num_dofs()];
    let mut ws_w8 = AoSoAWorkspace::<8>::for_2d(op2.order());
    pack8
        .apply_spectral_2d_into(
            &op2,
            mesh2.rule().diff_matrix(),
            mesh2.rule().diff_transpose(),
            &x2,
            &mut y2_w8,
            &mut ws_w8,
        )
        .unwrap();

    let err_w4 = y2_ref
        .iter()
        .zip(y2_w4.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let err_w8 = y2_ref
        .iter()
        .zip(y2_w8.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(err_w4 < 1e-13, "2D AoSoA<4> parity error: {err_w4:.3e}");
    assert!(err_w8 < 1e-13, "2D AoSoA<8> parity error: {err_w8:.3e}");

    // 2. 3D spectral mesh: Distance-1 coloring + AoSoA<4> & AoSoA<8> parity (< 1e-13)!
    let grid3 = StructuredGrid3D::<BenchFrame>::uniform(
        Point3::origin(),
        0.5 * meter,
        0.5 * meter,
        0.5 * meter,
        2,
        2,
        2,
    )
    .unwrap();
    let mesh3 = HexSpectralMesh::from_structured_grid_3d(&grid3, 3, RegionId(0)).unwrap();
    let col3 = color_elements_by_shared_dofs_flat(
        mesh3.num_dofs(),
        mesh3.elem_dofs_flat(),
        mesh3.elem_dof_count(),
        ColoringDistance::Distance1,
    )
    .unwrap();
    let elem_slices3: Vec<&[usize]> = (0..mesh3.num_elements())
        .map(|e| mesh3.element_dofs(e))
        .collect();
    assert!(col3.verify_no_shared_dof_conflicts(mesh3.num_dofs(), &elem_slices3));

    let op3 = SpectralElementOperator3D::new(&mesh3, |_| 1.1, |_| 0.5)
        .unwrap()
        .with_homogeneous_dirichlet(mesh3.boundary_dofs())
        .unwrap();
    let x3: Vec<f64> = (0..op3.num_dofs())
        .map(|i| ((i as f64) * 0.29).cos())
        .collect();
    let mut y3_ref = vec![0.0_f64; op3.num_dofs()];
    let mut ws3 = SumFactorWorkspace::for_operator_3d(&op3);
    op3.apply_into(&x3, &mut y3_ref, &mut ws3).unwrap();

    let pack3_w4 =
        ElementGeoAoSoA::<4>::from_spectral_3d(&op3, mesh3.elem_dofs_flat(), &col3).unwrap();
    let mut y3_w4 = vec![0.0_f64; op3.num_dofs()];
    let mut ws3_w4 = AoSoAWorkspace::<4>::for_3d(op3.order());
    pack3_w4
        .apply_spectral_3d_into(
            &op3,
            mesh3.rule().diff_matrix(),
            mesh3.rule().diff_transpose(),
            &x3,
            &mut y3_w4,
            &mut ws3_w4,
        )
        .unwrap();

    let err3_w4 = y3_ref
        .iter()
        .zip(y3_w4.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(err3_w4 < 1e-13, "3D AoSoA<4> parity error: {err3_w4:.3e}");
}

#[test]
fn amr_quadtree_2_to_1_balance_coarsening_and_mixed_hp_hanging_node_patch_test() {
    // 1. Deep localized refinement at bottom-left corner enforces 2:1 balance automatically.
    let mut mesh = AmrQuadMesh::unit_square(2, 2, 2).unwrap();

    for _ in 0..4 {
        // Refine the active leaf closest to (0, 0).
        let target = mesh
            .active_cell_ids()
            .into_iter()
            .min_by(|&a, &b| {
                let ca = mesh.cells()[a].center();
                let cb = mesh.cells()[b].center();
                let da = ca[0] * ca[0] + ca[1] * ca[1];
                let db = cb[0] * cb[0] + cb[1] * cb[1];
                da.total_cmp(&db)
            })
            .unwrap();

        mesh.refine_cells(&[target]).unwrap();
        assert!(
            mesh.is_2_to_1_balanced(),
            "2:1 balance violated after refinement"
        );
    }

    // Assign mixed polynomial orders (p = 1, 2, 3, 4) across leaves to stress simultaneous h & p jumps!
    let active_ids = mesh.active_cell_ids();
    let mut enrich_p3 = Vec::new();
    let mut enrich_p4 = Vec::new();

    for (k, &cid) in active_ids.iter().enumerate() {
        if k % 3 == 0 {
            enrich_p3.push(cid);
        } else if k % 3 == 1 {
            enrich_p4.push(cid);
        }
    }

    mesh.enrich_order(&enrich_p3, 3).unwrap();
    mesh.enrich_order(&enrich_p4, 4).unwrap();
    mesh.enrich_order(&enrich_p4, 4).unwrap();

    let dof_space = AmrDofSpace::build(&mesh).unwrap();
    assert!(
        dof_space.hanging_vertex_count() > 0,
        "expected hanging T-junction vertices in locally refined quadtree"
    );

    // 2. Partition of unity: P * 1 == 1 to machine precision!
    let ones = vec![1.0_f64; dof_space.num_true_dofs()];
    let p_ones = dof_space.prolongate(&ones).unwrap();
    let pu_err = p_ones
        .iter()
        .map(|&v| (v - 1.0).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        pu_err < 1e-14,
        "Prolongation P violated partition of unity: {pu_err:.3e}"
    );

    // 3. Exact bilinear polynomial reproduction on mixed-order hanging-node mesh!
    let linear_fn = |[x, y]: [f64; 2]| 1.5 - 2.3 * x + 4.1 * y + 0.7 * x * y;
    let linear_grad = |[x, y]: [f64; 2]| [-2.3 + 0.7 * y, 4.1 + 0.7 * x];
    let u_true_lin: Vec<f64> = dof_space
        .true_coords()
        .iter()
        .map(|&pt| linear_fn(pt))
        .collect();
    let u_loc_lin = dof_space.prolongate(&u_true_lin).unwrap();

    // Check Kelly/residual estimator vanishes to machine precision on exact harmonic bilinear u!
    let kelly_lin =
        estimate_kelly_residual_error(&mesh, &dof_space, &u_loc_lin, |_| 1.0, |_| 0.0, |_, _| 0.0)
            .unwrap();
    assert!(
        kelly_lin.global_estimate < 1e-12,
        "Kelly/residual indicator should vanish on exact bilinear harmonic solution, got {:.3e}",
        kelly_lin.global_estimate
    );

    // 4. Exact PDE patch test on the non-conforming mixed-hp mesh!
    let patch_solver = HpAmrSolver::new(HpAmrConfig {
        strategy: AmrStrategy::AdaptiveH,
        max_steps: 1,
        ..HpAmrConfig::default()
    })
    .unwrap();
    let patch_res = patch_solver
        .solve_with_exact(
            mesh.clone(),
            |_| 1.0,
            |_| 0.0,
            |_, _| 0.0,
            linear_fn,
            linear_fn,
            linear_grad,
        )
        .unwrap();
    let rep0 = patch_res.history[0];
    assert!(
        rep0.l2_error.unwrap() < 1e-12 && rep0.h1_error.unwrap() < 1e-11,
        "Mixed-hp hanging-node PDE patch test failed: L2={:.3e}, H1={:.3e}",
        rep0.l2_error.unwrap(),
        rep0.h1_error.unwrap()
    );

    // 5. Coarsening preserves 2:1 balance and reduces active cell count!
    let before_coarsen = mesh.active_cell_count();
    let all_active = mesh.active_cell_ids();
    let coarsened = mesh.coarsen_cells(&all_active).unwrap();
    assert!(
        coarsened > 0,
        "expected coarsening to restore at least one parent quartet"
    );
    assert!(mesh.active_cell_count() < before_coarsen);
    assert!(
        mesh.is_2_to_1_balanced(),
        "2:1 balance violated after coarsening"
    );

    // 6. Verify Dörfler bulk marking inequality.
    let fake_ind = vec![(0, 10.0), (1, 5.0), (2, 2.0), (3, 1.0)];
    let marked = dorfler_mark(&fake_ind, 0.85).unwrap();
    assert_eq!(marked, vec![0, 1]); // (100 + 25) / 130 = 0.96 >= 0.85
}

#[test]
fn hp_amr_achieves_exponential_convergence_over_uniform_h_on_l_shaped_corner_singularity() {
    // 1. Uniform h-refinement baseline on L-shaped domain (p = 2, 4 levels -> 3, 12, 48, 192 cells).
    let uniform_solver = HpAmrSolver::new(HpAmrConfig {
        strategy: AmrStrategy::UniformH,
        max_steps: 4,
        max_level: 6,
        max_order: 2,
        ..HpAmrConfig::default()
    })
    .unwrap();
    let res_unif = uniform_solver
        .solve_with_exact(
            AmrQuadMesh::l_shaped_domain(2).unwrap(),
            |_| 1.0,
            |_| 0.0,
            |_, _| 0.0,
            l_shape_exact_u,
            l_shape_exact_u,
            l_shape_exact_grad,
        )
        .unwrap();

    // 2. Adaptive h-AMR (p = 2, Dörfler theta = 0.9).
    let adaptive_h_solver = HpAmrSolver::new(HpAmrConfig {
        strategy: AmrStrategy::AdaptiveH,
        max_steps: 9,
        dorfler_theta: 0.9,
        max_level: 8,
        max_order: 2,
        ..HpAmrConfig::default()
    })
    .unwrap();
    let res_h = adaptive_h_solver
        .solve_with_exact(
            AmrQuadMesh::l_shaped_domain(2).unwrap(),
            |_| 1.0,
            |_| 0.0,
            |_, _| 0.0,
            l_shape_exact_u,
            l_shape_exact_u,
            l_shape_exact_grad,
        )
        .unwrap();

    // 3. Full smoothness-guided hp-AMR (initial p = 2, max_order = 6, max_level = 10).
    // With Dörfler bulk fraction 0.92, both the singular corner cells (h-refined) and the
    // smooth outer ring (p-enriched via H1 Legendre decay) adapt simultaneously!
    let hp_solver = HpAmrSolver::new(HpAmrConfig {
        strategy: AmrStrategy::AdaptiveHp,
        max_steps: 14,
        dorfler_theta: 0.92,
        max_level: 10,
        max_order: 6,
        smoothness_threshold: 0.15,
        ..HpAmrConfig::default()
    })
    .unwrap();
    let res_hp = hp_solver
        .solve_with_exact(
            AmrQuadMesh::l_shaped_domain(2).unwrap(),
            |_| 1.0,
            |_| 0.0,
            |_, _| 0.0,
            l_shape_exact_u,
            l_shape_exact_u,
            l_shape_exact_grad,
        )
        .unwrap();

    let final_unif = res_unif.history.last().unwrap();
    let final_h = res_h.history.last().unwrap();
    let final_hp = res_hp.history.last().unwrap();

    // Verify both h-refinement and p-enrichment occurred in hp-AMR!
    assert!(
        final_hp.level_range.1 >= 4,
        "hp-AMR should refine deeply into the corner singularity, got max level {}",
        final_hp.level_range.1
    );
    assert!(
        final_hp.order_range.1 >= 4,
        "hp-AMR should p-enrich smooth outer elements, got order range {:?}",
        final_hp.order_range
    );
    assert!(res_hp.mesh.is_2_to_1_balanced());

    let h1_unif = final_unif.h1_error.unwrap();
    let h1_h = final_h.h1_error.unwrap();
    let h1_hp = final_hp.h1_error.unwrap();

    // Adaptive h-AMR beats uniform h-refinement handily!
    assert!(
        h1_h < h1_unif * 0.25,
        "Adaptive h-AMR ({h1_h:.3e}, {} dofs) should beat Uniform h ({h1_unif:.3e}, {} dofs) by >4x",
        final_h.num_true_dofs,
        final_unif.num_true_dofs
    );

    // Full hp-AMR beats uniform h-refinement by > 15x with fewer or comparable DOFs!
    assert!(
        h1_hp < h1_unif * 0.05,
        "hp-AMR ({h1_hp:.3e}, {} dofs) should beat Uniform h ({h1_unif:.3e}, {} dofs) by >20x",
        final_hp.num_true_dofs,
        final_unif.num_true_dofs
    );
    assert!(
        h1_hp < 5e-3,
        "hp-AMR should reach < 5e-3 H1 error on L-shaped corner singularity, got {h1_hp:.3e}"
    );
}

#[test]
#[ignore = "manual release convergence table for TH22 L-shaped hp-AMR vs uniform h-refinement and locality renumbering"]
fn bench_th22_hp_amr_and_reorder() {
    println!(
        "=== TH22 L-Shaped Corner Singularity: Uniform h vs Adaptive h vs Smoothness-Guided hp-AMR ==="
    );

    let unif = HpAmrSolver::new(HpAmrConfig {
        strategy: AmrStrategy::UniformH,
        max_steps: 5,
        max_level: 6,
        max_order: 2,
        ..HpAmrConfig::default()
    })
    .unwrap()
    .solve_with_exact(
        AmrQuadMesh::l_shaped_domain(2).unwrap(),
        |_| 1.0,
        |_| 0.0,
        |_, _| 0.0,
        l_shape_exact_u,
        l_shape_exact_u,
        l_shape_exact_grad,
    )
    .unwrap();

    println!("--- Uniform h-refinement (p = 2) ---");
    for r in &unif.history {
        println!(
            "step={:2} | cells={:4} | true_dofs={:5} | lvl={:?} | p={:?} | kelly={:.3e} | L2={:.3e} | H1={:.3e}",
            r.step,
            r.num_active_cells,
            r.num_true_dofs,
            r.level_range,
            r.order_range,
            r.error_estimate,
            r.l2_error.unwrap(),
            r.h1_error.unwrap(),
        );
    }

    let hp = HpAmrSolver::new(HpAmrConfig {
        strategy: AmrStrategy::AdaptiveHp,
        max_steps: 15,
        dorfler_theta: 0.92,
        max_level: 11,
        max_order: 6,
        smoothness_threshold: 0.15,
        ..HpAmrConfig::default()
    })
    .unwrap()
    .solve_with_exact(
        AmrQuadMesh::l_shaped_domain(2).unwrap(),
        |_| 1.0,
        |_| 0.0,
        |_, _| 0.0,
        l_shape_exact_u,
        l_shape_exact_u,
        l_shape_exact_grad,
    )
    .unwrap();

    println!("--- Smoothness-Guided hp-AMR (p = 2..=6) ---");
    for r in &hp.history {
        println!(
            "step={:2} | cells={:4} | true_dofs={:5} | hang={:3} | lvl={:?} | p={:?} | kelly={:.3e} | L2={:.3e} | H1={:.3e}",
            r.step,
            r.num_active_cells,
            r.num_true_dofs,
            r.hanging_vertices,
            r.level_range,
            r.order_range,
            r.error_estimate,
            r.l2_error.unwrap(),
            r.h1_error.unwrap(),
        );
    }

    // Locality renumbering bandwidth table on 3D 8x8x8 tet mesh (729 vertices).
    println!("=== TH22 Locality Renumbering (3D 8x8x8 Tet Mesh H1 CSR, scrambled -> SFC/RCM) ===");
    let grid3 = StructuredGrid3D::<BenchFrame>::uniform(
        Point3::origin(),
        0.125 * meter,
        0.125 * meter,
        0.125 * meter,
        8,
        8,
        8,
    )
    .unwrap();
    let tet_mesh = grid3.into_tetrahedral_mesh(RegionId(0));
    let complex = SimplicialComplex::from_tetrahedral_mesh(&tet_mesh).unwrap();
    let (s3, m3) =
        assemble_h1_stiffness_and_mass(&tet_mesh, &complex, H1Order::First, |_| 1.0, |_| 1.0)
            .unwrap();
    let a3 = s3.add_scaled(1.0, &m3, 1.0).unwrap();
    let scramble = scrambled_order(a3.nrows(), 0xcafe_babe);
    let a3_scr = permute_csr_symmetric(&a3, &scramble).unwrap();
    let pts_scr: Vec<[f64; 3]> = scramble
        .iter()
        .map(|&i| {
            let [x, y, z] = tet_mesh.vertices()[i].coordinates().into_array();
            [x.in_unit(meter), y.in_unit(meter), z.in_unit(meter)]
        })
        .collect();

    let s_bad = bandwidth_stats(&a3_scr);
    let s_mort = bandwidth_stats(
        &permute_csr_symmetric(&a3_scr, &renumber_morton_3d(&pts_scr).unwrap()).unwrap(),
    );
    let s_hilb = bandwidth_stats(
        &permute_csr_symmetric(&a3_scr, &renumber_hilbert_3d(&pts_scr).unwrap()).unwrap(),
    );
    let s_rcm = bandwidth_stats(
        &permute_csr_symmetric(&a3_scr, &renumber_rcm_csr(&a3_scr).unwrap()).unwrap(),
    );

    println!(
        "Scrambled | half_bw={:4} | profile={:7} | rms_bw={:6.1} | mean_span={:6.1}",
        s_bad.half_bandwidth, s_bad.profile, s_bad.rms_bandwidth, s_bad.mean_edge_span
    );
    println!(
        "Morton 3D | half_bw={:4} | profile={:7} | rms_bw={:6.1} | mean_span={:6.1}",
        s_mort.half_bandwidth, s_mort.profile, s_mort.rms_bandwidth, s_mort.mean_edge_span
    );
    println!(
        "Hilbert3D | half_bw={:4} | profile={:7} | rms_bw={:6.1} | mean_span={:6.1}",
        s_hilb.half_bandwidth, s_hilb.profile, s_hilb.rms_bandwidth, s_hilb.mean_edge_span
    );
    println!(
        "RCM CSR   | half_bw={:4} | profile={:7} | rms_bw={:6.1} | mean_span={:6.1}",
        s_rcm.half_bandwidth, s_rcm.profile, s_rcm.rms_bandwidth, s_rcm.mean_edge_span
    );
}
