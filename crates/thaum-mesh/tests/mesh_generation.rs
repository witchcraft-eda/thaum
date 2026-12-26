#![forbid(unsafe_code)]

//! Integration tests for mesh generation.

use thaum::f64::*;
use thaum::{Coordinate, Vector};
use thaum_geometry::f64::*;
use thaum_mesh::generate::{
    Cdt2dDomain, Cdt2dOptions, PdkStackLayer3D, RefinementOptions, SurfacePlc3D, TetGenOptions,
    exude_slivers_3d, incircle2d_exact, insphere3d_exact, mesh_pdk_layer_stack_3d, orient2d_exact,
    orient3d_exact, refine_tetrahedra_rivara, refine_triangles_rivara, tet_quality_report,
    tetrahedralize_point_cloud_3d, tetrahedralize_surface_plc_3d, tri_quality_report,
    triangulate_cdt_2d,
};
use thaum_mesh::{
    BoundaryTag, Cell, CellVertices, Mesh, Polygon2D, RegionId, SimplicialComplex,
    StructuredGrid3D, check_watertight_surface,
};

struct DieFrame;
impl Frame for DieFrame {}

fn pt3(x: Length, y: Length, z: Length) -> Point3<DieFrame> {
    Point3::from_coordinates(Vector::from_array([x, y, z]))
}

fn regular_polygon_2d(cx: f64, cy: f64, radius: f64, sides: usize, unit: Length) -> Polygon2D {
    let mut verts = Vec::with_capacity(sides);

    for i in 0..sides {
        let theta = 2.0 * core::f64::consts::PI * (i as f64) / (sides as f64);
        verts.push([
            (cx + radius * theta.cos()) * unit,
            (cy + radius * theta.sin()) * unit,
        ]);
    }

    Polygon2D::new(verts).expect("regular polygon must be valid")
}

#[test]
fn exact_shewchuk_predicates_handle_cancellation_and_cospherical_points() {
    // Classic catastrophic f64 cancellation triplet (naive f64 yields 0.0, exact is -1).
    let a = [0.0, 0.0];
    let b = [1e15, 1e15 + 1.0];
    let c = [1e15 + 1.0, 1e15 + 2.0];

    assert!(orient2d_exact(a, b, c) < 0.0);
    assert!(orient2d_exact(a, c, b) > 0.0);

    // Exact cocircular square points vs strictly inside / outside query.
    let s0 = [0.0, 0.0];
    let s1 = [1.0, 0.0];
    let s2 = [1.0, 1.0];
    let s3 = [0.0, 1.0];

    assert_eq!(incircle2d_exact(s0, s1, s2, s3), 0.0);
    assert!(incircle2d_exact(s0, s1, s2, [0.5, 0.5]) > 0.0);
    assert!(incircle2d_exact(s0, s1, s2, [2.0, 2.0]) < 0.0);

    // Exact 3D orientation and exact cospherical cube vertices.
    let p0 = [0.0, 0.0, 0.0];
    let p1 = [1.0, 0.0, 0.0];
    let p2 = [0.0, 1.0, 0.0];
    let p3 = [0.0, 0.0, 1.0];

    assert!(orient3d_exact(p0, p1, p2, p3) > 0.0);
    assert!(orient3d_exact(p0, p1, p3, p2) < 0.0);
    assert_eq!(orient3d_exact(p0, p1, p2, [0.5, 0.5, 0.0]), 0.0);

    // Opposite cube corner (1, 1, 1) lies on the exact circumsphere of [p0, p1, p2, p3].
    assert_eq!(insphere3d_exact(p0, p1, p2, p3, [1.0, 1.0, 1.0]), 0.0);
    assert!(insphere3d_exact(p0, p1, p2, p3, [0.25, 0.25, 0.25]) > 0.0);
    assert!(insphere3d_exact(p0, p1, p2, p3, [2.0, 2.0, 2.0]) < 0.0);
}

#[test]
fn cdt_2d_meshes_hollow_domain_crossing_constraints_and_ruppert_quality() {
    let outer = Polygon2D::rectangle(
        0.0 * millimeter,
        0.0 * millimeter,
        10.0 * millimeter,
        10.0 * millimeter,
    )
    .unwrap();
    let hole = Polygon2D::rectangle(
        3.5 * millimeter,
        3.5 * millimeter,
        6.5 * millimeter,
        6.5 * millimeter,
    )
    .unwrap();

    // Two internal crossing constrained segments (cross in upper-left quadrant).
    let domain = Cdt2dDomain::new(outer.clone())
        .with_hole(hole.clone())
        .with_constrained_segment(
            [1.0 * millimeter, 7.0 * millimeter],
            [3.0 * millimeter, 9.0 * millimeter],
        )
        .with_constrained_segment(
            [1.0 * millimeter, 9.0 * millimeter],
            [3.0 * millimeter, 7.0 * millimeter],
        );

    let options = Cdt2dOptions::new()
        .with_z_elevation(0.0 * millimeter)
        .with_region(RegionId(7))
        .with_min_angle_deg(22.0)
        .with_max_edge_length(2.5 * millimeter)
        .with_max_steiner_points(1_024);

    let result = triangulate_cdt_2d::<DieFrame>(&domain, &options).unwrap();

    assert_eq!(result.quality.inverted_count, 0);
    assert!(result.quality.triangle_count >= 16);
    assert!(
        result.quality.min_angle_deg >= 20.0,
        "expected Ruppert quality min angle >= 20 deg, got {}",
        result.quality.min_angle_deg
    );
    assert!(
        result.quality.max_edge.in_unit(millimeter) <= 2.55,
        "expected max edge <= 2.55 mm, got {} mm",
        result.quality.max_edge.in_unit(millimeter)
    );

    let expected_area = outer.area() - hole.area();
    let actual_area = result.mesh.total_area().unwrap();
    let rel_err = (actual_area - expected_area).abs().into_si() / expected_area.into_si();

    assert!(rel_err < 1e-12, "CDT area mismatch: rel_err={rel_err}");
    assert!(!result.constrained_edges.is_empty());
    assert!(!result.mesh.boundary_faces().is_empty());
}

#[test]
fn bowyer_watson_3d_point_cloud_handles_regular_cospherical_cube_grid() {
    // 3x3x3 regular lattice contains many exact cospherical octuplets (tests exact predicates +
    // star-shaped cavity repair cleanly!).
    let mut points = Vec::new();

    for iz in 0..3 {
        for iy in 0..3 {
            for ix in 0..3 {
                points.push(pt3(
                    (ix as f64) * 10.0 * micrometer,
                    (iy as f64) * 10.0 * micrometer,
                    (iz as f64) * 10.0 * micrometer,
                ));
            }
        }
    }

    let res = tetrahedralize_point_cloud_3d(&points, RegionId(1), BoundaryTag(1)).unwrap();

    assert_eq!(res.quality.inverted_count, 0);
    assert!(res.boundary_report.is_watertight_manifold);
    assert_eq!(res.boundary_report.euler_characteristic, 2);

    let expected_vol = (20.0 * micrometer) * (20.0 * micrometer) * (20.0 * micrometer);
    let actual_vol = res.mesh.total_volume().unwrap();
    let rel_err = (actual_vol - expected_vol).abs().into_si() / expected_vol.into_si();

    assert!(
        rel_err < 1e-12,
        "3D point-cloud volume mismatch: rel_err={rel_err}"
    );
}

#[test]
fn surface_plc_3d_tetrahedralizes_box_and_nonconvex_l_prism_with_boundary_recovery() {
    // 1. Box PLC with interior Steiner seeding + sliver exudation.
    let box_plc = SurfacePlc3D::<DieFrame>::box_domain(
        pt3(0.0 * millimeter, 0.0 * millimeter, 0.0 * millimeter),
        pt3(4.0 * millimeter, 4.0 * millimeter, 4.0 * millimeter),
        BoundaryTag(10),
    )
    .unwrap();

    let opts = TetGenOptions::new()
        .with_region(RegionId(2))
        .with_interior_grid_spacing(2.0 * millimeter)
        .with_min_dihedral_deg(15.0)
        .with_sliver_exudation_passes(4);

    let box_res = tetrahedralize_surface_plc_3d(&box_plc, &opts).unwrap();

    assert_eq!(box_res.quality.inverted_count, 0);
    assert!(box_res.boundary_report.is_watertight_manifold);
    assert_eq!(box_res.boundary_report.euler_characteristic, 2);
    assert!(
        box_res.quality.min_dihedral_deg >= 15.0,
        "box min dihedral too low: {}",
        box_res.quality.min_dihedral_deg
    );

    let expected_box_vol = (4.0 * millimeter) * (4.0 * millimeter) * (4.0 * millimeter);
    let rel_err = (box_res.mesh.total_volume().unwrap() - expected_box_vol)
        .abs()
        .into_si()
        / expected_box_vol.into_si();

    assert!(rel_err < 1e-12);

    // 2. Non-convex L-shaped prism PLC verifying solid-angle interior filtering & boundary recovery.
    let l_poly = Polygon2D::new(vec![
        [0.0 * millimeter, 0.0 * millimeter],
        [6.0 * millimeter, 0.0 * millimeter],
        [6.0 * millimeter, 2.0 * millimeter],
        [2.0 * millimeter, 2.0 * millimeter],
        [2.0 * millimeter, 6.0 * millimeter],
        [0.0 * millimeter, 6.0 * millimeter],
    ])
    .unwrap();

    let l_plc = SurfacePlc3D::<DieFrame>::prism(
        &l_poly,
        0.0 * millimeter,
        2.0 * millimeter,
        BoundaryTag(1),
        BoundaryTag(2),
        BoundaryTag(3),
    )
    .unwrap();

    let l_opts = TetGenOptions::new()
        .with_region(RegionId(3))
        .with_min_dihedral_deg(12.0)
        .with_sliver_exudation_passes(4);

    let l_res = tetrahedralize_surface_plc_3d(&l_plc, &l_opts).unwrap();

    assert_eq!(l_res.quality.inverted_count, 0);
    assert!(l_res.boundary_report.is_watertight_manifold);
    assert_eq!(l_res.boundary_report.euler_characteristic, 2);
    assert!(l_res.quality.min_dihedral_deg > 5.0);

    let expected_l_vol = l_poly.area() * (2.0 * millimeter);
    let l_rel_err = (l_res.mesh.total_volume().unwrap() - expected_l_vol)
        .abs()
        .into_si()
        / expected_l_vol.into_si();

    assert!(
        l_rel_err < 1e-12,
        "non-convex L-prism volume mismatch: {l_rel_err}"
    );

    // Verify exact discrete de Rham cochain identities on the Bowyer-Watson recovered mesh!
    let complex = SimplicialComplex::from_tetrahedral_mesh(&l_res.mesh).unwrap();
    let h_edge: Vec<MagneticFieldStrength> = (0..complex.edges().len())
        .map(|i| (((i * 19 + 7) % 31) as f64 - 15.0) * ampere_per_meter)
        .collect();
    let j_face = complex.curl_faces(&h_edge).unwrap();
    let div_j = complex.div_cells(&j_face).unwrap();
    let max_j = j_face
        .iter()
        .map(|v| v.abs().into_si())
        .fold(0.0_f64, f64::max);
    let min_h = l_res.quality.min_edge.into_si();
    let scale_div = (max_j / min_h).max(1.0);

    for val in div_j {
        assert!(
            val.abs().into_si() <= 1e-11 * scale_div,
            "discrete div(curl(H)) must vanish to machine precision, got {} (scale {scale_div})",
            val.into_si()
        );
    }
}

#[test]
fn sliver_exudation_improves_perturbed_interior_vertex_and_preserves_volume() {
    // Build a 2x2x2 cube tetrahedral mesh and displace its central interior vertex close to a
    // face plane to create a severe sliver, then verify `exude_slivers_3d` heals it!
    let grid = StructuredGrid3D::<DieFrame>::uniform(
        Point3::origin(),
        1.0 * millimeter,
        1.0 * millimeter,
        1.0 * millimeter,
        2,
        2,
        2,
    )
    .unwrap();
    let base = grid.into_tetrahedral_mesh(RegionId(0));

    let mut verts = base.vertices().to_vec();
    let center_idx = verts
        .iter()
        .position(|p| {
            let [x, y, z] = p.coordinates().into_array().map(|c| c.in_unit(millimeter));
            (x - 1.0).abs() < 1e-9 && (y - 1.0).abs() < 1e-9 && (z - 1.0).abs() < 1e-9
        })
        .expect("2x2x2 grid must contain center interior vertex");

    // Push interior vertex close to z = 0.05 mm plane to form thin slivers.
    verts[center_idx] = pt3(1.0 * millimeter, 1.0 * millimeter, 0.05 * millimeter);

    let sliver_mesh =
        Mesh::new(verts, base.cells().to_vec(), base.boundary_faces().to_vec()).unwrap();
    let before_q = tet_quality_report(&sliver_mesh).unwrap();

    assert!(before_q.min_dihedral_deg < 5.0);

    let (healed, ops) = exude_slivers_3d(&sliver_mesh, 25.0, 8).unwrap();
    let after_q = tet_quality_report(&healed).unwrap();
    let after_topo = check_watertight_surface(&healed).unwrap();

    assert!(
        ops > 0,
        "sliver exudation should optimize the displaced interior vertex"
    );
    assert_eq!(after_q.inverted_count, 0);
    assert!(after_topo.is_watertight_manifold);
    assert_eq!(after_topo.euler_characteristic, 2);
    assert!(
        after_q.min_dihedral_deg > before_q.min_dihedral_deg + 10.0,
        "expected dramatic dihedral improvement: before={}, after={}",
        before_q.min_dihedral_deg,
        after_q.min_dihedral_deg
    );

    let vol_before = sliver_mesh.total_volume().unwrap().into_si();
    let vol_after = healed.total_volume().unwrap().into_si();

    assert!((vol_after - vol_before).abs() / vol_before < 1e-13);
}

#[test]
fn pdk_stack_3d_meshes_multi_layer_spiral_inductor_with_underpass_and_via() {
    const SI_SUB: RegionId = RegionId(1);
    const OXIDE: RegionId = RegionId(2);
    const M1_UNDERPASS: RegionId = RegionId(10);
    const VIA1: RegionId = RegionId(11);
    const M2_SPIRAL: RegionId = RegionId(12);

    let die = Polygon2D::rectangle(
        0.0 * micrometer,
        0.0 * micrometer,
        120.0 * micrometer,
        120.0 * micrometer,
    )
    .unwrap();

    // C-shaped outer turn + inner lead representing a planar spiral inductor segment on M2.
    let m2_turn = Polygon2D::new(vec![
        [20.0 * micrometer, 20.0 * micrometer],
        [100.0 * micrometer, 20.0 * micrometer],
        [100.0 * micrometer, 100.0 * micrometer],
        [20.0 * micrometer, 100.0 * micrometer],
        [20.0 * micrometer, 45.0 * micrometer],
        [32.0 * micrometer, 45.0 * micrometer],
        [32.0 * micrometer, 88.0 * micrometer],
        [88.0 * micrometer, 88.0 * micrometer],
        [88.0 * micrometer, 32.0 * micrometer],
        [20.0 * micrometer, 32.0 * micrometer],
    ])
    .unwrap();

    // M1 underpass crossing beneath M2 from inner pad to outside port (creates crossing edges
    // across M1 & M2 masks in the 2D planar overlay!).
    let m1_underpass = Polygon2D::rectangle(
        10.0 * micrometer,
        54.0 * micrometer,
        66.0 * micrometer,
        66.0 * micrometer,
    )
    .unwrap();

    // Via connecting M1 underpass to inner M2 landing pad.
    let via_box = Polygon2D::rectangle(
        56.0 * micrometer,
        56.0 * micrometer,
        64.0 * micrometer,
        64.0 * micrometer,
    )
    .unwrap();

    let inner_pad = Polygon2D::rectangle(
        52.0 * micrometer,
        52.0 * micrometer,
        68.0 * micrometer,
        68.0 * micrometer,
    )
    .unwrap();

    let layers = vec![
        PdkStackLayer3D::new(0.0 * micrometer, 20.0 * micrometer, SI_SUB).with_z_subdivisions(1),
        PdkStackLayer3D::new(20.0 * micrometer, 4.0 * micrometer, OXIDE)
            .with_feature(m1_underpass.clone(), M1_UNDERPASS),
        PdkStackLayer3D::new(24.0 * micrometer, 3.0 * micrometer, OXIDE)
            .with_feature(via_box.clone(), VIA1),
        PdkStackLayer3D::new(27.0 * micrometer, 5.0 * micrometer, OXIDE)
            .with_feature(m2_turn.clone(), M2_SPIRAL)
            .with_feature(inner_pad.clone(), M2_SPIRAL),
        PdkStackLayer3D::new(32.0 * micrometer, 8.0 * micrometer, OXIDE),
    ];

    let cdt_opts = Cdt2dOptions::new()
        .with_min_angle_deg(20.0)
        .with_max_edge_length(22.0 * micrometer)
        .with_max_steiner_points(512);

    let res = mesh_pdk_layer_stack_3d::<DieFrame>(&die, &layers, &cdt_opts, 12.0, 2).unwrap();

    assert_eq!(res.quality.inverted_count, 0);
    assert!(res.boundary_report.is_watertight_manifold);
    assert_eq!(res.boundary_report.euler_characteristic, 2);
    assert!(
        res.quality.min_dihedral_deg > 4.0,
        "unexpectedly degenerate dihedral angle on spiral stack: {}",
        res.quality.min_dihedral_deg
    );

    // Check exact total volume and presence of all 5 distinct material regions!
    let expected_die_vol = die.area() * (40.0 * micrometer);
    let actual_vol = res.mesh.total_volume().unwrap();
    let rel_err = (actual_vol - expected_die_vol).abs().into_si() / expected_die_vol.into_si();

    assert!(
        rel_err < 1e-12,
        "spiral stack total volume mismatch: {rel_err}"
    );

    let region_vol = |target: RegionId| -> f64 {
        res.mesh
            .cells()
            .iter()
            .enumerate()
            .filter(|(_, c)| c.region == target)
            .map(|(i, _)| res.mesh.cell_volume(i).unwrap().into_si())
            .sum()
    };

    let m1_vol = region_vol(M1_UNDERPASS);
    let via_vol = region_vol(VIA1);
    let m2_vol = region_vol(M2_SPIRAL);
    let si_vol = region_vol(SI_SUB);

    assert!(
        (m1_vol - (m1_underpass.area() * (4.0 * micrometer)).into_si()).abs()
            / (m1_underpass.area() * (4.0 * micrometer)).into_si()
            < 1e-11
    );
    assert!(
        (via_vol - (via_box.area() * (3.0 * micrometer)).into_si()).abs()
            / (via_box.area() * (3.0 * micrometer)).into_si()
            < 1e-11
    );
    assert!(
        (m2_vol - ((m2_turn.area() + inner_pad.area()) * (5.0 * micrometer)).into_si()).abs()
            / ((m2_turn.area() + inner_pad.area()) * (5.0 * micrometer)).into_si()
            < 1e-11
    );
    assert!(
        (si_vol - (die.area() * (20.0 * micrometer)).into_si()).abs()
            / (die.area() * (20.0 * micrometer)).into_si()
            < 1e-11
    );

    // Confirm discrete de Rham exactness `curl(grad(psi)) == 0` on the multi-layer spiral mesh.
    let complex = SimplicialComplex::from_tetrahedral_mesh(&res.mesh).unwrap();
    let psi: Vec<Current> = (0..complex.vertices().len())
        .map(|i| (((i * 11 + 3) % 23) as f64) * ampere)
        .collect();
    let d0_psi = complex.d0_cochain(&psi).unwrap();
    let d1_d0_psi = complex.d1_cochain(&d0_psi).unwrap();

    for loop_val in d1_d0_psi {
        assert!(loop_val.abs().into_si() < 1e-12);
    }

    let h_field: Vec<MagneticFieldStrength> = complex.grad_edges(&psi).unwrap();
    let j_field: Vec<CurrentDensity> = complex.curl_faces(&h_field).unwrap();
    let max_h = h_field
        .iter()
        .map(|v| v.abs().into_si())
        .fold(0.0_f64, f64::max);
    let min_h = res.quality.min_edge.into_si();
    let scale_curl = (max_h / min_h).max(1.0);

    for c in j_field {
        assert!(
            c.abs().into_si() <= 1e-11 * scale_curl,
            "curl(grad(psi)) relative residual too high: {} (scale {scale_curl})",
            c.into_si()
        );
    }
}

#[test]
fn pdk_stack_3d_meshes_octagonal_tsv_stack_and_rivara_skin_depth_refinement() {
    const SI_SUB: RegionId = RegionId(1);
    const LINER: RegionId = RegionId(2);
    const CU_TSV: RegionId = RegionId(3);
    const CU_PAD: RegionId = RegionId(4);
    const IMD: RegionId = RegionId(5);

    let die = Polygon2D::rectangle(
        0.0 * micrometer,
        0.0 * micrometer,
        60.0 * micrometer,
        60.0 * micrometer,
    )
    .unwrap();

    // Octagonal TSV copper core (radius 6 um) surrounded by a 1.5 um oxide liner (radius 7.5 um).
    let tsv_liner = regular_polygon_2d(30.0, 30.0, 7.5, 8, 1.0 * micrometer);
    let tsv_core = regular_polygon_2d(30.0, 30.0, 6.0, 8, 1.0 * micrometer);
    let landing_pad = Polygon2D::rectangle(
        20.0 * micrometer,
        20.0 * micrometer,
        40.0 * micrometer,
        40.0 * micrometer,
    )
    .unwrap();

    let layers = vec![
        PdkStackLayer3D::new(0.0 * micrometer, 30.0 * micrometer, SI_SUB)
            .with_z_subdivisions(2)
            .with_feature(tsv_liner.clone(), LINER)
            .with_feature(tsv_core.clone(), CU_TSV),
        PdkStackLayer3D::new(30.0 * micrometer, 4.0 * micrometer, IMD)
            .with_z_subdivisions(1)
            .with_feature(landing_pad.clone(), CU_PAD),
    ];

    let cdt_opts = Cdt2dOptions::new()
        .with_min_angle_deg(20.0)
        .with_max_edge_length(16.0 * micrometer)
        .with_max_steiner_points(256);

    let res = mesh_pdk_layer_stack_3d::<DieFrame>(&die, &layers, &cdt_opts, 10.0, 2).unwrap();

    assert_eq!(res.quality.inverted_count, 0);
    assert!(res.boundary_report.is_watertight_manifold);
    assert_eq!(res.boundary_report.euler_characteristic, 2);

    let initial_vol = res.mesh.total_volume().unwrap().into_si();

    // Verify TSV core & liner volumes match exact octagonal cylinder geometry.
    let cu_tsv_vol: f64 = res
        .mesh
        .cells()
        .iter()
        .enumerate()
        .filter(|(_, c)| c.region == CU_TSV)
        .map(|(i, _)| res.mesh.cell_volume(i).unwrap().into_si())
        .sum();
    let expected_tsv_vol = (tsv_core.area() * (30.0 * micrometer)).into_si();

    assert!((cu_tsv_vol - expected_tsv_vol).abs() / expected_tsv_vol < 1e-11);

    // Apply h-adaptive 3D Rivara longest-edge bisection focused around the Cu TSV skin-depth zone
    // (radius <= 10 um from TSV axis (30, 30) um).
    let refine_opts = RefinementOptions::new()
        .with_max_iterations(3)
        .with_max_cells(res.mesh.cell_count() * 4)
        .with_min_edge_length(4.0 * micrometer);

    let (refined, report) =
        refine_tetrahedra_rivara(&res.mesh, &refine_opts, |centroid, region, q| {
            let [x, y, _] = centroid
                .coordinates()
                .into_array()
                .map(|c| c.in_unit(micrometer));
            let r = (x - 30.0).hypot(y - 30.0);

            (region == CU_TSV || region == LINER || r < 11.0)
                && q.max_edge.in_unit(micrometer) > 8.0
        })
        .unwrap();

    let refined_q = tet_quality_report(&refined).unwrap();
    let refined_topo = check_watertight_surface(&refined).unwrap();

    assert!(report.edges_bisected > 0);
    assert!(report.final_cell_count > report.initial_cell_count);
    assert_eq!(refined_q.inverted_count, 0);
    assert!(refined_topo.is_watertight_manifold);
    assert_eq!(refined_topo.euler_characteristic, 2);

    let refined_vol = refined.total_volume().unwrap().into_si();

    assert!(
        (refined_vol - initial_vol).abs() / initial_vol < 1e-12,
        "3D Rivara refinement must conserve total volume"
    );

    // Verify 3D SimplicialComplex still builds with zero hanging nodes and exact div(curl(H)) = 0!
    let complex = SimplicialComplex::from_tetrahedral_mesh(&refined).unwrap();
    let h_edge: Vec<MagneticFieldStrength> = (0..complex.edges().len())
        .map(|i| (((i * 13 + 5) % 19) as f64 - 9.0) * ampere_per_meter)
        .collect();
    let h_int = complex.integrate_edges(&h_edge).unwrap();
    let d1_h = complex.d1_cochain(&h_int).unwrap();
    let d2_d1_h = complex.d2_cochain(&d1_h).unwrap();

    for flux in d2_d1_h {
        assert!(flux.abs().into_si() < 1e-15);
    }

    let j_face = complex.curl_faces(&h_edge).unwrap();
    let div_j = complex.div_cells(&j_face).unwrap();
    let max_j = j_face
        .iter()
        .map(|v| v.abs().into_si())
        .fold(0.0_f64, f64::max);
    let min_e = refined_q.min_edge.into_si();
    let scale_div = (max_j / min_e).max(1.0);

    for d in div_j {
        assert!(
            d.abs().into_si() <= 1e-10 * scale_div,
            "div(curl(H)) relative residual too high: {} (scale {scale_div})",
            d.into_si()
        );
    }
}

#[test]
fn rivara_2d_corner_singularity_refinement_preserves_area_and_quality() {
    let l_poly = Polygon2D::new(vec![
        [0.0 * millimeter, 0.0 * millimeter],
        [10.0 * millimeter, 0.0 * millimeter],
        [10.0 * millimeter, 4.0 * millimeter],
        [4.0 * millimeter, 4.0 * millimeter],
        [4.0 * millimeter, 10.0 * millimeter],
        [0.0 * millimeter, 10.0 * millimeter],
    ])
    .unwrap();

    let cdt =
        triangulate_cdt_2d::<DieFrame>(&Cdt2dDomain::new(l_poly.clone()), &Cdt2dOptions::new())
            .unwrap();
    let initial_area = cdt.mesh.total_area().unwrap().into_si();

    // Refine cells near the re-entrant corner singularity at (4, 4) mm.
    let refine_opts = RefinementOptions::new()
        .with_max_iterations(4)
        .with_max_cells(512)
        .with_min_edge_length(0.5 * millimeter);

    let (refined, report) = refine_triangles_rivara(&cdt.mesh, &refine_opts, |centroid, _, q| {
        let [x, y, _] = centroid
            .coordinates()
            .into_array()
            .map(|c| c.in_unit(millimeter));
        let dist = (x - 4.0).hypot(y - 4.0);

        dist < 3.0 && q.max_edge.in_unit(millimeter) > 1.0
    })
    .unwrap();

    let q = tri_quality_report(&refined).unwrap();
    let refined_area = refined.total_area().unwrap().into_si();

    assert!(report.edges_bisected > 0);
    assert!(report.final_cell_count > report.initial_cell_count);
    assert_eq!(q.inverted_count, 0);
    assert!(q.min_angle_deg > 10.0);
    assert!((refined_area - initial_area).abs() / initial_area < 1e-12);

    // Ensure every triangle cell remained a Triangle with valid connectivity.
    assert!(
        refined
            .cells()
            .iter()
            .all(|c| matches!(c.vertices, CellVertices::Triangle(_)))
    );
    let _ = Cell::triangle([0, 1, 2], RegionId(0));
}

fn test_splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[test]
fn bowyer_watson_3d_handles_5x5x5_cospherical_grid_and_large_random_cloud() {
    // 1. 5x5x5 regular cospherical grid (125 points, dense exact cospherical octuplets).
    let mut grid = Vec::with_capacity(125);

    for iz in 0..5 {
        for iy in 0..5 {
            for ix in 0..5 {
                grid.push(pt3(
                    (ix as f64) * 1.0 * millimeter,
                    (iy as f64) * 1.0 * millimeter,
                    (iz as f64) * 1.0 * millimeter,
                ));
            }
        }
    }

    let grid_res = tetrahedralize_point_cloud_3d(&grid, RegionId(1), BoundaryTag(1)).unwrap();

    assert_eq!(grid_res.quality.inverted_count, 0);
    assert!(grid_res.boundary_report.is_watertight_manifold);
    assert_eq!(grid_res.boundary_report.euler_characteristic, 2);

    let expected_grid_vol = (4.0 * millimeter) * (4.0 * millimeter) * (4.0 * millimeter);
    let grid_rel_err = (grid_res.mesh.total_volume().unwrap() - expected_grid_vol)
        .abs()
        .into_si()
        / expected_grid_vol.into_si();

    assert!(grid_rel_err < 1e-12, "5x5x5 grid vol err={grid_rel_err}");

    // 2. 1,500 random points inside [0, 10]^3 mm + 8 cube corners (exact convex hull volume).
    let mut pts = Vec::with_capacity(1_508);

    for iz in [0.0, 10.0] {
        for iy in [0.0, 10.0] {
            for ix in [0.0, 10.0] {
                pts.push(pt3(ix * millimeter, iy * millimeter, iz * millimeter));
            }
        }
    }

    let mut rng = 0x0bad_c0de_1234_5678_u64;

    for _ in 0..1_500 {
        let u = |s: &mut u64| -> f64 {
            ((test_splitmix64(s) >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
        };
        let x = 0.05 + 9.9 * u(&mut rng);
        let y = 0.05 + 9.9 * u(&mut rng);
        let z = 0.05 + 9.9 * u(&mut rng);
        pts.push(pt3(x * millimeter, y * millimeter, z * millimeter));
    }

    let res = tetrahedralize_point_cloud_3d(&pts, RegionId(2), BoundaryTag(2)).unwrap();

    assert_eq!(res.quality.inverted_count, 0);
    assert!(res.boundary_report.is_watertight_manifold);
    assert_eq!(res.boundary_report.euler_characteristic, 2);
    assert!(res.mesh.cell_count() > 5_000);

    let expected_vol = (10.0 * millimeter) * (10.0 * millimeter) * (10.0 * millimeter);
    let rel_err = (res.mesh.total_volume().unwrap() - expected_vol)
        .abs()
        .into_si()
        / expected_vol.into_si();

    assert!(
        rel_err < 1e-12,
        "1508-point cloud hull volume mismatch: {rel_err}"
    );
}

#[test]
fn surface_plc_3d_recovers_nonconvex_u_prism_with_bvh_interior_seeding_and_bfs_parity() {
    let u_poly = Polygon2D::new(vec![
        [0.0 * millimeter, 0.0 * millimeter],
        [8.0 * millimeter, 0.0 * millimeter],
        [8.0 * millimeter, 6.0 * millimeter],
        [6.0 * millimeter, 6.0 * millimeter],
        [6.0 * millimeter, 2.0 * millimeter],
        [2.0 * millimeter, 2.0 * millimeter],
        [2.0 * millimeter, 6.0 * millimeter],
        [0.0 * millimeter, 6.0 * millimeter],
    ])
    .unwrap();

    let u_plc = SurfacePlc3D::<DieFrame>::prism(
        &u_poly,
        0.0 * millimeter,
        3.0 * millimeter,
        BoundaryTag(11),
        BoundaryTag(12),
        BoundaryTag(13),
    )
    .unwrap();

    let opts = TetGenOptions::new()
        .with_region(RegionId(5))
        .with_interior_grid_spacing(1.0 * millimeter)
        .with_min_dihedral_deg(12.0)
        .with_sliver_exudation_passes(2);

    let res = tetrahedralize_surface_plc_3d(&u_plc, &opts).unwrap();

    assert_eq!(res.quality.inverted_count, 0);
    assert!(res.boundary_report.is_watertight_manifold);
    assert_eq!(res.boundary_report.euler_characteristic, 2);

    let expected_vol = u_poly.area() * (3.0 * millimeter);
    let rel_err = (res.mesh.total_volume().unwrap() - expected_vol)
        .abs()
        .into_si()
        / expected_vol.into_si();

    assert!(rel_err < 1e-12, "non-convex U-prism volume err={rel_err}");

    // Verify all three explicit boundary tags (bottom=11, top=12, side=13) survived extraction.
    let has_tag = |tag: BoundaryTag| res.mesh.boundary_faces().iter().any(|bf| bf.tag == tag);

    assert!(has_tag(BoundaryTag(11)));
    assert!(has_tag(BoundaryTag(12)));
    assert!(has_tag(BoundaryTag(13)));
}

#[test]
#[ignore = "Release-mode empirical O(N log N) scaling benchmark; run with --release -- --ignored --nocapture"]
fn bowyer_watson_3d_release_scaling_benchmark() {
    use std::time::Instant;

    // 1. Predicate throughput benchmark (fast path + forced cospherical Stage B/C/D).
    let n_pred = 2_000_000_usize;
    let t0 = Instant::now();
    let mut acc = 0.0_f64;

    for i in 0..n_pred {
        let d = (i as f64) * 1e-6;
        acc += orient3d_exact([0.0, 0.0, 0.0], [1.0, d, 0.0], [0.0, 1.0, d], [d, 0.0, 1.0]);
    }

    let o3d_ns = t0.elapsed().as_nanos() as f64 / (n_pred as f64);

    let t1 = Instant::now();

    for i in 0..n_pred {
        let d = (i as f64) * 1e-6;
        acc += insphere3d_exact(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.25 + d * 1e-3, 0.25, 0.25],
        );
    }

    let isp_fast_ns = t1.elapsed().as_nanos() as f64 / (n_pred as f64);

    let n_cosph = 100_000_usize;
    let t2 = Instant::now();

    for i in 0..n_cosph {
        let off = 1e6 + 0.123_456_789 + (i as f64) * 1e-3;
        acc += insphere3d_exact(
            [off + 1.0, off, off],
            [off, off + 1.0, off],
            [off, off, off + 1.0],
            [off - 1.0, off, off],
            [off, off - 1.0, off],
        );
    }

    let isp_exact_ns = t2.elapsed().as_nanos() as f64 / (n_cosph as f64);

    println!(
        "Predicates: orient3d={o3d_ns:.1} ns, insphere_fast={isp_fast_ns:.1} ns, insphere_cospherical_stageD={isp_exact_ns:.1} ns (acc={acc:.3e})"
    );

    // 2. 3D Bowyer–Watson scaling across N = 1_000, 10_000, 50_000 points.
    let mut prev_per_nlogn = 0.0_f64;

    for &n in &[1_000_usize, 10_000_usize, 50_000_usize] {
        let mut pts = Vec::with_capacity(n + 8);

        for iz in [0.0, 100.0] {
            for iy in [0.0, 100.0] {
                for ix in [0.0, 100.0] {
                    pts.push(pt3(ix * millimeter, iy * millimeter, iz * millimeter));
                }
            }
        }

        let mut rng = 0xfeed_face_cafe_0001_u64 ^ (n as u64);

        for _ in 0..n {
            let u = |s: &mut u64| -> f64 {
                ((test_splitmix64(s) >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
            };
            pts.push(pt3(
                (0.1 + 99.8 * u(&mut rng)) * millimeter,
                (0.1 + 99.8 * u(&mut rng)) * millimeter,
                (0.1 + 99.8 * u(&mut rng)) * millimeter,
            ));
        }

        let start = Instant::now();
        let res = tetrahedralize_point_cloud_3d(&pts, RegionId(0), BoundaryTag(1)).unwrap();
        let elapsed_ms = start.elapsed().as_secs_f64() * 1e3;

        assert_eq!(res.quality.inverted_count, 0);
        assert!(res.boundary_report.is_watertight_manifold);
        assert_eq!(res.boundary_report.euler_characteristic, 2);

        let expected_vol = (100.0 * millimeter) * (100.0 * millimeter) * (100.0 * millimeter);
        let rel_err = (res.mesh.total_volume().unwrap() - expected_vol)
            .abs()
            .into_si()
            / expected_vol.into_si();

        assert!(rel_err < 1e-11, "volume err={rel_err} at N={n}");

        let nlogn = (n as f64) * (n as f64).log2();
        let ns_per_nlogn = (elapsed_ms * 1e6) / nlogn;

        println!(
            "BW3D N={n:>6}: tets={:>7}, elapsed={elapsed_ms:>8.2} ms, ns/(N log2 N)={ns_per_nlogn:>6.1}",
            res.mesh.cell_count()
        );

        if prev_per_nlogn > 0.0 {
            // Confirm near-O(N log N) scaling (not quadratic!): ratio of ns/(N log N) stays bounded.
            assert!(
                ns_per_nlogn < prev_per_nlogn * 2.5,
                "scaling degraded unexpectedly: prev={prev_per_nlogn}, cur={ns_per_nlogn}"
            );
        }

        prev_per_nlogn = ns_per_nlogn;
    }

    // 3. Surface PLC with dense BVH interior seeding + BFS parity classification (no exudation).
    let l_poly = Polygon2D::new(vec![
        [0.0 * millimeter, 0.0 * millimeter],
        [12.0 * millimeter, 0.0 * millimeter],
        [12.0 * millimeter, 4.0 * millimeter],
        [4.0 * millimeter, 4.0 * millimeter],
        [4.0 * millimeter, 12.0 * millimeter],
        [0.0 * millimeter, 12.0 * millimeter],
    ])
    .unwrap();
    let l_plc = SurfacePlc3D::<DieFrame>::prism(
        &l_poly,
        0.0 * millimeter,
        4.0 * millimeter,
        BoundaryTag(1),
        BoundaryTag(2),
        BoundaryTag(3),
    )
    .unwrap();
    let plc_opts = TetGenOptions::new()
        .with_region(RegionId(1))
        .with_interior_grid_spacing(0.5 * millimeter)
        .with_sliver_exudation_passes(0);

    let t_plc = Instant::now();
    let plc_res = tetrahedralize_surface_plc_3d(&l_plc, &plc_opts).unwrap();
    let plc_ms = t_plc.elapsed().as_secs_f64() * 1e3;

    assert_eq!(plc_res.quality.inverted_count, 0);
    assert!(plc_res.boundary_report.is_watertight_manifold);
    assert_eq!(plc_res.boundary_report.euler_characteristic, 2);

    let expected_plc_vol = l_poly.area() * (4.0 * millimeter);
    let plc_rel_err = (plc_res.mesh.total_volume().unwrap() - expected_plc_vol)
        .abs()
        .into_si()
        / expected_plc_vol.into_si();

    assert!(plc_rel_err < 1e-11, "PLC volume err={plc_rel_err}");

    println!(
        "PLC L-prism (0.5mm grid): verts={}, tets={}, elapsed={plc_ms:.2} ms",
        plc_res.mesh.vertex_count(),
        plc_res.mesh.cell_count()
    );
}
