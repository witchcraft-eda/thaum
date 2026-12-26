//! Integration tests for layer stack extrusion.

use thaum::{Accumulator, Coordinate};
use thaum_geometry::f64::*;
use thaum_mesh::{
    BoundaryTag, Cell, CellVertices, LayerExtrusionSpec, Mesh, MeshError, Polygon2D, RectMaskBox,
    RegionId, SimplicialComplex, StackLayerSpec, StructuredGrid3D, check_watertight_surface,
    extrude_polygon_to_tetrahedra, extrude_rectilinear_stack, grad_tetrahedral,
    triangulate_polygon_2d,
};

struct ChipFrame;
impl Frame for ChipFrame {}

fn point_si(point: Point3<ChipFrame>) -> [f64; 3] {
    point.coordinates().into_array().map(Coordinate::into_si)
}

fn signed_tet_volume_si(mesh: &Mesh<ChipFrame>, cell_idx: usize) -> f64 {
    let verts = mesh.vertices();
    let [i0, i1, i2, i3] = match mesh.cells()[cell_idx].vertices {
        CellVertices::Tetrahedron(idx) => idx,
        other => panic!("expected Tetrahedron cell, got {other:?}"),
    };

    let p0 = point_si(verts[i0]);
    let p1 = point_si(verts[i1]);
    let p2 = point_si(verts[i2]);
    let p3 = point_si(verts[i3]);

    let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
    let e3 = [p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2]];

    let c23 = [
        e2[1] * e3[2] - e2[2] * e3[1],
        e2[2] * e3[0] - e2[0] * e3[2],
        e2[0] * e3[1] - e2[1] * e3[0],
    ];

    (e1[0] * c23[0] + e1[1] * c23[1] + e1[2] * c23[2]) / 6.0
}

fn assert_all_tets_positively_oriented(mesh: &Mesh<ChipFrame>) {
    assert!(mesh.cell_count() > 0);

    for idx in 0..mesh.cell_count() {
        let vol = signed_tet_volume_si(mesh, idx);
        assert!(
            vol > 0.0,
            "tetrahedron {idx} is inverted or degenerate: signed_vol = {vol}"
        );
    }
}

fn assert_dec_exact_sequence(mesh: &Mesh<ChipFrame>, check_absolute_si: bool) {
    let complex = SimplicialComplex::from_tetrahedral_mesh(mesh)
        .expect("extruded mesh must build a valid SimplicialComplex");

    let phi: Vec<Current> = (0..complex.vertices().len())
        .map(|i| {
            let x = (i as f64) + 1.0;
            (x.sin() * 1.3 - (x * 0.41).cos() * 0.7) * ampere
        })
        .collect();

    let h_grad: Vec<MagneticFieldStrength> = complex
        .grad_edges(&phi)
        .expect("grad_edges must succeed on extruded complex");
    let j_curl: Vec<CurrentDensity> = complex
        .curl_faces(&h_grad)
        .expect("curl_faces must succeed on extruded complex");

    let max_phi = phi
        .iter()
        .map(|v| v.into_si().abs())
        .fold(0.0_f64, f64::max)
        .max(1.0);

    for (face_idx, &j) in j_curl.iter().enumerate() {
        let face_area = complex.face_areas()[face_idx].into_si();
        let residual = (j.into_si() * face_area).abs() / max_phi;

        assert!(
            residual < 1e-13,
            "curl(grad(phi)) flux residual too large on face {face_idx}: {residual}"
        );

        if check_absolute_si {
            assert!(
                j.abs() < 1e-13 * ampere_per_square_meter,
                "curl(grad(phi)) SI residual too large on face {face_idx}: {j:?}"
            );
        }
    }

    let h_arb: Vec<MagneticFieldStrength> = (0..complex.edges().len())
        .map(|e| {
            let x = (e as f64) + 1.0;
            (x.cos() * 1.9 + (x * 0.73).sin() * 0.8) * ampere_per_meter
        })
        .collect();

    let j_from_h: Vec<CurrentDensity> = complex
        .curl_faces(&h_arb)
        .expect("curl_faces must succeed on arbitrary edge field");
    let div_j: Vec<ChargeDensityRate> = complex
        .div_cells(&j_from_h)
        .expect("div_cells must succeed on extruded complex");

    let max_edge_current = h_arb
        .iter()
        .zip(complex.edge_lengths())
        .map(|(&h, &len)| (h.into_si() * len.into_si()).abs())
        .fold(0.0_f64, f64::max)
        .max(1e-30);

    for (cell_idx, &dj) in div_j.iter().enumerate() {
        let cell_vol = complex.cell_volumes()[cell_idx].into_si();
        let residual = (dj.into_si() * cell_vol).abs() / max_edge_current;

        assert!(
            residual < 1e-13,
            "div(curl(H)) cell flux residual too large on cell {cell_idx}: {residual}"
        );

        if check_absolute_si {
            assert!(
                dj.abs() < 1e-13 * ampere_per_cubic_meter,
                "div(curl(H)) SI residual too large on cell {cell_idx}: {dj:?}"
            );
        }
    }
}

fn assert_polygon_extrusion_invariants(
    polygon: &Polygon2D,
    spec: &LayerExtrusionSpec,
    expected_area: Area,
    check_absolute_si: bool,
) {
    let area = polygon.area();
    assert!(
        (area - expected_area).abs() < 1e-12 * expected_area,
        "polygon area mismatch: got {area:?}, expected {expected_area:?}"
    );

    let triangles = triangulate_polygon_2d(polygon).expect("triangulation must succeed");
    assert_eq!(triangles.len(), polygon.len() - 2);

    let mesh: Mesh<ChipFrame> =
        extrude_polygon_to_tetrahedra(polygon, spec).expect("extrusion must succeed");

    let expected_tets = 3 * (polygon.len() - 2) * spec.z_subdivisions;
    assert_eq!(mesh.cell_count(), expected_tets);
    assert_eq!(
        mesh.vertex_count(),
        polygon.len() * (spec.z_subdivisions + 1)
    );

    assert_all_tets_positively_oriented(&mesh);

    let expected_volume = area * spec.thickness;
    let total_volume = mesh.total_volume().expect("total_volume must succeed");
    assert!(
        (total_volume - expected_volume).abs() < 1e-12 * expected_volume,
        "extruded volume mismatch: got {total_volume:?}, expected {expected_volume:?}"
    );

    let report = check_watertight_surface(&mesh).expect("watertightness audit must succeed");
    assert!(report.is_watertight_manifold, "report = {report:?}");
    assert_eq!(report.open_edges, 0);
    assert_eq!(report.non_manifold_edges, 0);
    assert_eq!(report.orientation_mismatches, 0);
    assert_eq!(report.euler_characteristic, 2);
    assert_eq!(mesh.boundary_faces().len(), report.boundary_faces);

    // Check bottom and top tagged boundary areas and outward unit normals.
    let mut bottom_area = Accumulator::<Area>::new();
    let mut top_area = Accumulator::<Area>::new();

    for (face_idx, _) in mesh.boundary_faces_with_tag(spec.bottom_tag) {
        bottom_area.add(mesh.boundary_face_area(face_idx).unwrap());
        let n = mesh.boundary_face_unit_normal(face_idx).unwrap();
        assert!((n[2] + 1.0).abs() < 1e-12);
    }

    for (face_idx, _) in mesh.boundary_faces_with_tag(spec.top_tag) {
        top_area.add(mesh.boundary_face_area(face_idx).unwrap());
        let n = mesh.boundary_face_unit_normal(face_idx).unwrap();
        assert!((n[2] - 1.0).abs() < 1e-12);
    }

    for (face_idx, _) in mesh.boundary_faces_with_tag(spec.side_tag) {
        let n = mesh.boundary_face_unit_normal(face_idx).unwrap();
        assert!(n[2].abs() < 1e-12);
    }

    assert!((bottom_area.total() - expected_area).abs() < 1e-12 * expected_area);
    assert!((top_area.total() - expected_area).abs() < 1e-12 * expected_area);

    assert_dec_exact_sequence(&mesh, check_absolute_si);
}

#[test]
fn extrude_rectangle_polygon_watertight_and_exact_dec() {
    let rect = Polygon2D::rectangle(0.0 * meter, 0.0 * meter, 4.0 * meter, 3.0 * meter)
        .expect("valid rectangle");

    assert_eq!(rect.len(), 4);
    assert!(!rect.is_empty());
    assert_eq!(
        rect.bounding_box(),
        ([0.0 * meter, 0.0 * meter], [4.0 * meter, 3.0 * meter])
    );

    let spec = LayerExtrusionSpec::new(1.0 * meter, 2.0 * meter, RegionId(10))
        .with_z_subdivisions(2)
        .with_boundary_tags(BoundaryTag(10), BoundaryTag(11), BoundaryTag(12));

    assert_polygon_extrusion_invariants(&rect, &spec, 12.0 * square_meter, true);
}

#[test]
fn extrude_concave_l_shape_with_cw_normalization_and_duplicate_cleanup() {
    // Clockwise L-shape with consecutive and closing duplicate vertices.
    let cw_l_shape = Polygon2D::new(vec![
        [0.0 * meter, 0.0 * meter],
        [0.0 * meter, 4.0 * meter],
        [2.0 * meter, 4.0 * meter],
        [2.0 * meter, 4.0 * meter],
        [2.0 * meter, 2.0 * meter],
        [4.0 * meter, 2.0 * meter],
        [4.0 * meter, 0.0 * meter],
        [0.0 * meter, 0.0 * meter],
    ])
    .expect("CW L-shape should normalize cleanly to CCW");

    assert_eq!(cw_l_shape.len(), 6);

    let spec =
        LayerExtrusionSpec::new(0.0 * meter, 1.5 * meter, RegionId(2)).with_z_subdivisions(3);

    assert_polygon_extrusion_invariants(&cw_l_shape, &spec, 12.0 * square_meter, true);
}

#[test]
fn extrude_concave_u_shape_polygon() {
    let u_shape = Polygon2D::new(vec![
        [0.0 * meter, 0.0 * meter],
        [6.0 * meter, 0.0 * meter],
        [6.0 * meter, 4.0 * meter],
        [4.0 * meter, 4.0 * meter],
        [4.0 * meter, 2.0 * meter],
        [2.0 * meter, 2.0 * meter],
        [2.0 * meter, 4.0 * meter],
        [0.0 * meter, 4.0 * meter],
    ])
    .expect("valid concave U-shape");

    assert_eq!(u_shape.len(), 8);

    let spec =
        LayerExtrusionSpec::new(-0.5 * meter, 2.0 * meter, RegionId(3)).with_z_subdivisions(2);

    assert_polygon_extrusion_invariants(&u_shape, &spec, 20.0 * square_meter, true);
}

#[test]
fn extrude_octagonal_rf_spiral_turns_from_i64_dbu() {
    // 8-vertex concave chamfered RF spiral turn in integer nanometer DBUs (CW input).
    let spiral_turn_cw_dbu: [[i64; 2]; 8] = [
        [0, 0],
        [0, 2_000],
        [5_000, 2_000],
        [6_000, 3_000],
        [6_000, 8_000],
        [8_000, 8_000],
        [8_000, 2_000],
        [6_000, 0],
    ];

    let spiral_turn = Polygon2D::from_i64_dbu(&spiral_turn_cw_dbu, 1.0 * nanometer)
        .expect("valid 8-vertex RF spiral turn");

    assert_eq!(spiral_turn.len(), 8);

    let spiral_spec = LayerExtrusionSpec::new(2.0 * micrometer, 1.2 * micrometer, RegionId(7))
        .with_z_subdivisions(2);

    assert_polygon_extrusion_invariants(
        &spiral_turn,
        &spiral_spec,
        26.5 * square_micrometer,
        false,
    );

    // 8-vertex convex octagonal RF inductor pad in integer millimeter DBUs (CW input).
    let octagon_cw_dbu: [[i64; 2]; 8] = [
        [2, 0],
        [0, 2],
        [0, 8],
        [2, 10],
        [8, 10],
        [10, 8],
        [10, 2],
        [8, 0],
    ];

    let octagon = Polygon2D::from_i64_dbu(&octagon_cw_dbu, 1.0 * meter)
        .expect("valid 8-vertex octagonal pad");

    assert_eq!(octagon.len(), 8);

    let oct_spec =
        LayerExtrusionSpec::new(0.0 * meter, 3.0 * meter, RegionId(8)).with_z_subdivisions(2);

    assert_polygon_extrusion_invariants(&octagon, &oct_spec, 92.0 * square_meter, true);
}

#[test]
fn extrude_five_layer_pdk_rectilinear_stack_volumes_field_and_dec() {
    const SUBSTRATE: RegionId = RegionId(1);
    const ILD: RegionId = RegionId(2);
    const METAL1: RegionId = RegionId(3);
    const VIA1: RegionId = RegionId(4);
    const METAL2: RegionId = RegionId(5);

    let domain_x = (0.0 * micrometer, 10.0 * micrometer);
    let domain_y = (0.0 * micrometer, 8.0 * micrometer);

    let m1_bar = RectMaskBox::new(
        1.0 * micrometer,
        3.0 * micrometer,
        9.0 * micrometer,
        5.0 * micrometer,
        METAL1,
    )
    .expect("valid M1 bar");

    let via1_plug = RectMaskBox::from_i64_dbu(4_000, 3_500, 6_000, 4_500, 1.0 * nanometer, VIA1)
        .expect("valid Via1 DBU box");

    let m2_bar = RectMaskBox::new(
        4.0 * micrometer,
        1.0 * micrometer,
        6.0 * micrometer,
        7.0 * micrometer,
        METAL2,
    )
    .expect("valid M2 bar");

    let layers = [
        StackLayerSpec::new(0.0 * micrometer, 2.0 * micrometer, SUBSTRATE).with_z_subdivisions(2),
        StackLayerSpec::new(2.0 * micrometer, 0.5 * micrometer, ILD),
        StackLayerSpec::new(2.5 * micrometer, 0.5 * micrometer, ILD)
            .with_z_subdivisions(2)
            .with_shapes(vec![m1_bar]),
        StackLayerSpec::new(3.0 * micrometer, 0.5 * micrometer, ILD).with_shapes(vec![via1_plug]),
        StackLayerSpec::new(3.5 * micrometer, 1.0 * micrometer, ILD)
            .with_z_subdivisions(2)
            .with_shapes(vec![m2_bar]),
    ];

    let mesh: Mesh<ChipFrame> =
        extrude_rectilinear_stack(domain_x, domain_y, &layers).expect("valid 5-layer PDK stack");

    assert_all_tets_positively_oriented(&mesh);

    let report = check_watertight_surface(&mesh).expect("watertightness audit must succeed");
    assert!(report.is_watertight_manifold, "report = {report:?}");
    assert_eq!(report.open_edges, 0);
    assert_eq!(report.non_manifold_edges, 0);
    assert_eq!(report.orientation_mismatches, 0);
    assert_eq!(report.euler_characteristic, 2);
    assert_eq!(mesh.boundary_faces().len(), report.boundary_faces);

    // Verify exact per-region volumes and total volume conservation.
    let region_volume = |region: RegionId| -> Volume {
        let mut acc = Accumulator::<Volume>::new();

        for (cell_idx, _) in mesh.cells_in_region(region) {
            acc.add(mesh.cell_volume(cell_idx).expect("valid tet volume"));
        }

        acc.total()
    };

    let expected_sub = (80.0 * square_micrometer) * (2.0 * micrometer);
    let expected_ild = (80.0 * square_micrometer) * (0.5 * micrometer)
        + (64.0 * square_micrometer) * (0.5 * micrometer)
        + (78.0 * square_micrometer) * (0.5 * micrometer)
        + (68.0 * square_micrometer) * (1.0 * micrometer);
    let expected_m1 = (16.0 * square_micrometer) * (0.5 * micrometer);
    let expected_v1 = (2.0 * square_micrometer) * (0.5 * micrometer);
    let expected_m2 = (12.0 * square_micrometer) * (1.0 * micrometer);

    let v_sub = region_volume(SUBSTRATE);
    let v_ild = region_volume(ILD);
    let v_m1 = region_volume(METAL1);
    let v_v1 = region_volume(VIA1);
    let v_m2 = region_volume(METAL2);

    assert!((v_sub - expected_sub).abs() < 1e-12 * expected_sub);
    assert!((v_ild - expected_ild).abs() < 1e-12 * expected_ild);
    assert!((v_m1 - expected_m1).abs() < 1e-12 * expected_m1);
    assert!((v_v1 - expected_v1).abs() < 1e-12 * expected_v1);
    assert!((v_m2 - expected_m2).abs() < 1e-12 * expected_m2);

    let total_volume = mesh.total_volume().expect("total_volume must succeed");
    let region_sum = v_sub + v_ild + v_m1 + v_v1 + v_m2;
    let domain_volume = (80.0 * square_micrometer) * (4.5 * micrometer);

    assert!((total_volume - region_sum).abs() < 1e-12 * domain_volume);
    assert!((total_volume - domain_volume).abs() < 1e-12 * domain_volume);

    // Recover exact uniform vertical electric field E_z = delta_v / H with P1 grad_tetrahedral.
    let stack_height = 4.5 * micrometer;
    let delta_v = 1.8 * volt;
    let expected_ez: ElectricFieldStrength = delta_v / stack_height;

    let nodal_v: Vec<Voltage> = mesh
        .vertices()
        .iter()
        .map(|p| {
            let [_, _, z] = p.coordinates().into_array();
            expected_ez * z
        })
        .collect();

    let grad_v: Vec<Vector3<ElectricFieldStrength, ChipFrame>> =
        grad_tetrahedral(&mesh, &nodal_v).expect("grad_tetrahedral must succeed");

    for g in grad_v {
        assert!(g[0].abs() < 1e-12 * expected_ez);
        assert!(g[1].abs() < 1e-12 * expected_ez);
        assert!((g[2] - expected_ez).abs() < 1e-12 * expected_ez);
    }

    // Verify exact discrete de Rham sequence div(curl(H)) == 0 and curl(grad(phi)) == 0.
    assert_dec_exact_sequence(&mesh, false);
}

#[test]
fn rectilinear_stack_later_shape_overrides_earlier_shape() {
    const BG: RegionId = RegionId(0);
    const FIRST: RegionId = RegionId(1);
    const OVERRIDE: RegionId = RegionId(2);

    let base_box = RectMaskBox::new(0.0 * meter, 0.0 * meter, 4.0 * meter, 4.0 * meter, FIRST)
        .expect("valid base box");
    let top_box = RectMaskBox::new(1.0 * meter, 1.0 * meter, 3.0 * meter, 3.0 * meter, OVERRIDE)
        .expect("valid override box");

    let layers =
        [StackLayerSpec::new(0.0 * meter, 1.0 * meter, BG).with_shapes(vec![base_box, top_box])];

    let mesh: Mesh<ChipFrame> = extrude_rectilinear_stack(
        (0.0 * meter, 5.0 * meter),
        (0.0 * meter, 5.0 * meter),
        &layers,
    )
    .expect("valid overlapping layer stack");

    let region_vol = |r: RegionId| -> Volume {
        let mut acc = Accumulator::<Volume>::new();

        for (idx, _) in mesh.cells_in_region(r) {
            acc.add(mesh.cell_volume(idx).unwrap());
        }

        acc.total()
    };

    assert!((region_vol(OVERRIDE) - 4.0 * cubic_meter).abs() < 1e-12 * cubic_meter);
    assert!((region_vol(FIRST) - 12.0 * cubic_meter).abs() < 1e-12 * cubic_meter);
    assert!((region_vol(BG) - 9.0 * cubic_meter).abs() < 1e-12 * cubic_meter);

    assert_dec_exact_sequence(&mesh, true);
}

#[test]
fn validation_rejects_invalid_polygons_extrusions_and_stacks() {
    // Fewer than 3 vertices (including duplicate collapse).
    assert!(matches!(
        Polygon2D::new(vec![]),
        Err(MeshError::DegenerateCell { .. })
    ));
    assert!(matches!(
        Polygon2D::new(vec![[0.0 * meter, 0.0 * meter], [1.0 * meter, 0.0 * meter]]),
        Err(MeshError::DegenerateCell { .. })
    ));
    assert!(matches!(
        Polygon2D::new(vec![
            [0.0 * meter, 0.0 * meter],
            [1.0 * meter, 0.0 * meter],
            [1.0 * meter, 0.0 * meter],
            [0.0 * meter, 0.0 * meter],
        ]),
        Err(MeshError::DegenerateCell { .. })
    ));

    // Non-finite coordinates.
    assert!(matches!(
        Polygon2D::new(vec![
            [f64::NAN * meter, 0.0 * meter],
            [1.0 * meter, 0.0 * meter],
            [0.0 * meter, 1.0 * meter],
        ]),
        Err(MeshError::NonFiniteCoordinate)
    ));

    // Collinear zero-area polygon.
    assert!(matches!(
        Polygon2D::new(vec![
            [0.0 * meter, 0.0 * meter],
            [1.0 * meter, 0.0 * meter],
            [2.0 * meter, 0.0 * meter],
        ]),
        Err(MeshError::DegenerateCell { .. })
    ));

    // Self-intersecting symmetric and asymmetric bowtie polygons.
    assert!(matches!(
        Polygon2D::new(vec![
            [0.0 * meter, 0.0 * meter],
            [2.0 * meter, 2.0 * meter],
            [0.0 * meter, 2.0 * meter],
            [2.0 * meter, 0.0 * meter],
        ]),
        Err(MeshError::DegenerateCell { .. })
    ));
    assert!(matches!(
        Polygon2D::new(vec![
            [0.0 * meter, 0.0 * meter],
            [3.0 * meter, 3.0 * meter],
            [0.0 * meter, 2.0 * meter],
            [2.0 * meter, 0.0 * meter],
        ]),
        Err(MeshError::DegenerateCell { .. })
    ));

    // Self-touching figure-8 and 180-degree edge foldback.
    assert!(matches!(
        Polygon2D::new(vec![
            [0.0 * meter, 0.0 * meter],
            [1.0 * meter, 0.0 * meter],
            [1.0 * meter, 1.0 * meter],
            [2.0 * meter, 1.0 * meter],
            [2.0 * meter, 2.0 * meter],
            [1.0 * meter, 2.0 * meter],
            [1.0 * meter, 1.0 * meter],
            [0.0 * meter, 1.0 * meter],
        ]),
        Err(MeshError::DegenerateCell { .. })
    ));
    assert!(matches!(
        Polygon2D::new(vec![
            [0.0 * meter, 0.0 * meter],
            [2.0 * meter, 0.0 * meter],
            [1.0 * meter, 0.0 * meter],
            [1.0 * meter, 1.0 * meter],
            [0.0 * meter, 1.0 * meter],
        ]),
        Err(MeshError::DegenerateCell { .. })
    ));

    // Non-positive thickness and zero z_subdivisions.
    let valid_rect =
        Polygon2D::rectangle(0.0 * meter, 0.0 * meter, 1.0 * meter, 1.0 * meter).unwrap();

    let zero_thick = LayerExtrusionSpec::new(0.0 * meter, 0.0 * meter, RegionId(0));
    assert!(matches!(
        extrude_polygon_to_tetrahedra::<ChipFrame>(&valid_rect, &zero_thick),
        Err(MeshError::NonPositiveSpacing)
    ));

    let neg_thick = LayerExtrusionSpec::new(0.0 * meter, -1.0 * meter, RegionId(0));
    assert!(matches!(
        extrude_polygon_to_tetrahedra::<ChipFrame>(&valid_rect, &neg_thick),
        Err(MeshError::NonPositiveSpacing)
    ));

    let zero_sub =
        LayerExtrusionSpec::new(0.0 * meter, 1.0 * meter, RegionId(0)).with_z_subdivisions(0);
    assert!(matches!(
        extrude_polygon_to_tetrahedra::<ChipFrame>(&valid_rect, &zero_sub),
        Err(MeshError::InvalidGridDimensions)
    ));

    // Non-contiguous Z-stack (gap, overlap, empty, zero subdivisions).
    let domain_x = (0.0 * micrometer, 5.0 * micrometer);
    let domain_y = (0.0 * micrometer, 5.0 * micrometer);

    assert!(matches!(
        extrude_rectilinear_stack::<ChipFrame>(domain_x, domain_y, &[]),
        Err(MeshError::EmptyMesh)
    ));

    let gapped = [
        StackLayerSpec::new(0.0 * micrometer, 1.0 * micrometer, RegionId(1)),
        StackLayerSpec::new(1.2 * micrometer, 1.0 * micrometer, RegionId(2)),
    ];
    assert!(matches!(
        extrude_rectilinear_stack::<ChipFrame>(domain_x, domain_y, &gapped),
        Err(MeshError::InvalidGridDimensions)
    ));

    let overlapping = [
        StackLayerSpec::new(0.0 * micrometer, 1.0 * micrometer, RegionId(1)),
        StackLayerSpec::new(0.8 * micrometer, 1.0 * micrometer, RegionId(2)),
    ];
    assert!(matches!(
        extrude_rectilinear_stack::<ChipFrame>(domain_x, domain_y, &overlapping),
        Err(MeshError::InvalidGridDimensions)
    ));

    let zero_stack_sub = [
        StackLayerSpec::new(0.0 * micrometer, 1.0 * micrometer, RegionId(1)).with_z_subdivisions(0),
    ];
    assert!(matches!(
        extrude_rectilinear_stack::<ChipFrame>(domain_x, domain_y, &zero_stack_sub),
        Err(MeshError::InvalidGridDimensions)
    ));
}

#[test]
fn watertightness_auditor_detects_overlapping_tets_and_rejects_hex_meshes() {
    // Two overlapping tetrahedra sharing the same face on the same side -> orientation mismatch.
    let vertices = vec![
        ChipFrame::point([0.0, 0.0, 0.0] * meter),
        ChipFrame::point([1.0, 0.0, 0.0] * meter),
        ChipFrame::point([0.0, 1.0, 0.0] * meter),
        ChipFrame::point([0.0, 0.0, 1.0] * meter),
        ChipFrame::point([0.2, 0.2, 2.0] * meter),
    ];

    let cells = vec![
        Cell::tetrahedron([0, 1, 2, 3], RegionId(0)),
        Cell::tetrahedron([0, 1, 2, 4], RegionId(0)),
    ];

    let bad_mesh = Mesh::new(vertices, cells, Vec::new()).expect("individual tets are valid");
    let report = check_watertight_surface(&bad_mesh).expect("audit runs on tet mesh");

    assert!(!report.is_watertight_manifold);
    assert!(report.orientation_mismatches > 0);

    // Hexahedral meshes are rejected by the tetrahedral watertightness auditor.
    let hex_mesh = StructuredGrid3D::<ChipFrame>::uniform(
        Point3::origin(),
        1.0 * meter,
        1.0 * meter,
        1.0 * meter,
        1,
        1,
        1,
    )
    .unwrap()
    .into_hex_mesh(RegionId(0));

    assert!(matches!(
        check_watertight_surface(&hex_mesh),
        Err(MeshError::UnsupportedCellKind { .. })
    ));
}

#[cfg(feature = "serde")]
#[test]
fn extrusion_types_roundtrip_serde() {
    let polygon = Polygon2D::rectangle(
        0.0 * micrometer,
        0.0 * micrometer,
        2.0 * micrometer,
        3.0 * micrometer,
    )
    .expect("valid polygon");
    let poly_json = serde_json::to_string(&polygon).expect("serialize Polygon2D");
    let poly_back: Polygon2D = serde_json::from_str(&poly_json).expect("deserialize Polygon2D");
    assert_eq!(polygon, poly_back);

    let spec = LayerExtrusionSpec::new(0.0 * micrometer, 1.0 * micrometer, RegionId(4))
        .with_z_subdivisions(3);
    let spec_json = serde_json::to_string(&spec).expect("serialize LayerExtrusionSpec");
    let spec_back: LayerExtrusionSpec =
        serde_json::from_str(&spec_json).expect("deserialize LayerExtrusionSpec");
    assert_eq!(spec, spec_back);

    let mask = RectMaskBox::new(
        0.5 * micrometer,
        0.5 * micrometer,
        1.5 * micrometer,
        2.5 * micrometer,
        RegionId(9),
    )
    .expect("valid RectMaskBox");
    let layer = StackLayerSpec::new(0.0 * micrometer, 0.5 * micrometer, RegionId(1))
        .with_shapes(vec![mask]);
    let layer_json = serde_json::to_string(&layer).expect("serialize StackLayerSpec");
    let layer_back: StackLayerSpec =
        serde_json::from_str(&layer_json).expect("deserialize StackLayerSpec");
    assert_eq!(layer, layer_back);
}
