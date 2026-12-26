//! Integration tests for mesh and operators.

use thaum_geometry::f64::*;
use thaum_mesh::{
    BoundaryFace, BoundaryTag, Cell, CellKind, CellScalarField, Mesh, MeshError, NodalScalarField,
    RegionId, SimplicialComplex, StaggeredEdgeField, StaggeredFaceField, StructuredGrid1D,
    StructuredGrid2D, StructuredGrid3D, curl_tetrahedral, div_tetrahedral, grad_tetrahedral,
    grad_triangular,
};

struct World;
impl Frame for World {}

fn pt(x: f64, y: f64, z: f64) -> Point3<World> {
    World::point([x, y, z] * meter)
}

#[test]
fn structured_1d_and_segment_geometry() {
    let grid = StructuredGrid1D::<World>::uniform(
        pt(1.0, 2.0, 3.0),
        World::vector([3.0, 4.0, 0.0].map(Number::from)),
        2.5 * meter,
        4,
    )
    .expect("valid 1D grid");
    let mesh = grid.into_mesh(RegionId(7));

    assert_eq!(mesh.vertex_count(), 5);
    assert_eq!(mesh.cell_count(), 4);
    assert_eq!(mesh.cells()[0].kind(), CellKind::Segment);

    for idx in 0..mesh.cell_count() {
        let len = mesh.cell_length(idx).expect("segment length");
        assert!((len - 2.5 * meter).abs() < 1e-13 * meter);
    }

    let total = mesh.total_length().expect("total length");
    assert!((total - 10.0 * meter).abs() < 1e-13 * meter);

    let c0 = mesh.cell_centroid(0).expect("centroid").coordinates();
    assert!((c0[0] - 1.75 * meter).abs() < 1e-13 * meter);
    assert!((c0[1] - 3.0 * meter).abs() < 1e-13 * meter);
    assert!((c0[2] - 3.0 * meter).abs() < 1e-13 * meter);

    let (bb_min, bb_max) = mesh.bounding_box().expect("bounding box");
    assert!((bb_min.coordinates()[0] - 1.0 * meter).abs() < 1e-13 * meter);
    assert!((bb_max.coordinates()[0] - 7.0 * meter).abs() < 1e-13 * meter);
    assert!((bb_max.coordinates()[1] - 10.0 * meter).abs() < 1e-13 * meter);

    assert_eq!(mesh.cells_in_region(RegionId(7)).count(), 4);
    assert_eq!(mesh.cells_in_region(RegionId(8)).count(), 0);
    assert_eq!(mesh.boundary_faces_with_tag(BoundaryTag(0)).count(), 1);
    assert_eq!(mesh.boundary_faces_with_tag(BoundaryTag(1)).count(), 1);

    let x_grid =
        StructuredGrid1D::<World>::from_axis(Point3::origin(), 0.5 * meter, 3).expect("axis grid");
    assert!((x_grid.cell_center(2).coordinates()[0] - 1.25 * meter).abs() < 1e-13 * meter);
}

#[test]
fn structured_2d_quad_and_triangle_meshes() {
    let grid =
        StructuredGrid2D::<World>::uniform(pt(1.0, -2.0, 0.5), 2.0 * meter, 3.0 * meter, 3, 2)
            .expect("valid 2D grid");

    let quad_mesh = grid.into_quad_mesh(RegionId(1));
    assert_eq!(quad_mesh.vertex_count(), 12);
    assert_eq!(quad_mesh.cell_count(), 6);
    assert_eq!(quad_mesh.cells()[0].kind(), CellKind::Quad);

    for idx in 0..quad_mesh.cell_count() {
        let area = quad_mesh.cell_area(idx).expect("quad area");
        assert!((area - 6.0 * square_meter).abs() < 1e-13 * square_meter);
    }

    let quad_total = quad_mesh.total_area().expect("quad total area");
    assert!((quad_total - 36.0 * square_meter).abs() < 1e-12 * square_meter);

    for tag in 0..4 {
        let count = quad_mesh.boundary_faces_with_tag(BoundaryTag(tag)).count();
        let expected = if tag < 2 { 2 } else { 3 };
        assert_eq!(count, expected);
    }

    let tri_mesh = grid.into_triangle_mesh(RegionId(2));
    assert_eq!(tri_mesh.cell_count(), 12);
    assert_eq!(tri_mesh.cells()[0].kind(), CellKind::Triangle);

    for idx in 0..tri_mesh.cell_count() {
        let area = tri_mesh.cell_area(idx).expect("triangle area");
        assert!((area - 3.0 * square_meter).abs() < 1e-13 * square_meter);
    }

    let tri_total = tri_mesh.total_area().expect("tri total area");
    assert!((tri_total - 36.0 * square_meter).abs() < 1e-12 * square_meter);

    let nodal_t: Vec<TemperatureDifference> = tri_mesh
        .vertices()
        .iter()
        .map(|p| {
            let [x, y, _] = p.coordinates().into_array();
            (4.0 * x.in_unit(meter) - 7.0 * y.in_unit(meter) + 12.0) * delta_kelvin
        })
        .collect();
    let grad_t: Vec<Vector3<TemperatureGradient, World>> =
        grad_triangular(&tri_mesh, &nodal_t).expect("2D grad");

    for g in grad_t {
        assert!((g[0] - 4.0 * kelvin_per_meter).abs() < 1e-12 * kelvin_per_meter);
        assert!((g[1] + 7.0 * kelvin_per_meter).abs() < 1e-12 * kelvin_per_meter);
        assert!(g[2].abs() < 1e-14 * kelvin_per_meter);
    }
}

#[test]
fn structured_3d_hex_and_tet_geometry_regions_and_boundaries() {
    let grid = StructuredGrid3D::<World>::uniform(
        pt(-1.0, 2.0, 0.5),
        2.0 * millimeter,
        3.0 * millimeter,
        5.0 * millimeter,
        2,
        3,
        2,
    )
    .expect("valid 3D grid");

    let hex_mesh = grid.into_hex_mesh(RegionId(10));
    let tet_mesh = grid.into_tetrahedral_mesh(RegionId(20));
    let expected_cube_vol = 30.0e-9 * cubic_meter;
    let expected_total_vol = 12.0 * expected_cube_vol;

    assert_eq!(hex_mesh.cell_count(), 12);
    assert_eq!(tet_mesh.cell_count(), 72);
    assert_eq!(hex_mesh.vertex_count(), 3 * 4 * 3);
    assert_eq!(tet_mesh.vertex_count(), hex_mesh.vertex_count());

    for idx in 0..hex_mesh.cell_count() {
        let vol = hex_mesh.cell_volume(idx).expect("hex volume");
        assert!((vol - expected_cube_vol).abs() < 1e-20 * cubic_meter);
    }

    for idx in 0..tet_mesh.cell_count() {
        let vol = tet_mesh.cell_volume(idx).expect("tet volume");
        assert!((vol - expected_cube_vol / 6.0).abs() < 1e-20 * cubic_meter);
    }

    let hex_total = hex_mesh.total_volume().expect("hex total");
    let tet_total = tet_mesh.total_volume().expect("tet total");
    assert!((hex_total - expected_total_vol).abs() < 1e-19 * cubic_meter);
    assert!((tet_total - expected_total_vol).abs() < 1e-19 * cubic_meter);

    let (min_pt, max_pt) = tet_mesh.bounding_box().expect("bbox");
    assert!((min_pt.coordinates()[0] + 1.0 * meter).abs() < 1e-14 * meter);
    assert!((max_pt.coordinates()[0] - (-1.0 + 4e-3) * meter).abs() < 1e-14 * meter);
    assert!((max_pt.coordinates()[1] - (2.0 + 9e-3) * meter).abs() < 1e-14 * meter);
    assert!((max_pt.coordinates()[2] - (0.5 + 10e-3) * meter).abs() < 1e-14 * meter);

    let expected_normals: [[f64; 3]; 6] = [
        [-1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 0.0, 1.0],
    ];

    for (tag, expected_n) in expected_normals.into_iter().enumerate() {
        let tag = BoundaryTag(tag as u32);
        let hex_face_count = hex_mesh.boundary_faces_with_tag(tag).count();
        let tet_faces: Vec<usize> = tet_mesh
            .boundary_faces_with_tag(tag)
            .map(|(i, _)| i)
            .collect();
        assert_eq!(tet_faces.len(), 2 * hex_face_count);

        for idx in tet_faces {
            let n = tet_mesh
                .boundary_face_unit_normal(idx)
                .expect("face normal");
            for axis in 0..3 {
                assert!((n[axis] - expected_n[axis]).abs() < 1e-13);
            }
        }
    }
}

#[test]
fn p1_tetrahedral_operators_and_gauss_divergence_theorem() {
    let grid = StructuredGrid3D::<World>::uniform(
        pt(0.25, -0.5, 1.0),
        0.4 * meter,
        0.6 * meter,
        0.5 * meter,
        2,
        2,
        2,
    )
    .expect("grid");
    let mesh = grid.into_tetrahedral_mesh(RegionId(0));

    // Voltage -> ElectricFieldStrength with large constant offset.
    let voltages: Vec<Voltage> = mesh
        .vertices()
        .iter()
        .map(|p| {
            let [x, y, z] = p.coordinates().into_array();
            (1.0e5 + 3.5 * x.in_unit(meter) - 2.25 * y.in_unit(meter) + 4.75 * z.in_unit(meter))
                * volt
        })
        .collect();
    let e_grad: Vec<Vector3<ElectricFieldStrength, World>> =
        grad_tetrahedral(&mesh, &voltages).expect("grad voltage");

    for g in e_grad {
        assert!((g[0] - 3.5 * volt_per_meter).abs() < 1e-10 * volt_per_meter);
        assert!((g[1] + 2.25 * volt_per_meter).abs() < 1e-10 * volt_per_meter);
        assert!((g[2] - 4.75 * volt_per_meter).abs() < 1e-10 * volt_per_meter);
    }

    // TemperatureDifference -> TemperatureGradient.
    let temps: Vec<TemperatureDifference> = mesh
        .vertices()
        .iter()
        .map(|p| {
            let [x, y, z] = p.coordinates().into_array();
            (-1.5 * x.in_unit(meter) + 8.0 * y.in_unit(meter) - 0.5 * z.in_unit(meter))
                * delta_kelvin
        })
        .collect();
    let grad_t: Vec<Vector3<TemperatureGradient, World>> =
        grad_tetrahedral(&mesh, &temps).expect("grad temp");

    for g in grad_t {
        assert!((g[0] + 1.5 * kelvin_per_meter).abs() < 1e-12 * kelvin_per_meter);
        assert!((g[1] - 8.0 * kelvin_per_meter).abs() < 1e-12 * kelvin_per_meter);
        assert!((g[2] + 0.5 * kelvin_per_meter).abs() < 1e-12 * kelvin_per_meter);
    }

    // CurrentDensity -> ChargeDensityRate.
    let current_density: Vec<Vector3<CurrentDensity, World>> = mesh
        .vertices()
        .iter()
        .map(|p| {
            let [x, y, z] = p.coordinates().into_array();
            let (xm, ym, zm) = (x.in_unit(meter), y.in_unit(meter), z.in_unit(meter));
            World::vector(
                [2.0 * xm + ym, -3.0 * ym + 4.0 * zm, 6.0 * zm - xm] * ampere_per_square_meter,
            )
        })
        .collect();
    let div_j: Vec<ChargeDensityRate> =
        div_tetrahedral(&mesh, &current_density).expect("div current density");

    for d in div_j {
        assert!((d - 5.0 * ampere_per_cubic_meter).abs() < 1e-12 * ampere_per_cubic_meter);
    }

    // MagneticFieldStrength -> CurrentDensity via curl.
    let h_field: Vec<Vector3<MagneticFieldStrength, World>> = mesh
        .vertices()
        .iter()
        .map(|p| {
            let [x, y, z] = p.coordinates().into_array();
            let (xm, ym, zm) = (x.in_unit(meter), y.in_unit(meter), z.in_unit(meter));
            World::vector(
                [
                    2.0 * ym - 3.0 * zm,
                    5.0 * zm + 4.0 * xm,
                    -7.0 * xm + 6.0 * ym,
                ] * ampere_per_meter,
            )
        })
        .collect();
    let curl_h: Vec<Vector3<CurrentDensity, World>> =
        curl_tetrahedral(&mesh, &h_field).expect("curl H");

    for c in curl_h {
        assert!((c[0] - 1.0 * ampere_per_square_meter).abs() < 1e-12 * ampere_per_square_meter);
        assert!((c[1] - 4.0 * ampere_per_square_meter).abs() < 1e-12 * ampere_per_square_meter);
        assert!((c[2] - 2.0 * ampere_per_square_meter).abs() < 1e-12 * ampere_per_square_meter);
    }

    // Gauss divergence theorem on Irradiance -> VolumetricPowerDensity, both sides in Watts!
    let heat_flux_at = |p: Point3<World>| {
        let [x, y, z] = p.coordinates().into_array();
        let (xm, ym, zm) = (x.in_unit(meter), y.in_unit(meter), z.in_unit(meter));
        World::vector(
            [
                1.5 * xm - 2.0 * ym + 3.0,
                2.5 * ym + zm - 1.0,
                3.0 * zm + 0.5 * xm,
            ] * watt_per_square_meter,
        )
    };
    let nodal_q: Vec<Vector3<Irradiance, World>> =
        mesh.vertices().iter().copied().map(heat_flux_at).collect();
    let div_q: Vec<VolumetricPowerDensity> =
        div_tetrahedral(&mesh, &nodal_q).expect("div irradiance");

    let mut volume_power = 0.0 * watt;
    for (idx, q_vol) in div_q.iter().enumerate() {
        volume_power += *q_vol * mesh.cell_volume(idx).expect("tet vol");
    }

    let mut surface_power = 0.0 * watt;
    for face_idx in 0..mesh.boundary_faces().len() {
        let centroid = mesh
            .boundary_face_centroid(face_idx)
            .expect("face centroid");
        let normal = mesh
            .boundary_face_unit_normal(face_idx)
            .expect("face normal");
        let area = mesh.boundary_face_area(face_idx).expect("face area");
        let flux_normal: Irradiance = heat_flux_at(centroid).dot(normal);
        surface_power += flux_normal * area;
    }

    assert!((volume_power - surface_power).abs() < 1e-12 * watt);
    let expected_power = (7.0 * watt_per_cubic_meter) * mesh.total_volume().expect("total vol");
    assert!((volume_power - expected_power).abs() < 1e-12 * watt);
}

#[test]
fn negatively_oriented_tetrahedron_preserves_operator_signs() {
    // Vertices with inverted orientation (swapped v2 and v3).
    let vertices = vec![
        pt(0.0, 0.0, 0.0),
        pt(1.0, 0.0, 0.0),
        pt(0.0, 0.0, 1.0),
        pt(0.0, 1.0, 0.0),
    ];
    let cells = vec![Cell::tetrahedron([0, 1, 2, 3], RegionId(0))];
    let mesh = Mesh::new(vertices, cells, Vec::new()).expect("valid inverted tet");

    let vol = mesh.cell_volume(0).expect("vol");
    assert!((vol - (1.0 / 6.0) * cubic_meter).abs() < 1e-14 * cubic_meter);

    let voltages = [0.0 * volt, 2.0 * volt, 5.0 * volt, 3.0 * volt];
    let grad = grad_tetrahedral(&mesh, &voltages).expect("grad");
    assert!((grad[0][0] - 2.0 * volt_per_meter).abs() < 1e-13 * volt_per_meter);
    assert!((grad[0][1] - 3.0 * volt_per_meter).abs() < 1e-13 * volt_per_meter);
    assert!((grad[0][2] - 5.0 * volt_per_meter).abs() < 1e-13 * volt_per_meter);
}

#[test]
fn simplicial_dec_exact_de_rham_on_perturbed_irregular_mesh() {
    let grid = StructuredGrid3D::<World>::uniform(
        Point3::origin(),
        1.0 * meter,
        1.2 * meter,
        0.9 * meter,
        3,
        2,
        2,
    )
    .expect("grid");
    let base = grid.into_tetrahedral_mesh(RegionId(0));

    // Perturb every vertex deterministically so edge lengths, face areas, and tet volumes are
    // all irregular while remaining well-conditioned.
    let perturbed_vertices: Vec<Point3<World>> = base
        .vertices()
        .iter()
        .enumerate()
        .map(|(idx, &p)| {
            let [x, y, z] = p.coordinates().into_array();
            let t = (idx as f64) + 1.0;
            let dx = 0.07 * (t * 1.13).sin();
            let dy = 0.08 * (t * 2.31).cos();
            let dz = 0.06 * (t * 0.79).sin();
            pt(
                x.in_unit(meter) + dx,
                y.in_unit(meter) + dy,
                z.in_unit(meter) + dz,
            )
        })
        .collect();

    let mesh = Mesh::new(
        perturbed_vertices,
        base.cells().to_vec(),
        base.boundary_faces().to_vec(),
    )
    .expect("perturbed tetrahedral mesh");

    let complex = SimplicialComplex::from_tetrahedral_mesh(&mesh).expect("DEC complex");
    assert_eq!(complex.tetrahedra().len(), mesh.cell_count());
    assert!(!complex.edges().is_empty());
    assert!(!complex.faces().is_empty());

    // Arbitrary nonlinear magnetic scalar potential psi -> H = grad(psi) -> J = curl(H) == 0.
    let psi: Vec<Current> = complex
        .vertices()
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let [x, y, z] = p.coordinates().into_array();
            let (xm, ym, zm) = (x.in_unit(meter), y.in_unit(meter), z.in_unit(meter));
            (xm * xm - 2.3 * ym * zm + (i as f64 * 0.7).sin() * 1.5) * ampere
        })
        .collect();

    let h_from_grad: Vec<MagneticFieldStrength> = complex.grad_edges(&psi).expect("grad_edges");
    let j_from_curl: Vec<CurrentDensity> = complex.curl_faces(&h_from_grad).expect("curl_faces");

    for &j in &j_from_curl {
        assert!(j.abs() < 1e-14 * ampere_per_square_meter);
    }

    // Arbitrary nonlinear edge H -> J = curl(H) -> div(J) == 0.
    let h_arbitrary: Vec<MagneticFieldStrength> = (0..complex.edges().len())
        .map(|e| {
            let t = (e as f64) * 0.37 + 0.5;
            (t.sin() * 3.2 - (t * 1.7).cos() * 1.9) * ampere_per_meter
        })
        .collect();
    let j_from_h: Vec<CurrentDensity> = complex.curl_faces(&h_arbitrary).expect("curl_faces");
    let div_j: Vec<ChargeDensityRate> = complex.div_cells(&j_from_h).expect("div_cells");

    for &d in &div_j {
        assert!(
            d.abs() < 1e-13 * ampere_per_cubic_meter,
            "div(curl(H)) residual too large: {}",
            d.in_unit(ampere_per_cubic_meter),
        );
    }

    let h_edge_circ: Vec<Current> = complex
        .integrate_edges(&h_arbitrary)
        .expect("integrate H edges");
    let d1_h: Vec<Current> = complex.d1_cochain(&h_edge_circ).expect("d1(H)");
    let d2_d1_h: Vec<Current> = complex.d2_cochain(&d1_h).expect("d2(d1(H))");

    for &net_i in &d2_d1_h {
        assert!(net_i.abs() < 1e-14 * ampere);
    }

    // Kirchhoff loop law for Voltage -> ElectricFieldStrength -> edge Voltage -> d1 == 0.
    let voltages: Vec<Voltage> = (0..complex.vertices().len())
        .map(|i| (((i as f64) * 1.23).cos() * 12.0 + 0.5 * (i as f64)) * volt)
        .collect();
    let e_edges: Vec<ElectricFieldStrength> = complex.grad_edges(&voltages).expect("grad_edges V");
    let edge_drops: Vec<Voltage> = complex.integrate_edges(&e_edges).expect("integrate_edges");
    let loop_emfs: Vec<Voltage> = complex.d1_cochain(&edge_drops).expect("d1_cochain");

    for &emf in &loop_emfs {
        assert!(emf.abs() < 1e-14 * volt);
    }

    // Exact Stokes recovery on irregular faces for affine H = (2y - 3z, 5z + 4x, -7x + 6y).
    let h_affine_edges: Vec<MagneticFieldStrength> = (0..complex.edges().len())
        .map(|e| {
            let [x, y, z] = complex
                .edge_midpoint(e)
                .expect("mid")
                .coordinates()
                .into_array();
            let (xm, ym, zm) = (x.in_unit(meter), y.in_unit(meter), z.in_unit(meter));
            let h_vec = World::vector(
                [
                    2.0 * ym - 3.0 * zm,
                    5.0 * zm + 4.0 * xm,
                    -7.0 * xm + 6.0 * ym,
                ] * ampere_per_meter,
            );
            h_vec.dot(complex.edge_tangent(e).expect("tangent"))
        })
        .collect();
    let j_affine_faces = complex
        .curl_faces(&h_affine_edges)
        .expect("affine curl_faces");
    let expected_curl = World::vector([1.0, 4.0, 2.0] * ampere_per_square_meter);

    for (f_idx, &j_n) in j_affine_faces.iter().enumerate() {
        let expected_n = expected_curl.dot(complex.face_normal(f_idx).expect("normal"));
        assert!((j_n - expected_n).abs() < 1e-12 * ampere_per_square_meter);
    }

    // Exact Gauss divergence recovery on irregular tets for affine q = (2x - y, 3y + 4z, -z + 5x).
    let q_affine_faces: Vec<Irradiance> = (0..complex.faces().len())
        .map(|f| {
            let [x, y, z] = complex
                .face_centroid(f)
                .expect("centroid")
                .coordinates()
                .into_array();
            let (xm, ym, zm) = (x.in_unit(meter), y.in_unit(meter), z.in_unit(meter));
            let q_vec = World::vector(
                [2.0 * xm - ym, 3.0 * ym + 4.0 * zm, -zm + 5.0 * xm] * watt_per_square_meter,
            );
            q_vec.dot(complex.face_normal(f).expect("normal"))
        })
        .collect();
    let div_q_cells: Vec<VolumetricPowerDensity> = complex
        .div_cells(&q_affine_faces)
        .expect("affine div_cells");

    for &dq in &div_q_cells {
        assert!((dq - 4.0 * watt_per_cubic_meter).abs() < 1e-12 * watt_per_cubic_meter);
    }
}

#[test]
fn staggered_yee_grid_exact_de_rham_and_polynomial_recovery() {
    let grid = StructuredGrid3D::<World>::uniform(
        pt(0.5, -1.0, 0.25),
        0.5 * meter,
        1.0 * meter,
        0.25 * meter,
        3,
        4,
        2,
    )
    .expect("yee grid");

    // Nonlinear scalar potential -> curl(grad(psi)) == 0 to < 1e-15.
    let psi = NodalScalarField::from_grid_fn(&grid, |p| {
        let [x, y, z] = p.coordinates().into_array();
        let (xm, ym, zm) = (x.in_unit(meter), y.in_unit(meter), z.in_unit(meter));
        (xm.sin() * (ym * ym + 1.0) + (2.0 * zm).cos() * xm) * ampere
    });
    let h_grad = grid.grad_staggered(&psi).expect("grad_staggered");
    let j_zero = grid.curl_staggered(&h_grad).expect("curl_staggered");

    for &v in j_zero.x().iter().chain(j_zero.y()).chain(j_zero.z()) {
        assert!(v.abs() < 1e-15 * ampere_per_square_meter);
    }

    // Nonlinear edge field -> div(curl(H)) == 0 to < 1e-15.
    let h_nonlin = StaggeredEdgeField::from_grid_fn(&grid, |p| {
        let [x, y, z] = p.coordinates().into_array();
        let (xm, ym, zm) = (x.in_unit(meter), y.in_unit(meter), z.in_unit(meter));
        World::vector(
            [
                (xm * ym).sin() + zm * zm,
                (ym + 2.0 * zm).cos() - xm,
                xm * ym * zm + xm.cos(),
            ] * ampere_per_meter,
        )
    });
    let j_curl = grid.curl_staggered(&h_nonlin).expect("curl_staggered");
    let div_zero = grid.div_staggered(&j_curl).expect("div_staggered");

    for &v in div_zero.values() {
        assert!(v.abs() < 1e-15 * ampere_per_cubic_meter);
    }

    // Non-power-of-two spacings also preserve discrete de Rham identities to < 1e-14.
    let non_dyadic = StructuredGrid3D::<World>::uniform(
        Point3::origin(),
        0.3 * meter,
        0.7 * meter,
        1.1 * meter,
        3,
        3,
        2,
    )
    .expect("non-dyadic grid");
    let psi2 = NodalScalarField::from_grid_fn(&non_dyadic, |p| {
        let [x, y, z] = p.coordinates().into_array();
        let (xm, ym, zm) = (x.in_unit(meter), y.in_unit(meter), z.in_unit(meter));
        (xm * ym * zm + (xm + ym).sin()) * ampere
    });
    let j2 = non_dyadic
        .curl_staggered(&non_dyadic.grad_staggered(&psi2).expect("grad"))
        .expect("curl");

    for &v in j2.x().iter().chain(j2.y()).chain(j2.z()) {
        assert!(v.abs() < 1e-14 * ampere_per_square_meter);
    }

    // Quadratic Irradiance field divergence is recovered exactly at every cell center.
    let q_faces = StaggeredFaceField::from_grid_fn(&grid, |p| {
        let [x, y, z] = p.coordinates().into_array();
        let (xm, ym, zm) = (x.in_unit(meter), y.in_unit(meter), z.in_unit(meter));
        World::vector(
            [2.0 * xm * xm + ym, -1.5 * ym * ym + zm, 0.5 * zm * zm - xm] * watt_per_square_meter,
        )
    });
    let div_q = grid.div_staggered(&q_faces).expect("div irradiance");

    for k in 0..grid.nz() {
        for j in 0..grid.ny() {
            for i in 0..grid.nx() {
                let [cx, cy, cz] = grid.cell_center(i, j, k).coordinates().into_array();
                let (xm, ym, zm) = (cx.in_unit(meter), cy.in_unit(meter), cz.in_unit(meter));
                let expected = (4.0 * xm - 3.0 * ym + zm) * watt_per_cubic_meter;
                let actual = *div_q.get(i, j, k).expect("cell value");
                assert!((actual - expected).abs() < 1e-13 * watt_per_cubic_meter);
            }
        }
    }
}

#[test]
fn validation_and_error_rejection() {
    // Empty mesh.
    assert_eq!(
        Mesh::<World>::new(Vec::new(), Vec::new(), Vec::new()).unwrap_err(),
        MeshError::EmptyMesh
    );

    // Out-of-range vertex index.
    assert_eq!(
        Mesh::new(
            vec![pt(0.0, 0.0, 0.0), pt(1.0, 0.0, 0.0)],
            vec![Cell::segment([0, 5], RegionId(0))],
            Vec::new(),
        )
        .unwrap_err(),
        MeshError::InvalidVertexIndex {
            index: 5,
            vertex_count: 2,
        }
    );

    // Duplicate vertex in cell.
    assert_eq!(
        Mesh::new(
            vec![pt(0.0, 0.0, 0.0), pt(1.0, 0.0, 0.0), pt(0.0, 1.0, 0.0)],
            vec![Cell::triangle([0, 1, 1], RegionId(0))],
            Vec::new(),
        )
        .unwrap_err(),
        MeshError::DuplicateCellVertex
    );

    // Non-finite vertex.
    assert_eq!(
        Mesh::new(
            vec![pt(f64::NAN, 0.0, 0.0), pt(1.0, 0.0, 0.0)],
            vec![Cell::segment([0, 1], RegionId(0))],
            Vec::new(),
        )
        .unwrap_err(),
        MeshError::NonFiniteCoordinate
    );

    // Coplanar zero-volume tetrahedron.
    assert_eq!(
        Mesh::new(
            vec![
                pt(0.0, 0.0, 0.0),
                pt(1.0, 0.0, 0.0),
                pt(0.0, 1.0, 0.0),
                pt(0.5, 0.5, 0.0),
            ],
            vec![Cell::tetrahedron([0, 1, 2, 3], RegionId(0))],
            Vec::new(),
        )
        .unwrap_err(),
        MeshError::DegenerateCell { cell_index: 0 }
    );

    // Bowtie quad rejected as degenerate.
    assert_eq!(
        Mesh::new(
            vec![
                pt(0.0, 0.0, 0.0),
                pt(1.0, 1.0, 0.0),
                pt(1.0, 0.0, 0.0),
                pt(0.0, 1.0, 0.0),
            ],
            vec![Cell::quad([0, 1, 2, 3], RegionId(0))],
            Vec::new(),
        )
        .unwrap_err(),
        MeshError::DegenerateCell { cell_index: 0 }
    );

    // Non-positive spacing and zero grid dims.
    assert_eq!(
        StructuredGrid3D::<World>::uniform(
            Point3::origin(),
            0.0 * meter,
            1.0 * meter,
            1.0 * meter,
            1,
            1,
            1,
        )
        .unwrap_err(),
        MeshError::NonPositiveSpacing
    );
    assert_eq!(
        StructuredGrid3D::<World>::uniform(
            Point3::origin(),
            1.0 * meter,
            1.0 * meter,
            1.0 * meter,
            0,
            1,
            1,
        )
        .unwrap_err(),
        MeshError::InvalidGridDimensions
    );

    // Field length mismatch, non-finite field, and unsupported cell kind.
    let grid = StructuredGrid3D::<World>::uniform(
        Point3::origin(),
        1.0 * meter,
        1.0 * meter,
        1.0 * meter,
        1,
        1,
        1,
    )
    .expect("unit grid");
    let tet_mesh = grid.into_tetrahedral_mesh(RegionId(0));
    let hex_mesh = grid.into_hex_mesh(RegionId(0));

    assert_eq!(
        grad_tetrahedral(&tet_mesh, &[0.0 * volt; 3]).unwrap_err(),
        MeshError::FieldLengthMismatch {
            expected: 8,
            actual: 3,
        }
    );
    assert_eq!(
        grad_tetrahedral(&tet_mesh, &[f64::INFINITY * volt; 8]).unwrap_err(),
        MeshError::NonFiniteCoordinate
    );
    assert_eq!(
        grad_tetrahedral(&hex_mesh, &[0.0 * volt; 8]).unwrap_err(),
        MeshError::UnsupportedCellKind {
            expected: "Tetrahedron",
            actual: CellKind::Hexahedron,
        }
    );
    assert_eq!(
        SimplicialComplex::from_tetrahedral_mesh(&hex_mesh).unwrap_err(),
        MeshError::UnsupportedCellKind {
            expected: "Tetrahedron",
            actual: CellKind::Hexahedron,
        }
    );
    assert_eq!(
        tet_mesh.cell_area(0).unwrap_err(),
        MeshError::UnsupportedCellKind {
            expected: "Triangle or Quad",
            actual: CellKind::Tetrahedron,
        }
    );
    assert_eq!(
        tet_mesh.cell_volume(999).unwrap_err(),
        MeshError::InvalidCellIndex {
            index: 999,
            cell_count: 6,
        }
    );

    // Boundary face with out-of-range vertex index.
    assert_eq!(
        Mesh::new(
            vec![pt(0.0, 0.0, 0.0), pt(1.0, 0.0, 0.0)],
            vec![Cell::segment([0, 1], RegionId(0))],
            vec![BoundaryFace::point(9, BoundaryTag(0))],
        )
        .unwrap_err(),
        MeshError::InvalidVertexIndex {
            index: 9,
            vertex_count: 2,
        }
    );

    // Staggered field length mismatch.
    assert_eq!(
        NodalScalarField::<Voltage, World>::new(2, 2, 2, vec![0.0 * volt; 5]).unwrap_err(),
        MeshError::FieldLengthMismatch {
            expected: 8,
            actual: 5,
        }
    );
    assert_eq!(
        CellScalarField::<ChargeDensityRate, World>::new(2, 2, 2, Vec::new()).unwrap_err(),
        MeshError::FieldLengthMismatch {
            expected: 8,
            actual: 0,
        }
    );
    assert_eq!(
        StaggeredEdgeField::<MagneticFieldStrength, World>::new(
            1,
            1,
            1,
            vec![0.0 * ampere_per_meter; 2],
            vec![0.0 * ampere_per_meter; 4],
            vec![0.0 * ampere_per_meter; 4],
        )
        .unwrap_err(),
        MeshError::FieldLengthMismatch {
            expected: 4,
            actual: 2,
        }
    );
}

#[cfg(feature = "serde")]
#[test]
fn serde_round_trip_and_invariant_validation() {
    let grid3 = StructuredGrid3D::<World>::uniform(
        pt(1.0, -2.0, 3.0),
        0.5 * meter,
        0.25 * meter,
        0.125 * meter,
        2,
        1,
        2,
    )
    .expect("grid3");
    let mesh = grid3.into_tetrahedral_mesh(RegionId(42));

    let mesh_json = serde_json::to_string(&mesh).expect("serialize mesh");
    let mesh_back: Mesh<World> = serde_json::from_str(&mesh_json).expect("deserialize mesh");
    assert_eq!(mesh, mesh_back);

    let grid_json = serde_json::to_string(&grid3).expect("serialize grid3");
    let grid_back: StructuredGrid3D<World> =
        serde_json::from_str(&grid_json).expect("deserialize grid3");
    assert_eq!(grid3, grid_back);

    let grid1 =
        StructuredGrid1D::<World>::from_axis(pt(0.0, 1.0, 2.0), 0.5 * meter, 4).expect("grid1");
    let grid1_json = serde_json::to_string(&grid1).expect("serialize grid1");
    let grid1_back: StructuredGrid1D<World> =
        serde_json::from_str(&grid1_json).expect("deserialize grid1");
    assert_eq!(grid1, grid1_back);

    let grid2 =
        StructuredGrid2D::<World>::uniform(pt(0.0, 0.0, 1.0), 0.5 * meter, 1.0 * meter, 2, 3)
            .expect("grid2");
    let grid2_json = serde_json::to_string(&grid2).expect("serialize grid2");
    let grid2_back: StructuredGrid2D<World> =
        serde_json::from_str(&grid2_json).expect("deserialize grid2");
    assert_eq!(grid2, grid2_back);

    let nodal = NodalScalarField::from_grid_fn(&grid3, |p| {
        let x = p.coordinates()[0].in_unit(meter);
        x * volt
    });
    let nodal_json = serde_json::to_string(&nodal).expect("serialize nodal");
    let nodal_back: NodalScalarField<Voltage, World> =
        serde_json::from_str(&nodal_json).expect("deserialize nodal");
    assert_eq!(nodal, nodal_back);

    let edges = grid3.grad_staggered(&nodal).expect("grad");
    let edges_json = serde_json::to_string(&edges).expect("serialize edges");
    let edges_back: StaggeredEdgeField<ElectricFieldStrength, World> =
        serde_json::from_str(&edges_json).expect("deserialize edges");
    assert_eq!(edges, edges_back);

    let faces = StaggeredFaceField::from_grid_fn(&grid3, |_| {
        World::vector([1.0, 2.0, 3.0] * ampere_per_square_meter)
    });
    let faces_json = serde_json::to_string(&faces).expect("serialize faces");
    let faces_back: StaggeredFaceField<CurrentDensity, World> =
        serde_json::from_str(&faces_json).expect("deserialize faces");
    assert_eq!(faces, faces_back);

    let cells = grid3.div_staggered(&faces).expect("div");
    let cells_json = serde_json::to_string(&cells).expect("serialize cells");
    let cells_back: CellScalarField<ChargeDensityRate, World> =
        serde_json::from_str(&cells_json).expect("deserialize cells");
    assert_eq!(cells, cells_back);

    // Corrupt mesh (empty cells) must be rejected on deserialization.
    let bad_json = r#"{"vertices":[["0 m","0 m","0 m"]],"cells":[],"boundary_faces":[]}"#;
    assert!(serde_json::from_str::<Mesh<World>>(bad_json).is_err());
}
