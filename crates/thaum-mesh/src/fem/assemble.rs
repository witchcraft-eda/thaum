//! Global finite-element matrix assemblers, Discrete Exterior Calculus (DEC) Hodge stars,
//! manufactured-solution error norms, and Hiptmair–Xu AMS preconditioner operator export.
//!
//! All routines are `#![no_std]` + `alloc` and `#![forbid(unsafe_code)]`, directly consuming
//! validated tetrahedral [`Mesh`]es and [`SimplicialComplex`]es while preserving exact discrete
//! de Rham complex commutativity (`C * G = 0`, `D * C = 0`, `K_curl * G = 0`, `K_div * C = 0`).

use alloc::vec;
use alloc::vec::Vec;

use thaum::{Coordinate, Elementary};

use crate::fem::basis::{
    H1Order, NedelecOrder, TetGeometry, TetQuadratureOrder, h1_p1_element_mass,
    h1_p1_element_stiffness_and_mass, h1_p2_basis_gradients, h1_p2_basis_values,
    h1_p2_element_stiffness_and_mass, nedelec_first_basis_curls, nedelec_first_basis_values,
    nedelec_first_element_curl_curl_and_mass, nedelec_first_element_mass,
    nedelec_second_basis_values, nedelec_second_basis_values_and_curls,
    nedelec_second_element_curl_curl_and_mass, raviart_thomas_basis_values_and_divs,
    raviart_thomas_element_div_and_mass, raviart_thomas_element_mass, tet_quadrature_rule,
};
use crate::fem::sparse::{CooBuilder, SparseCsrMatrix};
use crate::mesh::{CellVertices, Mesh, MeshError, RegionId, dot3, point_si, sub3};
use crate::operators::SimplicialComplex;

/// Symmetric lookup table mapping a pair of distinct local tet vertex indices `(u, v)` to the
/// corresponding local edge slot in `TET_LOCAL_EDGES = [[0,1],[0,2],[0,3],[1,2],[1,3],[2,3]]`.
const LOCAL_EDGE_SLOT: [[usize; 4]; 4] = [
    [usize::MAX, 0, 1, 2],
    [0, usize::MAX, 3, 4],
    [1, 3, usize::MAX, 5],
    [2, 4, 5, usize::MAX],
];

#[inline]
fn find_local_vertex(tv: [usize; 4], global_v: usize) -> Option<usize> {
    if tv[0] == global_v {
        Some(0)
    } else if tv[1] == global_v {
        Some(1)
    } else if tv[2] == global_v {
        Some(2)
    } else if tv[3] == global_v {
        Some(3)
    } else {
        None
    }
}

/// Extract per-tetrahedron local-to-global edge IDs and orientation signs directly from
/// [`SimplicialComplex`]'s `d2_incidence` and `d1_incidence` tables in `O(1)` without maps or
/// heap allocations.
#[inline]
fn extract_tet_edges_only<F>(
    complex: &SimplicialComplex<F>,
    tv: [usize; 4],
    cell_index: usize,
) -> Result<([usize; 6], [f64; 6]), MeshError> {
    let faces = complex.faces();
    let d1 = complex.d1_incidence();
    let d2_row = &complex.d2_incidence()[cell_index];

    let mut edge_ids = [0_usize; 6];
    let mut edge_signs = [1.0_f64; 6];
    let mut seen_edges = 0_u8;

    // Any 3 of a tetrahedron's 4 faces cover all 6 edges.
    for &(face_id, _) in &d2_row[..3] {
        let [fa, fb, fc] = faces[face_id];
        let la = find_local_vertex(tv, fa).ok_or(MeshError::DegenerateCell { cell_index })?;
        let lb = find_local_vertex(tv, fb).ok_or(MeshError::DegenerateCell { cell_index })?;
        let lc = find_local_vertex(tv, fc).ok_or(MeshError::DegenerateCell { cell_index })?;

        let d1_row = d1[face_id];
        let face_edges = [
            (lb, lc, d1_row[0].0),
            (la, lc, d1_row[1].0),
            (la, lb, d1_row[2].0),
        ];

        for (u, v, edge_id) in face_edges {
            let slot = LOCAL_EDGE_SLOT[u][v];

            if slot >= 6 {
                return Err(MeshError::DegenerateCell { cell_index });
            }

            edge_ids[slot] = edge_id;
            edge_signs[slot] = if u < v { 1.0 } else { -1.0 };
            seen_edges |= 1_u8 << slot;
        }
    }

    if seen_edges != 0b11_1111 {
        return Err(MeshError::DegenerateCell { cell_index });
    }

    Ok((edge_ids, edge_signs))
}

/// Extract per-tetrahedron local-to-global face IDs and outward Raviart–Thomas orientation signs
/// directly from [`SimplicialComplex::d2_incidence`] in `O(1)` without `orient3d_exact` calls or
/// heap allocations.
#[inline]
fn extract_tet_faces_only<F>(
    complex: &SimplicialComplex<F>,
    tv: [usize; 4],
    cell_index: usize,
) -> Result<([usize; 4], [f64; 4]), MeshError> {
    let faces = complex.faces();
    let d2_row = &complex.d2_incidence()[cell_index];

    let mut face_ids = [0_usize; 4];
    let mut face_signs = [1.0_f64; 4];
    let mut seen_faces = 0_u8;

    for &(face_id, d2_sign) in d2_row {
        let [fa, fb, fc] = faces[face_id];
        let la = find_local_vertex(tv, fa).ok_or(MeshError::DegenerateCell { cell_index })?;
        let lb = find_local_vertex(tv, fb).ok_or(MeshError::DegenerateCell { cell_index })?;
        let lc = find_local_vertex(tv, fc).ok_or(MeshError::DegenerateCell { cell_index })?;

        if la == lb || la == lc || lb == lc {
            return Err(MeshError::DegenerateCell { cell_index });
        }

        let slot = 6 - la - lb - lc;

        face_ids[slot] = face_id;
        face_signs[slot] = f64::from(d2_sign);
        seen_faces |= 1_u8 << slot;
    }

    if seen_faces != 0b1111 {
        return Err(MeshError::DegenerateCell { cell_index });
    }

    Ok((face_ids, face_signs))
}

/// Per-tetrahedron edge and face topology required for 2nd-order `H(curl)` Nédélec elements.
struct TetEdgesAndFaces {
    edge_ids: [usize; 6],
    edge_signs: [f64; 6],
    face_ids: [usize; 4],
    face_perms: [[usize; 3]; 4],
}

/// Extract edge IDs, edge signs, face IDs, and globally sorted local face vertex permutations
/// directly from [`SimplicialComplex`]'s incidence tables in `O(1)` without heap allocations.
#[inline]
fn extract_tet_edges_and_faces<F>(
    complex: &SimplicialComplex<F>,
    tv: [usize; 4],
    cell_index: usize,
) -> Result<TetEdgesAndFaces, MeshError> {
    let faces = complex.faces();
    let d1 = complex.d1_incidence();
    let d2_row = &complex.d2_incidence()[cell_index];

    let mut edge_ids = [0_usize; 6];
    let mut edge_signs = [1.0_f64; 6];
    let mut face_ids = [0_usize; 4];
    let mut face_perms = [[0_usize; 3]; 4];
    let mut seen_edges = 0_u8;
    let mut seen_faces = 0_u8;

    for (idx, &(face_id, _)) in d2_row.iter().enumerate() {
        let [fa, fb, fc] = faces[face_id];
        let la = find_local_vertex(tv, fa).ok_or(MeshError::DegenerateCell { cell_index })?;
        let lb = find_local_vertex(tv, fb).ok_or(MeshError::DegenerateCell { cell_index })?;
        let lc = find_local_vertex(tv, fc).ok_or(MeshError::DegenerateCell { cell_index })?;

        if la == lb || la == lc || lb == lc {
            return Err(MeshError::DegenerateCell { cell_index });
        }

        let slot = 6 - la - lb - lc;

        face_ids[slot] = face_id;
        face_perms[slot] = [la, lb, lc];
        seen_faces |= 1_u8 << slot;

        if idx < 3 {
            let d1_row = d1[face_id];
            let face_edges = [
                (lb, lc, d1_row[0].0),
                (la, lc, d1_row[1].0),
                (la, lb, d1_row[2].0),
            ];

            for (u, v, edge_id) in face_edges {
                let e_slot = LOCAL_EDGE_SLOT[u][v];

                if e_slot >= 6 {
                    return Err(MeshError::DegenerateCell { cell_index });
                }

                edge_ids[e_slot] = edge_id;
                edge_signs[e_slot] = if u < v { 1.0 } else { -1.0 };
                seen_edges |= 1_u8 << e_slot;
            }
        }
    }

    if seen_faces != 0b1111 || seen_edges != 0b11_1111 {
        return Err(MeshError::DegenerateCell { cell_index });
    }

    Ok(TetEdgesAndFaces {
        edge_ids,
        edge_signs,
        face_ids,
        face_perms,
    })
}

#[inline]
fn h1_p2_local_dofs(tv: [usize; 4], edge_ids: [usize; 6], n_verts: usize) -> [usize; 10] {
    [
        tv[0],
        tv[1],
        tv[2],
        tv[3],
        n_verts + edge_ids[0],
        n_verts + edge_ids[1],
        n_verts + edge_ids[2],
        n_verts + edge_ids[3],
        n_verts + edge_ids[4],
        n_verts + edge_ids[5],
    ]
}

#[inline]
fn nedelec_second_local_dofs(topo: &TetEdgesAndFaces, n_edges: usize) -> [usize; 20] {
    let base_f = 2 * n_edges;

    [
        topo.edge_ids[0],
        topo.edge_ids[1],
        topo.edge_ids[2],
        topo.edge_ids[3],
        topo.edge_ids[4],
        topo.edge_ids[5],
        n_edges + topo.edge_ids[0],
        n_edges + topo.edge_ids[1],
        n_edges + topo.edge_ids[2],
        n_edges + topo.edge_ids[3],
        n_edges + topo.edge_ids[4],
        n_edges + topo.edge_ids[5],
        base_f + 2 * topo.face_ids[0],
        base_f + 2 * topo.face_ids[0] + 1,
        base_f + 2 * topo.face_ids[1],
        base_f + 2 * topo.face_ids[1] + 1,
        base_f + 2 * topo.face_ids[2],
        base_f + 2 * topo.face_ids[2] + 1,
        base_f + 2 * topo.face_ids[3],
        base_f + 2 * topo.face_ids[3] + 1,
    ]
}

fn validate_tet_mesh_matches_complex<F>(
    mesh: &Mesh<F>,
    complex: &SimplicialComplex<F>,
) -> Result<(), MeshError> {
    if mesh.vertex_count() != complex.vertices().len()
        || mesh.cell_count() != complex.tetrahedra().len()
    {
        return Err(MeshError::FieldLengthMismatch {
            expected: complex.tetrahedra().len(),
            actual: mesh.cell_count(),
        });
    }

    for cell in mesh.cells() {
        if !matches!(cell.vertices, CellVertices::Tetrahedron(_)) {
            return Err(MeshError::UnsupportedCellKind {
                expected: "Tetrahedron",
                actual: cell.kind(),
            });
        }
    }

    Ok(())
}

/// Extract sorted exterior boundary vertex indices, edge indices, and face indices from a
/// conforming tetrahedral [`SimplicialComplex`].
///
/// An exterior face is any face incident to exactly one tetrahedron in `complex`; exterior edges
/// and vertices are all edges and vertices lying on at least one exterior face.
pub fn exterior_boundary_entities<F>(
    complex: &SimplicialComplex<F>,
) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let mut face_counts = vec![0_u8; complex.faces().len()];

    for row in complex.d2_incidence() {
        for &(face_idx, _) in row {
            face_counts[face_idx] = face_counts[face_idx].saturating_add(1);
        }
    }

    let mut bnd_faces = Vec::new();
    let mut is_bnd_edge = vec![false; complex.edges().len()];
    let mut is_bnd_vert = vec![false; complex.vertices().len()];

    for (face_idx, &count) in face_counts.iter().enumerate() {
        if count == 1 {
            bnd_faces.push(face_idx);

            for &(edge_idx, _) in &complex.d1_incidence()[face_idx] {
                is_bnd_edge[edge_idx] = true;
            }

            for &v in &complex.faces()[face_idx] {
                is_bnd_vert[v] = true;
            }
        }
    }

    let bnd_verts = is_bnd_vert
        .iter()
        .enumerate()
        .filter_map(|(i, &b)| b.then_some(i))
        .collect();
    let bnd_edges = is_bnd_edge
        .iter()
        .enumerate()
        .filter_map(|(i, &b)| b.then_some(i))
        .collect();

    (bnd_verts, bnd_edges, bnd_faces)
}

/// Exterior boundary DOF indices for a global `H^1` space (`P1` or `P2`).
pub fn h1_boundary_dofs<F>(complex: &SimplicialComplex<F>, order: H1Order) -> Vec<usize> {
    let (bnd_verts, bnd_edges, _) = exterior_boundary_entities(complex);

    match order {
        H1Order::First => bnd_verts,
        H1Order::Second => {
            let n_verts = complex.vertices().len();
            let mut dofs = bnd_verts;

            for e in bnd_edges {
                dofs.push(n_verts + e);
            }

            dofs
        }
    }
}

/// Exterior PEC tangential boundary DOF indices for a global `H(curl)` Nédélec space
/// (1st or 2nd order).
pub fn nedelec_boundary_dofs<F>(complex: &SimplicialComplex<F>, order: NedelecOrder) -> Vec<usize> {
    let (_, bnd_edges, bnd_faces) = exterior_boundary_entities(complex);

    match order {
        NedelecOrder::First => bnd_edges,
        NedelecOrder::Second => {
            let n_edges = complex.edges().len();
            let mut dofs = Vec::with_capacity(2 * bnd_edges.len() + 2 * bnd_faces.len());

            for &e in &bnd_edges {
                dofs.push(e);
            }

            for &e in &bnd_edges {
                dofs.push(n_edges + e);
            }

            for &f in &bnd_faces {
                dofs.push(2 * n_edges + 2 * f);
                dofs.push(2 * n_edges + 2 * f + 1);
            }

            dofs.sort_unstable();
            dofs
        }
    }
}

/// Exterior normal-flux boundary DOF indices for a global `H(div)` Raviart–Thomas `RT_0` space.
pub fn raviart_thomas_boundary_dofs<F>(complex: &SimplicialComplex<F>) -> Vec<usize> {
    let (_, _, bnd_faces) = exterior_boundary_entities(complex);
    bnd_faces
}

/// Total number of global DOFs in an `H^1` (`P1` or `P2`) space on `complex`.
#[inline]
pub fn h1_dof_count<F>(complex: &SimplicialComplex<F>, order: H1Order) -> usize {
    match order {
        H1Order::First => complex.vertices().len(),
        H1Order::Second => complex.vertices().len() + complex.edges().len(),
    }
}

/// Total number of global DOFs in an `H(curl)` Nédélec (1st or 2nd order) space on `complex`.
#[inline]
pub fn nedelec_dof_count<F>(complex: &SimplicialComplex<F>, order: NedelecOrder) -> usize {
    match order {
        NedelecOrder::First => complex.edges().len(),
        NedelecOrder::Second => 2 * complex.edges().len() + 2 * complex.faces().len(),
    }
}

/// Total number of global DOFs in an `H(div)` Raviart–Thomas `RT_0` space on `complex`.
#[inline]
pub fn raviart_thomas_dof_count<F>(complex: &SimplicialComplex<F>) -> usize {
    complex.faces().len()
}

// ---------------------------------------------------------------------------
// Global H^1 Assemblers & Error Norms
// ---------------------------------------------------------------------------

/// Assemble global `H^1` (`P1` or `P2`) weighted stiffness `S` and mass `M` matrices in CSR format:
///
/// - `S_{ij} = Σ_K α(region_K) ∫_K ∇φ_i · ∇φ_j dV`
/// - `M_{ij} = Σ_K β(region_K) ∫_K φ_i φ_j dV`
///
/// # Errors
///
/// Returns [`MeshError::UnsupportedCellKind`] if any cell is not a tetrahedron,
/// [`MeshError::FieldLengthMismatch`] if `mesh` and `complex` disagree,
/// [`MeshError::NonFiniteCoordinate`] if any material weight is non-finite, or
/// [`MeshError::DegenerateCell`] if a tetrahedron is singular.
pub fn assemble_h1_stiffness_and_mass<F>(
    mesh: &Mesh<F>,
    complex: &SimplicialComplex<F>,
    order: H1Order,
    stiffness_weight: impl Fn(RegionId) -> f64,
    mass_weight: impl Fn(RegionId) -> f64,
) -> Result<(SparseCsrMatrix, SparseCsrMatrix), MeshError> {
    validate_tet_mesh_matches_complex(mesh, complex)?;

    let n_verts = complex.vertices().len();
    let n_dofs = h1_dof_count(complex, order);
    let n_loc = match order {
        H1Order::First => 4,
        H1Order::Second => 10,
    };

    let mut s_coo = CooBuilder::with_capacity(n_dofs, n_dofs, mesh.cell_count() * n_loc * n_loc);
    let mut m_coo = CooBuilder::with_capacity(n_dofs, n_dofs, mesh.cell_count() * n_loc * n_loc);
    let verts = mesh.vertices();

    match order {
        H1Order::First => {
            for (cell_index, cell) in mesh.cells().iter().enumerate() {
                let CellVertices::Tetrahedron(tv) = cell.vertices else {
                    return Err(MeshError::UnsupportedCellKind {
                        expected: "Tetrahedron",
                        actual: cell.kind(),
                    });
                };

                let alpha = stiffness_weight(cell.region);
                let beta = mass_weight(cell.region);

                if !alpha.is_finite() || !beta.is_finite() {
                    return Err(MeshError::NonFiniteCoordinate);
                }

                let coords = [
                    point_si(verts[tv[0]]),
                    point_si(verts[tv[1]]),
                    point_si(verts[tv[2]]),
                    point_si(verts[tv[3]]),
                ];
                let geom = TetGeometry::from_vertices(coords, cell_index)?;
                let (mut loc_s, mut loc_m) = h1_p1_element_stiffness_and_mass(&geom);

                for v in &mut loc_s {
                    *v *= alpha;
                }

                for v in &mut loc_m {
                    *v *= beta;
                }

                s_coo.add_local_matrix(&tv, &loc_s);
                m_coo.add_local_matrix(&tv, &loc_m);
            }
        }
        H1Order::Second => {
            for (cell_index, cell) in mesh.cells().iter().enumerate() {
                let CellVertices::Tetrahedron(tv) = cell.vertices else {
                    return Err(MeshError::UnsupportedCellKind {
                        expected: "Tetrahedron",
                        actual: cell.kind(),
                    });
                };

                let alpha = stiffness_weight(cell.region);
                let beta = mass_weight(cell.region);

                if !alpha.is_finite() || !beta.is_finite() {
                    return Err(MeshError::NonFiniteCoordinate);
                }

                let coords = [
                    point_si(verts[tv[0]]),
                    point_si(verts[tv[1]]),
                    point_si(verts[tv[2]]),
                    point_si(verts[tv[3]]),
                ];
                let geom = TetGeometry::from_vertices(coords, cell_index)?;
                let (edge_ids, _) = extract_tet_edges_only(complex, tv, cell_index)?;
                let dofs = h1_p2_local_dofs(tv, edge_ids, n_verts);
                let (mut loc_s, mut loc_m) = h1_p2_element_stiffness_and_mass(&geom);

                for v in &mut loc_s {
                    *v *= alpha;
                }

                for v in &mut loc_m {
                    *v *= beta;
                }

                s_coo.add_local_matrix(&dofs, &loc_s);
                m_coo.add_local_matrix(&dofs, &loc_m);
            }
        }
    }

    Ok((s_coo.build()?, m_coo.build()?))
}

/// Assemble the global `H^1` load vector `b_i = ∫_Ω f(x) φ_i(x) dV` using high-order quadrature.
///
/// # Errors
///
/// Returns [`MeshError::UnsupportedCellKind`], [`MeshError::FieldLengthMismatch`],
/// [`MeshError::DegenerateCell`], or [`MeshError::NonFiniteCoordinate`] if the source function
/// returns a non-finite value.
pub fn assemble_h1_load<F>(
    mesh: &Mesh<F>,
    complex: &SimplicialComplex<F>,
    order: H1Order,
    quad_order: TetQuadratureOrder,
    rhs: impl Fn([f64; 3], RegionId) -> f64,
) -> Result<Vec<f64>, MeshError> {
    validate_tet_mesh_matches_complex(mesh, complex)?;

    let n_verts = complex.vertices().len();
    let n_dofs = h1_dof_count(complex, order);
    let mut b = vec![0.0_f64; n_dofs];
    let qpts = tet_quadrature_rule(quad_order);
    let verts = mesh.vertices();

    match order {
        H1Order::First => {
            for (cell_index, cell) in mesh.cells().iter().enumerate() {
                let CellVertices::Tetrahedron(tv) = cell.vertices else {
                    return Err(MeshError::UnsupportedCellKind {
                        expected: "Tetrahedron",
                        actual: cell.kind(),
                    });
                };

                let coords = [
                    point_si(verts[tv[0]]),
                    point_si(verts[tv[1]]),
                    point_si(verts[tv[2]]),
                    point_si(verts[tv[3]]),
                ];
                let geom = TetGeometry::from_vertices(coords, cell_index)?;

                for qp in qpts {
                    let x = geom.map_barycentric(qp.bary);
                    let f_val = rhs(x, cell.region);

                    if !f_val.is_finite() {
                        return Err(MeshError::NonFiniteCoordinate);
                    }

                    let w = geom.volume * qp.weight * f_val;

                    for loc_i in 0..4 {
                        b[tv[loc_i]] += w * qp.bary[loc_i];
                    }
                }
            }
        }
        H1Order::Second => {
            for (cell_index, cell) in mesh.cells().iter().enumerate() {
                let CellVertices::Tetrahedron(tv) = cell.vertices else {
                    return Err(MeshError::UnsupportedCellKind {
                        expected: "Tetrahedron",
                        actual: cell.kind(),
                    });
                };

                let coords = [
                    point_si(verts[tv[0]]),
                    point_si(verts[tv[1]]),
                    point_si(verts[tv[2]]),
                    point_si(verts[tv[3]]),
                ];
                let geom = TetGeometry::from_vertices(coords, cell_index)?;
                let (edge_ids, _) = extract_tet_edges_only(complex, tv, cell_index)?;
                let dofs = h1_p2_local_dofs(tv, edge_ids, n_verts);

                for qp in qpts {
                    let x = geom.map_barycentric(qp.bary);
                    let f_val = rhs(x, cell.region);

                    if !f_val.is_finite() {
                        return Err(MeshError::NonFiniteCoordinate);
                    }

                    let w = geom.volume * qp.weight * f_val;
                    let phi = h1_p2_basis_values(qp.bary);

                    for loc_i in 0..10 {
                        b[dofs[loc_i]] += w * phi[loc_i];
                    }
                }
            }
        }
    }

    Ok(b)
}

/// Evaluate exact `(L2_error, H1_seminorm_error)` of a computed `H^1` solution vector against an
/// analytical reference solution `(exact_u, exact_grad_u)`.
///
/// # Errors
///
/// Returns [`MeshError::FieldLengthMismatch`] if `dofs.len()` does not match the `H^1` DOF count,
/// or any geometry validation error.
pub fn h1_solution_errors<F>(
    mesh: &Mesh<F>,
    complex: &SimplicialComplex<F>,
    order: H1Order,
    dofs: &[f64],
    quad_order: TetQuadratureOrder,
    exact_u: impl Fn([f64; 3]) -> f64,
    exact_grad_u: impl Fn([f64; 3]) -> [f64; 3],
) -> Result<(f64, f64), MeshError> {
    validate_tet_mesh_matches_complex(mesh, complex)?;

    let expected = h1_dof_count(complex, order);

    if dofs.len() != expected {
        return Err(MeshError::FieldLengthMismatch {
            expected,
            actual: dofs.len(),
        });
    }

    let n_verts = complex.vertices().len();
    let qpts = tet_quadrature_rule(quad_order);
    let verts = mesh.vertices();

    let mut l2_sq = 0.0_f64;
    let mut h1_sq = 0.0_f64;

    match order {
        H1Order::First => {
            for (cell_index, cell) in mesh.cells().iter().enumerate() {
                let CellVertices::Tetrahedron(tv) = cell.vertices else {
                    return Err(MeshError::UnsupportedCellKind {
                        expected: "Tetrahedron",
                        actual: cell.kind(),
                    });
                };

                let coords = [
                    point_si(verts[tv[0]]),
                    point_si(verts[tv[1]]),
                    point_si(verts[tv[2]]),
                    point_si(verts[tv[3]]),
                ];
                let geom = TetGeometry::from_vertices(coords, cell_index)?;

                // Constant gradient across the P1 tetrahedron.
                let mut gu_h = [0.0_f64; 3];

                for i in 0..4 {
                    let c = dofs[tv[i]];
                    gu_h[0] += c * geom.grad_lambda[i][0];
                    gu_h[1] += c * geom.grad_lambda[i][1];
                    gu_h[2] += c * geom.grad_lambda[i][2];
                }

                for qp in qpts {
                    let x = geom.map_barycentric(qp.bary);
                    let u_h = dofs[tv[0]] * qp.bary[0]
                        + dofs[tv[1]] * qp.bary[1]
                        + dofs[tv[2]] * qp.bary[2]
                        + dofs[tv[3]] * qp.bary[3];

                    let du = u_h - exact_u(x);
                    let dgu = sub3(gu_h, exact_grad_u(x));
                    let w = geom.volume * qp.weight;

                    l2_sq += w * du * du;
                    h1_sq += w * dot3(dgu, dgu);
                }
            }
        }
        H1Order::Second => {
            for (cell_index, cell) in mesh.cells().iter().enumerate() {
                let CellVertices::Tetrahedron(tv) = cell.vertices else {
                    return Err(MeshError::UnsupportedCellKind {
                        expected: "Tetrahedron",
                        actual: cell.kind(),
                    });
                };

                let coords = [
                    point_si(verts[tv[0]]),
                    point_si(verts[tv[1]]),
                    point_si(verts[tv[2]]),
                    point_si(verts[tv[3]]),
                ];
                let geom = TetGeometry::from_vertices(coords, cell_index)?;
                let (edge_ids, _) = extract_tet_edges_only(complex, tv, cell_index)?;
                let loc_dofs = h1_p2_local_dofs(tv, edge_ids, n_verts);

                for qp in qpts {
                    let x = geom.map_barycentric(qp.bary);
                    let phi = h1_p2_basis_values(qp.bary);
                    let gphi = h1_p2_basis_gradients(&geom, qp.bary);

                    let mut u_h = 0.0_f64;
                    let mut gu_h = [0.0_f64; 3];

                    for i in 0..10 {
                        let c = dofs[loc_dofs[i]];
                        u_h += c * phi[i];
                        gu_h[0] += c * gphi[i][0];
                        gu_h[1] += c * gphi[i][1];
                        gu_h[2] += c * gphi[i][2];
                    }

                    let du = u_h - exact_u(x);
                    let dgu = sub3(gu_h, exact_grad_u(x));
                    let w = geom.volume * qp.weight;

                    l2_sq += w * du * du;
                    h1_sq += w * dot3(dgu, dgu);
                }
            }
        }
    }

    Ok((Elementary::sqrt(l2_sq), Elementary::sqrt(h1_sq)))
}

// ---------------------------------------------------------------------------
// Global H(curl) Nédélec Assemblers & Error Norms
// ---------------------------------------------------------------------------

/// Assemble global `H(curl)` Nédélec (1st or 2nd order) curl-curl stiffness `K_curl` and mass
/// `M_edge` matrices in CSR format:
///
/// - `K_{ij} = Σ_K α(region_K) ∫_K (∇ × N_i) · (∇ × N_j) dV` (for Maxwell, `α = 1 / μ`)
/// - `M_{ij} = Σ_K β(region_K) ∫_K N_i · N_j dV` (for Maxwell, `β = ε` or `ω² ε`)
///
/// # Errors
///
/// Returns [`MeshError::UnsupportedCellKind`], [`MeshError::FieldLengthMismatch`],
/// [`MeshError::NonFiniteCoordinate`], or [`MeshError::DegenerateCell`].
pub fn assemble_nedelec_curl_curl_and_mass<F>(
    mesh: &Mesh<F>,
    complex: &SimplicialComplex<F>,
    order: NedelecOrder,
    curl_weight: impl Fn(RegionId) -> f64,
    mass_weight: impl Fn(RegionId) -> f64,
) -> Result<(SparseCsrMatrix, SparseCsrMatrix), MeshError> {
    validate_tet_mesh_matches_complex(mesh, complex)?;

    let n_edges = complex.edges().len();
    let n_dofs = nedelec_dof_count(complex, order);
    let n_loc = match order {
        NedelecOrder::First => 6,
        NedelecOrder::Second => 20,
    };

    let mut k_coo = CooBuilder::with_capacity(n_dofs, n_dofs, mesh.cell_count() * n_loc * n_loc);
    let mut m_coo = CooBuilder::with_capacity(n_dofs, n_dofs, mesh.cell_count() * n_loc * n_loc);
    let verts = mesh.vertices();

    match order {
        NedelecOrder::First => {
            for (cell_index, cell) in mesh.cells().iter().enumerate() {
                let CellVertices::Tetrahedron(tv) = cell.vertices else {
                    return Err(MeshError::UnsupportedCellKind {
                        expected: "Tetrahedron",
                        actual: cell.kind(),
                    });
                };

                let alpha = curl_weight(cell.region);
                let beta = mass_weight(cell.region);

                if !alpha.is_finite() || !beta.is_finite() {
                    return Err(MeshError::NonFiniteCoordinate);
                }

                let coords = [
                    point_si(verts[tv[0]]),
                    point_si(verts[tv[1]]),
                    point_si(verts[tv[2]]),
                    point_si(verts[tv[3]]),
                ];
                let geom = TetGeometry::from_vertices(coords, cell_index)?;
                let (edge_ids, edge_signs) = extract_tet_edges_only(complex, tv, cell_index)?;
                let (mut loc_k, mut loc_m) =
                    nedelec_first_element_curl_curl_and_mass(&geom, edge_signs);

                for v in &mut loc_k {
                    *v *= alpha;
                }

                for v in &mut loc_m {
                    *v *= beta;
                }

                k_coo.add_local_matrix(&edge_ids, &loc_k);
                m_coo.add_local_matrix(&edge_ids, &loc_m);
            }
        }
        NedelecOrder::Second => {
            for (cell_index, cell) in mesh.cells().iter().enumerate() {
                let CellVertices::Tetrahedron(tv) = cell.vertices else {
                    return Err(MeshError::UnsupportedCellKind {
                        expected: "Tetrahedron",
                        actual: cell.kind(),
                    });
                };

                let alpha = curl_weight(cell.region);
                let beta = mass_weight(cell.region);

                if !alpha.is_finite() || !beta.is_finite() {
                    return Err(MeshError::NonFiniteCoordinate);
                }

                let coords = [
                    point_si(verts[tv[0]]),
                    point_si(verts[tv[1]]),
                    point_si(verts[tv[2]]),
                    point_si(verts[tv[3]]),
                ];
                let geom = TetGeometry::from_vertices(coords, cell_index)?;
                let topo = extract_tet_edges_and_faces(complex, tv, cell_index)?;
                let (mut loc_k, mut loc_m) = nedelec_second_element_curl_curl_and_mass(
                    &geom,
                    topo.edge_signs,
                    topo.face_perms,
                );

                for v in &mut loc_k {
                    *v *= alpha;
                }

                for v in &mut loc_m {
                    *v *= beta;
                }

                let dofs = nedelec_second_local_dofs(&topo, n_edges);
                k_coo.add_local_matrix(&dofs, &loc_k);
                m_coo.add_local_matrix(&dofs, &loc_m);
            }
        }
    }

    Ok((k_coo.build()?, m_coo.build()?))
}

/// Assemble the global `H(curl)` Nédélec vector load `b_i = ∫_Ω f(x) · N_i(x) dV`.
///
/// # Errors
///
/// Returns [`MeshError::UnsupportedCellKind`], [`MeshError::FieldLengthMismatch`],
/// [`MeshError::DegenerateCell`], or [`MeshError::NonFiniteCoordinate`].
pub fn assemble_nedelec_load<F>(
    mesh: &Mesh<F>,
    complex: &SimplicialComplex<F>,
    order: NedelecOrder,
    quad_order: TetQuadratureOrder,
    rhs: impl Fn([f64; 3], RegionId) -> [f64; 3],
) -> Result<Vec<f64>, MeshError> {
    validate_tet_mesh_matches_complex(mesh, complex)?;

    let n_edges = complex.edges().len();
    let n_dofs = nedelec_dof_count(complex, order);
    let mut b = vec![0.0_f64; n_dofs];
    let qpts = tet_quadrature_rule(quad_order);
    let verts = mesh.vertices();

    match order {
        NedelecOrder::First => {
            for (cell_index, cell) in mesh.cells().iter().enumerate() {
                let CellVertices::Tetrahedron(tv) = cell.vertices else {
                    return Err(MeshError::UnsupportedCellKind {
                        expected: "Tetrahedron",
                        actual: cell.kind(),
                    });
                };

                let coords = [
                    point_si(verts[tv[0]]),
                    point_si(verts[tv[1]]),
                    point_si(verts[tv[2]]),
                    point_si(verts[tv[3]]),
                ];
                let geom = TetGeometry::from_vertices(coords, cell_index)?;
                let (edge_ids, edge_signs) = extract_tet_edges_only(complex, tv, cell_index)?;

                for qp in qpts {
                    let x = geom.map_barycentric(qp.bary);
                    let f_val = rhs(x, cell.region);

                    if !f_val.iter().all(|v| v.is_finite()) {
                        return Err(MeshError::NonFiniteCoordinate);
                    }

                    let vals = nedelec_first_basis_values(&geom, edge_signs, qp.bary);
                    let w = geom.volume * qp.weight;

                    for loc_i in 0..6 {
                        b[edge_ids[loc_i]] += w * dot3(f_val, vals[loc_i]);
                    }
                }
            }
        }
        NedelecOrder::Second => {
            for (cell_index, cell) in mesh.cells().iter().enumerate() {
                let CellVertices::Tetrahedron(tv) = cell.vertices else {
                    return Err(MeshError::UnsupportedCellKind {
                        expected: "Tetrahedron",
                        actual: cell.kind(),
                    });
                };

                let coords = [
                    point_si(verts[tv[0]]),
                    point_si(verts[tv[1]]),
                    point_si(verts[tv[2]]),
                    point_si(verts[tv[3]]),
                ];
                let geom = TetGeometry::from_vertices(coords, cell_index)?;
                let topo = extract_tet_edges_and_faces(complex, tv, cell_index)?;
                let dofs = nedelec_second_local_dofs(&topo, n_edges);

                for qp in qpts {
                    let x = geom.map_barycentric(qp.bary);
                    let f_val = rhs(x, cell.region);

                    if !f_val.iter().all(|v| v.is_finite()) {
                        return Err(MeshError::NonFiniteCoordinate);
                    }

                    let vals = nedelec_second_basis_values(
                        &geom,
                        topo.edge_signs,
                        topo.face_perms,
                        qp.bary,
                    );
                    let w = geom.volume * qp.weight;

                    for loc_i in 0..20 {
                        b[dofs[loc_i]] += w * dot3(f_val, vals[loc_i]);
                    }
                }
            }
        }
    }

    Ok(b)
}

/// Evaluate exact `(L2_field_error, L2_curl_error)` of a computed `H(curl)` Nédélec solution
/// against analytical `(exact_e, exact_curl_e)`.
///
/// # Errors
///
/// Returns [`MeshError::FieldLengthMismatch`] if `dofs.len()` does not match the Nédélec DOF
/// count, or any geometry error.
pub fn nedelec_solution_errors<F>(
    mesh: &Mesh<F>,
    complex: &SimplicialComplex<F>,
    order: NedelecOrder,
    dofs: &[f64],
    quad_order: TetQuadratureOrder,
    exact_e: impl Fn([f64; 3]) -> [f64; 3],
    exact_curl_e: impl Fn([f64; 3]) -> [f64; 3],
) -> Result<(f64, f64), MeshError> {
    validate_tet_mesh_matches_complex(mesh, complex)?;

    let expected = nedelec_dof_count(complex, order);

    if dofs.len() != expected {
        return Err(MeshError::FieldLengthMismatch {
            expected,
            actual: dofs.len(),
        });
    }

    let n_edges = complex.edges().len();
    let qpts = tet_quadrature_rule(quad_order);
    let verts = mesh.vertices();

    let mut l2_sq = 0.0_f64;
    let mut curl_sq = 0.0_f64;

    match order {
        NedelecOrder::First => {
            for (cell_index, cell) in mesh.cells().iter().enumerate() {
                let CellVertices::Tetrahedron(tv) = cell.vertices else {
                    return Err(MeshError::UnsupportedCellKind {
                        expected: "Tetrahedron",
                        actual: cell.kind(),
                    });
                };

                let coords = [
                    point_si(verts[tv[0]]),
                    point_si(verts[tv[1]]),
                    point_si(verts[tv[2]]),
                    point_si(verts[tv[3]]),
                ];
                let geom = TetGeometry::from_vertices(coords, cell_index)?;
                let (edge_ids, edge_signs) = extract_tet_edges_only(complex, tv, cell_index)?;
                let curls = nedelec_first_basis_curls(&geom, edge_signs);

                // Constant curl across a 1st-order Nedelec tetrahedron.
                let mut ce_h = [0.0_f64; 3];

                for i in 0..6 {
                    let c = dofs[edge_ids[i]];
                    ce_h[0] += c * curls[i][0];
                    ce_h[1] += c * curls[i][1];
                    ce_h[2] += c * curls[i][2];
                }

                for qp in qpts {
                    let x = geom.map_barycentric(qp.bary);
                    let vals = nedelec_first_basis_values(&geom, edge_signs, qp.bary);
                    let mut e_h = [0.0_f64; 3];

                    for i in 0..6 {
                        let c = dofs[edge_ids[i]];
                        e_h[0] += c * vals[i][0];
                        e_h[1] += c * vals[i][1];
                        e_h[2] += c * vals[i][2];
                    }

                    let de = sub3(e_h, exact_e(x));
                    let dce = sub3(ce_h, exact_curl_e(x));
                    let w = geom.volume * qp.weight;

                    l2_sq += w * dot3(de, de);
                    curl_sq += w * dot3(dce, dce);
                }
            }
        }
        NedelecOrder::Second => {
            for (cell_index, cell) in mesh.cells().iter().enumerate() {
                let CellVertices::Tetrahedron(tv) = cell.vertices else {
                    return Err(MeshError::UnsupportedCellKind {
                        expected: "Tetrahedron",
                        actual: cell.kind(),
                    });
                };

                let coords = [
                    point_si(verts[tv[0]]),
                    point_si(verts[tv[1]]),
                    point_si(verts[tv[2]]),
                    point_si(verts[tv[3]]),
                ];
                let geom = TetGeometry::from_vertices(coords, cell_index)?;
                let topo = extract_tet_edges_and_faces(complex, tv, cell_index)?;
                let loc_dofs = nedelec_second_local_dofs(&topo, n_edges);

                for qp in qpts {
                    let x = geom.map_barycentric(qp.bary);
                    let (vals, curls) = nedelec_second_basis_values_and_curls(
                        &geom,
                        topo.edge_signs,
                        topo.face_perms,
                        qp.bary,
                    );

                    let mut e_h = [0.0_f64; 3];
                    let mut ce_h = [0.0_f64; 3];

                    for i in 0..20 {
                        let c = dofs[loc_dofs[i]];
                        e_h[0] += c * vals[i][0];
                        e_h[1] += c * vals[i][1];
                        e_h[2] += c * vals[i][2];
                        ce_h[0] += c * curls[i][0];
                        ce_h[1] += c * curls[i][1];
                        ce_h[2] += c * curls[i][2];
                    }

                    let de = sub3(e_h, exact_e(x));
                    let dce = sub3(ce_h, exact_curl_e(x));
                    let w = geom.volume * qp.weight;

                    l2_sq += w * dot3(de, de);
                    curl_sq += w * dot3(dce, dce);
                }
            }
        }
    }

    Ok((Elementary::sqrt(l2_sq), Elementary::sqrt(curl_sq)))
}

// ---------------------------------------------------------------------------
// Global H(div) Raviart–Thomas Assemblers & Error Norms
// ---------------------------------------------------------------------------

/// Assemble global `H(div)` Raviart–Thomas `RT_0` div-div stiffness `K_div` and mass `M_face`
/// matrices in CSR format:
///
/// - `K_{ij} = Σ_K α(region_K) ∫_K (∇ · Φ_i)(∇ · Φ_j) dV`
/// - `M_{ij} = Σ_K β(region_K) ∫_K Φ_i · Φ_j dV`
///
/// # Errors
///
/// Returns [`MeshError::UnsupportedCellKind`], [`MeshError::FieldLengthMismatch`],
/// [`MeshError::NonFiniteCoordinate`], or [`MeshError::DegenerateCell`].
pub fn assemble_raviart_thomas_div_and_mass<F>(
    mesh: &Mesh<F>,
    complex: &SimplicialComplex<F>,
    div_weight: impl Fn(RegionId) -> f64,
    mass_weight: impl Fn(RegionId) -> f64,
) -> Result<(SparseCsrMatrix, SparseCsrMatrix), MeshError> {
    validate_tet_mesh_matches_complex(mesh, complex)?;

    let n_dofs = raviart_thomas_dof_count(complex);
    let mut k_coo = CooBuilder::with_capacity(n_dofs, n_dofs, mesh.cell_count() * 16);
    let mut m_coo = CooBuilder::with_capacity(n_dofs, n_dofs, mesh.cell_count() * 16);
    let verts = mesh.vertices();

    for (cell_index, cell) in mesh.cells().iter().enumerate() {
        let CellVertices::Tetrahedron(tv) = cell.vertices else {
            return Err(MeshError::UnsupportedCellKind {
                expected: "Tetrahedron",
                actual: cell.kind(),
            });
        };

        let alpha = div_weight(cell.region);
        let beta = mass_weight(cell.region);

        if !alpha.is_finite() || !beta.is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        let coords = [
            point_si(verts[tv[0]]),
            point_si(verts[tv[1]]),
            point_si(verts[tv[2]]),
            point_si(verts[tv[3]]),
        ];
        let geom = TetGeometry::from_vertices(coords, cell_index)?;
        let (face_ids, face_signs) = extract_tet_faces_only(complex, tv, cell_index)?;
        let (mut loc_k, mut loc_m) = raviart_thomas_element_div_and_mass(&geom, face_signs);

        for v in &mut loc_k {
            *v *= alpha;
        }

        for v in &mut loc_m {
            *v *= beta;
        }

        k_coo.add_local_matrix(&face_ids, &loc_k);
        m_coo.add_local_matrix(&face_ids, &loc_m);
    }

    Ok((k_coo.build()?, m_coo.build()?))
}

/// Assemble the global `H(div)` Raviart–Thomas `RT_0` vector load `b_i = ∫_Ω f(x) · Φ_i(x) dV`.
///
/// # Errors
///
/// Returns [`MeshError::UnsupportedCellKind`], [`MeshError::FieldLengthMismatch`],
/// [`MeshError::DegenerateCell`], or [`MeshError::NonFiniteCoordinate`].
pub fn assemble_raviart_thomas_load<F>(
    mesh: &Mesh<F>,
    complex: &SimplicialComplex<F>,
    quad_order: TetQuadratureOrder,
    rhs: impl Fn([f64; 3], RegionId) -> [f64; 3],
) -> Result<Vec<f64>, MeshError> {
    validate_tet_mesh_matches_complex(mesh, complex)?;

    let n_dofs = raviart_thomas_dof_count(complex);
    let mut b = vec![0.0_f64; n_dofs];
    let qpts = tet_quadrature_rule(quad_order);
    let verts = mesh.vertices();

    for (cell_index, cell) in mesh.cells().iter().enumerate() {
        let CellVertices::Tetrahedron(tv) = cell.vertices else {
            return Err(MeshError::UnsupportedCellKind {
                expected: "Tetrahedron",
                actual: cell.kind(),
            });
        };

        let coords = [
            point_si(verts[tv[0]]),
            point_si(verts[tv[1]]),
            point_si(verts[tv[2]]),
            point_si(verts[tv[3]]),
        ];
        let geom = TetGeometry::from_vertices(coords, cell_index)?;
        let (face_ids, face_signs) = extract_tet_faces_only(complex, tv, cell_index)?;

        for qp in qpts {
            let x = geom.map_barycentric(qp.bary);
            let f_val = rhs(x, cell.region);

            if !f_val.iter().all(|v| v.is_finite()) {
                return Err(MeshError::NonFiniteCoordinate);
            }

            let (vals, _) = raviart_thomas_basis_values_and_divs(&geom, face_signs, qp.bary);
            let w = geom.volume * qp.weight;

            for loc_i in 0..4 {
                b[face_ids[loc_i]] += w * dot3(f_val, vals[loc_i]);
            }
        }
    }

    Ok(b)
}

/// Evaluate exact `(L2_field_error, L2_div_error)` of a computed `H(div)` Raviart–Thomas `RT_0`
/// solution against analytical `(exact_u, exact_div_u)`.
///
/// # Errors
///
/// Returns [`MeshError::FieldLengthMismatch`] if `dofs.len()` does not match the face count, or
/// any geometry validation error.
pub fn raviart_thomas_solution_errors<F>(
    mesh: &Mesh<F>,
    complex: &SimplicialComplex<F>,
    dofs: &[f64],
    quad_order: TetQuadratureOrder,
    exact_u: impl Fn([f64; 3]) -> [f64; 3],
    exact_div_u: impl Fn([f64; 3]) -> f64,
) -> Result<(f64, f64), MeshError> {
    validate_tet_mesh_matches_complex(mesh, complex)?;

    let expected = raviart_thomas_dof_count(complex);

    if dofs.len() != expected {
        return Err(MeshError::FieldLengthMismatch {
            expected,
            actual: dofs.len(),
        });
    }

    let qpts = tet_quadrature_rule(quad_order);
    let verts = mesh.vertices();

    let mut l2_sq = 0.0_f64;
    let mut div_sq = 0.0_f64;

    for (cell_index, cell) in mesh.cells().iter().enumerate() {
        let CellVertices::Tetrahedron(tv) = cell.vertices else {
            return Err(MeshError::UnsupportedCellKind {
                expected: "Tetrahedron",
                actual: cell.kind(),
            });
        };

        let coords = [
            point_si(verts[tv[0]]),
            point_si(verts[tv[1]]),
            point_si(verts[tv[2]]),
            point_si(verts[tv[3]]),
        ];
        let geom = TetGeometry::from_vertices(coords, cell_index)?;
        let (face_ids, face_signs) = extract_tet_faces_only(complex, tv, cell_index)?;

        // Constant divergence across an RT_0 tetrahedron.
        let inv_vol = 1.0 / geom.volume;
        let div_h = (dofs[face_ids[0]] * face_signs[0]
            + dofs[face_ids[1]] * face_signs[1]
            + dofs[face_ids[2]] * face_signs[2]
            + dofs[face_ids[3]] * face_signs[3])
            * inv_vol;

        for qp in qpts {
            let x = geom.map_barycentric(qp.bary);
            let (vals, _) = raviart_thomas_basis_values_and_divs(&geom, face_signs, qp.bary);

            let mut u_h = [0.0_f64; 3];

            for i in 0..4 {
                let c = dofs[face_ids[i]];
                u_h[0] += c * vals[i][0];
                u_h[1] += c * vals[i][1];
                u_h[2] += c * vals[i][2];
            }

            let du = sub3(u_h, exact_u(x));
            let ddiv = div_h - exact_div_u(x);
            let w = geom.volume * qp.weight;

            l2_sq += w * dot3(du, du);
            div_sq += w * ddiv * ddiv;
        }
    }

    Ok((Elementary::sqrt(l2_sq), Elementary::sqrt(div_sq)))
}

// ---------------------------------------------------------------------------
// Mass-Only Assemblers for DEC Hodge Stars
// ---------------------------------------------------------------------------

fn assemble_h1_p1_mass_only<F>(
    mesh: &Mesh<F>,
    complex: &SimplicialComplex<F>,
) -> Result<SparseCsrMatrix, MeshError> {
    let n_dofs = complex.vertices().len();
    let mut m_coo = CooBuilder::with_capacity(n_dofs, n_dofs, mesh.cell_count() * 16);
    let verts = mesh.vertices();

    for (cell_index, cell) in mesh.cells().iter().enumerate() {
        let CellVertices::Tetrahedron(tv) = cell.vertices else {
            return Err(MeshError::UnsupportedCellKind {
                expected: "Tetrahedron",
                actual: cell.kind(),
            });
        };

        let coords = [
            point_si(verts[tv[0]]),
            point_si(verts[tv[1]]),
            point_si(verts[tv[2]]),
            point_si(verts[tv[3]]),
        ];
        let geom = TetGeometry::from_vertices(coords, cell_index)?;
        let loc_m = h1_p1_element_mass(&geom);

        m_coo.add_local_matrix(&tv, &loc_m);
    }

    m_coo.build()
}

fn assemble_nedelec_first_mass_only<F>(
    mesh: &Mesh<F>,
    complex: &SimplicialComplex<F>,
) -> Result<SparseCsrMatrix, MeshError> {
    let n_dofs = complex.edges().len();
    let mut m_coo = CooBuilder::with_capacity(n_dofs, n_dofs, mesh.cell_count() * 36);
    let verts = mesh.vertices();

    for (cell_index, cell) in mesh.cells().iter().enumerate() {
        let CellVertices::Tetrahedron(tv) = cell.vertices else {
            return Err(MeshError::UnsupportedCellKind {
                expected: "Tetrahedron",
                actual: cell.kind(),
            });
        };

        let coords = [
            point_si(verts[tv[0]]),
            point_si(verts[tv[1]]),
            point_si(verts[tv[2]]),
            point_si(verts[tv[3]]),
        ];
        let geom = TetGeometry::from_vertices(coords, cell_index)?;
        let (edge_ids, edge_signs) = extract_tet_edges_only(complex, tv, cell_index)?;
        let loc_m = nedelec_first_element_mass(&geom, edge_signs);

        m_coo.add_local_matrix(&edge_ids, &loc_m);
    }

    m_coo.build()
}

fn assemble_raviart_thomas_mass_only<F>(
    mesh: &Mesh<F>,
    complex: &SimplicialComplex<F>,
) -> Result<SparseCsrMatrix, MeshError> {
    let n_dofs = complex.faces().len();
    let mut m_coo = CooBuilder::with_capacity(n_dofs, n_dofs, mesh.cell_count() * 16);
    let verts = mesh.vertices();

    for (cell_index, cell) in mesh.cells().iter().enumerate() {
        let CellVertices::Tetrahedron(tv) = cell.vertices else {
            return Err(MeshError::UnsupportedCellKind {
                expected: "Tetrahedron",
                actual: cell.kind(),
            });
        };

        let coords = [
            point_si(verts[tv[0]]),
            point_si(verts[tv[1]]),
            point_si(verts[tv[2]]),
            point_si(verts[tv[3]]),
        ];
        let geom = TetGeometry::from_vertices(coords, cell_index)?;
        let (face_ids, face_signs) = extract_tet_faces_only(complex, tv, cell_index)?;
        let loc_m = raviart_thomas_element_mass(&geom, face_signs);

        m_coo.add_local_matrix(&face_ids, &loc_m);
    }

    m_coo.build()
}

// ---------------------------------------------------------------------------
// Discrete Exterior Calculus (DEC) Hodge Stars & Hiptmair–Xu AMS Export
// ---------------------------------------------------------------------------

/// Discrete Exterior Calculus (DEC) Hodge stars on a 3D tetrahedral [`SimplicialComplex`],
/// pairing unconditionally positive-definite lumped barycentric diagonal Hodge stars (`★₀..★₃`)
/// with consistent symmetric positive-definite Galerkin Whitney Hodge-star mass matrices.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DecHodgeStars {
    /// Diagonal barycentric dual-cell 0-form Hodge star `★₀` (units: `m³`, length `n_vertices`).
    pub star0_lumped: Vec<f64>,
    /// Diagonal barycentric 1-form Hodge star `★₁` (units: `m`, length `n_edges`).
    pub star1_lumped: Vec<f64>,
    /// Diagonal barycentric 2-form Hodge star `★₂` (units: `m⁻¹`, length `n_faces`).
    pub star2_lumped: Vec<f64>,
    /// Exact diagonal 3-form Hodge star `★₃ = 1 / V_K` (units: `m⁻³`, length `n_tets`).
    pub star3_exact: Vec<f64>,
    /// Consistent SPD Galerkin Whitney 0-form Hodge star (`P₁` mass matrix, `n_vertices × n_vertices`).
    pub star0_galerkin: SparseCsrMatrix,
    /// Consistent SPD Galerkin Whitney 1-form Hodge star (`N₁⁽¹⁾` mass matrix, `n_edges × n_edges`).
    pub star1_galerkin: SparseCsrMatrix,
    /// Consistent SPD Galerkin Whitney 2-form Hodge star (`RT₀` mass matrix, `n_faces × n_faces`).
    pub star2_galerkin: SparseCsrMatrix,
}

/// Assemble both barycentric diagonal and consistent Galerkin Whitney DEC Hodge stars on a
/// conforming tetrahedral [`Mesh`] / [`SimplicialComplex`].
///
/// # Errors
///
/// Returns any error from [`assemble_h1_stiffness_and_mass`],
/// [`assemble_nedelec_curl_curl_and_mass`], or [`assemble_raviart_thomas_div_and_mass`].
pub fn assemble_dec_hodge_stars<F>(
    mesh: &Mesh<F>,
    complex: &SimplicialComplex<F>,
) -> Result<DecHodgeStars, MeshError> {
    validate_tet_mesh_matches_complex(mesh, complex)?;

    let star0_galerkin = assemble_h1_p1_mass_only(mesh, complex)?;
    let star1_galerkin = assemble_nedelec_first_mass_only(mesh, complex)?;
    let star2_galerkin = assemble_raviart_thomas_mass_only(mesh, complex)?;

    // Row-sum mass-lumped positive-definite ★₀ (equals exact barycentric dual volume Σ V_K / 4).
    let mut star0_lumped = vec![0.0_f64; complex.vertices().len()];

    for (tid, tet) in complex.tetrahedra().iter().enumerate() {
        let quarter_vol = 0.25 * complex.cell_volumes()[tid].into_si();

        for &v in tet {
            star0_lumped[v] += quarter_vol;
        }
    }

    // Positive diagonal barycentric ★₁ and ★₂ extracted from Galerkin Whitney mass diagonals
    // (guaranteed strictly positive on every non-degenerate mesh, even non-Delaunay meshes).
    let star1_lumped = star1_galerkin.diagonal();
    let star2_lumped = star2_galerkin.diagonal();
    let star3_exact: Vec<f64> = complex
        .cell_volumes()
        .iter()
        .map(|v| 1.0 / v.into_si())
        .collect();

    Ok(DecHodgeStars {
        star0_lumped,
        star1_lumped,
        star2_lumped,
        star3_exact,
        star0_galerkin,
        star1_galerkin,
        star2_galerkin,
    })
}

/// Complete discrete de Rham incidence and Hiptmair–Xu Auxiliary-Space Maxwell Solver (`AMS`)
/// operator bundle exported from a 3D tetrahedral [`SimplicialComplex`].
///
/// Directly supplies the discrete gradient (`G`), discrete curl (`C`), discrete divergence (`D`),
/// nodal vector prolongation (`Π_x`, `Π_y`, `Π_z`), vertex coordinates, and PEC boundary masks
/// required by Hiptmair–Xu `AMS` preconditioners (such as `gemmstone` `GM18`) and native 3D
/// Maxwell curl-curl / electro-thermal FEM solvers.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AmsOperatorData {
    /// Nédélec element order (`First` or `Second`) that `discrete_gradient` targets.
    pub order: NedelecOrder,
    /// Exact discrete gradient matrix `G` mapping `H^1` (`P1` or `P2`) scalar DOFs into `H(curl)`
    /// Nédélec DOFs, satisfying `K_curl * G = 0` to machine precision.
    pub discrete_gradient: SparseCsrMatrix,
    /// Exact discrete curl coboundary matrix `C = d1` (`n_faces × n_edges`, lowest-order complex),
    /// satisfying `C * G_1 = 0` identically.
    pub discrete_curl: SparseCsrMatrix,
    /// Exact discrete divergence coboundary matrix `D = d2` (`n_tets × n_faces`), satisfying
    /// `D * C = 0` identically.
    pub discrete_div: SparseCsrMatrix,
    /// Hiptmair–Xu nodal-to-edge X-component prolongation `Π_x` (`n_edges × n_vertices`, units `m`).
    pub pi_x: SparseCsrMatrix,
    /// Hiptmair–Xu nodal-to-edge Y-component prolongation `Π_y` (`n_edges × n_vertices`, units `m`).
    pub pi_y: SparseCsrMatrix,
    /// Hiptmair–Xu nodal-to-edge Z-component prolongation `Π_z` (`n_edges × n_vertices`, units `m`).
    pub pi_z: SparseCsrMatrix,
    /// Physical SI vertex coordinates `[x, y, z]` in meters (`n_vertices`).
    pub vertex_coords_m: Vec<[f64; 3]>,
    /// Sorted exterior boundary `H^1` DOF indices corresponding to `order`.
    pub boundary_h1_dofs: Vec<usize>,
    /// Sorted exterior PEC tangential `H(curl)` DOF indices corresponding to `order`.
    pub boundary_edge_dofs: Vec<usize>,
}

/// Build the discrete de Rham incidence matrices and Hiptmair–Xu `AMS` prolongation operators
/// directly from a conforming tetrahedral [`SimplicialComplex`].
///
/// - For [`NedelecOrder::First`], `discrete_gradient` has shape `n_edges × n_vertices` with exact
///   `±1` edge-to-node entries (`d0`).
/// - For [`NedelecOrder::Second`], `discrete_gradient` maps `P2` DOFs (`n_vertices + n_edges`)
///   into `N₁⁽²⁾` DOFs (`2 * n_edges + 2 * n_faces`) via exact hierarchical gradient relations
///   (`G[e, u] = -1, G[e, v] = +1` on lowest-order edges and
///   `G[n_edges + e, u] = -2, G[n_edges + e, v] = -2, G[n_edges + e, n_verts + e] = +4` on
///   2nd-order edge gradients), satisfying `K_curl * G = 0` to machine precision.
///
/// # Errors
///
/// Returns any sparse matrix construction error if the complex is malformed.
pub fn build_ams_operator_data<F>(
    complex: &SimplicialComplex<F>,
    order: NedelecOrder,
) -> Result<AmsOperatorData, MeshError> {
    let n_verts = complex.vertices().len();
    let n_edges = complex.edges().len();
    let n_faces = complex.faces().len();
    let n_tets = complex.tetrahedra().len();

    let vertex_coords_m: Vec<[f64; 3]> = complex.vertices().iter().map(|&p| point_si(p)).collect();

    // 1. Discrete gradient G (matches order = First or Second).
    let (h1_order, g_rows, g_cols) = match order {
        NedelecOrder::First => (H1Order::First, n_edges, n_verts),
        NedelecOrder::Second => (
            H1Order::Second,
            2 * n_edges + 2 * n_faces,
            n_verts + n_edges,
        ),
    };

    let mut g_triplets = Vec::with_capacity(match order {
        NedelecOrder::First => 2 * n_edges,
        NedelecOrder::Second => 5 * n_edges,
    });

    for (e_idx, &[(u, su), (v, sv)]) in complex.d0_incidence().iter().enumerate() {
        g_triplets.push((e_idx, u, f64::from(su)));
        g_triplets.push((e_idx, v, f64::from(sv)));

        if order == NedelecOrder::Second {
            let grad_edge_row = n_edges + e_idx;
            g_triplets.push((grad_edge_row, u, -2.0));
            g_triplets.push((grad_edge_row, v, -2.0));
            g_triplets.push((grad_edge_row, n_verts + e_idx, 4.0));
        }
    }

    let discrete_gradient = SparseCsrMatrix::from_triplets(g_rows, g_cols, g_triplets)?;

    // 2. Discrete curl C = d1 (`n_faces × n_edges`).
    let mut c_triplets = Vec::with_capacity(3 * n_faces);

    for (f_idx, row) in complex.d1_incidence().iter().enumerate() {
        for &(e_idx, sign) in row {
            c_triplets.push((f_idx, e_idx, f64::from(sign)));
        }
    }

    let discrete_curl = SparseCsrMatrix::from_triplets(n_faces, n_edges, c_triplets)?;

    // 3. Discrete divergence D = d2 (`n_tets × n_faces`).
    let mut d_triplets = Vec::with_capacity(4 * n_tets);

    for (t_idx, row) in complex.d2_incidence().iter().enumerate() {
        for &(f_idx, sign) in row {
            d_triplets.push((t_idx, f_idx, f64::from(sign)));
        }
    }

    let discrete_div = SparseCsrMatrix::from_triplets(n_tets, n_faces, d_triplets)?;

    // 4. Hiptmair–Xu nodal vector-to-edge prolongation operators Π_x, Π_y, Π_z.
    //    For edge e = [u, v], (Π_α u_α)_e = 0.5 * (x_v[α] - x_u[α]) * (u_α(u) + u_α(v)).
    let mut px_triplets = Vec::with_capacity(2 * n_edges);
    let mut py_triplets = Vec::with_capacity(2 * n_edges);
    let mut pz_triplets = Vec::with_capacity(2 * n_edges);

    for (e_idx, &[u, v]) in complex.edges().iter().enumerate() {
        let pu = vertex_coords_m[u];
        let pv = vertex_coords_m[v];
        let hx = 0.5 * (pv[0] - pu[0]);
        let hy = 0.5 * (pv[1] - pu[1]);
        let hz = 0.5 * (pv[2] - pu[2]);

        if hx != 0.0 {
            px_triplets.push((e_idx, u, hx));
            px_triplets.push((e_idx, v, hx));
        }

        if hy != 0.0 {
            py_triplets.push((e_idx, u, hy));
            py_triplets.push((e_idx, v, hy));
        }

        if hz != 0.0 {
            pz_triplets.push((e_idx, u, hz));
            pz_triplets.push((e_idx, v, hz));
        }
    }

    let pi_x = SparseCsrMatrix::from_triplets(n_edges, n_verts, px_triplets)?;
    let pi_y = SparseCsrMatrix::from_triplets(n_edges, n_verts, py_triplets)?;
    let pi_z = SparseCsrMatrix::from_triplets(n_edges, n_verts, pz_triplets)?;

    let boundary_h1_dofs = h1_boundary_dofs(complex, h1_order);
    let boundary_edge_dofs = nedelec_boundary_dofs(complex, order);

    Ok(AmsOperatorData {
        order,
        discrete_gradient,
        discrete_curl,
        discrete_div,
        pi_x,
        pi_y,
        pi_z,
        vertex_coords_m,
        boundary_h1_dofs,
        boundary_edge_dofs,
    })
}
