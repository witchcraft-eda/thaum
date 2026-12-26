//! Global finite-element matrix assemblers, Discrete Exterior Calculus (DEC) Hodge stars,
//! manufactured-solution error norms, and Hiptmair–Xu AMS preconditioner operator export.
//!
//! All routines are `#![no_std]` + `alloc` and `#![forbid(unsafe_code)]`, directly consuming
//! validated tetrahedral [`Mesh`]es and [`SimplicialComplex`]es while preserving exact discrete
//! de Rham complex commutativity (`C * G = 0`, `D * C = 0`, `K_curl * G = 0`, `K_div * C = 0`).

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec;
use alloc::vec::Vec;

use thaum::{Coordinate, Elementary};

use crate::fem::basis::{
    H1Order, NedelecOrder, TET_LOCAL_EDGES, TET_LOCAL_FACES, TetGeometry, TetQuadratureOrder,
    h1_basis_gradients, h1_basis_values, h1_element_stiffness_and_mass,
    nedelec_basis_values_and_curls, nedelec_element_curl_curl_and_mass,
    raviart_thomas_basis_values_and_divs, raviart_thomas_element_div_and_mass, tet_quadrature_rule,
};
use crate::fem::sparse::{CooBuilder, SparseCsrMatrix};
use crate::generate::orient3d_exact;
use crate::mesh::{CellVertices, Mesh, MeshError, RegionId, dot3, point_si, sub3};
use crate::operators::SimplicialComplex;

/// Lookups mapping canonical edges `[u, v]` (`u < v`) and faces `[a, b, c]` (`a < b < c`) to
/// their global indices in a [`SimplicialComplex`].
struct ComplexIndexLookup {
    edge_map: BTreeMap<[usize; 2], usize>,
    face_map: BTreeMap<[usize; 3], usize>,
}

impl ComplexIndexLookup {
    fn from_complex<F>(complex: &SimplicialComplex<F>) -> Self {
        let mut edge_map = BTreeMap::new();

        for (idx, &e) in complex.edges().iter().enumerate() {
            edge_map.insert(e, idx);
        }

        let mut face_map = BTreeMap::new();

        for (idx, &f) in complex.faces().iter().enumerate() {
            face_map.insert(f, idx);
        }

        Self { edge_map, face_map }
    }
}

/// Extract per-tetrahedron local-to-global edge IDs, edge orientation signs, face IDs, sorted
/// local face vertex permutations, and outward Raviart–Thomas face signs.
struct TetTopologyInfo {
    edge_ids: [usize; 6],
    edge_signs: [f64; 6],
    face_ids: [usize; 4],
    face_perms: [[usize; 3]; 4],
    face_signs: [f64; 4],
}

fn extract_tet_topology<F>(
    mesh: &Mesh<F>,
    lookup: &ComplexIndexLookup,
    tv: [usize; 4],
    cell_index: usize,
) -> Result<TetTopologyInfo, MeshError> {
    let verts = mesh.vertices();
    let mut edge_ids = [0_usize; 6];
    let mut edge_signs = [1.0_f64; 6];

    for (slot, [li, lj]) in TET_LOCAL_EDGES.into_iter().enumerate() {
        let gi = tv[li];
        let gj = tv[lj];
        let key = if gi < gj { [gi, gj] } else { [gj, gi] };

        edge_ids[slot] = *lookup
            .edge_map
            .get(&key)
            .ok_or(MeshError::DegenerateCell { cell_index })?;
        edge_signs[slot] = if gi < gj { 1.0 } else { -1.0 };
    }

    let mut face_ids = [0_usize; 4];
    let mut face_perms = [[0_usize; 3]; 4];
    let mut face_signs = [1.0_f64; 4];

    for (slot, [la, lb, lc]) in TET_LOCAL_FACES.into_iter().enumerate() {
        let mut local_sorted = [la, lb, lc];
        local_sorted.sort_unstable_by_key(|&l| tv[l]);

        let g_face = [
            tv[local_sorted[0]],
            tv[local_sorted[1]],
            tv[local_sorted[2]],
        ];

        face_ids[slot] = *lookup
            .face_map
            .get(&g_face)
            .ok_or(MeshError::DegenerateCell { cell_index })?;
        face_perms[slot] = local_sorted;

        // Canonical normal points outward from tet iff `orient3d(fa, fb, fc, opp) < 0`.
        let opp_g = tv[slot];
        let ori = orient3d_exact(
            point_si(verts[g_face[0]]),
            point_si(verts[g_face[1]]),
            point_si(verts[g_face[2]]),
            point_si(verts[opp_g]),
        );

        face_signs[slot] = if ori < 0.0 { 1.0 } else { -1.0 };
    }

    Ok(TetTopologyInfo {
        edge_ids,
        edge_signs,
        face_ids,
        face_perms,
        face_signs,
    })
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
    let mut face_counts = vec![0_usize; complex.faces().len()];

    for row in complex.d2_incidence() {
        for &(face_idx, _) in row {
            face_counts[face_idx] += 1;
        }
    }

    let mut bnd_faces = Vec::new();
    let mut bnd_edge_set = BTreeSet::new();
    let mut bnd_vert_set = BTreeSet::new();

    for (face_idx, &count) in face_counts.iter().enumerate() {
        if count == 1 {
            bnd_faces.push(face_idx);

            for &(edge_idx, _) in &complex.d1_incidence()[face_idx] {
                bnd_edge_set.insert(edge_idx);
            }

            for &v in &complex.faces()[face_idx] {
                bnd_vert_set.insert(v);
            }
        }
    }

    (
        bnd_vert_set.into_iter().collect(),
        bnd_edge_set.into_iter().collect(),
        bnd_faces,
    )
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

    let lookup = ComplexIndexLookup::from_complex(complex);
    let n_verts = complex.vertices().len();
    let n_dofs = h1_dof_count(complex, order);
    let n_loc = match order {
        H1Order::First => 4,
        H1Order::Second => 10,
    };

    let mut s_coo = CooBuilder::with_capacity(n_dofs, n_dofs, mesh.cell_count() * n_loc * n_loc);
    let mut m_coo = CooBuilder::with_capacity(n_dofs, n_dofs, mesh.cell_count() * n_loc * n_loc);
    let verts = mesh.vertices();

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
        let (mut loc_s, mut loc_m) = h1_element_stiffness_and_mass(&geom, order);

        for v in &mut loc_s {
            *v *= alpha;
        }

        for v in &mut loc_m {
            *v *= beta;
        }

        let dofs: Vec<usize> = match order {
            H1Order::First => tv.to_vec(),
            H1Order::Second => {
                let topo = extract_tet_topology(mesh, &lookup, tv, cell_index)?;
                let mut d = Vec::with_capacity(10);
                d.extend_from_slice(&tv);

                for e in topo.edge_ids {
                    d.push(n_verts + e);
                }

                d
            }
        };

        s_coo.add_local_matrix(&dofs, &loc_s);
        m_coo.add_local_matrix(&dofs, &loc_m);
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

    let lookup = ComplexIndexLookup::from_complex(complex);
    let n_verts = complex.vertices().len();
    let n_dofs = h1_dof_count(complex, order);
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

        let dofs: Vec<usize> = match order {
            H1Order::First => tv.to_vec(),
            H1Order::Second => {
                let topo = extract_tet_topology(mesh, &lookup, tv, cell_index)?;
                let mut d = Vec::with_capacity(10);
                d.extend_from_slice(&tv);

                for e in topo.edge_ids {
                    d.push(n_verts + e);
                }

                d
            }
        };

        for qp in qpts {
            let x = geom.map_barycentric(qp.bary);
            let f_val = rhs(x, cell.region);

            if !f_val.is_finite() {
                return Err(MeshError::NonFiniteCoordinate);
            }

            let w = geom.volume * qp.weight * f_val;
            let phi = h1_basis_values(order, qp.bary);

            for (loc_i, &g_i) in dofs.iter().enumerate() {
                b[g_i] += w * phi[loc_i];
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

    let lookup = ComplexIndexLookup::from_complex(complex);
    let n_verts = complex.vertices().len();
    let qpts = tet_quadrature_rule(quad_order);
    let verts = mesh.vertices();

    let mut l2_sq = 0.0_f64;
    let mut h1_sq = 0.0_f64;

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

        let loc_dofs: Vec<usize> = match order {
            H1Order::First => tv.to_vec(),
            H1Order::Second => {
                let topo = extract_tet_topology(mesh, &lookup, tv, cell_index)?;
                let mut d = Vec::with_capacity(10);
                d.extend_from_slice(&tv);

                for e in topo.edge_ids {
                    d.push(n_verts + e);
                }

                d
            }
        };

        for qp in qpts {
            let x = geom.map_barycentric(qp.bary);
            let phi = h1_basis_values(order, qp.bary);
            let gphi = h1_basis_gradients(&geom, order, qp.bary);

            let mut u_h = 0.0_f64;
            let mut gu_h = [0.0_f64; 3];

            for (i, &gid) in loc_dofs.iter().enumerate() {
                let c = dofs[gid];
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

    Ok((Elementary::sqrt(l2_sq), Elementary::sqrt(h1_sq)))
}

// ---------------------------------------------------------------------------
// Global H(curl) Nédélec Assemblers & Error Norms
// ---------------------------------------------------------------------------

fn nedelec_local_dofs(topo: &TetTopologyInfo, n_edges: usize, order: NedelecOrder) -> Vec<usize> {
    match order {
        NedelecOrder::First => topo.edge_ids.to_vec(),
        NedelecOrder::Second => {
            let mut dofs = Vec::with_capacity(20);
            dofs.extend_from_slice(&topo.edge_ids);

            for e in topo.edge_ids {
                dofs.push(n_edges + e);
            }

            for f in topo.face_ids {
                dofs.push(2 * n_edges + 2 * f);
                dofs.push(2 * n_edges + 2 * f + 1);
            }

            dofs
        }
    }
}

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

    let lookup = ComplexIndexLookup::from_complex(complex);
    let n_edges = complex.edges().len();
    let n_dofs = nedelec_dof_count(complex, order);
    let n_loc = match order {
        NedelecOrder::First => 6,
        NedelecOrder::Second => 20,
    };

    let mut k_coo = CooBuilder::with_capacity(n_dofs, n_dofs, mesh.cell_count() * n_loc * n_loc);
    let mut m_coo = CooBuilder::with_capacity(n_dofs, n_dofs, mesh.cell_count() * n_loc * n_loc);
    let verts = mesh.vertices();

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
        let topo = extract_tet_topology(mesh, &lookup, tv, cell_index)?;

        let (mut loc_k, mut loc_m) =
            nedelec_element_curl_curl_and_mass(&geom, order, topo.edge_signs, topo.face_perms);

        for v in &mut loc_k {
            *v *= alpha;
        }

        for v in &mut loc_m {
            *v *= beta;
        }

        let dofs = nedelec_local_dofs(&topo, n_edges, order);
        k_coo.add_local_matrix(&dofs, &loc_k);
        m_coo.add_local_matrix(&dofs, &loc_m);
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

    let lookup = ComplexIndexLookup::from_complex(complex);
    let n_edges = complex.edges().len();
    let n_dofs = nedelec_dof_count(complex, order);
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
        let topo = extract_tet_topology(mesh, &lookup, tv, cell_index)?;
        let dofs = nedelec_local_dofs(&topo, n_edges, order);

        for qp in qpts {
            let x = geom.map_barycentric(qp.bary);
            let f_val = rhs(x, cell.region);

            if !f_val.iter().all(|v| v.is_finite()) {
                return Err(MeshError::NonFiniteCoordinate);
            }

            let (vals, _) = nedelec_basis_values_and_curls(
                &geom,
                order,
                topo.edge_signs,
                topo.face_perms,
                qp.bary,
            );
            let w = geom.volume * qp.weight;

            for (loc_i, &g_i) in dofs.iter().enumerate() {
                b[g_i] += w * dot3(f_val, vals[loc_i]);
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

    let lookup = ComplexIndexLookup::from_complex(complex);
    let n_edges = complex.edges().len();
    let qpts = tet_quadrature_rule(quad_order);
    let verts = mesh.vertices();

    let mut l2_sq = 0.0_f64;
    let mut curl_sq = 0.0_f64;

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
        let topo = extract_tet_topology(mesh, &lookup, tv, cell_index)?;
        let loc_dofs = nedelec_local_dofs(&topo, n_edges, order);

        for qp in qpts {
            let x = geom.map_barycentric(qp.bary);
            let (vals, curls) = nedelec_basis_values_and_curls(
                &geom,
                order,
                topo.edge_signs,
                topo.face_perms,
                qp.bary,
            );

            let mut e_h = [0.0_f64; 3];
            let mut ce_h = [0.0_f64; 3];

            for (i, &gid) in loc_dofs.iter().enumerate() {
                let c = dofs[gid];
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

    let lookup = ComplexIndexLookup::from_complex(complex);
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
        let topo = extract_tet_topology(mesh, &lookup, tv, cell_index)?;
        let (mut loc_k, mut loc_m) = raviart_thomas_element_div_and_mass(&geom, topo.face_signs);

        for v in &mut loc_k {
            *v *= alpha;
        }

        for v in &mut loc_m {
            *v *= beta;
        }

        k_coo.add_local_matrix(&topo.face_ids, &loc_k);
        m_coo.add_local_matrix(&topo.face_ids, &loc_m);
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

    let lookup = ComplexIndexLookup::from_complex(complex);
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
        let topo = extract_tet_topology(mesh, &lookup, tv, cell_index)?;

        for qp in qpts {
            let x = geom.map_barycentric(qp.bary);
            let f_val = rhs(x, cell.region);

            if !f_val.iter().all(|v| v.is_finite()) {
                return Err(MeshError::NonFiniteCoordinate);
            }

            let (vals, _) = raviart_thomas_basis_values_and_divs(&geom, topo.face_signs, qp.bary);
            let w = geom.volume * qp.weight;

            for (loc_i, &g_i) in topo.face_ids.iter().enumerate() {
                b[g_i] += w * dot3(f_val, vals[loc_i]);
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

    let lookup = ComplexIndexLookup::from_complex(complex);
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
        let topo = extract_tet_topology(mesh, &lookup, tv, cell_index)?;

        for qp in qpts {
            let x = geom.map_barycentric(qp.bary);
            let (vals, divs) =
                raviart_thomas_basis_values_and_divs(&geom, topo.face_signs, qp.bary);

            let mut u_h = [0.0_f64; 3];
            let mut div_h = 0.0_f64;

            for (i, &gid) in topo.face_ids.iter().enumerate() {
                let c = dofs[gid];
                u_h[0] += c * vals[i][0];
                u_h[1] += c * vals[i][1];
                u_h[2] += c * vals[i][2];
                div_h += c * divs[i];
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

    let (_, star0_galerkin) =
        assemble_h1_stiffness_and_mass(mesh, complex, H1Order::First, |_| 0.0, |_| 1.0)?;
    let (_, star1_galerkin) =
        assemble_nedelec_curl_curl_and_mass(mesh, complex, NedelecOrder::First, |_| 0.0, |_| 1.0)?;
    let (_, star2_galerkin) =
        assemble_raviart_thomas_div_and_mass(mesh, complex, |_| 0.0, |_| 1.0)?;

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
