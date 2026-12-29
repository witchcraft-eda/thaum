//! Conforming high-order `Q_p` spectral-element meshes on 2D quadrilaterals and 3D hexahedra
//! (`p = 1..=6`), including Low-Order-Refined (`LOR`) micro-element connectivity extraction.

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use crate::mesh::{
    CellVertices, Mesh, MeshError, RegionId, StructuredGrid2D, StructuredGrid3D, point_si,
};

use super::GllRule1D;

/// Conforming 2D quadrilateral spectral-element mesh of polynomial order `p ∈ 1..=6`.
///
/// Global DOFs correspond directly to the `C⁰`-continuous tensor-product Gauss–Lobatto–Legendre
/// (`GLL`) nodes across vertices, shared edges (with canonical orientation matching), and element
/// interiors. Local element DOFs are stored in `j`-major (`η`), `i`-minor (`ξ`) order:
/// `local_idx = j * (p + 1) + i`.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct QuadSpectralMesh {
    order: usize,
    rule: GllRule1D,
    num_elements: usize,
    dof_coords: Vec<[f64; 2]>,
    elem_dofs: Vec<usize>,
    elem_regions: Vec<RegionId>,
    boundary_dofs: Vec<usize>,
}

impl QuadSpectralMesh {
    /// Lift a validated 2D quadrilateral [`Mesh`] to a conforming `Q_p` spectral-element mesh.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::InvalidGridDimensions`] if `order` is outside `1..=6`, or
    /// [`MeshError::UnsupportedCellKind`] if any cell in `mesh` is not a quadrilateral.
    pub fn from_quad_mesh<F>(mesh: &Mesh<F>, order: usize) -> Result<Self, MeshError> {
        let mut vertices = Vec::with_capacity(mesh.vertex_count());

        for &p in mesh.vertices() {
            let [x, y, _] = point_si(p);
            vertices.push([x, y]);
        }

        let mut quads = Vec::with_capacity(mesh.cell_count());
        let mut regions = Vec::with_capacity(mesh.cell_count());

        for cell in mesh.cells() {
            let CellVertices::Quad(q) = cell.vertices else {
                return Err(MeshError::UnsupportedCellKind {
                    expected: "Quad",
                    actual: cell.kind(),
                });
            };

            quads.push(q);
            regions.push(cell.region);
        }

        Self::from_raw_quads(vertices, quads, regions, order)
    }

    /// Construct a conforming `Q_p` spectral-element mesh directly from a [`StructuredGrid2D`].
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::InvalidGridDimensions`] if `order` is outside `1..=6`.
    pub fn from_structured_grid_2d<F>(
        grid: &StructuredGrid2D<F>,
        order: usize,
        region: RegionId,
    ) -> Result<Self, MeshError> {
        let mesh = grid.into_quad_mesh(region);
        Self::from_quad_mesh(&mesh, order)
    }

    /// Construct a conforming `Q_p` spectral-element mesh from raw 2D vertex coordinates,
    /// counter-clockwise quad corner indices `[v00, v10, v11, v01]`, and per-element region tags.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::InvalidGridDimensions`] if `order` is outside `1..=6`,
    /// [`MeshError::EmptyMesh`] if `vertices` or `quads` is empty,
    /// [`MeshError::FieldLengthMismatch`] if `regions.len() != quads.len()`,
    /// [`MeshError::NonFiniteCoordinate`] if any vertex coordinate is non-finite, or
    /// [`MeshError::InvalidVertexIndex`] if any quad references an out-of-range vertex.
    pub fn from_raw_quads(
        vertices: Vec<[f64; 2]>,
        quads: Vec<[usize; 4]>,
        regions: Vec<RegionId>,
        order: usize,
    ) -> Result<Self, MeshError> {
        let rule = GllRule1D::new(order)?;

        if vertices.is_empty() || quads.is_empty() {
            return Err(MeshError::EmptyMesh);
        }

        if regions.len() != quads.len() {
            return Err(MeshError::FieldLengthMismatch {
                expected: quads.len(),
                actual: regions.len(),
            });
        }

        if vertices
            .iter()
            .any(|p| !p[0].is_finite() || !p[1].is_finite())
        {
            return Err(MeshError::NonFiniteCoordinate);
        }

        let n_verts = vertices.len();

        for q in &quads {
            for &v in q {
                if v >= n_verts {
                    return Err(MeshError::InvalidVertexIndex {
                        index: v,
                        vertex_count: n_verts,
                    });
                }
            }
        }

        let n1d = order + 1;
        let n_elem_dofs = n1d * n1d;
        let nodes = rule.nodes();

        let mut dof_coords = vertices.clone();
        let mut elem_dofs = vec![0_usize; quads.len() * n_elem_dofs];

        // Track edge interior DOF start index and incidence count to identify exterior boundary edges.
        let mut edge_map: BTreeMap<[usize; 2], (usize, usize)> = BTreeMap::new();
        let mut edge_dofs_of: BTreeMap<[usize; 2], Vec<usize>> = BTreeMap::new();

        for (e_idx, &q) in quads.iter().enumerate() {
            let [v0, v1, v2, v3] = q;
            let p0 = vertices[v0];
            let p1 = vertices[v1];
            let p2 = vertices[v2];
            let p3 = vertices[v3];

            let base = e_idx * n_elem_dofs;
            let loc = |i: usize, j: usize| base + j * n1d + i;

            // 4 corners
            elem_dofs[loc(0, 0)] = v0;
            elem_dofs[loc(order, 0)] = v1;
            elem_dofs[loc(order, order)] = v2;
            elem_dofs[loc(0, order)] = v3;

            // 4 edges: bottom (v0->v1), right (v1->v2), top (v3->v2), left (v0->v3)
            let edge_specs = [
                (v0, v1, 0_usize), // bottom: (k, 0)
                (v1, v2, 1_usize), // right: (order, k)
                (v3, v2, 2_usize), // top: (k, order)
                (v0, v3, 3_usize), // left: (0, k)
            ];

            for (a, b, side) in edge_specs {
                let key = if a < b { [a, b] } else { [b, a] };
                let entry = edge_map.entry(key).or_insert_with(|| {
                    let start = dof_coords.len();
                    let pa = vertices[key[0]];
                    let pb = vertices[key[1]];
                    let mut all_edge = Vec::with_capacity(n1d);
                    all_edge.push(key[0]);

                    for &node in &nodes[1..order] {
                        let t = f64::midpoint(1.0, node);
                        let x = (1.0 - t) * pa[0] + t * pb[0];
                        let y = (1.0 - t) * pa[1] + t * pb[1];
                        let id = dof_coords.len();
                        dof_coords.push([x, y]);
                        all_edge.push(id);
                    }

                    all_edge.push(key[1]);
                    edge_dofs_of.insert(key, all_edge);
                    (start, 0)
                });

                entry.1 += 1;
                let start = entry.0;
                let forward = a < b;

                for k in 1..order {
                    let dof_id = if forward {
                        start + (k - 1)
                    } else {
                        start + (order - 1 - k)
                    };

                    match side {
                        0 => elem_dofs[loc(k, 0)] = dof_id,
                        1 => elem_dofs[loc(order, k)] = dof_id,
                        2 => elem_dofs[loc(k, order)] = dof_id,
                        _ => elem_dofs[loc(0, k)] = dof_id,
                    }
                }
            }

            // Interior GLL nodes mapped via bilinear isoparametric quad transformation.
            for j in 1..order {
                let eta = nodes[j];
                let e0 = 0.5 * (1.0 - eta);
                let e1 = f64::midpoint(1.0, eta);

                for i in 1..order {
                    let xi = nodes[i];
                    let s0 = 0.5 * (1.0 - xi);
                    let s1 = f64::midpoint(1.0, xi);

                    let w00 = s0 * e0;
                    let w10 = s1 * e0;
                    let w11 = s1 * e1;
                    let w01 = s0 * e1;

                    let x = w00 * p0[0] + w10 * p1[0] + w11 * p2[0] + w01 * p3[0];
                    let y = w00 * p0[1] + w10 * p1[1] + w11 * p2[1] + w01 * p3[1];

                    let id = dof_coords.len();
                    dof_coords.push([x, y]);
                    elem_dofs[loc(i, j)] = id;
                }
            }
        }

        let mut is_bnd = vec![false; dof_coords.len()];

        for (key, &(_, count)) in &edge_map {
            if count == 1
                && let Some(dofs) = edge_dofs_of.get(key)
            {
                for &d in dofs {
                    is_bnd[d] = true;
                }
            }
        }

        let boundary_dofs = is_bnd
            .iter()
            .enumerate()
            .filter_map(|(d, &b)| b.then_some(d))
            .collect();

        Ok(Self {
            order,
            rule,
            num_elements: quads.len(),
            dof_coords,
            elem_dofs,
            elem_regions: regions,
            boundary_dofs,
        })
    }

    /// Polynomial order `p`.
    #[inline]
    pub const fn order(&self) -> usize {
        self.order
    }

    /// 1D GLL node count `n = p + 1`.
    #[inline]
    pub const fn n1d(&self) -> usize {
        self.order + 1
    }

    /// Number of local DOFs per quadrilateral element `(p + 1)²`.
    #[inline]
    pub const fn elem_dof_count(&self) -> usize {
        let n = self.order + 1;
        n * n
    }

    /// Underlying 1D GLL quadrature and differentiation rule.
    #[inline]
    pub fn rule(&self) -> &GllRule1D {
        &self.rule
    }

    /// Number of high-order quadrilateral spectral elements.
    #[inline]
    pub const fn num_elements(&self) -> usize {
        self.num_elements
    }

    /// Total number of global `C⁰` DOFs.
    #[inline]
    pub fn num_dofs(&self) -> usize {
        self.dof_coords.len()
    }

    /// Physical `[x, y]` coordinates of every global GLL DOF.
    #[inline]
    pub fn dof_coords(&self) -> &[[f64; 2]] {
        &self.dof_coords
    }

    /// Flat element-to-global DOF table of length `num_elements() * (p + 1)²`.
    #[inline]
    pub fn elem_dofs_flat(&self) -> &[usize] {
        &self.elem_dofs
    }

    /// Global DOF indices for spectral element `elem_idx` in `(j, i)` tensor order.
    #[inline]
    pub fn element_dofs(&self, elem_idx: usize) -> &[usize] {
        let n_loc = self.elem_dof_count();
        let start = elem_idx * n_loc;
        &self.elem_dofs[start..start + n_loc]
    }

    /// Region identifier per spectral element.
    #[inline]
    pub fn elem_regions(&self) -> &[RegionId] {
        &self.elem_regions
    }

    /// Sorted exterior boundary global DOF indices.
    #[inline]
    pub fn boundary_dofs(&self) -> &[usize] {
        &self.boundary_dofs
    }

    /// Apply an in-place smooth coordinate mapping `f([x, y]) -> [x', y']` to all GLL DOF
    /// coordinates (enabling curved isoparametric high-order domains).
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::NonFiniteCoordinate`] if any mapped coordinate is non-finite.
    pub fn map_coordinates(
        &mut self,
        mut f: impl FnMut([f64; 2]) -> [f64; 2],
    ) -> Result<(), MeshError> {
        for p in &mut self.dof_coords {
            let mapped = f(*p);

            if !mapped[0].is_finite() || !mapped[1].is_finite() {
                return Err(MeshError::NonFiniteCoordinate);
            }

            *p = mapped;
        }

        Ok(())
    }

    /// Extract the Low-Order-Refined (`LOR`) `Q_1` micro-quadrilateral mesh `(sub_quads,
    /// sub_regions)` connecting adjacent GLL nodes inside every spectral element.
    ///
    /// Produces `num_elements() * p²` micro-quads sharing the exact same global DOF numbering as
    /// this high-order mesh.
    pub fn lor_sub_quads(&self) -> (Vec<[usize; 4]>, Vec<RegionId>) {
        let p = self.order;
        let n1d = self.n1d();
        let mut sub_quads = Vec::with_capacity(self.num_elements * p * p);
        let mut sub_regions = Vec::with_capacity(self.num_elements * p * p);

        for e in 0..self.num_elements {
            let dofs = self.element_dofs(e);
            let region = self.elem_regions[e];

            for j in 0..p {
                for i in 0..p {
                    let v00 = dofs[j * n1d + i];
                    let v10 = dofs[j * n1d + (i + 1)];
                    let v11 = dofs[(j + 1) * n1d + (i + 1)];
                    let v01 = dofs[(j + 1) * n1d + i];

                    sub_quads.push([v00, v10, v11, v01]);
                    sub_regions.push(region);
                }
            }
        }

        (sub_quads, sub_regions)
    }
}

/// Conforming 3D hexahedral spectral-element mesh of polynomial order `p ∈ 1..=6`.
///
/// Global DOFs correspond directly to the `C⁰`-continuous tensor-product GLL nodes across
/// vertices, shared edges, shared faces (with exact dihedral orientation matching across all 8
/// square symmetries), and element interiors. Local element DOFs are stored in `k`-major (`ζ`),
/// `j`-middle (`η`), `i`-minor (`ξ`) order: `local_idx = (k * (p + 1) + j) * (p + 1) + i`.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HexSpectralMesh {
    order: usize,
    rule: GllRule1D,
    num_elements: usize,
    dof_coords: Vec<[f64; 3]>,
    elem_dofs: Vec<usize>,
    elem_regions: Vec<RegionId>,
    boundary_dofs: Vec<usize>,
}

/// Local vertex indices of the 12 hexahedron edges in `[-1, 1]^3` parametric coordinates:
/// `(start_v, end_v, axis, fixed_a, fixed_b)` where:
/// - `axis == 0`: varies `i ∈ 1..p` at `(i, fixed_a, fixed_b)`
/// - `axis == 1`: varies `j ∈ 1..p` at `(fixed_a, j, fixed_b)`
/// - `axis == 2`: varies `k ∈ 1..p` at `(fixed_a, fixed_b, k)`
const HEX_EDGES: [(usize, usize, usize, usize, usize); 12] = [
    // x-aligned edges (axis = 0, fixed = (j_flag, k_flag))
    (0, 1, 0, 0, 0),
    (3, 2, 0, 1, 0),
    (4, 5, 0, 0, 1),
    (7, 6, 0, 1, 1),
    // y-aligned edges (axis = 1, fixed = (i_flag, k_flag))
    (0, 3, 1, 0, 0),
    (1, 2, 1, 1, 0),
    (4, 7, 1, 0, 1),
    (5, 6, 1, 1, 1),
    // z-aligned edges (axis = 2, fixed = (i_flag, j_flag))
    (0, 4, 2, 0, 0),
    (1, 5, 2, 1, 0),
    (2, 6, 2, 1, 1),
    (3, 7, 2, 0, 1),
];

/// Local vertex corners `[c00, c10, c11, c01]` and face plane specification `(fixed_axis,
/// fixed_flag)` for each of the 6 hexahedron faces.
///
/// The parametric face coordinates `(s, t) ∈ {0..=p}²` map to:
/// - `fixed_axis == 0` (`x` fixed): `(fixed, s, t)` with `(s=y, t=z)`
/// - `fixed_axis == 1` (`y` fixed): `(s, fixed, t)` with `(s=x, t=z)`
/// - `fixed_axis == 2` (`z` fixed): `(s, t, fixed)` with `(s=x, t=y)`
const HEX_FACES: [([usize; 4], usize, usize); 6] = [
    ([0, 3, 7, 4], 0, 0), // -x: (0, s, t) -> (0,0,0)=0, (0,1,0)=3, (0,1,1)=7, (0,0,1)=4
    ([1, 2, 6, 5], 0, 1), // +x: (p, s, t) -> (1,0,0)=1, (1,1,0)=2, (1,1,1)=6, (1,0,1)=5
    ([0, 1, 5, 4], 1, 0), // -y: (s, 0, t) -> (0,0,0)=0, (1,0,0)=1, (1,0,1)=5, (0,0,1)=4
    ([3, 2, 6, 7], 1, 1), // +y: (s, p, t) -> (0,1,0)=3, (1,1,0)=2, (1,1,1)=6, (0,1,1)=7
    ([0, 1, 2, 3], 2, 0), // -z: (s, t, 0) -> (0,0,0)=0, (1,0,0)=1, (1,1,0)=2, (0,1,0)=3
    ([4, 5, 6, 7], 2, 1), // +z: (s, t, p) -> (0,0,1)=4, (1,0,1)=5, (1,1,1)=6, (0,1,1)=7
];

struct FaceEntry {
    canonical_corners: [usize; 4],
    interior_start: usize,
    incidence: usize,
}

/// Map local face interior GLL coordinates `(s, t) ∈ {1..p-1}²` onto canonical face interior
/// coordinates `(cs, ct) ∈ {1..p-1}²` by matching `local_corners` against `canonical_corners`.
#[inline]
fn map_face_coords(
    canonical: [usize; 4],
    local: [usize; 4],
    s: usize,
    t: usize,
    order: usize,
) -> Option<(usize, usize)> {
    // Corner positions in canonical (u, v) ∈ {0, 1}²:
    // idx 0 -> (0, 0), idx 1 -> (1, 0), idx 2 -> (1, 1), idx 3 -> (0, 1).
    const UV: [(usize, usize); 4] = [(0, 0), (1, 0), (1, 1), (0, 1)];

    let find_pos = |v: usize| -> Option<usize> { canonical.iter().position(|&c| c == v) };

    let p00 = UV[find_pos(local[0])?];
    let p10 = UV[find_pos(local[1])?];
    let p01 = UV[find_pos(local[3])?];

    let ds_u = p10.0 as isize - p00.0 as isize;
    let ds_v = p10.1 as isize - p00.1 as isize;
    let dt_u = p01.0 as isize - p00.0 as isize;
    let dt_v = p01.1 as isize - p00.1 as isize;

    let cu = (p00.0 * order) as isize + ds_u * (s as isize) + dt_u * (t as isize);
    let cv = (p00.1 * order) as isize + ds_v * (s as isize) + dt_v * (t as isize);

    if cu <= 0 || cu >= order as isize || cv <= 0 || cv >= order as isize {
        return None;
    }

    Some((cu as usize, cv as usize))
}

impl HexSpectralMesh {
    /// Lift a validated 3D hexahedral [`Mesh`] to a conforming `Q_p` spectral-element mesh.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::InvalidGridDimensions`] if `order` is outside `1..=6`, or
    /// [`MeshError::UnsupportedCellKind`] if any cell in `mesh` is not a hexahedron.
    pub fn from_hex_mesh<F>(mesh: &Mesh<F>, order: usize) -> Result<Self, MeshError> {
        let mut vertices = Vec::with_capacity(mesh.vertex_count());

        for &p in mesh.vertices() {
            vertices.push(point_si(p));
        }

        let mut hexes = Vec::with_capacity(mesh.cell_count());
        let mut regions = Vec::with_capacity(mesh.cell_count());

        for cell in mesh.cells() {
            let CellVertices::Hexahedron(h) = cell.vertices else {
                return Err(MeshError::UnsupportedCellKind {
                    expected: "Hexahedron",
                    actual: cell.kind(),
                });
            };

            hexes.push(h);
            regions.push(cell.region);
        }

        Self::from_raw_hexes(vertices, hexes, regions, order)
    }

    /// Construct a conforming 3D `Q_p` spectral-element mesh directly from a
    /// [`StructuredGrid3D`].
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::InvalidGridDimensions`] if `order` is outside `1..=6`.
    pub fn from_structured_grid_3d<F>(
        grid: &StructuredGrid3D<F>,
        order: usize,
        region: RegionId,
    ) -> Result<Self, MeshError> {
        let mesh = grid.into_hex_mesh(region);
        Self::from_hex_mesh(&mesh, order)
    }

    /// Construct a conforming 3D `Q_p` spectral-element mesh from raw 3D vertex coordinates,
    /// hexahedron corner indices `[v0, v1, v2, v3, v4, v5, v6, v7]`, and per-element region tags.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::InvalidGridDimensions`] if `order` is outside `1..=6`,
    /// [`MeshError::EmptyMesh`] if `vertices` or `hexes` is empty,
    /// [`MeshError::FieldLengthMismatch`] if `regions.len() != hexes.len()`,
    /// [`MeshError::NonFiniteCoordinate`] if any vertex coordinate is non-finite,
    /// [`MeshError::InvalidVertexIndex`] if any hex references an out-of-range vertex, or
    /// [`MeshError::DegenerateCell`] if face topology matching fails.
    pub fn from_raw_hexes(
        vertices: Vec<[f64; 3]>,
        hexes: Vec<[usize; 8]>,
        regions: Vec<RegionId>,
        order: usize,
    ) -> Result<Self, MeshError> {
        let rule = GllRule1D::new(order)?;

        if vertices.is_empty() || hexes.is_empty() {
            return Err(MeshError::EmptyMesh);
        }

        if regions.len() != hexes.len() {
            return Err(MeshError::FieldLengthMismatch {
                expected: hexes.len(),
                actual: regions.len(),
            });
        }

        if vertices
            .iter()
            .any(|p| !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite())
        {
            return Err(MeshError::NonFiniteCoordinate);
        }

        let n_verts = vertices.len();

        for h in &hexes {
            for &v in h {
                if v >= n_verts {
                    return Err(MeshError::InvalidVertexIndex {
                        index: v,
                        vertex_count: n_verts,
                    });
                }
            }
        }

        let n1d = order + 1;
        let n_elem_dofs = n1d * n1d * n1d;
        let nodes = rule.nodes();

        let mut dof_coords = vertices.clone();
        let mut elem_dofs = vec![0_usize; hexes.len() * n_elem_dofs];

        let mut edge_map: BTreeMap<[usize; 2], usize> = BTreeMap::new();
        let mut face_map: BTreeMap<[usize; 4], FaceEntry> = BTreeMap::new();

        for (e_idx, &h) in hexes.iter().enumerate() {
            let base = e_idx * n_elem_dofs;
            let loc = |i: usize, j: usize, k: usize| base + (k * n1d + j) * n1d + i;

            // 8 corners
            elem_dofs[loc(0, 0, 0)] = h[0];
            elem_dofs[loc(order, 0, 0)] = h[1];
            elem_dofs[loc(order, order, 0)] = h[2];
            elem_dofs[loc(0, order, 0)] = h[3];
            elem_dofs[loc(0, 0, order)] = h[4];
            elem_dofs[loc(order, 0, order)] = h[5];
            elem_dofs[loc(order, order, order)] = h[6];
            elem_dofs[loc(0, order, order)] = h[7];

            // 12 edges
            if order > 1 {
                for &(la, lb, axis, fa, fb) in &HEX_EDGES {
                    let va = h[la];
                    let vb = h[lb];
                    let key = if va < vb { [va, vb] } else { [vb, va] };

                    let start = *edge_map.entry(key).or_insert_with(|| {
                        let start_id = dof_coords.len();
                        let pa = vertices[key[0]];
                        let pb = vertices[key[1]];

                        for &node in &nodes[1..order] {
                            let t = f64::midpoint(1.0, node);
                            dof_coords.push([
                                (1.0 - t) * pa[0] + t * pb[0],
                                (1.0 - t) * pa[1] + t * pb[1],
                                (1.0 - t) * pa[2] + t * pb[2],
                            ]);
                        }

                        start_id
                    });

                    let forward = va < vb;
                    let fix_a = fa * order;
                    let fix_b = fb * order;

                    for m in 1..order {
                        let dof_id = if forward {
                            start + (m - 1)
                        } else {
                            start + (order - 1 - m)
                        };

                        match axis {
                            0 => elem_dofs[loc(m, fix_a, fix_b)] = dof_id,
                            1 => elem_dofs[loc(fix_a, m, fix_b)] = dof_id,
                            _ => elem_dofs[loc(fix_a, fix_b, m)] = dof_id,
                        }
                    }
                }
            }

            // 6 faces (always tracked for exterior boundary detection, interior DOFs for order > 1)
            let face_inner = order.saturating_sub(1);

            for &(local_idx, fixed_axis, fixed_flag) in &HEX_FACES {
                let local_corners = [
                    h[local_idx[0]],
                    h[local_idx[1]],
                    h[local_idx[2]],
                    h[local_idx[3]],
                ];
                let mut key = local_corners;
                key.sort_unstable();

                let entry = face_map.entry(key).or_insert_with(|| {
                    let interior_start = dof_coords.len();

                    if face_inner > 0 {
                        let p00 = vertices[local_corners[0]];
                        let p10 = vertices[local_corners[1]];
                        let p11 = vertices[local_corners[2]];
                        let p01 = vertices[local_corners[3]];

                        for &et in &nodes[1..order] {
                            let t0 = 0.5 * (1.0 - et);
                            let t1 = f64::midpoint(1.0, et);

                            for &es in &nodes[1..order] {
                                let s0 = 0.5 * (1.0 - es);
                                let s1 = f64::midpoint(1.0, es);

                                let w00 = s0 * t0;
                                let w10 = s1 * t0;
                                let w11 = s1 * t1;
                                let w01 = s0 * t1;

                                dof_coords.push([
                                    w00 * p00[0] + w10 * p10[0] + w11 * p11[0] + w01 * p01[0],
                                    w00 * p00[1] + w10 * p10[1] + w11 * p11[1] + w01 * p01[1],
                                    w00 * p00[2] + w10 * p10[2] + w11 * p11[2] + w01 * p01[2],
                                ]);
                            }
                        }
                    }

                    FaceEntry {
                        canonical_corners: local_corners,
                        interior_start,
                        incidence: 0,
                    }
                });

                entry.incidence += 1;

                if face_inner > 0 {
                    let canonical = entry.canonical_corners;
                    let interior_start = entry.interior_start;
                    let fixed_pos = fixed_flag * order;

                    for t in 1..order {
                        for s in 1..order {
                            let (cs, ct) =
                                map_face_coords(canonical, local_corners, s, t, order)
                                    .ok_or(MeshError::DegenerateCell { cell_index: e_idx })?;
                            let dof_id = interior_start + (ct - 1) * face_inner + (cs - 1);

                            match fixed_axis {
                                0 => elem_dofs[loc(fixed_pos, s, t)] = dof_id,
                                1 => elem_dofs[loc(s, fixed_pos, t)] = dof_id,
                                _ => elem_dofs[loc(s, t, fixed_pos)] = dof_id,
                            }
                        }
                    }
                }
            }

            // Interior GLL nodes mapped via trilinear isoparametric hex transformation.
            if order > 1 {
                let p = [
                    vertices[h[0]],
                    vertices[h[1]],
                    vertices[h[2]],
                    vertices[h[3]],
                    vertices[h[4]],
                    vertices[h[5]],
                    vertices[h[6]],
                    vertices[h[7]],
                ];

                for k in 1..order {
                    let z0 = 0.5 * (1.0 - nodes[k]);
                    let z1 = f64::midpoint(1.0, nodes[k]);

                    for j in 1..order {
                        let y0 = 0.5 * (1.0 - nodes[j]);
                        let y1 = f64::midpoint(1.0, nodes[j]);

                        for i in 1..order {
                            let x0 = 0.5 * (1.0 - nodes[i]);
                            let x1 = f64::midpoint(1.0, nodes[i]);

                            let w = [
                                x0 * y0 * z0,
                                x1 * y0 * z0,
                                x1 * y1 * z0,
                                x0 * y1 * z0,
                                x0 * y0 * z1,
                                x1 * y0 * z1,
                                x1 * y1 * z1,
                                x0 * y1 * z1,
                            ];

                            let mut coord = [0.0_f64; 3];

                            for c in 0..8 {
                                coord[0] += w[c] * p[c][0];
                                coord[1] += w[c] * p[c][1];
                                coord[2] += w[c] * p[c][2];
                            }

                            let id = dof_coords.len();
                            dof_coords.push(coord);
                            elem_dofs[loc(i, j, k)] = id;
                        }
                    }
                }
            }
        }

        // Identify all DOFs lying on exterior faces (incidence == 1).
        let mut is_bnd = vec![false; dof_coords.len()];

        for (e_idx, &h) in hexes.iter().enumerate() {
            let base = e_idx * n_elem_dofs;
            let loc = |i: usize, j: usize, k: usize| base + (k * n1d + j) * n1d + i;

            for &(local_idx, fixed_axis, fixed_flag) in &HEX_FACES {
                let mut key = [
                    h[local_idx[0]],
                    h[local_idx[1]],
                    h[local_idx[2]],
                    h[local_idx[3]],
                ];
                key.sort_unstable();

                if let Some(entry) = face_map.get(&key)
                    && entry.incidence == 1
                {
                    let fixed_pos = fixed_flag * order;

                    for t in 0..=order {
                        for s in 0..=order {
                            let dof_id = match fixed_axis {
                                0 => elem_dofs[loc(fixed_pos, s, t)],
                                1 => elem_dofs[loc(s, fixed_pos, t)],
                                _ => elem_dofs[loc(s, t, fixed_pos)],
                            };

                            is_bnd[dof_id] = true;
                        }
                    }
                }
            }
        }

        let boundary_dofs = is_bnd
            .iter()
            .enumerate()
            .filter_map(|(d, &b)| b.then_some(d))
            .collect();

        Ok(Self {
            order,
            rule,
            num_elements: hexes.len(),
            dof_coords,
            elem_dofs,
            elem_regions: regions,
            boundary_dofs,
        })
    }

    /// Polynomial order `p`.
    #[inline]
    pub const fn order(&self) -> usize {
        self.order
    }

    /// 1D GLL node count `n = p + 1`.
    #[inline]
    pub const fn n1d(&self) -> usize {
        self.order + 1
    }

    /// Number of local DOFs per hexahedral element `(p + 1)³`.
    #[inline]
    pub const fn elem_dof_count(&self) -> usize {
        let n = self.order + 1;
        n * n * n
    }

    /// Underlying 1D GLL quadrature and differentiation rule.
    #[inline]
    pub fn rule(&self) -> &GllRule1D {
        &self.rule
    }

    /// Number of high-order hexahedral spectral elements.
    #[inline]
    pub const fn num_elements(&self) -> usize {
        self.num_elements
    }

    /// Total number of global `C⁰` DOFs.
    #[inline]
    pub fn num_dofs(&self) -> usize {
        self.dof_coords.len()
    }

    /// Physical `[x, y, z]` coordinates of every global GLL DOF.
    #[inline]
    pub fn dof_coords(&self) -> &[[f64; 3]] {
        &self.dof_coords
    }

    /// Flat element-to-global DOF table of length `num_elements() * (p + 1)³`.
    #[inline]
    pub fn elem_dofs_flat(&self) -> &[usize] {
        &self.elem_dofs
    }

    /// Global DOF indices for spectral element `elem_idx` in `(k, j, i)` tensor order.
    #[inline]
    pub fn element_dofs(&self, elem_idx: usize) -> &[usize] {
        let n_loc = self.elem_dof_count();
        let start = elem_idx * n_loc;
        &self.elem_dofs[start..start + n_loc]
    }

    /// Region identifier per spectral element.
    #[inline]
    pub fn elem_regions(&self) -> &[RegionId] {
        &self.elem_regions
    }

    /// Sorted exterior boundary global DOF indices.
    #[inline]
    pub fn boundary_dofs(&self) -> &[usize] {
        &self.boundary_dofs
    }

    /// Apply an in-place smooth coordinate mapping `f([x, y, z]) -> [x', y', z']` to all GLL DOF
    /// coordinates (enabling curved isoparametric high-order 3D domains).
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::NonFiniteCoordinate`] if any mapped coordinate is non-finite.
    pub fn map_coordinates(
        &mut self,
        mut f: impl FnMut([f64; 3]) -> [f64; 3],
    ) -> Result<(), MeshError> {
        for p in &mut self.dof_coords {
            let mapped = f(*p);

            if !mapped[0].is_finite() || !mapped[1].is_finite() || !mapped[2].is_finite() {
                return Err(MeshError::NonFiniteCoordinate);
            }

            *p = mapped;
        }

        Ok(())
    }

    /// Extract the Low-Order-Refined (`LOR`) `Q_1` micro-hexahedral mesh `(sub_hexes,
    /// sub_regions)` connecting adjacent GLL nodes inside every spectral element.
    ///
    /// Produces `num_elements() * p³` micro-hexes sharing the exact same global DOF numbering as
    /// this high-order mesh.
    pub fn lor_sub_hexes(&self) -> (Vec<[usize; 8]>, Vec<RegionId>) {
        let p = self.order;
        let n1d = self.n1d();
        let mut sub_hexes = Vec::with_capacity(self.num_elements * p * p * p);
        let mut sub_regions = Vec::with_capacity(self.num_elements * p * p * p);

        for e in 0..self.num_elements {
            let dofs = self.element_dofs(e);
            let region = self.elem_regions[e];
            let idx = |i: usize, j: usize, k: usize| dofs[(k * n1d + j) * n1d + i];

            for k in 0..p {
                for j in 0..p {
                    for i in 0..p {
                        sub_hexes.push([
                            idx(i, j, k),
                            idx(i + 1, j, k),
                            idx(i + 1, j + 1, k),
                            idx(i, j + 1, k),
                            idx(i, j, k + 1),
                            idx(i + 1, j, k + 1),
                            idx(i + 1, j + 1, k + 1),
                            idx(i, j + 1, k + 1),
                        ]);
                        sub_regions.push(region);
                    }
                }
            }
        }

        (sub_hexes, sub_regions)
    }
}
