//! Conforming h-adaptive Rivara / Plaza longest-edge bisection refinement for 2D triangular and
//! 3D tetrahedral meshes.
//!
//! - **2D triangular refinement** ([`refine_triangles_rivara`]) walks the Rivara longest-edge
//!   propagation path (LEPP) from each marked triangle until reaching a terminal edge (an edge that
//!   is the longest edge of every incident triangle), then bisects that terminal edge at its exact
//!   midpoint across all incident triangles and matching boundary edges.
//! - **3D tetrahedral refinement** ([`refine_tetrahedra_rivara`]) walks the 3D Rivara–Plaza LEPP
//!   from each marked tetrahedron until reaching a terminal edge across its full edge star, then
//!   bisects that edge across every tetrahedron in the star and every incident boundary triangle.
//!
//! Both routines use `canonical_edge_len_sq` and `compare_edge_length_tiebreak` to establish a
//! deterministic strict total order on mesh edges, guaranteeing finite acyclic LEPP walks, zero
//! hanging nodes, exact orientation preservation, and exact boundary tag and winding preservation
//! with `#![no_std]` + `alloc` and `#![forbid(unsafe_code)]`.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;
use core::cmp::Ordering;

use thaum::f64::Length;
use thaum::{Coordinate, Float};
use thaum_geometry::Point3;

use super::predicates::{
    TetQuality, TriQuality, canonical_edge, canonical_edge_len_sq, compare_edge_length_tiebreak,
    compute_tet_quality, compute_tri_quality,
};
use crate::mesh::{
    BoundaryFace, BoundaryTag, BoundaryVertices, Cell, CellVertices, Mesh, MeshError, RegionId,
    cross3, dot3, norm3, point_from_si, point_si, sub3, tet_signed_volume_si, triangle_area_si,
};

/// Configuration options controlling h-adaptive Rivara / Plaza longest-edge bisection refinement.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RefinementOptions {
    /// Maximum number of adaptive refinement passes to execute.
    pub max_iterations: usize,
    /// Upper bound on the live cell count during refinement.
    pub max_cells: usize,
    /// Optional minimum longest-edge physical length below which cells are not marked for
    /// refinement.
    pub min_edge_length: Option<Length>,
    /// Minimum acceptable child dihedral angle in degrees for 3D tetrahedral bisection (`0.0`
    /// disables the dihedral quality guard).
    pub min_dihedral_deg: f64,
}

impl Default for RefinementOptions {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl RefinementOptions {
    /// Construct refinement options with defaults (`max_iterations: 6`, `max_cells: 50_000`,
    /// `min_edge_length: None`, `min_dihedral_deg: 0.0`).
    #[inline]
    pub const fn new() -> Self {
        Self {
            max_iterations: 6,
            max_cells: 50_000,
            min_edge_length: None,
            min_dihedral_deg: 0.0,
        }
    }

    /// Set the maximum number of adaptive refinement passes.
    #[inline]
    pub const fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Set the upper bound on the live cell count during refinement.
    #[inline]
    pub const fn with_max_cells(mut self, max_cells: usize) -> Self {
        self.max_cells = max_cells;
        self
    }

    /// Set the minimum longest-edge physical length below which cells are skipped.
    #[inline]
    pub fn with_min_edge_length(mut self, min_edge_length: impl Into<Option<Length>>) -> Self {
        self.min_edge_length = min_edge_length.into();
        self
    }

    /// Set the minimum acceptable child dihedral angle in degrees for 3D tetrahedral bisection.
    #[inline]
    pub const fn with_min_dihedral_deg(mut self, min_dihedral_deg: f64) -> Self {
        self.min_dihedral_deg = min_dihedral_deg;
        self
    }
}

/// Summary statistics returned by h-adaptive Rivara / Plaza mesh refinement.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RefinementReport {
    /// Number of refinement iterations in which at least one edge was bisected.
    pub iterations_run: usize,
    /// Number of cells in the input mesh prior to refinement.
    pub initial_cell_count: usize,
    /// Number of cells in the refined output mesh.
    pub final_cell_count: usize,
    /// Total number of mesh edges bisected across all iterations.
    pub edges_bisected: usize,
    /// Shortest edge physical length across all cells of the refined mesh.
    pub final_min_edge: Length,
    /// Longest edge physical length across all cells of the refined mesh.
    pub final_max_edge: Length,
}

// ---------------------------------------------------------------------------
// Shared geometry and adjacency helpers
// ---------------------------------------------------------------------------

fn validate_options(options: &RefinementOptions) -> Result<Option<f64>, MeshError> {
    if options.max_cells == 0 {
        return Err(MeshError::InvalidGridDimensions);
    }

    let min_edge_si = match options.min_edge_length {
        Some(length) => {
            let value = length.into_si();

            if !value.is_finite() || value <= 0.0 {
                return Err(MeshError::NonPositiveSpacing);
            }

            Some(value)
        }
        None => None,
    };

    if !options.min_dihedral_deg.is_finite() || options.min_dihedral_deg < 0.0 {
        return Err(MeshError::InvalidGridDimensions);
    }

    Ok(min_edge_si)
}

#[inline]
fn midpoint3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        f64::midpoint(a[0], b[0]),
        f64::midpoint(a[1], b[1]),
        f64::midpoint(a[2], b[2]),
    ]
}

#[inline]
fn tri_centroid(p0: [f64; 3], p1: [f64; 3], p2: [f64; 3]) -> [f64; 3] {
    [
        (p0[0] + p1[0] + p2[0]) / 3.0,
        (p0[1] + p1[1] + p2[1]) / 3.0,
        (p0[2] + p1[2] + p2[2]) / 3.0,
    ]
}

#[inline]
fn tet_centroid(p0: [f64; 3], p1: [f64; 3], p2: [f64; 3], p3: [f64; 3]) -> [f64; 3] {
    [
        0.25 * (p0[0] + p1[0] + p2[0] + p3[0]),
        0.25 * (p0[1] + p1[1] + p2[1] + p3[1]),
        0.25 * (p0[2] + p1[2] + p2[2] + p3[2]),
    ]
}

#[inline]
const fn tri_edges(verts: [usize; 3]) -> [[usize; 2]; 3] {
    [
        canonical_edge(verts[0], verts[1]),
        canonical_edge(verts[1], verts[2]),
        canonical_edge(verts[2], verts[0]),
    ]
}

#[inline]
const fn tet_edges(verts: [usize; 4]) -> [[usize; 2]; 6] {
    [
        canonical_edge(verts[0], verts[1]),
        canonical_edge(verts[0], verts[2]),
        canonical_edge(verts[0], verts[3]),
        canonical_edge(verts[1], verts[2]),
        canonical_edge(verts[1], verts[3]),
        canonical_edge(verts[2], verts[3]),
    ]
}

#[inline]
fn longest_edge_of_tri(pts: &[[f64; 3]], verts: [usize; 3]) -> ([usize; 2], f64) {
    let edges = tri_edges(verts);
    let mut best_edge = edges[0];
    let mut best_len_sq = canonical_edge_len_sq(pts, best_edge[0], best_edge[1]);

    for &edge in &edges[1..] {
        let len_sq = canonical_edge_len_sq(pts, edge[0], edge[1]);

        if compare_edge_length_tiebreak(len_sq, edge, best_len_sq, best_edge) == Ordering::Greater {
            best_edge = edge;
            best_len_sq = len_sq;
        }
    }

    (best_edge, best_len_sq)
}

#[inline]
fn longest_edge_of_tet(pts: &[[f64; 3]], verts: [usize; 4]) -> ([usize; 2], f64) {
    let edges = tet_edges(verts);
    let mut best_edge = edges[0];
    let mut best_len_sq = canonical_edge_len_sq(pts, best_edge[0], best_edge[1]);

    for &edge in &edges[1..] {
        let len_sq = canonical_edge_len_sq(pts, edge[0], edge[1]);

        if compare_edge_length_tiebreak(len_sq, edge, best_len_sq, best_edge) == Ordering::Greater {
            best_edge = edge;
            best_len_sq = len_sq;
        }
    }

    (best_edge, best_len_sq)
}

#[inline]
fn split_tri_verts(verts: [usize; 3], u: usize, v: usize, m: usize) -> ([usize; 3], [usize; 3]) {
    let child1 = verts.map(|idx| if idx == v { m } else { idx });
    let child2 = verts.map(|idx| if idx == u { m } else { idx });

    (child1, child2)
}

#[inline]
fn split_tet_verts(verts: [usize; 4], u: usize, v: usize, m: usize) -> ([usize; 4], [usize; 4]) {
    let child1 = verts.map(|idx| if idx == v { m } else { idx });
    let child2 = verts.map(|idx| if idx == u { m } else { idx });

    (child1, child2)
}

#[inline]
fn insert_edge_entry(map: &mut BTreeMap<[usize; 2], Vec<usize>>, edge: [usize; 2], id: usize) {
    map.entry(edge).or_default().push(id);
}

#[inline]
fn remove_edge_entry(map: &mut BTreeMap<[usize; 2], Vec<usize>>, edge: [usize; 2], id: usize) {
    let should_remove_key = if let Some(bucket) = map.get_mut(&edge) {
        if let Some(pos) = bucket.iter().position(|&entry| entry == id) {
            bucket.swap_remove(pos);
        }

        bucket.is_empty()
    } else {
        false
    };

    if should_remove_key {
        map.remove(&edge);
    }
}

// ---------------------------------------------------------------------------
// 2D Rivara LEPP triangular refinement
// ---------------------------------------------------------------------------

struct TriEntry {
    verts: [usize; 3],
    region: RegionId,
    alive: bool,
    longest_edge: [usize; 2],
    longest_len_sq: f64,
}

struct BoundaryEdgeEntry {
    verts: [usize; 2],
    tag: BoundaryTag,
    alive: bool,
}

struct TriRefiner<F> {
    pts: Vec<[f64; 3]>,
    vertices: Vec<Point3<F>>,
    tris: Vec<TriEntry>,
    edge_to_tris: BTreeMap<[usize; 2], Vec<usize>>,
    bfaces: Vec<BoundaryEdgeEntry>,
    edge_to_bfaces: BTreeMap<[usize; 2], Vec<usize>>,
    preserved_boundary: Vec<BoundaryFace>,
    live_count: usize,
}

impl<F> TriRefiner<F> {
    fn from_mesh(mesh: &Mesh<F>) -> Result<Self, MeshError> {
        let vertices: Vec<Point3<F>> = mesh.vertices().to_vec();
        let pts: Vec<[f64; 3]> = vertices.iter().map(|&p| point_si(p)).collect();

        let mut refiner = Self {
            pts,
            vertices,
            tris: Vec::with_capacity(mesh.cell_count()),
            edge_to_tris: BTreeMap::new(),
            bfaces: Vec::with_capacity(mesh.boundary_faces().len()),
            edge_to_bfaces: BTreeMap::new(),
            preserved_boundary: Vec::new(),
            live_count: 0,
        };

        for cell in mesh.cells() {
            let verts = match cell.vertices {
                CellVertices::Triangle(idx) => idx,
                _ => {
                    return Err(MeshError::UnsupportedCellKind {
                        expected: "Triangle",
                        actual: cell.kind(),
                    });
                }
            };

            refiner.spawn_tri(verts, cell.region);
            refiner.live_count += 1;
        }

        for &face in mesh.boundary_faces() {
            match face.vertices {
                BoundaryVertices::Edge(verts) => {
                    refiner.spawn_boundary_edge(verts, face.tag);
                }
                _ => {
                    refiner.preserved_boundary.push(face);
                }
            }
        }

        Ok(refiner)
    }

    fn spawn_tri(&mut self, verts: [usize; 3], region: RegionId) {
        let (longest_edge, longest_len_sq) = longest_edge_of_tri(&self.pts, verts);
        let tri_id = self.tris.len();

        self.tris.push(TriEntry {
            verts,
            region,
            alive: true,
            longest_edge,
            longest_len_sq,
        });

        for edge in tri_edges(verts) {
            insert_edge_entry(&mut self.edge_to_tris, edge, tri_id);
        }
    }

    fn spawn_boundary_edge(&mut self, verts: [usize; 2], tag: BoundaryTag) {
        let bf_id = self.bfaces.len();

        self.bfaces.push(BoundaryEdgeEntry {
            verts,
            tag,
            alive: true,
        });

        let edge = canonical_edge(verts[0], verts[1]);
        insert_edge_entry(&mut self.edge_to_bfaces, edge, bf_id);
    }

    fn find_terminal_edge(&self, start: usize) -> [usize; 2] {
        let mut curr = start;

        loop {
            let curr_edge = self.tris[curr].longest_edge;
            let curr_len_sq = self.tris[curr].longest_len_sq;
            let mut next_step: Option<(usize, [usize; 2], f64)> = None;

            if let Some(neighbors) = self.edge_to_tris.get(&curr_edge) {
                for &nb in neighbors {
                    if nb == curr {
                        continue;
                    }

                    let nb_edge = self.tris[nb].longest_edge;
                    let nb_len_sq = self.tris[nb].longest_len_sq;

                    if compare_edge_length_tiebreak(nb_len_sq, nb_edge, curr_len_sq, curr_edge)
                        == Ordering::Greater
                    {
                        let is_better = match next_step {
                            None => true,
                            Some((_, best_edge, best_len_sq)) => {
                                compare_edge_length_tiebreak(
                                    nb_len_sq,
                                    nb_edge,
                                    best_len_sq,
                                    best_edge,
                                ) == Ordering::Greater
                            }
                        };

                        if is_better {
                            next_step = Some((nb, nb_edge, nb_len_sq));
                        }
                    }
                }
            }

            match next_step {
                Some((nb, _, _)) => curr = nb,
                None => return curr_edge,
            }
        }
    }

    fn can_bisect_star(&self, star: &[usize], u: usize, v: usize, m_pt: [f64; 3]) -> bool {
        if m_pt == self.pts[u] || m_pt == self.pts[v] {
            return false;
        }

        for &tri_id in star {
            let verts = self.tris[tri_id].verts;
            let c1 = verts.map(|idx| if idx == v { m_pt } else { self.pts[idx] });
            let c2 = verts.map(|idx| if idx == u { m_pt } else { self.pts[idx] });

            if triangle_area_si(c1[0], c1[1], c1[2]).is_none()
                || triangle_area_si(c2[0], c2[1], c2[2]).is_none()
            {
                return false;
            }

            let n1 = cross3(sub3(c1[1], c1[0]), sub3(c1[2], c1[0]));
            let n2 = cross3(sub3(c2[1], c2[0]), sub3(c2[2], c2[0]));

            if dot3(n1, n2) <= 0.0 {
                return false;
            }
        }

        true
    }

    fn bisect_edge(&mut self, edge: [usize; 2], m_pt: [f64; 3]) -> usize {
        let Some(star) = self.edge_to_tris.remove(&edge) else {
            return 0;
        };

        let [u, v] = edge;
        let m = self.pts.len();

        self.pts.push(m_pt);
        self.vertices.push(point_from_si(m_pt));

        for &tri_id in &star {
            let verts = self.tris[tri_id].verts;
            let region = self.tris[tri_id].region;
            self.tris[tri_id].alive = false;

            for other_e in tri_edges(verts) {
                if other_e != edge {
                    remove_edge_entry(&mut self.edge_to_tris, other_e, tri_id);
                }
            }

            let (child1, child2) = split_tri_verts(verts, u, v, m);

            self.spawn_tri(child1, region);
            self.spawn_tri(child2, region);
        }

        if let Some(incident_bfaces) = self.edge_to_bfaces.remove(&edge) {
            for bf_id in incident_bfaces {
                let [a, b] = self.bfaces[bf_id].verts;
                let tag = self.bfaces[bf_id].tag;
                self.bfaces[bf_id].alive = false;

                self.spawn_boundary_edge([a, m], tag);
                self.spawn_boundary_edge([m, b], tag);
            }
        }

        self.live_count += star.len();

        star.len()
    }

    fn edge_extrema(&self) -> (Length, Length) {
        let mut min_e = f64::INFINITY;
        let mut max_e = 0.0_f64;

        for tri in &self.tris {
            if !tri.alive {
                continue;
            }

            for [u, v] in tri_edges(tri.verts) {
                let len = norm3(sub3(self.pts[v], self.pts[u]));

                min_e = Float::min(min_e, len);
                max_e = Float::max(max_e, len);
            }
        }

        (Length::from_si(min_e), Length::from_si(max_e))
    }

    fn into_mesh(self) -> Result<Mesh<F>, MeshError> {
        let mut cells = Vec::with_capacity(self.live_count);

        for tri in &self.tris {
            if tri.alive {
                cells.push(Cell::triangle(tri.verts, tri.region));
            }
        }

        let live_bfaces = self.bfaces.iter().filter(|bf| bf.alive).count();
        let mut boundary_faces = Vec::with_capacity(live_bfaces + self.preserved_boundary.len());

        for bf in &self.bfaces {
            if bf.alive {
                boundary_faces.push(BoundaryFace::edge(bf.verts, bf.tag));
            }
        }

        boundary_faces.extend(self.preserved_boundary);

        Mesh::new(self.vertices, cells, boundary_faces)
    }
}

/// Refine a 2D triangular [`Mesh`] using h-adaptive Rivara longest-edge propagation path (LEPP)
/// bisection.
///
/// In each iteration (up to `options.max_iterations`), `should_refine` is evaluated on every live
/// triangle whose longest edge exceeds `options.min_edge_length` (when specified), receiving the
/// triangle centroid in frame `F`, its [`RegionId`], and its [`TriQuality`] metrics. Marked
/// triangles are refined conformally by walking their LEPP to a terminal edge and bisecting that
/// edge across all incident triangles and boundary edges, preserving orientation, region tags, and
/// [`BoundaryTag`]s without introducing hanging nodes.
///
/// # Errors
///
/// Returns:
/// - [`MeshError::InvalidGridDimensions`] if `options.max_cells == 0` or if
///   `options.min_dihedral_deg` is negative or non-finite,
/// - [`MeshError::NonPositiveSpacing`] if `options.min_edge_length` is `Some(len)` and `len` is
///   non-finite or non-positive,
/// - [`MeshError::UnsupportedCellKind`] if any cell in `mesh` is not a
///   [`crate::CellKind::Triangle`],
/// - [`MeshError::DegenerateCell`] if any triangle is numerically degenerate.
pub fn refine_triangles_rivara<F, P>(
    mesh: &Mesh<F>,
    options: &RefinementOptions,
    mut should_refine: P,
) -> Result<(Mesh<F>, RefinementReport), MeshError>
where
    P: FnMut(Point3<F>, RegionId, &TriQuality) -> bool,
{
    let min_edge_si = validate_options(options)?;
    let mut refiner = TriRefiner::from_mesh(mesh)?;

    let initial_cell_count = refiner.live_count;
    let mut iterations_run = 0_usize;
    let mut edges_bisected = 0_usize;
    let mut marked = Vec::new();

    for _iter in 0..options.max_iterations {
        if refiner.live_count >= options.max_cells {
            break;
        }

        marked.clear();

        for (idx, tri) in refiner.tris.iter().enumerate() {
            if !tri.alive {
                continue;
            }

            let [a, b, c] = tri.verts;
            let pa = refiner.pts[a];
            let pb = refiner.pts[b];
            let pc = refiner.pts[c];

            let quality = compute_tri_quality(pa, pb, pc)
                .ok_or(MeshError::DegenerateCell { cell_index: idx })?;

            if min_edge_si.is_some_and(|limit| quality.max_edge.into_si() <= limit) {
                continue;
            }

            let centroid = point_from_si(tri_centroid(pa, pb, pc));

            if should_refine(centroid, tri.region, &quality) {
                marked.push(idx);
            }
        }

        if marked.is_empty() {
            break;
        }

        let mut bisected_in_iter = 0_usize;
        let mut hit_cell_limit = false;

        for &t0 in &marked {
            while refiner.tris[t0].alive && refiner.live_count < options.max_cells {
                let terminal = refiner.find_terminal_edge(t0);

                let Some(star) = refiner.edge_to_tris.get(&terminal) else {
                    break;
                };

                if refiner.live_count + star.len() > options.max_cells {
                    hit_cell_limit = true;
                    break;
                }

                let m_pt = midpoint3(refiner.pts[terminal[0]], refiner.pts[terminal[1]]);

                if !refiner.can_bisect_star(star, terminal[0], terminal[1], m_pt) {
                    break;
                }

                if refiner.bisect_edge(terminal, m_pt) == 0 {
                    break;
                }

                edges_bisected += 1;
                bisected_in_iter += 1;
            }

            if hit_cell_limit || refiner.live_count >= options.max_cells {
                break;
            }
        }

        if bisected_in_iter == 0 {
            break;
        }

        iterations_run += 1;

        if hit_cell_limit {
            break;
        }
    }

    let (final_min_edge, final_max_edge) = refiner.edge_extrema();
    let refined = refiner.into_mesh()?;

    let report = RefinementReport {
        iterations_run,
        initial_cell_count,
        final_cell_count: refined.cell_count(),
        edges_bisected,
        final_min_edge,
        final_max_edge,
    };

    Ok((refined, report))
}

// ---------------------------------------------------------------------------
// 3D Rivara–Plaza terminal longest-edge star bisection refinement
// ---------------------------------------------------------------------------

struct TetEntry {
    verts: [usize; 4],
    region: RegionId,
    alive: bool,
    longest_edge: [usize; 2],
    longest_len_sq: f64,
}

struct BoundaryTriEntry {
    verts: [usize; 3],
    tag: BoundaryTag,
    alive: bool,
}

struct TetRefiner<F> {
    pts: Vec<[f64; 3]>,
    vertices: Vec<Point3<F>>,
    tets: Vec<TetEntry>,
    edge_to_tets: BTreeMap<[usize; 2], Vec<usize>>,
    bfaces: Vec<BoundaryTriEntry>,
    edge_to_bfaces: BTreeMap<[usize; 2], Vec<usize>>,
    preserved_boundary: Vec<BoundaryFace>,
    live_count: usize,
}

impl<F> TetRefiner<F> {
    fn from_mesh(mesh: &Mesh<F>) -> Result<Self, MeshError> {
        let vertices: Vec<Point3<F>> = mesh.vertices().to_vec();
        let pts: Vec<[f64; 3]> = vertices.iter().map(|&p| point_si(p)).collect();

        let mut refiner = Self {
            pts,
            vertices,
            tets: Vec::with_capacity(mesh.cell_count()),
            edge_to_tets: BTreeMap::new(),
            bfaces: Vec::with_capacity(mesh.boundary_faces().len()),
            edge_to_bfaces: BTreeMap::new(),
            preserved_boundary: Vec::new(),
            live_count: 0,
        };

        for cell in mesh.cells() {
            let verts = match cell.vertices {
                CellVertices::Tetrahedron(idx) => idx,
                _ => {
                    return Err(MeshError::UnsupportedCellKind {
                        expected: "Tetrahedron",
                        actual: cell.kind(),
                    });
                }
            };

            refiner.spawn_tet(verts, cell.region);
            refiner.live_count += 1;
        }

        for &face in mesh.boundary_faces() {
            match face.vertices {
                BoundaryVertices::Triangle(verts) => {
                    refiner.spawn_boundary_tri(verts, face.tag);
                }
                _ => {
                    refiner.preserved_boundary.push(face);
                }
            }
        }

        Ok(refiner)
    }

    fn spawn_tet(&mut self, verts: [usize; 4], region: RegionId) {
        let (longest_edge, longest_len_sq) = longest_edge_of_tet(&self.pts, verts);
        let tet_id = self.tets.len();

        self.tets.push(TetEntry {
            verts,
            region,
            alive: true,
            longest_edge,
            longest_len_sq,
        });

        for edge in tet_edges(verts) {
            insert_edge_entry(&mut self.edge_to_tets, edge, tet_id);
        }
    }

    fn spawn_boundary_tri(&mut self, verts: [usize; 3], tag: BoundaryTag) {
        let bf_id = self.bfaces.len();

        self.bfaces.push(BoundaryTriEntry {
            verts,
            tag,
            alive: true,
        });

        for edge in tri_edges(verts) {
            insert_edge_entry(&mut self.edge_to_bfaces, edge, bf_id);
        }
    }

    fn find_terminal_edge(&self, start: usize) -> [usize; 2] {
        let mut curr = start;

        loop {
            let curr_edge = self.tets[curr].longest_edge;
            let curr_len_sq = self.tets[curr].longest_len_sq;
            let mut next_step: Option<(usize, [usize; 2], f64)> = None;

            if let Some(neighbors) = self.edge_to_tets.get(&curr_edge) {
                for &nb in neighbors {
                    if nb == curr {
                        continue;
                    }

                    let nb_edge = self.tets[nb].longest_edge;
                    let nb_len_sq = self.tets[nb].longest_len_sq;

                    if compare_edge_length_tiebreak(nb_len_sq, nb_edge, curr_len_sq, curr_edge)
                        == Ordering::Greater
                    {
                        let is_better = match next_step {
                            None => true,
                            Some((_, best_edge, best_len_sq)) => {
                                compare_edge_length_tiebreak(
                                    nb_len_sq,
                                    nb_edge,
                                    best_len_sq,
                                    best_edge,
                                ) == Ordering::Greater
                            }
                        };

                        if is_better {
                            next_step = Some((nb, nb_edge, nb_len_sq));
                        }
                    }
                }
            }

            match next_step {
                Some((nb, _, _)) => curr = nb,
                None => return curr_edge,
            }
        }
    }

    fn can_bisect_star(
        &self,
        star: &[usize],
        u: usize,
        v: usize,
        m_pt: [f64; 3],
        min_dihedral_deg: f64,
    ) -> bool {
        if m_pt == self.pts[u] || m_pt == self.pts[v] {
            return false;
        }

        for &tet_id in star {
            let verts = self.tets[tet_id].verts;
            let c1 = verts.map(|idx| if idx == v { m_pt } else { self.pts[idx] });
            let c2 = verts.map(|idx| if idx == u { m_pt } else { self.pts[idx] });

            let Some(v1) = tet_signed_volume_si(c1[0], c1[1], c1[2], c1[3]) else {
                return false;
            };
            let Some(v2) = tet_signed_volume_si(c2[0], c2[1], c2[2], c2[3]) else {
                return false;
            };

            if (v1 > 0.0) != (v2 > 0.0) {
                return false;
            }

            if min_dihedral_deg > 0.0 {
                let Some(q1) = compute_tet_quality(c1[0], c1[1], c1[2], c1[3]) else {
                    return false;
                };
                let Some(q2) = compute_tet_quality(c2[0], c2[1], c2[2], c2[3]) else {
                    return false;
                };

                if q1.min_dihedral_deg < min_dihedral_deg || q2.min_dihedral_deg < min_dihedral_deg
                {
                    return false;
                }
            }
        }

        true
    }

    fn bisect_edge(&mut self, edge: [usize; 2], m_pt: [f64; 3]) -> usize {
        let Some(star) = self.edge_to_tets.remove(&edge) else {
            return 0;
        };

        let [u, v] = edge;
        let m = self.pts.len();

        self.pts.push(m_pt);
        self.vertices.push(point_from_si(m_pt));

        for &tet_id in &star {
            let verts = self.tets[tet_id].verts;
            let region = self.tets[tet_id].region;
            self.tets[tet_id].alive = false;

            for other_e in tet_edges(verts) {
                if other_e != edge {
                    remove_edge_entry(&mut self.edge_to_tets, other_e, tet_id);
                }
            }

            let (child1, child2) = split_tet_verts(verts, u, v, m);

            self.spawn_tet(child1, region);
            self.spawn_tet(child2, region);
        }

        if let Some(incident_bfaces) = self.edge_to_bfaces.remove(&edge) {
            for bf_id in incident_bfaces {
                let verts = self.bfaces[bf_id].verts;
                let tag = self.bfaces[bf_id].tag;
                self.bfaces[bf_id].alive = false;

                for other_e in tri_edges(verts) {
                    if other_e != edge {
                        remove_edge_entry(&mut self.edge_to_bfaces, other_e, bf_id);
                    }
                }

                let (child1, child2) = split_tri_verts(verts, u, v, m);

                self.spawn_boundary_tri(child1, tag);
                self.spawn_boundary_tri(child2, tag);
            }
        }

        self.live_count += star.len();

        star.len()
    }

    fn edge_extrema(&self) -> (Length, Length) {
        let mut min_e = f64::INFINITY;
        let mut max_e = 0.0_f64;

        for tet in &self.tets {
            if !tet.alive {
                continue;
            }

            for [u, v] in tet_edges(tet.verts) {
                let len = norm3(sub3(self.pts[v], self.pts[u]));

                min_e = Float::min(min_e, len);
                max_e = Float::max(max_e, len);
            }
        }

        (Length::from_si(min_e), Length::from_si(max_e))
    }

    fn into_mesh(self) -> Result<Mesh<F>, MeshError> {
        let mut cells = Vec::with_capacity(self.live_count);

        for tet in &self.tets {
            if tet.alive {
                cells.push(Cell::tetrahedron(tet.verts, tet.region));
            }
        }

        let live_bfaces = self.bfaces.iter().filter(|bf| bf.alive).count();
        let mut boundary_faces = Vec::with_capacity(live_bfaces + self.preserved_boundary.len());

        for bf in &self.bfaces {
            if bf.alive {
                boundary_faces.push(BoundaryFace::triangle(bf.verts, bf.tag));
            }
        }

        boundary_faces.extend(self.preserved_boundary);

        Mesh::new(self.vertices, cells, boundary_faces)
    }
}

/// Refine a 3D tetrahedral [`Mesh`] using h-adaptive Rivara–Plaza terminal longest-edge star
/// bisection.
///
/// In each iteration (up to `options.max_iterations`), `should_refine` is evaluated on every live
/// tetrahedron whose longest edge exceeds `options.min_edge_length` (when specified), receiving the
/// tetrahedron centroid in frame `F`, its [`RegionId`], and its [`TetQuality`] metrics. Marked
/// tetrahedra are refined conformally by walking the 3D Rivara LEPP to a terminal edge across its
/// entire incident edge star and bisecting that edge at its midpoint, preserving positive Jacobian
/// volume, region tags, and outward boundary triangle winding and [`BoundaryTag`]s with zero
/// hanging nodes.
///
/// # Errors
///
/// Returns:
/// - [`MeshError::InvalidGridDimensions`] if `options.max_cells == 0` or if
///   `options.min_dihedral_deg` is negative or non-finite,
/// - [`MeshError::NonPositiveSpacing`] if `options.min_edge_length` is `Some(len)` and `len` is
///   non-finite or non-positive,
/// - [`MeshError::UnsupportedCellKind`] if any cell in `mesh` is not a
///   [`crate::CellKind::Tetrahedron`],
/// - [`MeshError::DegenerateCell`] if any tetrahedron is numerically degenerate.
pub fn refine_tetrahedra_rivara<F, P>(
    mesh: &Mesh<F>,
    options: &RefinementOptions,
    mut should_refine: P,
) -> Result<(Mesh<F>, RefinementReport), MeshError>
where
    P: FnMut(Point3<F>, RegionId, &TetQuality) -> bool,
{
    let min_edge_si = validate_options(options)?;
    let mut refiner = TetRefiner::from_mesh(mesh)?;

    let initial_cell_count = refiner.live_count;
    let mut iterations_run = 0_usize;
    let mut edges_bisected = 0_usize;
    let mut marked = Vec::new();

    for _iter in 0..options.max_iterations {
        if refiner.live_count >= options.max_cells {
            break;
        }

        marked.clear();

        for (idx, tet) in refiner.tets.iter().enumerate() {
            if !tet.alive {
                continue;
            }

            let [a, b, c, d] = tet.verts;
            let pa = refiner.pts[a];
            let pb = refiner.pts[b];
            let pc = refiner.pts[c];
            let pd = refiner.pts[d];

            let quality = compute_tet_quality(pa, pb, pc, pd)
                .ok_or(MeshError::DegenerateCell { cell_index: idx })?;

            if min_edge_si.is_some_and(|limit| quality.max_edge.into_si() <= limit) {
                continue;
            }

            let centroid = point_from_si(tet_centroid(pa, pb, pc, pd));

            if should_refine(centroid, tet.region, &quality) {
                marked.push(idx);
            }
        }

        if marked.is_empty() {
            break;
        }

        let mut bisected_in_iter = 0_usize;
        let mut hit_cell_limit = false;

        for &k0 in &marked {
            while refiner.tets[k0].alive && refiner.live_count < options.max_cells {
                let terminal = refiner.find_terminal_edge(k0);

                let Some(star) = refiner.edge_to_tets.get(&terminal) else {
                    break;
                };

                if refiner.live_count + star.len() > options.max_cells {
                    hit_cell_limit = true;
                    break;
                }

                let m_pt = midpoint3(refiner.pts[terminal[0]], refiner.pts[terminal[1]]);

                if !refiner.can_bisect_star(
                    star,
                    terminal[0],
                    terminal[1],
                    m_pt,
                    options.min_dihedral_deg,
                ) {
                    break;
                }

                if refiner.bisect_edge(terminal, m_pt) == 0 {
                    break;
                }

                edges_bisected += 1;
                bisected_in_iter += 1;
            }

            if hit_cell_limit || refiner.live_count >= options.max_cells {
                break;
            }
        }

        if bisected_in_iter == 0 {
            break;
        }

        iterations_run += 1;

        if hit_cell_limit {
            break;
        }
    }

    let (final_min_edge, final_max_edge) = refiner.edge_extrema();
    let refined = refiner.into_mesh()?;

    let report = RefinementReport {
        iterations_run,
        initial_cell_count,
        final_cell_count: refined.cell_count(),
        edges_bisected,
        final_min_edge,
        final_max_edge,
    };

    Ok((refined, report))
}
