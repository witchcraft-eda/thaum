//! 3D tetrahedralization options, closed triangular surface PLC validation and constructors,
//! result reporting, and exact solid-angle / point-triangle surface geometry queries.

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use thaum::f64::{Length, Volume};
use thaum::{Coordinate, Float};
use thaum_geometry::Point3;

use crate::extrude::{
    BoundaryTopologyReport, Polygon2D, check_watertight_surface, triangulate_polygon_2d,
};
use crate::generate::predicates::{
    TetMeshQualityReport, canonical_edge, orient2d_exact, orient3d_exact, triangle_solid_angle,
};
use crate::mesh::{
    BoundaryTag, CellVertices, Mesh, MeshError, RegionId, cross3, dot3, norm3, point_from_si,
    point_si, sub3,
};

const FOUR_PI: f64 = 4.0 * core::f64::consts::PI;

/// Configuration options for 3D PLC tetrahedralization, sizing, and sliver exudation.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TetGenOptions {
    /// Material or subdomain [`RegionId`] assigned to interior tetrahedra.
    pub region: RegionId,
    /// Default [`BoundaryTag`] when extracting boundary faces without explicit tags.
    pub boundary_tag: BoundaryTag,
    /// Optional upper bound on tetrahedral edge length (enforced via Rivara refinement).
    pub max_edge_length: Option<Length>,
    /// Optional upper bound on tetrahedral volume (enforced via Rivara refinement).
    pub max_cell_volume: Option<Volume>,
    /// Target minimum dihedral angle in degrees for sliver exudation (default `12.0`).
    pub min_dihedral_deg: f64,
    /// Maximum number of sliver exudation optimization passes (default `4`).
    pub sliver_exudation_passes: usize,
    /// Maximum number of Steiner vertices allowed during boundary recovery (default `2_048`).
    pub max_steiner_points: usize,
    /// Optional uniform spacing for seeding interior Steiner points before Bowyer–Watson.
    pub interior_grid_spacing: Option<Length>,
}

impl Default for TetGenOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl TetGenOptions {
    /// Create default 3D tetrahedralization options (`RegionId(0)`, `min_dihedral_deg = 12.0`,
    /// `sliver_exudation_passes = 4`).
    #[inline]
    pub const fn new() -> Self {
        Self {
            region: RegionId(0),
            boundary_tag: BoundaryTag(1),
            max_edge_length: None,
            max_cell_volume: None,
            min_dihedral_deg: 12.0,
            sliver_exudation_passes: 4,
            max_steiner_points: 2_048,
            interior_grid_spacing: None,
        }
    }

    /// Set the [`RegionId`] assigned to generated tetrahedra.
    #[inline]
    pub const fn with_region(mut self, region: RegionId) -> Self {
        self.region = region;
        self
    }

    /// Set the default [`BoundaryTag`].
    #[inline]
    pub const fn with_boundary_tag(mut self, tag: BoundaryTag) -> Self {
        self.boundary_tag = tag;
        self
    }

    /// Set an optional maximum edge length enforced via h-adaptive Rivara refinement.
    #[inline]
    pub const fn with_max_edge_length(mut self, max_edge_length: Length) -> Self {
        self.max_edge_length = Some(max_edge_length);
        self
    }

    /// Set an optional maximum tetrahedral volume enforced via h-adaptive Rivara refinement.
    #[inline]
    pub const fn with_max_cell_volume(mut self, max_cell_volume: Volume) -> Self {
        self.max_cell_volume = Some(max_cell_volume);
        self
    }

    /// Set the target minimum dihedral angle (in degrees) for sliver exudation.
    #[inline]
    pub const fn with_min_dihedral_deg(mut self, min_dihedral_deg: f64) -> Self {
        self.min_dihedral_deg = min_dihedral_deg;
        self
    }

    /// Set the maximum number of sliver exudation optimization passes.
    #[inline]
    pub const fn with_sliver_exudation_passes(mut self, passes: usize) -> Self {
        self.sliver_exudation_passes = passes;
        self
    }

    /// Set the maximum Steiner vertex budget during boundary recovery.
    #[inline]
    pub const fn with_max_steiner_points(mut self, max_steiner_points: usize) -> Self {
        self.max_steiner_points = max_steiner_points;
        self
    }

    /// Seed an interior Steiner lattice at the requested physical grid spacing before running
    /// 3D Bowyer–Watson tetrahedralization.
    #[inline]
    pub const fn with_interior_grid_spacing(mut self, spacing: Length) -> Self {
        self.interior_grid_spacing = Some(spacing);
        self
    }

    pub(super) fn validate(&self) -> Result<(), MeshError> {
        if !self.min_dihedral_deg.is_finite()
            || self.min_dihedral_deg < 0.0
            || self.min_dihedral_deg > 70.0
        {
            return Err(MeshError::InvalidGridDimensions);
        }

        if let Some(len) = self.max_edge_length {
            let v = len.into_si();

            if !v.is_finite() || v <= 0.0 {
                return Err(MeshError::NonPositiveSpacing);
            }
        }

        if let Some(vol) = self.max_cell_volume {
            let v = vol.into_si();

            if !v.is_finite() || v <= 0.0 {
                return Err(MeshError::NonPositiveSpacing);
            }
        }

        if let Some(sp) = self.interior_grid_spacing {
            let v = sp.into_si();

            if !v.is_finite() || v <= 0.0 {
                return Err(MeshError::NonPositiveSpacing);
            }
        }

        Ok(())
    }
}

/// Closed, watertight, outward-oriented triangular surface Piecewise Linear Complex (PLC) in
/// coordinate frame `F`.
///
/// Serves as the boundary input for
/// [`tetrahedralize_surface_plc_3d`](super::tetrahedralize_surface_plc_3d). Every edge is
/// validated to appear twice with opposite half-edge orientations (closed orientable 2-manifold).
pub struct SurfacePlc3D<F> {
    vertices: Vec<Point3<F>>,
    faces: Vec<[usize; 3]>,
    face_tags: Vec<BoundaryTag>,
}

impl<F> Clone for SurfacePlc3D<F> {
    fn clone(&self) -> Self {
        Self {
            vertices: self.vertices.clone(),
            faces: self.faces.clone(),
            face_tags: self.face_tags.clone(),
        }
    }
}

impl<F> fmt::Debug for SurfacePlc3D<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SurfacePlc3D")
            .field("vertex_count", &self.vertices.len())
            .field("face_count", &self.faces.len())
            .finish()
    }
}

impl<F> PartialEq for SurfacePlc3D<F> {
    fn eq(&self, other: &Self) -> bool {
        self.vertices == other.vertices
            && self.faces == other.faces
            && self.face_tags == other.face_tags
    }
}

impl<F> SurfacePlc3D<F> {
    /// Construct and validate a closed, watertight, outward-oriented triangular surface PLC.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`MeshError::EmptyMesh`] if `vertices` has fewer than 4 points or `faces` has fewer than
    ///   4 triangles,
    /// - [`MeshError::FieldLengthMismatch`] if `face_tags.len() != faces.len()`,
    /// - [`MeshError::NonFiniteCoordinate`] if any vertex is non-finite,
    /// - [`MeshError::InvalidVertexIndex`] or [`MeshError::DuplicateCellVertex`] if any face is
    ///   malformed,
    /// - [`MeshError::DegenerateCell`] if any triangle has zero area, if the surface is not a
    ///   closed orientable 2-manifold, or if its enclosed signed volume is non-positive.
    pub fn new(
        vertices: Vec<Point3<F>>,
        faces: Vec<[usize; 3]>,
        face_tags: Vec<BoundaryTag>,
    ) -> Result<Self, MeshError> {
        if vertices.len() < 4 || faces.len() < 4 {
            return Err(MeshError::EmptyMesh);
        }

        if face_tags.len() != faces.len() {
            return Err(MeshError::FieldLengthMismatch {
                expected: faces.len(),
                actual: face_tags.len(),
            });
        }

        if vertices.iter().any(|p| !p.coordinates().is_finite()) {
            return Err(MeshError::NonFiniteCoordinate);
        }

        let n_verts = vertices.len();
        let pts: Vec<[f64; 3]> = vertices.iter().map(|&p| point_si(p)).collect();
        let origin = pts[0];

        let mut edge_dir_counts: BTreeMap<[usize; 2], (usize, usize)> = BTreeMap::new();
        let mut signed_vol6 = 0.0_f64;

        for (face_idx, &[a, b, c]) in faces.iter().enumerate() {
            for idx in [a, b, c] {
                if idx >= n_verts {
                    return Err(MeshError::InvalidVertexIndex {
                        index: idx,
                        vertex_count: n_verts,
                    });
                }
            }

            if a == b || b == c || a == c {
                return Err(MeshError::DuplicateCellVertex);
            }

            let pa = sub3(pts[a], origin);
            let pb = sub3(pts[b], origin);
            let pc = sub3(pts[c], origin);

            let area2 = norm3(cross3(sub3(pb, pa), sub3(pc, pa)));

            if !area2.is_finite() || area2 <= 0.0 {
                return Err(MeshError::DegenerateCell {
                    cell_index: face_idx,
                });
            }

            signed_vol6 += dot3(pa, cross3(pb, pc));

            for [u, v] in [[a, b], [b, c], [c, a]] {
                let key = canonical_edge(u, v);
                let counts = edge_dir_counts.entry(key).or_insert((0, 0));

                if u < v {
                    counts.0 += 1;
                } else {
                    counts.1 += 1;
                }
            }
        }

        if !signed_vol6.is_finite() || signed_vol6 <= 0.0 {
            return Err(MeshError::DegenerateCell { cell_index: 0 });
        }

        if edge_dir_counts
            .values()
            .any(|&(fwd, rev)| fwd != 1 || rev != 1)
        {
            return Err(MeshError::DegenerateCell { cell_index: 0 });
        }

        Ok(Self {
            vertices,
            faces,
            face_tags,
        })
    }

    /// Construct a closed triangular surface PLC for an axis-aligned 3D box `[min, max]`.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::NonFiniteCoordinate`] if any corner coordinate is non-finite or
    /// [`MeshError::NonPositiveSpacing`] if `max <= min` along any axis.
    pub fn box_domain(min: Point3<F>, max: Point3<F>, tag: BoundaryTag) -> Result<Self, MeshError> {
        let p0 = point_si(min);
        let p1 = point_si(max);

        if !p0.iter().all(|v| v.is_finite()) || !p1.iter().all(|v| v.is_finite()) {
            return Err(MeshError::NonFiniteCoordinate);
        }

        if p1[0] <= p0[0] || p1[1] <= p0[1] || p1[2] <= p0[2] {
            return Err(MeshError::NonPositiveSpacing);
        }

        let vertices = vec![
            point_from_si([p0[0], p0[1], p0[2]]), // 0
            point_from_si([p1[0], p0[1], p0[2]]), // 1
            point_from_si([p1[0], p1[1], p0[2]]), // 2
            point_from_si([p0[0], p1[1], p0[2]]), // 3
            point_from_si([p0[0], p0[1], p1[2]]), // 4
            point_from_si([p1[0], p0[1], p1[2]]), // 5
            point_from_si([p1[0], p1[1], p1[2]]), // 6
            point_from_si([p0[0], p1[1], p1[2]]), // 7
        ];

        // Outward-oriented right-handed triangles on all 6 faces of the box.
        let faces = vec![
            [0, 2, 1],
            [0, 3, 2], // bottom (-z)
            [4, 5, 6],
            [4, 6, 7], // top (+z)
            [0, 1, 5],
            [0, 5, 4], // front (-y)
            [2, 3, 7],
            [2, 7, 6], // back (+y)
            [0, 4, 7],
            [0, 7, 3], // left (-x)
            [1, 2, 6],
            [1, 6, 5], // right (+x)
        ];
        let face_tags = vec![tag; faces.len()];

        Self::new(vertices, faces, face_tags)
    }

    /// Construct a closed outward-oriented triangular surface PLC by capping and extruding a
    /// simple 2D [`Polygon2D`] between `z_bottom` and `z_bottom + thickness`.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::NonFiniteCoordinate`] if elevations are non-finite,
    /// [`MeshError::NonPositiveSpacing`] if `thickness <= 0`, or any triangulation error from
    /// [`triangulate_polygon_2d`].
    pub fn prism(
        polygon: &Polygon2D,
        z_bottom: Length,
        thickness: Length,
        bottom_tag: BoundaryTag,
        top_tag: BoundaryTag,
        side_tag: BoundaryTag,
    ) -> Result<Self, MeshError> {
        let zb = z_bottom.into_si();
        let h = thickness.into_si();

        if !zb.is_finite() || !h.is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        if h <= 0.0 {
            return Err(MeshError::NonPositiveSpacing);
        }

        let zt = zb + h;
        let tris = triangulate_polygon_2d(polygon)?;
        let n = polygon.len();

        let mut vertices = Vec::with_capacity(2 * n);

        for &[x, y] in polygon.vertices() {
            vertices.push(point_from_si([x.into_si(), y.into_si(), zb]));
        }

        for &[x, y] in polygon.vertices() {
            vertices.push(point_from_si([x.into_si(), y.into_si(), zt]));
        }

        let mut faces = Vec::with_capacity(2 * tris.len() + 2 * n);
        let mut face_tags = Vec::with_capacity(2 * tris.len() + 2 * n);

        for &[a, b, c] in &tris {
            // Bottom cap faces -z (CW viewed from +z).
            faces.push([a, c, b]);
            face_tags.push(bottom_tag);

            // Top cap faces +z (CCW viewed from +z).
            faces.push([n + a, n + b, n + c]);
            face_tags.push(top_tag);
        }

        for i in 0..n {
            let u = i;
            let v = (i + 1) % n;
            let u0 = u;
            let v0 = v;
            let u1 = n + u;
            let v1 = n + v;

            faces.push([u0, v0, v1]);
            face_tags.push(side_tag);

            faces.push([u0, v1, u1]);
            face_tags.push(side_tag);
        }

        Self::new(vertices, faces, face_tags)
    }

    /// Extract the closed outward-oriented triangular boundary surface PLC of an existing
    /// watertight tetrahedral [`Mesh`].
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::UnsupportedCellKind`] if any cell is not a tetrahedron, or
    /// [`MeshError::DegenerateCell`] if the mesh boundary is not a closed orientable 2-manifold.
    pub fn from_tetrahedral_mesh_boundary(
        mesh: &Mesh<F>,
        default_tag: BoundaryTag,
    ) -> Result<Self, MeshError> {
        let report = check_watertight_surface(mesh)?;

        if !report.is_watertight_manifold {
            return Err(MeshError::DegenerateCell { cell_index: 0 });
        }

        let mut tag_map: BTreeMap<[usize; 3], BoundaryTag> = BTreeMap::new();

        for bf in mesh.boundary_faces() {
            if let crate::mesh::BoundaryVertices::Triangle(tri) = bf.vertices {
                let mut key = tri;
                key.sort_unstable();
                tag_map.insert(key, bf.tag);
            }
        }

        let pts: Vec<[f64; 3]> = mesh.vertices().iter().map(|&p| point_si(p)).collect();
        let mut face_counts: BTreeMap<[usize; 3], (usize, [usize; 3])> = BTreeMap::new();

        for cell in mesh.cells() {
            let CellVertices::Tetrahedron(v) = cell.vertices else {
                return Err(MeshError::UnsupportedCellKind {
                    expected: "Tetrahedron",
                    actual: cell.kind(),
                });
            };

            let positive = orient3d_exact(pts[v[0]], pts[v[1]], pts[v[2]], pts[v[3]]) > 0.0;
            let [a, b, c, d] = if positive {
                v
            } else {
                [v[0], v[1], v[3], v[2]]
            };

            // Outward faces of positively oriented [a, b, c, d]:
            let outward = [[a, c, b], [a, b, d], [a, d, c], [b, c, d]];

            for f in outward {
                let mut key = f;
                key.sort_unstable();

                face_counts
                    .entry(key)
                    .and_modify(|e| e.0 += 1)
                    .or_insert((1, f));
            }
        }

        let mut used_map: BTreeMap<usize, usize> = BTreeMap::new();
        let mut vertices = Vec::new();
        let mut faces = Vec::new();
        let mut face_tags = Vec::new();

        for (key, (count, f)) in face_counts {
            if count != 1 {
                continue;
            }

            let mut remapped = [0_usize; 3];

            for (slot, old_v) in f.into_iter().enumerate() {
                let new_v = *used_map.entry(old_v).or_insert_with(|| {
                    let id = vertices.len();
                    vertices.push(mesh.vertices()[old_v]);
                    id
                });

                remapped[slot] = new_v;
            }

            faces.push(remapped);
            face_tags.push(tag_map.get(&key).copied().unwrap_or(default_tag));
        }

        Self::new(vertices, faces, face_tags)
    }

    /// Borrow surface PLC vertices.
    #[inline]
    pub fn vertices(&self) -> &[Point3<F>] {
        &self.vertices
    }

    /// Borrow outward-oriented surface triangles.
    #[inline]
    pub fn faces(&self) -> &[[usize; 3]] {
        &self.faces
    }

    /// Borrow boundary tags corresponding to each surface triangle.
    #[inline]
    pub fn face_tags(&self) -> &[BoundaryTag] {
        &self.face_tags
    }
}

/// Output of 3D tetrahedral mesh generation, pairing the validated tetrahedral [`Mesh`] with its
/// quality metrics, watertight manifold audit, and sliver exudation summary.
pub struct TetGenResult<F> {
    /// Validated positively oriented 3D tetrahedral mesh in coordinate frame `F`.
    pub mesh: Mesh<F>,
    /// Aggregate geometric quality report (dihedral angles, radius ratio, aspect ratio, Jacobian).
    pub quality: TetMeshQualityReport,
    /// Independent watertight 2-manifold and Euler characteristic (`χ = V - E + F`) report.
    pub boundary_report: BoundaryTopologyReport,
    /// Number of sliver-eliminating topological flips and vertex optimizations applied.
    pub slivers_removed: usize,
}

impl<F> Clone for TetGenResult<F> {
    fn clone(&self) -> Self {
        Self {
            mesh: self.mesh.clone(),
            quality: self.quality,
            boundary_report: self.boundary_report,
            slivers_removed: self.slivers_removed,
        }
    }
}

impl<F> fmt::Debug for TetGenResult<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TetGenResult")
            .field("tet_count", &self.mesh.cell_count())
            .field("vertex_count", &self.mesh.vertex_count())
            .field("quality", &self.quality)
            .field("boundary_report", &self.boundary_report)
            .field("slivers_removed", &self.slivers_removed)
            .finish()
    }
}

impl<F> PartialEq for TetGenResult<F> {
    fn eq(&self, other: &Self) -> bool {
        self.mesh == other.mesh
            && self.quality == other.quality
            && self.boundary_report == other.boundary_report
            && self.slivers_removed == other.slivers_removed
    }
}

/// Evaluate exact Van Oosterom–Strackee solid-angle winding number at query point `p` relative to
/// a closed outward-oriented triangular surface.
pub(super) fn point_inside_closed_surface(
    p: [f64; 3],
    pts: &[[f64; 3]],
    faces: &[([usize; 3], BoundaryTag)],
) -> bool {
    let mut total_omega = 0.0_f64;

    for &(f, _) in faces {
        total_omega += triangle_solid_angle(p, pts[f[0]], pts[f[1]], pts[f[2]]);
    }

    (total_omega / FOUR_PI) > 0.5
}

/// Minimum Euclidean distance from point `p` to triangle `[a, b, c]`.
pub(super) fn point_triangle_distance(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    // Project onto triangle plane, clamp to edges/vertices cleanly.
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ap = sub3(p, a);

    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);

    if d1 <= 0.0 && d2 <= 0.0 {
        return norm3(ap);
    }

    let bp = sub3(p, b);
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);

    if d3 >= 0.0 && d4 <= d3 {
        return norm3(bp);
    }

    let vc = d1 * d4 - d3 * d2;

    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        let proj = [a[0] + v * ab[0], a[1] + v * ab[1], a[2] + v * ab[2]];
        return norm3(sub3(p, proj));
    }

    let cp = sub3(p, c);
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);

    if d6 >= 0.0 && d5 <= d6 {
        return norm3(cp);
    }

    let vb = d5 * d2 - d1 * d6;

    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        let proj = [a[0] + w * ac[0], a[1] + w * ac[1], a[2] + w * ac[2]];
        return norm3(sub3(p, proj));
    }

    let va = d3 * d6 - d5 * d4;

    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        let bc = sub3(c, b);
        let proj = [b[0] + w * bc[0], b[1] + w * bc[1], b[2] + w * bc[2]];
        return norm3(sub3(p, proj));
    }

    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    let proj = [
        a[0] + ab[0] * v + ac[0] * w,
        a[1] + ab[1] * v + ac[1] * w,
        a[2] + ab[2] * v + ac[2] * w,
    ];

    norm3(sub3(p, proj))
}

// ---------------------------------------------------------------------------
// AABB / BVH acceleration structure for closed triangular PLC surface queries
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct BvhNode {
    min: [f64; 3],
    max: [f64; 3],
    left_or_first: usize,
    right_or_count: usize,
    is_leaf: bool,
}

/// Flat axis-aligned bounding-box hierarchy (BVH) over a closed triangular PLC surface for
/// `O(log F)` clearance distance pruning and exact Simulation-of-Simplicity point-in-surface
/// classification during optional interior lattice seeding.
pub(super) struct SurfaceBvh3D {
    tris: Vec<[[f64; 3]; 3]>,
    nodes: Vec<BvhNode>,
}

impl SurfaceBvh3D {
    const LEAF_THRESHOLD: usize = 4;
    const MAX_DEPTH: usize = 60;

    /// Build a balanced median-split AABB BVH over `faces` indexed into `pts` in `O(F log F)`.
    pub(super) fn build(pts: &[[f64; 3]], faces: &[([usize; 3], BoundaryTag)]) -> Self {
        let mut entries: Vec<([[f64; 3]; 3], [f64; 3])> = faces
            .iter()
            .map(|&(f, _)| {
                let a = pts[f[0]];
                let b = pts[f[1]];
                let c = pts[f[2]];
                let centroid = [
                    (a[0] + b[0] + c[0]) / 3.0,
                    (a[1] + b[1] + c[1]) / 3.0,
                    (a[2] + b[2] + c[2]) / 3.0,
                ];

                ([a, b, c], centroid)
            })
            .collect();

        let mut nodes = Vec::with_capacity(faces.len().saturating_mul(2).max(1));

        if !entries.is_empty() {
            let len = entries.len();
            Self::build_node(&mut entries, 0, len, 0, &mut nodes);
        }

        let tris = entries.into_iter().map(|(tri, _)| tri).collect();

        Self { tris, nodes }
    }

    fn build_node(
        entries: &mut [([[f64; 3]; 3], [f64; 3])],
        start: usize,
        end: usize,
        depth: usize,
        nodes: &mut Vec<BvhNode>,
    ) -> usize {
        let mut min_c = [f64::INFINITY; 3];
        let mut max_c = [f64::NEG_INFINITY; 3];
        let mut c_min = [f64::INFINITY; 3];
        let mut c_max = [f64::NEG_INFINITY; 3];

        for &(tri, cen) in &entries[start..end] {
            for p in tri {
                for k in 0..3 {
                    min_c[k] = Float::min(min_c[k], p[k]);
                    max_c[k] = Float::max(max_c[k], p[k]);
                }
            }

            for k in 0..3 {
                c_min[k] = Float::min(c_min[k], cen[k]);
                c_max[k] = Float::max(c_max[k], cen[k]);
            }
        }

        let count = end - start;
        let node_idx = nodes.len();

        if count <= Self::LEAF_THRESHOLD || depth >= Self::MAX_DEPTH {
            nodes.push(BvhNode {
                min: min_c,
                max: max_c,
                left_or_first: start,
                right_or_count: count,
                is_leaf: true,
            });

            return node_idx;
        }

        let ext = [
            c_max[0] - c_min[0],
            c_max[1] - c_min[1],
            c_max[2] - c_min[2],
        ];
        let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
            0
        } else if ext[1] >= ext[2] {
            1
        } else {
            2
        };

        let mid_offset = count / 2;
        entries[start..end]
            .select_nth_unstable_by(mid_offset, |a, b| a.1[axis].total_cmp(&b.1[axis]));
        let mid = start + mid_offset;

        nodes.push(BvhNode {
            min: min_c,
            max: max_c,
            left_or_first: 0,
            right_or_count: 0,
            is_leaf: false,
        });

        let left = Self::build_node(entries, start, mid, depth + 1, nodes);
        let right = Self::build_node(entries, mid, end, depth + 1, nodes);

        nodes[node_idx].left_or_first = left;
        nodes[node_idx].right_or_count = right;

        node_idx
    }

    /// Return `true` iff any surface triangle lies strictly closer than `clearance` to `p`.
    pub(super) fn has_triangle_within_distance(&self, p: [f64; 3], clearance: f64) -> bool {
        if self.nodes.is_empty() || clearance <= 0.0 {
            return false;
        }

        let clearance_sq = clearance * clearance;

        if aabb_point_dist_sq(self.nodes[0].min, self.nodes[0].max, p) >= clearance_sq {
            return false;
        }

        let mut stack = [0_usize; 64];
        let mut sp = 1_usize;

        while sp > 0 {
            sp -= 1;
            let node = self.nodes[stack[sp]];

            if node.is_leaf {
                let first = node.left_or_first;
                let end = first + node.right_or_count;

                for &[a, b, c] in &self.tris[first..end] {
                    if point_triangle_distance(p, a, b, c) < clearance {
                        return true;
                    }
                }
            } else {
                let left = node.left_or_first;
                let right = node.right_or_count;
                let d_left = aabb_point_dist_sq(self.nodes[left].min, self.nodes[left].max, p);
                let d_right = aabb_point_dist_sq(self.nodes[right].min, self.nodes[right].max, p);

                // Push farther child first so closer child is visited first for early exit.
                if d_left < d_right {
                    if d_right < clearance_sq {
                        stack[sp] = right;
                        sp += 1;
                    }

                    if d_left < clearance_sq {
                        stack[sp] = left;
                        sp += 1;
                    }
                } else {
                    if d_left < clearance_sq {
                        stack[sp] = left;
                        sp += 1;
                    }

                    if d_right < clearance_sq {
                        stack[sp] = right;
                        sp += 1;
                    }
                }
            }
        }

        false
    }

    /// Exact Simulation-of-Simplicity `+X` ray-parity test returning `true` iff `p` lies strictly
    /// inside the closed surface represented by this BVH.
    pub(super) fn point_inside(&self, p: [f64; 3]) -> bool {
        if self.nodes.is_empty() {
            return false;
        }

        let root = self.nodes[0];

        if p[0] < root.min[0]
            || p[0] > root.max[0]
            || p[1] < root.min[1]
            || p[1] > root.max[1]
            || p[2] < root.min[2]
            || p[2] > root.max[2]
        {
            return false;
        }

        let mut crossings = 0_usize;
        let mut stack = [0_usize; 64];
        let mut sp = 1_usize;

        while sp > 0 {
            sp -= 1;
            let node = self.nodes[stack[sp]];

            if p[0] > node.max[0]
                || p[1] < node.min[1]
                || p[1] > node.max[1]
                || p[2] < node.min[2]
                || p[2] > node.max[2]
            {
                continue;
            }

            if node.is_leaf {
                let first = node.left_or_first;
                let end = first + node.right_or_count;

                for &[a, b, c] in &self.tris[first..end] {
                    if ray_pos_x_hits_triangle_sos(p, a, b, c) {
                        crossings += 1;
                    }
                }
            } else {
                stack[sp] = node.left_or_first;
                sp += 1;
                stack[sp] = node.right_or_count;
                sp += 1;
            }
        }

        (crossings & 1) == 1
    }
}

#[inline]
fn aabb_point_dist_sq(min: [f64; 3], max: [f64; 3], p: [f64; 3]) -> f64 {
    let dx = if p[0] < min[0] {
        min[0] - p[0]
    } else if p[0] > max[0] {
        p[0] - max[0]
    } else {
        0.0
    };

    let dy = if p[1] < min[1] {
        min[1] - p[1]
    } else if p[1] > max[1] {
        p[1] - max[1]
    } else {
        0.0
    };

    let dz = if p[2] < min[2] {
        min[2] - p[2]
    } else if p[2] > max[2] {
        p[2] - max[2]
    } else {
        0.0
    };

    dx * dx + dy * dy + dz * dz
}

/// Exact Simulation-of-Simplicity test for whether the infinitesimally perturbed `+X` ray
/// `R(t) = (p[0] + t, p[1] + eps, p[2] + eps^2)` (`t > 0`, `eps -> 0+`) intersects triangle
/// `[a, b, c]`.
#[inline]
fn ray_pos_x_hits_triangle_sos(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> bool {
    let max_x = Float::max(a[0], Float::max(b[0], c[0]));

    if p[0] > max_x {
        return false;
    }

    let min_y = Float::min(a[1], Float::min(b[1], c[1]));
    let max_y = Float::max(a[1], Float::max(b[1], c[1]));

    if p[1] < min_y || p[1] > max_y {
        return false;
    }

    let min_z = Float::min(a[2], Float::min(b[2], c[2]));
    let max_z = Float::max(a[2], Float::max(b[2], c[2]));

    if p[2] < min_z || p[2] > max_z {
        return false;
    }

    let ayz = [a[1], a[2]];
    let byz = [b[1], b[2]];
    let cyz = [c[1], c[2]];
    let pyz = [p[1], p[2]];

    let tri_area2 = orient2d_exact(ayz, byz, cyz);

    if tri_area2 == 0.0 {
        return false;
    }

    let tri_sign = if tri_area2 > 0.0 { 1_i8 } else { -1_i8 };

    let edge_side = |u: [f64; 2], v: [f64; 2]| -> i8 {
        let o = orient2d_exact(u, v, pyz);

        if o > 0.0 {
            1
        } else if o < 0.0 {
            -1
        } else if u[1] != v[1] {
            if u[1] > v[1] { 1 } else { -1 }
        } else if v[0] > u[0] {
            1
        } else {
            -1
        }
    };

    if edge_side(ayz, byz) != tri_sign
        || edge_side(byz, cyz) != tri_sign
        || edge_side(cyz, ayz) != tri_sign
    {
        return false;
    }

    let o3 = orient3d_exact(a, b, c, p);

    if o3 != 0.0 {
        let o3_sign = if o3 > 0.0 { 1_i8 } else { -1_i8 };
        return o3_sign == -tri_sign;
    }

    let ny = orient2d_exact([a[2], a[0]], [b[2], b[0]], [c[2], c[0]]);

    if ny != 0.0 {
        let ny_sign = if ny > 0.0 { 1_i8 } else { -1_i8 };
        return ny_sign == -tri_sign;
    }

    let nz = orient2d_exact([a[0], a[1]], [b[0], b[1]], [c[0], c[1]]);

    if nz != 0.0 {
        let nz_sign = if nz > 0.0 { 1_i8 } else { -1_i8 };
        return nz_sign == -tri_sign;
    }

    false
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use thaum::f64::millimeter;
    use thaum_geometry::f64::Frame;

    use super::{SurfaceBvh3D, SurfacePlc3D, point_inside_closed_surface, point_triangle_distance};
    use crate::extrude::Polygon2D;
    use crate::mesh::{BoundaryTag, point_from_si, point_si};

    struct TestFrame;
    impl Frame for TestFrame {}

    #[test]
    fn surface_bvh_matches_exact_solid_angle_and_bruteforce_distance_on_l_prism() {
        let l_poly = Polygon2D::new(vec![
            [0.0 * millimeter, 0.0 * millimeter],
            [6.0 * millimeter, 0.0 * millimeter],
            [6.0 * millimeter, 2.0 * millimeter],
            [2.0 * millimeter, 2.0 * millimeter],
            [2.0 * millimeter, 6.0 * millimeter],
            [0.0 * millimeter, 6.0 * millimeter],
        ])
        .unwrap();

        let plc = SurfacePlc3D::<TestFrame>::prism(
            &l_poly,
            0.0 * millimeter,
            2.0 * millimeter,
            BoundaryTag(1),
            BoundaryTag(2),
            BoundaryTag(3),
        )
        .unwrap();

        let pts: Vec<[f64; 3]> = plc.vertices().iter().map(|&p| point_si(p)).collect();
        let faces: Vec<([usize; 3], BoundaryTag)> = plc
            .faces()
            .iter()
            .zip(plc.face_tags().iter())
            .map(|(&f, &t)| (f, t))
            .collect();

        let bvh = SurfaceBvh3D::build(&pts, &faces);

        // Include exact edge/diagonal-aligned points (like y = 1mm, z = 1mm) to exercise SoS.
        let queries = [
            [1.0e-3, 1.0e-3, 1.0e-3], // inside (aligned with box diagonal!)
            [4.0e-3, 1.0e-3, 1.0e-3], // inside lower arm
            [1.0e-3, 4.0e-3, 1.0e-3], // inside upper arm
            [4.0e-3, 4.0e-3, 1.0e-3], // outside concave pocket
            [2.5e-3, 2.5e-3, 1.0e-3], // outside near re-entrant corner
            [-1.0e-3, 1.0e-3, 1.0e-3],
            [7.0e-3, 1.0e-3, 1.0e-3],
            [1.0e-3, 2.0e-3, 1.0e-3], // aligned with interior concave plane y = 2mm!
            [2.0e-3, 1.0e-3, 1.0e-3], // aligned with x = 2mm!
        ];

        for q in queries {
            let bvh_in = bvh.point_inside(q);
            let sa_in = point_inside_closed_surface(q, &pts, &faces);

            assert_eq!(bvh_in, sa_in, "BVH inside mismatch at {q:?}");

            let brute_min = faces
                .iter()
                .map(|&(f, _)| point_triangle_distance(q, pts[f[0]], pts[f[1]], pts[f[2]]))
                .fold(f64::INFINITY, f64::min);

            assert!(bvh.has_triangle_within_distance(q, brute_min * 1.01 + 1e-12));
            assert!(!bvh.has_triangle_within_distance(q, brute_min * 0.99));
        }

        // Also test box domain where center (2, 2, 2) hits the right face's diagonal edge!
        let box_plc = SurfacePlc3D::<TestFrame>::box_domain(
            point_from_si([0.0, 0.0, 0.0]),
            point_from_si([4.0, 4.0, 4.0]),
            BoundaryTag(1),
        )
        .unwrap();
        let box_pts: Vec<[f64; 3]> = box_plc.vertices().iter().map(|&p| point_si(p)).collect();
        let box_faces: Vec<([usize; 3], BoundaryTag)> = box_plc
            .faces()
            .iter()
            .zip(box_plc.face_tags().iter())
            .map(|(&f, &t)| (f, t))
            .collect();
        let box_bvh = SurfaceBvh3D::build(&box_pts, &box_faces);

        assert!(box_bvh.point_inside([2.0, 2.0, 2.0]));
        assert!(!box_bvh.point_inside([5.0, 2.0, 2.0]));
    }
}
