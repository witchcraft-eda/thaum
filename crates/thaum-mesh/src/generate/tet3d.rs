//! Pure-Rust 3D Bowyer–Watson Delaunay tetrahedralization, PLC boundary recovery, multi-layer
//! PDK stack meshing, and volume-preserving sliver exudation.
//!
//! All algorithms are `#![no_std]` + `alloc` and `#![forbid(unsafe_code)]`, using exact adaptive
//! predicates from [`super::predicates`] and producing validated right-handed tetrahedral
//! [`Mesh`]es with zero inverted elements.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use thaum::f64::{Length, Volume};
use thaum::{Coordinate, Float, Magnitude};
use thaum_geometry::Point3;

use crate::extrude::{
    BoundaryTopologyReport, Polygon2D, check_watertight_surface, dompierre_prism_tets,
    triangulate_polygon_2d,
};
use crate::generate::cdt2d::{Cdt2dDomain, Cdt2dOptions, point_in_polygon_2d, triangulate_cdt_2d};
use crate::generate::predicates::{
    TetMeshQualityReport, canonical_edge, compute_tet_quality, insphere3d_exact, orient3d_exact,
    tet_quality_report, triangle_solid_angle,
};
use crate::generate::refine::{RefinementOptions, refine_tetrahedra_rivara};
use crate::mesh::{
    BoundaryFace, BoundaryTag, Cell, CellVertices, Mesh, MeshError, RegionId, cross3, dot3, norm3,
    point_from_si, point_si, sub3,
};

const FOUR_PI: f64 = 4.0 * core::f64::consts::PI;
const GEOM_REL_TOL: f64 = 1e-12;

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

    fn validate(&self) -> Result<(), MeshError> {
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
/// Serves as the boundary input for [`tetrahedralize_surface_plc_3d`]. Every edge is validated to
/// appear twice with opposite half-edge orientations (closed orientable 2-manifold).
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

// ---------------------------------------------------------------------------
// Internal 3D Bowyer–Watson incremental Delaunay tetrahedralization engine
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct BwTet {
    v: [usize; 4],
    alive: bool,
}

/// Four inward-oriented faces of positively oriented tetrahedron `[v0, v1, v2, v3]`.
///
/// Each face `[a, b, c]` satisfies `orient3d_exact(a, b, c, v_opp) > 0`.
#[inline]
const fn tet_inward_faces(v: [usize; 4]) -> [[usize; 3]; 4] {
    [
        [v[1], v[3], v[2]], // opposite v0
        [v[0], v[2], v[3]], // opposite v1
        [v[0], v[3], v[1]], // opposite v2
        [v[0], v[1], v[2]], // opposite v3
    ]
}

/// Four outward-oriented faces of positively oriented tetrahedron `[v0, v1, v2, v3]`.
#[inline]
const fn tet_outward_faces(v: [usize; 4]) -> [[usize; 3]; 4] {
    [
        [v[1], v[2], v[3]], // opposite v0
        [v[0], v[3], v[2]], // opposite v1
        [v[0], v[1], v[3]], // opposite v2
        [v[0], v[2], v[1]], // opposite v3
    ]
}

#[inline]
fn sorted_face_key(f: [usize; 3]) -> [usize; 3] {
    let mut k = f;
    k.sort_unstable();
    k
}

struct BowyerWatson3D {
    pts: Vec<[f64; 3]>,
    super_start: usize,
    tets: Vec<BwTet>,
    face_to_tets: BTreeMap<[usize; 3], [Option<usize>; 2]>,
}

impl BowyerWatson3D {
    fn new(input_pts: &[[f64; 3]]) -> Result<Self, MeshError> {
        if input_pts.len() < 4 {
            return Err(MeshError::EmptyMesh);
        }

        let mut min_c = input_pts[0];
        let mut max_c = input_pts[0];

        for &p in input_pts {
            if !p.iter().all(|c| c.is_finite()) {
                return Err(MeshError::NonFiniteCoordinate);
            }

            for k in 0..3 {
                min_c[k] = Float::min(min_c[k], p[k]);
                max_c[k] = Float::max(max_c[k], p[k]);
            }
        }

        let span = Float::max(
            max_c[0] - min_c[0],
            Float::max(max_c[1] - min_c[1], max_c[2] - min_c[2]),
        );

        if !span.is_finite() || span <= 0.0 {
            return Err(MeshError::DegenerateCell { cell_index: 0 });
        }

        let cx = f64::midpoint(min_c[0], max_c[0]);
        let cy = f64::midpoint(min_c[1], max_c[1]);
        let cz = f64::midpoint(min_c[2], max_c[2]);
        let s = 32.0 * span;

        // Large regular-ish super-tetrahedron enclosing the entire bounding box strictly inside.
        let s0 = [cx - 3.0 * s, cy - 3.0 * s, cz - 3.0 * s];
        let s1 = [cx + 9.0 * s, cy - 3.0 * s, cz - 3.0 * s];
        let s2 = [cx - 3.0 * s, cy + 9.0 * s, cz - 3.0 * s];
        let s3 = [cx - 3.0 * s, cy - 3.0 * s, cz + 9.0 * s];

        let mut pts = Vec::with_capacity(input_pts.len() + 4);
        pts.push(s0);
        pts.push(s1);
        pts.push(s2);
        pts.push(s3);

        let mut bw = Self {
            pts,
            super_start: 0,
            tets: Vec::with_capacity(input_pts.len() * 8),
            face_to_tets: BTreeMap::new(),
        };

        let _ = bw.add_tet([0, 1, 2, 3]);

        for &p in input_pts {
            bw.insert_point(p)?;
        }

        Ok(bw)
    }

    fn is_super_vertex(&self, v: usize) -> bool {
        v >= self.super_start && v < self.super_start + 4
    }

    fn add_tet(&mut self, mut v: [usize; 4]) -> usize {
        if orient3d_exact(
            self.pts[v[0]],
            self.pts[v[1]],
            self.pts[v[2]],
            self.pts[v[3]],
        ) < 0.0
        {
            v.swap(2, 3);
        }

        let tid = self.tets.len();
        self.tets.push(BwTet { v, alive: true });

        for f in tet_inward_faces(v) {
            let key = sorted_face_key(f);
            let slot = self.face_to_tets.entry(key).or_insert([None, None]);

            if slot[0].is_none() {
                slot[0] = Some(tid);
            } else if slot[1].is_none() {
                slot[1] = Some(tid);
            }
        }

        tid
    }

    fn kill_tet(&mut self, tid: usize) {
        if !self.tets[tid].alive {
            return;
        }

        self.tets[tid].alive = false;
        let v = self.tets[tid].v;

        for f in tet_inward_faces(v) {
            let key = sorted_face_key(f);

            if let Some(slot) = self.face_to_tets.get_mut(&key) {
                if slot[0] == Some(tid) {
                    slot[0] = slot[1];
                    slot[1] = None;
                } else if slot[1] == Some(tid) {
                    slot[1] = None;
                }

                if slot[0].is_none() && slot[1].is_none() {
                    self.face_to_tets.remove(&key);
                }
            }
        }
    }

    fn neighbor_across_face(&self, tid: usize, f: [usize; 3]) -> Option<usize> {
        let key = sorted_face_key(f);
        let slot = self.face_to_tets.get(&key)?;

        if slot[0] == Some(tid) {
            slot[1]
        } else if slot[1] == Some(tid) {
            slot[0]
        } else {
            None
        }
    }

    /// Locate an alive tetrahedron containing `p` (including on its boundary faces/edges).
    fn locate_containing_tet(&self, p: [f64; 3]) -> Option<usize> {
        // Walk from the most recently created alive tetrahedron using visibility stepping,
        // falling back to a full scan if a coplanar cycle occurs.
        let mut current = self.tets.iter().rposition(|t| t.alive)?;

        for _ in 0..self.tets.len().min(512) {
            let v = self.tets[current].v;
            let mut next = None;

            for f in tet_inward_faces(v) {
                if orient3d_exact(self.pts[f[0]], self.pts[f[1]], self.pts[f[2]], p) < 0.0
                    && let Some(nb) = self.neighbor_across_face(current, f)
                {
                    next = Some(nb);
                    break;
                }
            }

            if let Some(nb) = next {
                current = nb;
            } else {
                let faces = tet_inward_faces(v);

                if faces.iter().all(|&f| {
                    orient3d_exact(self.pts[f[0]], self.pts[f[1]], self.pts[f[2]], p) >= 0.0
                }) {
                    return Some(current);
                }

                break;
            }
        }

        for (tid, tet) in self.tets.iter().enumerate() {
            if !tet.alive {
                continue;
            }

            let faces = tet_inward_faces(tet.v);

            if faces
                .iter()
                .all(|&f| orient3d_exact(self.pts[f[0]], self.pts[f[1]], self.pts[f[2]], p) >= 0.0)
            {
                return Some(tid);
            }
        }

        None
    }

    fn insert_point(&mut self, p: [f64; 3]) -> Result<usize, MeshError> {
        let Some(seed) = self.locate_containing_tet(p) else {
            return Err(MeshError::DegenerateCell { cell_index: 0 });
        };

        // Check if `p` coincides with an existing vertex of the containing tet.
        for &existing in &self.tets[seed].v {
            if self.pts[existing] == p {
                return Ok(existing);
            }
        }

        let vid = self.pts.len();
        self.pts.push(p);

        // 1. Flood-fill the Bowyer–Watson cavity from `seed` via face adjacency.
        let mut cavity: BTreeSet<usize> = BTreeSet::new();
        let mut stack = vec![seed];
        cavity.insert(seed);

        while let Some(tid) = stack.pop() {
            for f in tet_inward_faces(self.tets[tid].v) {
                if let Some(nb) = self.neighbor_across_face(tid, f)
                    && !cavity.contains(&nb)
                {
                    let nv = self.tets[nb].v;

                    // Include `nb` if `p` is strictly inside its circumsphere OR if `p` lies
                    // coplanar on the shared face `f` (ensuring face/edge splits remain strictly
                    // star-shaped).
                    let on_shared_face =
                        orient3d_exact(self.pts[f[0]], self.pts[f[1]], self.pts[f[2]], p) == 0.0;
                    let in_sphere = insphere3d_exact(
                        self.pts[nv[0]],
                        self.pts[nv[1]],
                        self.pts[nv[2]],
                        self.pts[nv[3]],
                        p,
                    ) > 0.0;

                    if in_sphere || on_shared_face {
                        cavity.insert(nb);
                        stack.push(nb);
                    }
                }
            }
        }

        // 2. Enforce strict star-shapedness of the cavity from `p`:
        //    - If a cavity boundary face has `orient3d(f, p) == 0`, expand across it so the
        //      coplanar face becomes interior and cancels cleanly.
        //    - If a cavity boundary face has `orient3d(f, p) < 0`, shrink by removing the cavity
        //      tet owning that face (never removing `seed`).
        for _ in 0..(self.tets.len() + 64) {
            let mut action_expand: Option<usize> = None;
            let mut action_shrink: Option<usize> = None;

            for &tid in &cavity {
                for f in tet_inward_faces(self.tets[tid].v) {
                    let nb = self.neighbor_across_face(tid, f);

                    if nb.is_some_and(|n| cavity.contains(&n)) {
                        continue;
                    }

                    let ori = orient3d_exact(self.pts[f[0]], self.pts[f[1]], self.pts[f[2]], p);

                    if ori < 0.0 && tid != seed {
                        action_shrink = Some(tid);
                        break;
                    } else if ori <= 0.0
                        && let Some(ext) = nb
                    {
                        action_expand = Some(ext);
                        break;
                    }
                }

                if action_shrink.is_some() || action_expand.is_some() {
                    break;
                }
            }

            if let Some(rm) = action_shrink {
                cavity.remove(&rm);
            } else if let Some(add) = action_expand {
                cavity.insert(add);
            } else {
                break;
            }
        }

        // 3. Extract the inward-oriented boundary faces of the finalized star-shaped cavity.
        let mut boundary_faces: Vec<[usize; 3]> = Vec::new();

        for &tid in &cavity {
            for f in tet_inward_faces(self.tets[tid].v) {
                let nb = self.neighbor_across_face(tid, f);

                if nb.is_some_and(|n| cavity.contains(&n)) {
                    continue;
                }

                if orient3d_exact(self.pts[f[0]], self.pts[f[1]], self.pts[f[2]], p) > 0.0 {
                    boundary_faces.push(f);
                }
            }
        }

        if boundary_faces.is_empty() {
            return Err(MeshError::DegenerateCell { cell_index: 0 });
        }

        // 4. Replace cavity tets with star tets `[f[0], f[1], f[2], vid]`.
        for &tid in &cavity {
            self.kill_tet(tid);
        }

        for f in boundary_faces {
            let _ = self.add_tet([f[0], f[1], f[2], vid]);
        }

        Ok(vid)
    }

    fn has_edge(&self, u: usize, v: usize) -> bool {
        let target = canonical_edge(u, v);

        for tet in &self.tets {
            if !tet.alive {
                continue;
            }

            let tv = tet.v;
            let edges = [
                canonical_edge(tv[0], tv[1]),
                canonical_edge(tv[0], tv[2]),
                canonical_edge(tv[0], tv[3]),
                canonical_edge(tv[1], tv[2]),
                canonical_edge(tv[1], tv[3]),
                canonical_edge(tv[2], tv[3]),
            ];

            if edges.contains(&target) {
                return true;
            }
        }

        false
    }

    fn has_face(&self, f: [usize; 3]) -> bool {
        self.face_to_tets.contains_key(&sorted_face_key(f))
    }

    /// Attempt a single local 2-3 flip to recover missing edge `[u, v]`.
    fn try_recover_edge_23_flip(&mut self, u: usize, v: usize) -> bool {
        let mut candidate: Option<(usize, usize, [usize; 3])> = None;

        for (&face_key, slot) in &self.face_to_tets {
            let (Some(t1), Some(t2)) = (slot[0], slot[1]) else {
                continue;
            };

            let v1 = self.tets[t1].v;
            let v2 = self.tets[t2].v;

            let opp1 = v1.iter().copied().find(|x| !face_key.contains(x));
            let opp2 = v2.iter().copied().find(|x| !face_key.contains(x));

            if let (Some(o1), Some(o2)) = (opp1, opp2)
                && canonical_edge(o1, o2) == canonical_edge(u, v)
            {
                // Orient face `[a, b, c]` so `orient3d(a, b, c, o1) > 0` and `orient3d(a, b, c, o2) < 0`.
                let mut f = face_key;

                if orient3d_exact(self.pts[f[0]], self.pts[f[1]], self.pts[f[2]], self.pts[o1])
                    < 0.0
                {
                    f.swap(1, 2);
                }

                let new_tets = [
                    [f[0], f[1], o2, o1],
                    [f[1], f[2], o2, o1],
                    [f[2], f[0], o2, o1],
                ];

                let all_pos = new_tets.iter().all(|&nt| {
                    orient3d_exact(
                        self.pts[nt[0]],
                        self.pts[nt[1]],
                        self.pts[nt[2]],
                        self.pts[nt[3]],
                    ) > 0.0
                });

                if all_pos {
                    candidate = Some((t1, t2, f));
                    break;
                }
            }
        }

        if let Some((t1, t2, f)) = candidate {
            let v1 = self.tets[t1].v;
            let v2 = self.tets[t2].v;
            let fk = sorted_face_key(f);
            let o1 = v1.iter().copied().find(|x| !fk.contains(x)).unwrap();
            let o2 = v2.iter().copied().find(|x| !fk.contains(x)).unwrap();

            self.kill_tet(t1);
            self.kill_tet(t2);

            let _ = self.add_tet([f[0], f[1], o2, o1]);
            let _ = self.add_tet([f[1], f[2], o2, o1]);
            let _ = self.add_tet([f[2], f[0], o2, o1]);

            return true;
        }

        false
    }

    /// Attempt a single local 3-2 flip to recover missing triangular face `[a, b, c]`.
    fn try_recover_face_32_flip(&mut self, face: [usize; 3]) -> bool {
        let [a, b, c] = face;

        // Look for an edge `[d, e]` whose star consists of exactly the 3 tets
        // `{d, e, a, b}`, `{d, e, b, c}`, `{d, e, c, a}`.
        let mut edge_stars: BTreeMap<[usize; 2], Vec<usize>> = BTreeMap::new();

        for (tid, tet) in self.tets.iter().enumerate() {
            if !tet.alive {
                continue;
            }

            let tv = tet.v;
            let shared = tv.iter().filter(|x| face.contains(x)).count();

            if shared == 2 {
                let mut others = [0_usize; 2];
                let mut k = 0;

                for &x in &tv {
                    if !face.contains(&x) {
                        others[k] = x;
                        k += 1;
                    }
                }

                edge_stars
                    .entry(canonical_edge(others[0], others[1]))
                    .or_default()
                    .push(tid);
            }
        }

        for ([d, e], star) in edge_stars {
            if star.len() != 3 {
                continue;
            }

            // Confirm no other alive tet contains edge `[d, e]`.
            let total_star = self
                .tets
                .iter()
                .filter(|t| t.alive && t.v.contains(&d) && t.v.contains(&e))
                .count();

            if total_star != 3 {
                continue;
            }

            let o_d = orient3d_exact(self.pts[a], self.pts[b], self.pts[c], self.pts[d]);
            let o_e = orient3d_exact(self.pts[a], self.pts[b], self.pts[c], self.pts[e]);

            if o_d * o_e < 0.0 {
                let (top, bot) = if o_d > 0.0 { (d, e) } else { (e, d) };

                for tid in star {
                    self.kill_tet(tid);
                }

                let _ = self.add_tet([a, b, c, top]);
                let _ = self.add_tet([a, c, b, bot]);

                return true;
            }
        }

        false
    }
}

/// Map from sorted canonical boundary triangle keys to `(outward_face, tag)`.
type ExplicitBoundaryMap = BTreeMap<[usize; 3], ([usize; 3], BoundaryTag)>;

/// Extract validated positively oriented tetrahedral `Mesh<F>` from a `BowyerWatson3D` filtered
/// by an interior tet predicate `keep_tet`, compacting vertices and attaching boundary faces.
fn build_mesh_from_bw<F>(
    bw: &BowyerWatson3D,
    keep_tets: &[usize],
    region: RegionId,
    explicit_boundary: Option<&ExplicitBoundaryMap>,
    default_boundary_tag: BoundaryTag,
) -> Result<Mesh<F>, MeshError> {
    if keep_tets.is_empty() {
        return Err(MeshError::EmptyMesh);
    }

    let mut vert_remap: BTreeMap<usize, usize> = BTreeMap::new();
    let mut vertices: Vec<Point3<F>> = Vec::new();
    let mut cells: Vec<Cell> = Vec::with_capacity(keep_tets.len());
    let mut face_counts: BTreeMap<[usize; 3], (usize, [usize; 3])> = BTreeMap::new();

    for &tid in keep_tets {
        let mut raw = bw.tets[tid].v;

        if orient3d_exact(
            bw.pts[raw[0]],
            bw.pts[raw[1]],
            bw.pts[raw[2]],
            bw.pts[raw[3]],
        ) <= 0.0
        {
            raw.swap(2, 3);
        }

        let mut mapped = [0_usize; 4];

        for (slot, old_v) in raw.into_iter().enumerate() {
            let new_v = *vert_remap.entry(old_v).or_insert_with(|| {
                let id = vertices.len();
                vertices.push(point_from_si(bw.pts[old_v]));
                id
            });

            mapped[slot] = new_v;
        }

        for f in tet_outward_faces(raw) {
            let key = sorted_face_key(f);

            face_counts
                .entry(key)
                .and_modify(|e| e.0 += 1)
                .or_insert((1, f));
        }

        cells.push(Cell::tetrahedron(mapped, region));
    }

    let mut boundary_faces = Vec::new();

    for (key, (count, raw_f)) in face_counts {
        if count != 1 {
            continue;
        }

        let tag = explicit_boundary
            .and_then(|map| map.get(&key).map(|&(_, t)| t))
            .unwrap_or(default_boundary_tag);

        let mapped_f = [
            vert_remap[&raw_f[0]],
            vert_remap[&raw_f[1]],
            vert_remap[&raw_f[2]],
        ];
        boundary_faces.push(BoundaryFace::triangle(mapped_f, tag));
    }

    Mesh::new(vertices, cells, boundary_faces)
}

// ---------------------------------------------------------------------------
// Public 3D Tetrahedralization API
// ---------------------------------------------------------------------------

/// Build a conforming, positively oriented 3D Delaunay tetrahedralization of an arbitrary 3D
/// point cloud using exact-predicate Bowyer–Watson insertion.
///
/// The resulting tetrahedral mesh covers the convex hull of `points` with zero inverted elements.
///
/// # Errors
///
/// Returns:
/// - [`MeshError::EmptyMesh`] if fewer than 4 points are provided,
/// - [`MeshError::NonFiniteCoordinate`] if any point is non-finite,
/// - [`MeshError::DegenerateCell`] if all points are coplanar or fail to span a positive 3D
///   volume.
pub fn tetrahedralize_point_cloud_3d<F>(
    points: &[Point3<F>],
    region: RegionId,
    boundary_tag: BoundaryTag,
) -> Result<TetGenResult<F>, MeshError> {
    if points.len() < 4 {
        return Err(MeshError::EmptyMesh);
    }

    let pts: Vec<[f64; 3]> = points.iter().map(|&p| point_si(p)).collect();
    let bw = BowyerWatson3D::new(&pts)?;

    let mut keep_tets = Vec::new();

    for (tid, tet) in bw.tets.iter().enumerate() {
        if !tet.alive {
            continue;
        }

        if tet.v.iter().any(|&v| bw.is_super_vertex(v)) {
            continue;
        }

        if compute_tet_quality(
            bw.pts[tet.v[0]],
            bw.pts[tet.v[1]],
            bw.pts[tet.v[2]],
            bw.pts[tet.v[3]],
        )
        .is_some()
        {
            keep_tets.push(tid);
        }
    }

    let mesh = build_mesh_from_bw(&bw, &keep_tets, region, None, boundary_tag)?;
    let quality = tet_quality_report(&mesh)?;
    let boundary_report = check_watertight_surface(&mesh)?;

    Ok(TetGenResult {
        mesh,
        quality,
        boundary_report,
        slivers_removed: 0,
    })
}

/// Evaluate exact Van Oosterom–Strackee solid-angle winding number at query point `p` relative to
/// a closed outward-oriented triangular surface.
fn point_inside_closed_surface(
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
fn point_triangle_distance(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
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

/// Generate a conforming 3D tetrahedral [`Mesh`] bounded by a closed triangular [`SurfacePlc3D`]
/// using exact-predicate 3D Bowyer–Watson tetrahedralization, bistellar-flip + Steiner boundary
/// recovery, optional Rivara h-adaptive sizing refinement, and volume-preserving sliver exudation.
///
/// # Errors
///
/// Returns:
/// - [`MeshError::InvalidGridDimensions`] or [`MeshError::NonPositiveSpacing`] if `options` are
///   invalid,
/// - [`MeshError::DegenerateCell`] if boundary recovery exhausts `max_steiner_points` or cannot
///   produce a positive-volume interior mesh.
pub fn tetrahedralize_surface_plc_3d<F>(
    plc: &SurfacePlc3D<F>,
    options: &TetGenOptions,
) -> Result<TetGenResult<F>, MeshError> {
    options.validate()?;

    let base_pts: Vec<[f64; 3]> = plc.vertices().iter().map(|&p| point_si(p)).collect();
    let mut bw = BowyerWatson3D::new(&base_pts)?;

    // Because BowyerWatson3D reserves indices `0..4` for the super-tetrahedron, PLC vertex `i`
    // lives at index `4 + i`.
    let offset = 4_usize;
    let mut req_faces: Vec<([usize; 3], BoundaryTag)> = plc
        .faces()
        .iter()
        .zip(plc.face_tags().iter())
        .map(|(&[a, b, c], &tag)| ([a + offset, b + offset, c + offset], tag))
        .collect();

    // Optional interior Steiner lattice seeding strictly inside the PLC.
    if let Some(spacing_len) = options.interior_grid_spacing {
        let spacing = spacing_len.into_si();
        let mut min_c = base_pts[0];
        let mut max_c = base_pts[0];

        for &p in &base_pts[1..] {
            for k in 0..3 {
                min_c[k] = Float::min(min_c[k], p[k]);
                max_c[k] = Float::max(max_c[k], p[k]);
            }
        }

        let clearance = 0.35 * spacing;
        let nx = Float::floor((max_c[0] - min_c[0]) / spacing) as usize;
        let ny = Float::floor((max_c[1] - min_c[1]) / spacing) as usize;
        let nz = Float::floor((max_c[2] - min_c[2]) / spacing) as usize;

        for iz in 1..nz {
            let z = min_c[2] + (iz as f64) * spacing;

            for iy in 1..ny {
                let y = min_c[1] + (iy as f64) * spacing;

                for ix in 1..nx {
                    let x = min_c[0] + (ix as f64) * spacing;
                    let candidate = [x, y, z];

                    if point_inside_closed_surface(candidate, &bw.pts, &req_faces) {
                        let min_dist = req_faces
                            .iter()
                            .map(|&(f, _)| {
                                point_triangle_distance(
                                    candidate,
                                    bw.pts[f[0]],
                                    bw.pts[f[1]],
                                    bw.pts[f[2]],
                                )
                            })
                            .fold(f64::INFINITY, Float::min);

                        if min_dist >= clearance {
                            let _ = bw.insert_point(candidate)?;
                        }
                    }
                }
            }
        }
    }

    // Boundary recovery loop: recover missing boundary edges first (2-3 flips + midpoint splits),
    // then missing boundary faces (3-2 flips + longest-edge midpoint splits).
    let mut steiner_used = 0_usize;

    loop {
        // 1. Find any missing boundary edge.
        let mut missing_edge: Option<[usize; 2]> = None;

        'edge_search: for &(f, _) in &req_faces {
            for [u, v] in [[f[0], f[1]], [f[1], f[2]], [f[2], f[0]]] {
                if !bw.has_edge(u, v) {
                    missing_edge = Some(canonical_edge(u, v));
                    break 'edge_search;
                }
            }
        }

        if let Some([u, v]) = missing_edge {
            if bw.try_recover_edge_23_flip(u, v) {
                continue;
            }

            if steiner_used >= options.max_steiner_points {
                return Err(MeshError::DegenerateCell { cell_index: 0 });
            }

            let mid = [
                f64::midpoint(bw.pts[u][0], bw.pts[v][0]),
                f64::midpoint(bw.pts[u][1], bw.pts[v][1]),
                f64::midpoint(bw.pts[u][2], bw.pts[v][2]),
            ];
            let mid_id = bw.insert_point(mid)?;
            steiner_used += 1;

            split_required_faces_on_edge(&mut req_faces, u, v, mid_id);
            continue;
        }

        // 2. Find any missing boundary face.
        let mut missing_face: Option<[usize; 3]> = None;

        for &(f, _) in &req_faces {
            if !bw.has_face(f) {
                missing_face = Some(f);
                break;
            }
        }

        if let Some(f) = missing_face {
            if bw.try_recover_face_32_flip(f) {
                continue;
            }

            if steiner_used >= options.max_steiner_points {
                return Err(MeshError::DegenerateCell { cell_index: 0 });
            }

            // Split the longest edge of the missing boundary triangle so both adjacent surface
            // triangles remain strictly conforming.
            let candidates = [[f[0], f[1]], [f[1], f[2]], [f[2], f[0]]];
            let mut best = candidates[0];
            let mut best_len_sq = -1.0_f64;

            for [u, v] in candidates {
                let d = sub3(bw.pts[v], bw.pts[u]);
                let l2 = dot3(d, d);

                if l2 > best_len_sq {
                    best_len_sq = l2;
                    best = [u, v];
                }
            }

            let [u, v] = best;
            let mid = [
                f64::midpoint(bw.pts[u][0], bw.pts[v][0]),
                f64::midpoint(bw.pts[u][1], bw.pts[v][1]),
                f64::midpoint(bw.pts[u][2], bw.pts[v][2]),
            ];
            let mid_id = bw.insert_point(mid)?;
            steiner_used += 1;

            split_required_faces_on_edge(&mut req_faces, u, v, mid_id);
            continue;
        }

        break;
    }

    // Build boundary tag map and keep strictly interior tetrahedra classified by exact 3D solid
    // angle winding number.
    let mut boundary_map: BTreeMap<[usize; 3], ([usize; 3], BoundaryTag)> = BTreeMap::new();

    for &(f, tag) in &req_faces {
        boundary_map.insert(sorted_face_key(f), (f, tag));
    }

    let mut keep_tets = Vec::new();

    for (tid, tet) in bw.tets.iter().enumerate() {
        if !tet.alive {
            continue;
        }

        if tet.v.iter().any(|&v| bw.is_super_vertex(v)) {
            continue;
        }

        let p0 = bw.pts[tet.v[0]];
        let p1 = bw.pts[tet.v[1]];
        let p2 = bw.pts[tet.v[2]];
        let p3 = bw.pts[tet.v[3]];

        let centroid = [
            0.25 * (p0[0] + p1[0] + p2[0] + p3[0]),
            0.25 * (p0[1] + p1[1] + p2[1] + p3[1]),
            0.25 * (p0[2] + p1[2] + p2[2] + p3[2]),
        ];

        if point_inside_closed_surface(centroid, &bw.pts, &req_faces) {
            keep_tets.push(tid);
        }
    }

    let mut mesh = build_mesh_from_bw(
        &bw,
        &keep_tets,
        options.region,
        Some(&boundary_map),
        options.boundary_tag,
    )?;

    // Optional h-adaptive sizing refinement via 3D Rivara longest-edge bisection.
    if options.max_edge_length.is_some() || options.max_cell_volume.is_some() {
        let max_e = options.max_edge_length.map(Coordinate::into_si);
        let max_v = options.max_cell_volume.map(Coordinate::into_si);
        let refine_opts = RefinementOptions::new().with_max_iterations(12);

        let (refined, _) = refine_tetrahedra_rivara(&mesh, &refine_opts, |_, _, q| {
            let over_edge = max_e.is_some_and(|lim| q.max_edge.into_si() > lim);
            let over_vol = max_v.is_some_and(|lim| Magnitude::abs(q.signed_volume.into_si()) > lim);

            over_edge || over_vol
        })?;

        mesh = refined;
    }

    // Sliver exudation & quality optimization.
    let (mesh, slivers_removed) =
        if options.sliver_exudation_passes > 0 && options.min_dihedral_deg > 0.0 {
            exude_slivers_3d(
                &mesh,
                options.min_dihedral_deg,
                options.sliver_exudation_passes,
            )?
        } else {
            (mesh, 0)
        };

    let quality = tet_quality_report(&mesh)?;
    let boundary_report = check_watertight_surface(&mesh)?;

    Ok(TetGenResult {
        mesh,
        quality,
        boundary_report,
        slivers_removed,
    })
}

fn split_required_faces_on_edge(
    req_faces: &mut Vec<([usize; 3], BoundaryTag)>,
    u: usize,
    v: usize,
    mid: usize,
) {
    let target = canonical_edge(u, v);
    let mut updated = Vec::with_capacity(req_faces.len() + 2);

    for &(f, tag) in req_faces.iter() {
        if canonical_edge(f[0], f[1]) == target {
            updated.push(([f[0], mid, f[2]], tag));
            updated.push(([mid, f[1], f[2]], tag));
        } else if canonical_edge(f[1], f[2]) == target {
            updated.push(([f[0], f[1], mid], tag));
            updated.push(([f[0], mid, f[2]], tag));
        } else if canonical_edge(f[2], f[0]) == target {
            updated.push(([f[0], f[1], mid], tag));
            updated.push(([mid, f[1], f[2]], tag));
        } else {
            updated.push((f, tag));
        }
    }

    *req_faces = updated;
}

// ---------------------------------------------------------------------------
// Volume-preserving sliver exudation & quality optimization
// ---------------------------------------------------------------------------

/// Optimize a conforming 3D tetrahedral [`Mesh`] to eliminate slivers and raise the worst dihedral
/// angle using interior 2-3 face flips, 3-2 edge flips, and max-min dihedral interior vertex
/// relocation.
///
/// Strictly preserves all exterior boundary surfaces, boundary tags, inter-region material
/// interfaces, total physical volume, and positive Jacobian orientations across every element.
///
/// Returns `(optimized_mesh, operations_applied)`.
///
/// # Errors
///
/// Returns [`MeshError::UnsupportedCellKind`] if any cell is not a tetrahedron, or
/// [`MeshError::InvalidGridDimensions`] if `min_dihedral_deg` is outside `[0.0, 70.0]`.
pub fn exude_slivers_3d<F>(
    mesh: &Mesh<F>,
    min_dihedral_deg: f64,
    max_passes: usize,
) -> Result<(Mesh<F>, usize), MeshError> {
    if !min_dihedral_deg.is_finite() || !(0.0..=70.0).contains(&min_dihedral_deg) {
        return Err(MeshError::InvalidGridDimensions);
    }

    let mut pts: Vec<[f64; 3]> = mesh.vertices().iter().map(|&p| point_si(p)).collect();
    let mut tets: Vec<([usize; 4], RegionId, bool)> = Vec::with_capacity(mesh.cell_count());

    for cell in mesh.cells() {
        let CellVertices::Tetrahedron(mut v) = cell.vertices else {
            return Err(MeshError::UnsupportedCellKind {
                expected: "Tetrahedron",
                actual: cell.kind(),
            });
        };

        if orient3d_exact(pts[v[0]], pts[v[1]], pts[v[2]], pts[v[3]]) < 0.0 {
            v.swap(2, 3);
        }

        tets.push((v, cell.region, true));
    }

    if max_passes == 0 || min_dihedral_deg == 0.0 {
        return Ok((mesh.clone(), 0));
    }

    // Identify pinned vertices (all exterior boundary vertices and all inter-region interface
    // vertices) so geometry and material interfaces are preserved bit-for-bit.
    let mut face_regions: BTreeMap<[usize; 3], Vec<RegionId>> = BTreeMap::new();

    for &(v, region, _) in &tets {
        for f in tet_outward_faces(v) {
            face_regions
                .entry(sorted_face_key(f))
                .or_default()
                .push(region);
        }
    }

    let mut pinned_vertices: BTreeSet<usize> = BTreeSet::new();

    for (&face_key, regs) in &face_regions {
        let is_boundary_or_interface = regs.len() != 2 || regs[0] != regs[1];

        if is_boundary_or_interface {
            for v in face_key {
                pinned_vertices.insert(v);
            }
        }
    }

    let mut total_ops = 0_usize;

    for _pass in 0..max_passes {
        let mut pass_ops = 0_usize;

        // Phase A: Interior 2-3 face flips on sliver pairs sharing a same-region interior face.
        let mut face_adj: BTreeMap<[usize; 3], Vec<usize>> = BTreeMap::new();

        for (tid, &(v, _, alive)) in tets.iter().enumerate() {
            if !alive {
                continue;
            }

            for f in tet_outward_faces(v) {
                face_adj.entry(sorted_face_key(f)).or_default().push(tid);
            }
        }

        let mut existing_edges: BTreeSet<[usize; 2]> = BTreeSet::new();

        for &(v, _, alive) in &tets {
            if !alive {
                continue;
            }

            for [a, b] in [
                [v[0], v[1]],
                [v[0], v[2]],
                [v[0], v[3]],
                [v[1], v[2]],
                [v[1], v[3]],
                [v[2], v[3]],
            ] {
                existing_edges.insert(canonical_edge(a, b));
            }
        }

        for (face_key, owners) in face_adj {
            if owners.len() != 2 {
                continue;
            }

            let t1 = owners[0];
            let t2 = owners[1];

            if !tets[t1].2 || !tets[t2].2 || tets[t1].1 != tets[t2].1 {
                continue;
            }

            let region = tets[t1].1;
            let v1 = tets[t1].0;
            let v2 = tets[t2].0;

            let Some(q1) = compute_tet_quality(pts[v1[0]], pts[v1[1]], pts[v1[2]], pts[v1[3]])
            else {
                continue;
            };
            let Some(q2) = compute_tet_quality(pts[v2[0]], pts[v2[1]], pts[v2[2]], pts[v2[3]])
            else {
                continue;
            };

            let old_min = Float::min(q1.min_dihedral_deg, q2.min_dihedral_deg);

            if old_min >= min_dihedral_deg {
                continue;
            }

            let Some(o1) = v1.iter().copied().find(|x| !face_key.contains(x)) else {
                continue;
            };
            let Some(o2) = v2.iter().copied().find(|x| !face_key.contains(x)) else {
                continue;
            };

            // Avoid creating a duplicate interior edge already present elsewhere in the mesh.
            let new_edge = canonical_edge(o1, o2);

            if existing_edges.contains(&new_edge) {
                continue;
            }

            let mut f = face_key;

            if orient3d_exact(pts[f[0]], pts[f[1]], pts[f[2]], pts[o1]) < 0.0 {
                f.swap(1, 2);
            }

            let candidates = [
                [f[0], f[1], o2, o1],
                [f[1], f[2], o2, o1],
                [f[2], f[0], o2, o1],
            ];

            let mut new_min = 180.0_f64;
            let mut valid = true;

            for &nt in &candidates {
                if orient3d_exact(pts[nt[0]], pts[nt[1]], pts[nt[2]], pts[nt[3]]) <= 0.0 {
                    valid = false;
                    break;
                }

                let Some(q) = compute_tet_quality(pts[nt[0]], pts[nt[1]], pts[nt[2]], pts[nt[3]])
                else {
                    valid = false;
                    break;
                };

                new_min = Float::min(new_min, q.min_dihedral_deg);
            }

            if valid && new_min > old_min + 1e-4 {
                tets[t1].2 = false;
                tets[t2].2 = false;

                for nt in candidates {
                    tets.push((nt, region, true));
                }

                existing_edges.insert(new_edge);
                pass_ops += 1;
            }
        }

        // Phase B: Interior 3-2 edge flips on degree-3 same-region interior edges incident to a
        // sliver tet.
        let mut edge_stars: BTreeMap<[usize; 2], Vec<usize>> = BTreeMap::new();

        for (tid, &(v, _, alive)) in tets.iter().enumerate() {
            if !alive {
                continue;
            }

            for [a, b] in [
                [v[0], v[1]],
                [v[0], v[2]],
                [v[0], v[3]],
                [v[1], v[2]],
                [v[1], v[3]],
                [v[2], v[3]],
            ] {
                edge_stars
                    .entry(canonical_edge(a, b))
                    .or_default()
                    .push(tid);
            }
        }

        for ([d, e], star) in edge_stars {
            if star.len() != 3 {
                continue;
            }

            // Never collapse an edge where both endpoints lie on a boundary/interface face
            // unless we verify the edge itself is strictly interior (no boundary face contains it).
            if pinned_vertices.contains(&d) && pinned_vertices.contains(&e) {
                continue;
            }

            if !star.iter().all(|&tid| tets[tid].2) {
                continue;
            }

            let region = tets[star[0]].1;

            if !star.iter().all(|&tid| tets[tid].1 == region) {
                continue;
            }

            let mut old_min = 180.0_f64;
            let mut ring_verts: Vec<usize> = Vec::new();
            let mut valid_star = true;

            for &tid in &star {
                let tv = tets[tid].0;
                let Some(q) = compute_tet_quality(pts[tv[0]], pts[tv[1]], pts[tv[2]], pts[tv[3]])
                else {
                    valid_star = false;
                    break;
                };

                old_min = Float::min(old_min, q.min_dihedral_deg);

                for &v in &tv {
                    if v != d && v != e && !ring_verts.contains(&v) {
                        ring_verts.push(v);
                    }
                }
            }

            if !valid_star || old_min >= min_dihedral_deg || ring_verts.len() != 3 {
                continue;
            }

            let mut a = ring_verts[0];
            let mut b = ring_verts[1];
            let c = ring_verts[2];

            let o_d = orient3d_exact(pts[a], pts[b], pts[c], pts[d]);
            let o_e = orient3d_exact(pts[a], pts[b], pts[c], pts[e]);

            if o_d * o_e >= 0.0 {
                continue;
            }

            if o_d < 0.0 {
                core::mem::swap(&mut a, &mut b);
            }

            let t_top = [a, b, c, d];
            let t_bot = [a, c, b, e];

            if orient3d_exact(pts[t_top[0]], pts[t_top[1]], pts[t_top[2]], pts[t_top[3]]) <= 0.0
                || orient3d_exact(pts[t_bot[0]], pts[t_bot[1]], pts[t_bot[2]], pts[t_bot[3]]) <= 0.0
            {
                continue;
            }

            let (Some(qt), Some(qb)) = (
                compute_tet_quality(pts[t_top[0]], pts[t_top[1]], pts[t_top[2]], pts[t_top[3]]),
                compute_tet_quality(pts[t_bot[0]], pts[t_bot[1]], pts[t_bot[2]], pts[t_bot[3]]),
            ) else {
                continue;
            };

            let new_min = Float::min(qt.min_dihedral_deg, qb.min_dihedral_deg);

            if new_min > old_min + 1e-4 {
                for &tid in &star {
                    tets[tid].2 = false;
                }

                tets.push((t_top, region, true));
                tets.push((t_bot, region, true));
                pass_ops += 1;
            }
        }

        // Phase C: Smart max-min dihedral interior vertex relocation for unpinned interior
        // vertices incident to a sliver tetrahedron.
        let mut vert_tets: Vec<Vec<usize>> = vec![Vec::new(); pts.len()];

        for (tid, &(v, _, alive)) in tets.iter().enumerate() {
            if !alive {
                continue;
            }

            for vi in v {
                vert_tets[vi].push(tid);
            }
        }

        for vid in 0..pts.len() {
            if pinned_vertices.contains(&vid) || vert_tets[vid].is_empty() {
                continue;
            }

            let mut worst_before = 180.0_f64;
            let mut neighbor_verts: BTreeSet<usize> = BTreeSet::new();

            for &tid in &vert_tets[vid] {
                let tv = tets[tid].0;

                if let Some(q) = compute_tet_quality(pts[tv[0]], pts[tv[1]], pts[tv[2]], pts[tv[3]])
                {
                    worst_before = Float::min(worst_before, q.min_dihedral_deg);
                }

                for &nv in &tv {
                    if nv != vid {
                        neighbor_verts.insert(nv);
                    }
                }
            }

            if worst_before >= min_dihedral_deg || neighbor_verts.is_empty() {
                continue;
            }

            let mut avg = [0.0_f64; 3];

            for &nv in &neighbor_verts {
                avg[0] += pts[nv][0];
                avg[1] += pts[nv][1];
                avg[2] += pts[nv][2];
            }

            let inv_n = 1.0 / (neighbor_verts.len() as f64);
            let target = [avg[0] * inv_n, avg[1] * inv_n, avg[2] * inv_n];
            let orig = pts[vid];

            let mut best_pos = orig;
            let mut best_worst = worst_before;

            for alpha in [0.5_f64, 0.25, 0.125] {
                let cand = [
                    orig[0] + alpha * (target[0] - orig[0]),
                    orig[1] + alpha * (target[1] - orig[1]),
                    orig[2] + alpha * (target[2] - orig[2]),
                ];
                pts[vid] = cand;

                let mut cand_worst = 180.0_f64;
                let mut ok = true;

                for &tid in &vert_tets[vid] {
                    let tv = tets[tid].0;

                    if orient3d_exact(pts[tv[0]], pts[tv[1]], pts[tv[2]], pts[tv[3]]) <= 0.0 {
                        ok = false;
                        break;
                    }

                    let Some(q) =
                        compute_tet_quality(pts[tv[0]], pts[tv[1]], pts[tv[2]], pts[tv[3]])
                    else {
                        ok = false;
                        break;
                    };

                    cand_worst = Float::min(cand_worst, q.min_dihedral_deg);
                }

                if ok && cand_worst > best_worst + 1e-4 {
                    best_worst = cand_worst;
                    best_pos = cand;
                }
            }

            pts[vid] = best_pos;

            if best_pos != orig {
                pass_ops += 1;
            }
        }

        total_ops += pass_ops;

        if pass_ops == 0 {
            break;
        }
    }

    let vertices: Vec<Point3<F>> = pts.into_iter().map(point_from_si).collect();
    let cells: Vec<Cell> = tets
        .into_iter()
        .filter(|&(_, _, alive)| alive)
        .map(|(v, region, _)| Cell::tetrahedron(v, region))
        .collect();
    let boundary_faces = Vec::from(mesh.boundary_faces());

    let optimized = Mesh::new(vertices, cells, boundary_faces)?;

    Ok((optimized, total_ops))
}

// ---------------------------------------------------------------------------
// Multi-layer 2.5D PDK mask stack -> conforming 3D tetrahedral mesher
// ---------------------------------------------------------------------------

/// Specification of a single vertical layer in a multi-layer PDK mask stack containing arbitrary
/// polygonal mask features (such as chamfered spiral inductors, octagonal/circular TSVs, landing
/// pads, vias, and dielectric/substrate regions).
#[derive(Clone, Debug, PartialEq)]
pub struct PdkStackLayer3D {
    /// Bottom elevation `z_bottom` of this layer.
    pub z_bottom: Length,
    /// Strictly positive vertical thickness of this layer.
    pub thickness: Length,
    /// Number of vertical Z-slab subdivisions (`>= 1`).
    pub z_subdivisions: usize,
    /// Background material [`RegionId`] outside all mask polygons in this layer.
    pub background_region: RegionId,
    /// Ordered list of `(polygon, region)` mask features inside this layer. Later entries take
    /// precedence over earlier entries wherever two features overlap.
    pub features: Vec<(Polygon2D, RegionId)>,
}

impl PdkStackLayer3D {
    /// Create a PDK layer with 1 vertical Z-subdivision and no features yet.
    #[inline]
    pub const fn new(z_bottom: Length, thickness: Length, background_region: RegionId) -> Self {
        Self {
            z_bottom,
            thickness,
            z_subdivisions: 1,
            background_region,
            features: Vec::new(),
        }
    }

    /// Set the number of vertical Z-slab subdivisions (`>= 1`).
    #[inline]
    pub const fn with_z_subdivisions(mut self, z_subdivisions: usize) -> Self {
        self.z_subdivisions = z_subdivisions;
        self
    }

    /// Append a polygonal mask feature with its assigned [`RegionId`].
    pub fn with_feature(mut self, polygon: Polygon2D, region: RegionId) -> Self {
        self.features.push((polygon, region));
        self
    }
}

/// Generate a globally conforming, watertight, positively oriented 3D tetrahedral [`Mesh`] for a
/// multi-layer PDK mask stack (such as multi-turn spiral inductors with underpass + vias, or
/// cylindrical/octagonal TSV arrays with landing pads in a silicon substrate).
///
/// Builds a single planar 2D Constrained Delaunay Triangulation ([`triangulate_cdt_2d`]) over the
/// overlay of `substrate_outline` and every feature polygon across all layers (automatically
/// resolving crossing polygon edges between overlapping layers), extrudes conformally across all
/// Z-slabs via Dompierre's global-vertex-index 3-tetrahedron prism rule, assigns per-layer
/// material [`RegionId`]s, and runs optional volume-preserving sliver exudation
/// ([`exude_slivers_3d`]).
///
/// # Errors
///
/// Returns:
/// - [`MeshError::EmptyMesh`] if `layers` is empty,
/// - [`MeshError::NonFiniteCoordinate`] if any Z-elevation or thickness is non-finite,
/// - [`MeshError::NonPositiveSpacing`] if any layer thickness is `<= 0`,
/// - [`MeshError::InvalidGridDimensions`] if any `z_subdivisions == 0`, if adjacent layers have
///   Z gaps or overlaps, or if sliver exudation options are invalid,
/// - any error from [`triangulate_cdt_2d`] or [`Mesh::new`].
pub fn mesh_pdk_layer_stack_3d<F>(
    substrate_outline: &Polygon2D,
    layers: &[PdkStackLayer3D],
    cdt_options: &Cdt2dOptions,
    sliver_min_dihedral_deg: f64,
    sliver_exudation_passes: usize,
) -> Result<TetGenResult<F>, MeshError> {
    if layers.is_empty() {
        return Err(MeshError::EmptyMesh);
    }

    // 1. Validate Z-stack contiguity and build vertical Z-level coordinates.
    let mut z_levels: Vec<f64> = Vec::new();
    let mut slab_to_layer: Vec<usize> = Vec::new();
    let mut total_thickness = 0.0_f64;

    for (idx, layer) in layers.iter().enumerate() {
        let zb = layer.z_bottom.into_si();
        let h = layer.thickness.into_si();

        if !zb.is_finite() || !h.is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        if h <= 0.0 {
            return Err(MeshError::NonPositiveSpacing);
        }

        if layer.z_subdivisions == 0 {
            return Err(MeshError::InvalidGridDimensions);
        }

        total_thickness += h;

        if idx == 0 {
            z_levels.push(zb);
        } else {
            let prev_top = *z_levels.last().unwrap();
            let scale = Float::max(total_thickness, 1.0);

            if Magnitude::abs(zb - prev_top) > GEOM_REL_TOL * scale {
                return Err(MeshError::InvalidGridDimensions);
            }
        }

        let nz = layer.z_subdivisions;

        for s in 1..=nz {
            let z = if s == nz {
                zb + h
            } else {
                zb + h * (s as f64) / (nz as f64)
            };
            z_levels.push(z);
            slab_to_layer.push(idx);
        }
    }

    // 2. Build planar overlay 2D CDT with all mask feature outlines constrained.
    let mut domain = Cdt2dDomain::new(substrate_outline.clone());

    for layer in layers {
        for (poly, _) in &layer.features {
            domain = domain.with_constrained_polygon(poly);
        }
    }

    let cdt = triangulate_cdt_2d::<F>(&domain, cdt_options)?;
    let n_xy = cdt.mesh.vertex_count();
    let xy_pts: Vec<[f64; 2]> = cdt
        .mesh
        .vertices()
        .iter()
        .map(|&p| {
            let c = point_si(p);
            [c[0], c[1]]
        })
        .collect();

    let mut tris_2d: Vec<[usize; 3]> = Vec::with_capacity(cdt.mesh.cell_count());

    for cell in cdt.mesh.cells() {
        if let CellVertices::Triangle(tri) = cell.vertices {
            tris_2d.push(tri);
        }
    }

    // Pre-extract raw SI vertex loops for fast centroid-in-polygon material classification.
    let layer_feature_loops: Vec<Vec<(Vec<[f64; 2]>, RegionId)>> = layers
        .iter()
        .map(|layer| {
            layer
                .features
                .iter()
                .map(|(poly, region)| {
                    let pts = poly
                        .vertices()
                        .iter()
                        .map(|&[x, y]| [x.into_si(), y.into_si()])
                        .collect();
                    (pts, *region)
                })
                .collect()
        })
        .collect();

    // Classify each 2D triangle per Z-layer once.
    let mut tri_regions: Vec<Vec<RegionId>> = Vec::with_capacity(layers.len());

    for (layer_idx, layer) in layers.iter().enumerate() {
        let mut regs = Vec::with_capacity(tris_2d.len());

        for &[a, b, c] in &tris_2d {
            let cx = (xy_pts[a][0] + xy_pts[b][0] + xy_pts[c][0]) / 3.0;
            let cy = (xy_pts[a][1] + xy_pts[b][1] + xy_pts[c][1]) / 3.0;
            let mut assigned = layer.background_region;

            for (poly_pts, reg) in &layer_feature_loops[layer_idx] {
                if point_in_polygon_2d([cx, cy], poly_pts) {
                    assigned = *reg;
                }
            }

            regs.push(assigned);
        }

        tri_regions.push(regs);
    }

    // 3. Extrude vertices and Dompierre 3-tet prisms across all Z-slabs.
    let n_z_levels = z_levels.len();
    let n_slabs = slab_to_layer.len();
    let mut vertices = Vec::with_capacity(n_xy * n_z_levels);

    for &z in &z_levels {
        for &[x, y] in &xy_pts {
            vertices.push(point_from_si([x, y, z]));
        }
    }

    let mut cells = Vec::with_capacity(n_slabs * tris_2d.len() * 3);

    for (slab_idx, &layer_idx) in slab_to_layer.iter().enumerate() {
        for (tri_idx, &tri) in tris_2d.iter().enumerate() {
            let region = tri_regions[layer_idx][tri_idx];

            for tet in dompierre_prism_tets(slab_idx, tri, n_xy) {
                cells.push(Cell::tetrahedron(tet, region));
            }
        }
    }

    // 4. Emit exact matching outward boundary faces on bottom, top, and outer perimeter walls.
    let mut boundary_faces = Vec::new();
    let top_offset = (n_z_levels - 1) * n_xy;

    for &[a, b, c] in &tris_2d {
        boundary_faces.push(BoundaryFace::triangle([a, c, b], BoundaryTag(0)));
        boundary_faces.push(BoundaryFace::triangle(
            [top_offset + a, top_offset + b, top_offset + c],
            BoundaryTag(1),
        ));
    }

    // Extract directed outer perimeter edges from the 2D triangulation (edges belonging to exactly
    // 1 triangle inherit CCW perimeter direction `[u, v]` with interior on the left).
    let mut edge_owner: BTreeMap<[usize; 2], (usize, [usize; 2])> = BTreeMap::new();

    for &[a, b, c] in &tris_2d {
        for [u, v] in [[a, b], [b, c], [c, a]] {
            let key = canonical_edge(u, v);

            edge_owner
                .entry(key)
                .and_modify(|e| e.0 += 1)
                .or_insert((1, [u, v]));
        }
    }

    for (_, (count, [u, v])) in edge_owner {
        if count != 1 {
            continue;
        }

        for k in 0..n_slabs {
            let base0 = k * n_xy;
            let base1 = (k + 1) * n_xy;
            let u0 = base0 + u;
            let v0 = base0 + v;
            let u1 = base1 + u;
            let v1 = base1 + v;

            // Match Dompierre's exact global-vertex-index diagonal `min(u, v)_0 -> max(u, v)_1`.
            if u < v {
                boundary_faces.push(BoundaryFace::triangle([u0, v0, v1], BoundaryTag(2)));
                boundary_faces.push(BoundaryFace::triangle([u0, v1, u1], BoundaryTag(2)));
            } else {
                boundary_faces.push(BoundaryFace::triangle([u0, v0, u1], BoundaryTag(2)));
                boundary_faces.push(BoundaryFace::triangle([v0, v1, u1], BoundaryTag(2)));
            }
        }
    }

    let raw_mesh = Mesh::new(vertices, cells, boundary_faces)?;

    let (mesh, slivers_removed) = if sliver_exudation_passes > 0 && sliver_min_dihedral_deg > 0.0 {
        exude_slivers_3d(&raw_mesh, sliver_min_dihedral_deg, sliver_exudation_passes)?
    } else {
        (raw_mesh, 0)
    };

    let quality = tet_quality_report(&mesh)?;
    let boundary_report = check_watertight_surface(&mesh)?;

    Ok(TetGenResult {
        mesh,
        quality,
        boundary_report,
        slivers_removed,
    })
}
