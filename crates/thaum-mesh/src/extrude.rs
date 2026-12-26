//! 2.5D-to-3D layer-stack mesh extrusion and watertightness auditing.
//!
//! This module extrudes validated 2D polygonal mask features ([`Polygon2D`]) and multi-layer
//! rectilinear PDK layer stacks ([`StackLayerSpec`], [`RectMaskBox`]) into watertight, conforming,
//! positively oriented 3D tetrahedral [`Mesh`]es carrying material [`RegionId`]s and outward
//! [`BoundaryTag`]s.
//!
//! - Single-polygon extrusion ([`extrude_polygon_to_tetrahedra`]) combines pure safe ear-clipping
//!   triangulation ([`triangulate_polygon_2d`]) with Dompierre's global-vertex-index prism-to-3-tet
//!   splitting rule so every shared vertical quad diagonal matches conformally across adjacent
//!   triangles.
//! - Multi-layer PDK stack extrusion ([`extrude_rectilinear_stack`]) constructs a globally
//!   conforming tensor-product tetrahedral mesh across stacked dielectric, metal, and via layers
//!   using the Kuhn / Freudenthal 6-tetrahedron decomposition with zero hanging nodes.
//! - Surface topology verification ([`check_watertight_surface`]) extracts the outward boundary
//!   2-manifold of any tetrahedral [`Mesh`], cancels opposite interior faces, checks edge
//!   manifoldness and winding consistency, and computes the exact Euler characteristic
//!   `χ = V - E + F`.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec;
use alloc::vec::Vec;

use thaum::f64::{Area, Length};
use thaum::{Coordinate, Float, Magnitude};
use thaum_geometry::Point3;

use crate::mesh::{
    BoundaryFace, BoundaryTag, Cell, CellVertices, DEGENERACY_REL_TOL, Mesh, MeshError, RegionId,
    hex_kuhn_tets, point_from_si, point_si, tet_signed_volume_si,
};

/// Relative tolerance for stripping consecutive duplicate polygon vertices.
const DUPLICATE_VERTEX_REL_TOL: f64 = 1e-14;

/// Scale-invariant relative area threshold for validating non-degenerate 2D polygons and ears.
const AREA_REL_TOL: f64 = 1e-14;

/// Scale-invariant geometric tolerance for simplicity checks, breakpoint merging, and Z-contiguity.
const GEOM_REL_TOL: f64 = 1e-12;

#[inline]
fn sub2(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

#[inline]
fn dot2(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

#[inline]
fn cross2(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

#[inline]
fn norm2(v: [f64; 2]) -> f64 {
    Float::hypot(v[0], v[1])
}

#[inline]
fn orient2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    cross2(sub2(b, a), sub2(c, a))
}

fn bbox2(pts: &[[f64; 2]]) -> ([f64; 2], [f64; 2]) {
    let mut min_c = pts[0];
    let mut max_c = pts[0];

    for &[x, y] in &pts[1..] {
        min_c[0] = Float::min(min_c[0], x);
        min_c[1] = Float::min(min_c[1], y);
        max_c[0] = Float::max(max_c[0], x);
        max_c[1] = Float::max(max_c[1], y);
    }

    (min_c, max_c)
}

fn signed_twice_area(pts: &[[f64; 2]]) -> f64 {
    let n = pts.len();
    let mut sum = 0.0_f64;

    for i in 0..n {
        let [x0, y0] = pts[i];
        let [x1, y1] = pts[(i + 1) % n];
        sum += x0 * y1 - x1 * y0;
    }

    sum
}

#[inline]
fn point_in_segment_bbox(p: [f64; 2], a: [f64; 2], b: [f64; 2], tol: f64) -> bool {
    let min_x = Float::min(a[0], b[0]) - tol;
    let max_x = Float::max(a[0], b[0]) + tol;
    let min_y = Float::min(a[1], b[1]) - tol;
    let max_y = Float::max(a[1], b[1]) + tol;

    p[0] >= min_x && p[0] <= max_x && p[1] >= min_y && p[1] <= max_y
}

#[inline]
fn orient_sign(orient: f64, seg_len: f64, dist_tol: f64) -> i8 {
    let thresh = dist_tol * seg_len;

    if orient > thresh {
        1
    } else if orient < -thresh {
        -1
    } else {
        0
    }
}

fn segments_intersect_closed(
    a: [f64; 2],
    b: [f64; 2],
    c: [f64; 2],
    d: [f64; 2],
    dist_tol: f64,
) -> bool {
    let ab_min_x = Float::min(a[0], b[0]);
    let ab_max_x = Float::max(a[0], b[0]);
    let cd_min_x = Float::min(c[0], d[0]);
    let cd_max_x = Float::max(c[0], d[0]);

    if ab_max_x + dist_tol < cd_min_x || cd_max_x + dist_tol < ab_min_x {
        return false;
    }

    let ab_min_y = Float::min(a[1], b[1]);
    let ab_max_y = Float::max(a[1], b[1]);
    let cd_min_y = Float::min(c[1], d[1]);
    let cd_max_y = Float::max(c[1], d[1]);

    if ab_max_y + dist_tol < cd_min_y || cd_max_y + dist_tol < ab_min_y {
        return false;
    }

    let len_ab = norm2(sub2(b, a));
    let len_cd = norm2(sub2(d, c));

    let s1 = orient_sign(orient2d(a, b, c), len_ab, dist_tol);
    let s2 = orient_sign(orient2d(a, b, d), len_ab, dist_tol);
    let s3 = orient_sign(orient2d(c, d, a), len_cd, dist_tol);
    let s4 = orient_sign(orient2d(c, d, b), len_cd, dist_tol);

    if s1 * s2 < 0 && s3 * s4 < 0 {
        return true;
    }

    (s1 == 0 && point_in_segment_bbox(c, a, b, dist_tol))
        || (s2 == 0 && point_in_segment_bbox(d, a, b, dist_tol))
        || (s3 == 0 && point_in_segment_bbox(a, c, d, dist_tol))
        || (s4 == 0 && point_in_segment_bbox(b, c, d, dist_tol))
}

fn is_simple_polygon(pts: &[[f64; 2]], span: f64) -> bool {
    let n = pts.len();
    let dup_tol = DUPLICATE_VERTEX_REL_TOL * span;
    let dist_tol = GEOM_REL_TOL * span;

    // Reject non-consecutive duplicate / pinched vertices.
    for i in 0..n {
        for j in (i + 1)..n {
            if norm2(sub2(pts[j], pts[i])) <= dup_tol {
                return false;
            }
        }
    }

    // Reject 180-degree foldbacks (zero interior angle spikes) along adjacent edges.
    for i in 0..n {
        let prev = pts[(i + n - 1) % n];
        let curr = pts[i];
        let next = pts[(i + 1) % n];

        let e_in = sub2(curr, prev);
        let e_out = sub2(next, curr);
        let scale = norm2(e_in) * norm2(e_out);

        if scale <= 0.0 {
            return false;
        }

        let c = cross2(e_in, e_out);
        let d = dot2(e_in, e_out);

        if Magnitude::abs(c) <= GEOM_REL_TOL * scale && d < 0.0 {
            return false;
        }
    }

    // Reject any crossing, touching, or overlapping non-adjacent edges.
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];

        for j in (i + 2)..n {
            if i == 0 && j == n - 1 {
                continue;
            }

            let c = pts[j];
            let d = pts[(j + 1) % n];

            if segments_intersect_closed(a, b, c, d, dist_tol) {
                return false;
            }
        }
    }

    true
}

/// Validated, simple, counter-clockwise 2D mask polygon with SI [`Length`] vertex coordinates.
///
/// Construction guarantees at least three distinct finite vertices, strictly positive enclosed
/// area, canonical counter-clockwise (CCW) winding, and no self-intersections or edge foldbacks.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Polygon2D {
    vertices: Vec<[Length; 2]>,
}

impl Polygon2D {
    /// Construct and validate a simple 2D polygon from ordered perimeter vertices.
    ///
    /// Consecutive duplicate vertices (including a repeated closing vertex) are stripped, and
    /// clockwise vertex loops are automatically reversed into canonical counter-clockwise order.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`MeshError::NonFiniteCoordinate`] if any vertex coordinate is `NaN` or infinite,
    /// - [`MeshError::DegenerateCell`] if fewer than three unique vertices remain, if the polygon
    ///   is collinear or has zero enclosed area, or if the polygon is self-intersecting or
    ///   self-touching.
    pub fn new(vertices: Vec<[Length; 2]>) -> Result<Self, MeshError> {
        if vertices
            .iter()
            .any(|&[x, y]| !x.into_si().is_finite() || !y.into_si().is_finite())
        {
            return Err(MeshError::NonFiniteCoordinate);
        }

        if vertices.len() < 3 {
            return Err(MeshError::DegenerateCell { cell_index: 0 });
        }

        let raw: Vec<[f64; 2]> = vertices
            .iter()
            .map(|&[x, y]| [x.into_si(), y.into_si()])
            .collect();

        let (min_c, max_c) = bbox2(&raw);
        let span = Float::max(max_c[0] - min_c[0], max_c[1] - min_c[1]);

        if !span.is_finite() || span <= 0.0 {
            return Err(MeshError::DegenerateCell { cell_index: 0 });
        }

        let dup_tol = DUPLICATE_VERTEX_REL_TOL * span;
        let mut cleaned_si: Vec<[f64; 2]> = Vec::with_capacity(raw.len());
        let mut cleaned_len: Vec<[Length; 2]> = Vec::with_capacity(vertices.len());

        for (si, len_pt) in raw.into_iter().zip(vertices) {
            let duplicate = cleaned_si
                .last()
                .is_some_and(|&prev| norm2(sub2(si, prev)) <= dup_tol);

            if !duplicate {
                cleaned_si.push(si);
                cleaned_len.push(len_pt);
            }
        }

        while cleaned_si.len() > 1
            && cleaned_si
                .last()
                .is_some_and(|&last| norm2(sub2(last, cleaned_si[0])) <= dup_tol)
        {
            cleaned_si.pop();
            cleaned_len.pop();
        }

        if cleaned_si.len() < 3 {
            return Err(MeshError::DegenerateCell { cell_index: 0 });
        }

        let origin = cleaned_si[0];
        let mut shifted: Vec<[f64; 2]> = cleaned_si.iter().map(|&p| sub2(p, origin)).collect();

        let twice_area = signed_twice_area(&shifted);

        if !twice_area.is_finite() || Magnitude::abs(twice_area) <= AREA_REL_TOL * span * span {
            return Err(MeshError::DegenerateCell { cell_index: 0 });
        }

        if twice_area < 0.0 {
            cleaned_len.reverse();
            shifted.reverse();
        }

        if !is_simple_polygon(&shifted, span) {
            return Err(MeshError::DegenerateCell { cell_index: 0 });
        }

        Ok(Self {
            vertices: cleaned_len,
        })
    }

    /// Construct an axis-aligned counter-clockwise rectangular [`Polygon2D`].
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::NonFiniteCoordinate`] if any bound is non-finite,
    /// [`MeshError::NonPositiveSpacing`] if `x_max <= x_min` or `y_max <= y_min`, or
    /// [`MeshError::DegenerateCell`] if the resulting rectangle underflows to zero area.
    pub fn rectangle(
        x_min: Length,
        y_min: Length,
        x_max: Length,
        y_max: Length,
    ) -> Result<Self, MeshError> {
        let x0 = x_min.into_si();
        let y0 = y_min.into_si();
        let x1 = x_max.into_si();
        let y1 = y_max.into_si();

        if !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        if x1 <= x0 || y1 <= y0 {
            return Err(MeshError::NonPositiveSpacing);
        }

        Self::new(vec![
            [x_min, y_min],
            [x_max, y_min],
            [x_max, y_max],
            [x_min, y_max],
        ])
    }

    /// Construct a validated [`Polygon2D`] from exact integer mask database-unit (DBU)
    /// coordinates scaled by a strictly positive physical `dbu_unit` (for example `1.0 * nanometer`).
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::NonPositiveSpacing`] if `dbu_unit` is not finite and strictly
    /// positive, or any error returned by [`Polygon2D::new`].
    pub fn from_i64_dbu(coords: &[[i64; 2]], dbu_unit: Length) -> Result<Self, MeshError> {
        let dbu = dbu_unit.into_si();

        if !dbu.is_finite() || dbu <= 0.0 {
            return Err(MeshError::NonPositiveSpacing);
        }

        let mut vertices = Vec::with_capacity(coords.len());

        for &[ix, iy] in coords {
            let x = (ix as f64) * dbu;
            let y = (iy as f64) * dbu;

            if !x.is_finite() || !y.is_finite() {
                return Err(MeshError::NonFiniteCoordinate);
            }

            vertices.push([Length::from_si(x), Length::from_si(y)]);
        }

        Self::new(vertices)
    }

    /// Construct a validated [`Polygon2D`] directly from [`thaum::DbuCoord`] vertices sharing a
    /// common [`thaum::dbu::DbuScale`].
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::DegenerateCell`] if `coords` has fewer than 3 vertices or contains
    /// mixed DBU scales, or any error returned by [`Polygon2D::new`].
    pub fn from_dbu_coords(coords: &[thaum::DbuCoord]) -> Result<Self, MeshError> {
        let Some(first) = coords.first() else {
            return Err(MeshError::DegenerateCell { cell_index: 0 });
        };

        let scale = first.scale();

        if coords.iter().any(|c| c.scale() != scale) {
            return Err(MeshError::DegenerateCell { cell_index: 0 });
        }

        let mut vertices = Vec::with_capacity(coords.len());

        for &coord in coords {
            let (x, y) = coord.to_lengths();

            vertices.push([x, y]);
        }

        Self::new(vertices)
    }

    /// Borrow the validated counter-clockwise vertices of this polygon.
    #[inline]
    pub fn vertices(&self) -> &[[Length; 2]] {
        &self.vertices
    }

    /// Number of vertices in this polygon (always at least 3).
    #[inline]
    pub fn len(&self) -> usize {
        self.vertices.len()
    }

    /// Always `false`, as every validated polygon has at least three vertices.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.vertices.is_empty()
    }

    /// Exact positive physical area enclosed by this polygon.
    pub fn area(&self) -> Area {
        let origin = [self.vertices[0][0].into_si(), self.vertices[0][1].into_si()];
        let shifted: Vec<[f64; 2]> = self
            .vertices
            .iter()
            .map(|&[x, y]| [x.into_si() - origin[0], y.into_si() - origin[1]])
            .collect();

        Area::from_si(0.5 * Magnitude::abs(signed_twice_area(&shifted)))
    }

    /// Axis-aligned 2D bounding box `([x_min, y_min], [x_max, y_max])` of this polygon.
    pub fn bounding_box(&self) -> ([Length; 2], [Length; 2]) {
        let first = [self.vertices[0][0].into_si(), self.vertices[0][1].into_si()];
        let mut min_c = first;
        let mut max_c = first;

        for &[x, y] in &self.vertices[1..] {
            let xs = x.into_si();
            let ys = y.into_si();

            min_c[0] = Float::min(min_c[0], xs);
            min_c[1] = Float::min(min_c[1], ys);
            max_c[0] = Float::max(max_c[0], xs);
            max_c[1] = Float::max(max_c[1], ys);
        }

        (
            [Length::from_si(min_c[0]), Length::from_si(min_c[1])],
            [Length::from_si(max_c[0]), Length::from_si(max_c[1])],
        )
    }
}

fn point_in_or_on_triangle(
    p: [f64; 2],
    a: [f64; 2],
    b: [f64; 2],
    c: [f64; 2],
    dist_tol: f64,
) -> bool {
    let min_x = Float::min(Float::min(a[0], b[0]), c[0]) - dist_tol;
    let max_x = Float::max(Float::max(a[0], b[0]), c[0]) + dist_tol;

    if p[0] < min_x || p[0] > max_x {
        return false;
    }

    let min_y = Float::min(Float::min(a[1], b[1]), c[1]) - dist_tol;
    let max_y = Float::max(Float::max(a[1], b[1]), c[1]) + dist_tol;

    if p[1] < min_y || p[1] > max_y {
        return false;
    }

    let ab = sub2(b, a);
    let bc = sub2(c, b);
    let ca = sub2(a, c);

    let c1 = cross2(ab, sub2(p, a));
    let c2 = cross2(bc, sub2(p, b));
    let c3 = cross2(ca, sub2(p, c));

    let t1 = dist_tol * norm2(ab);
    let t2 = dist_tol * norm2(bc);
    let t3 = dist_tol * norm2(ca);

    c1 >= -t1 && c2 >= -t2 && c3 >= -t3
}

fn find_best_ear(
    pts: &[[f64; 2]],
    remaining: &[usize],
    area_rel_tol: f64,
    dist_tol: f64,
) -> Option<(usize, [usize; 3])> {
    let m = remaining.len();
    let mut best: Option<(f64, usize, [usize; 3])> = None;

    for pos in 0..m {
        let prev = remaining[(pos + m - 1) % m];
        let curr = remaining[pos];
        let next = remaining[(pos + 1) % m];

        let a = pts[prev];
        let b = pts[curr];
        let c = pts[next];

        let ab = sub2(b, a);
        let ac = sub2(c, a);
        let area2 = cross2(ab, ac);
        let len_ab = norm2(ab);
        let len_ac = norm2(ac);

        if !area2.is_finite() || area2 <= area_rel_tol * len_ab * len_ac {
            continue;
        }

        let mut contains_other = false;

        for &other in remaining {
            if other == prev || other == curr || other == next {
                continue;
            }

            if point_in_or_on_triangle(pts[other], a, b, c, dist_tol) {
                contains_other = true;
                break;
            }
        }

        if contains_other {
            continue;
        }

        let bc = sub2(c, b);
        let perimeter_sq = dot2(ab, ab) + dot2(bc, bc) + dot2(ac, ac);
        let quality = if perimeter_sq > 0.0 {
            area2 / perimeter_sq
        } else {
            0.0
        };

        let is_better = match best {
            None => true,
            Some((best_q, _, _)) => quality > best_q,
        };

        if is_better {
            best = Some((quality, pos, [prev, curr, next]));
        }
    }

    best.map(|(_, pos, tri)| (pos, tri))
}

/// Triangulate any simple counter-clockwise [`Polygon2D`] into `n - 2` positively oriented
/// triangles `[v0, v1, v2]` indexing the polygon's original vertices via pure safe ear clipping.
///
/// Works on both convex and concave polygons (L-shapes, U-turns, octagonal spiral arms, and
/// arbitrary simple mask contours) without inserting Steiner points.
///
/// # Errors
///
/// Returns [`MeshError::DegenerateCell`] if ear clipping encounters a numerically singular or
/// non-simple contour that cannot be decomposed into positively oriented triangles.
pub fn triangulate_polygon_2d(polygon: &Polygon2D) -> Result<Vec<[usize; 3]>, MeshError> {
    let n = polygon.len();

    if n < 3 {
        return Err(MeshError::DegenerateCell { cell_index: 0 });
    }

    let verts = polygon.vertices();
    let origin = [verts[0][0].into_si(), verts[0][1].into_si()];
    let pts: Vec<[f64; 2]> = verts
        .iter()
        .map(|&[x, y]| [x.into_si() - origin[0], y.into_si() - origin[1]])
        .collect();

    let (min_c, max_c) = bbox2(&pts);
    let span = Float::max(max_c[0] - min_c[0], max_c[1] - min_c[1]);

    if !span.is_finite() || span <= 0.0 {
        return Err(MeshError::DegenerateCell { cell_index: 0 });
    }

    let strict_dist_tol = GEOM_REL_TOL * span;
    let mut remaining: Vec<usize> = (0..n).collect();
    let mut triangles: Vec<[usize; 3]> = Vec::with_capacity(n - 2);

    while remaining.len() > 3 {
        let ear = find_best_ear(&pts, &remaining, AREA_REL_TOL, strict_dist_tol)
            .or_else(|| find_best_ear(&pts, &remaining, DEGENERACY_REL_TOL, 0.0))
            .ok_or(MeshError::DegenerateCell { cell_index: 0 })?;

        let (remove_pos, tri) = ear;
        triangles.push(tri);
        remaining.remove(remove_pos);
    }

    let final_tri = [remaining[0], remaining[1], remaining[2]];
    let a = pts[final_tri[0]];
    let b = pts[final_tri[1]];
    let c = pts[final_tri[2]];
    let ab = sub2(b, a);
    let ac = sub2(c, a);
    let area2 = cross2(ab, ac);

    if !area2.is_finite() || area2 <= DEGENERACY_REL_TOL * norm2(ab) * norm2(ac) {
        return Err(MeshError::DegenerateCell { cell_index: 0 });
    }

    triangles.push(final_tri);

    Ok(triangles)
}

/// Parameters controlling single-polygon 2.5D-to-3D tetrahedral extrusion along `+z`.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LayerExtrusionSpec {
    /// Bottom elevation `z_bottom` of the extruded layer.
    pub z_bottom: Length,
    /// Strictly positive extrusion thickness along `+z`.
    pub thickness: Length,
    /// Number of vertical Z-slab subdivisions (`>= 1`).
    pub z_subdivisions: usize,
    /// Material or subdomain [`RegionId`] assigned to all extruded tetrahedra.
    pub region: RegionId,
    /// [`BoundaryTag`] attached to outward faces on the bottom (`z = z_bottom`) surface.
    pub bottom_tag: BoundaryTag,
    /// [`BoundaryTag`] attached to outward faces on the top (`z = z_bottom + thickness`) surface.
    pub top_tag: BoundaryTag,
    /// [`BoundaryTag`] attached to outward faces on the vertical perimeter walls.
    pub side_tag: BoundaryTag,
}

impl LayerExtrusionSpec {
    /// Create an extrusion specification with 1 vertical subdivision and default boundary tags
    /// (`BoundaryTag(0)` bottom, `BoundaryTag(1)` top, `BoundaryTag(2)` side).
    #[inline]
    pub const fn new(z_bottom: Length, thickness: Length, region: RegionId) -> Self {
        Self {
            z_bottom,
            thickness,
            z_subdivisions: 1,
            region,
            bottom_tag: BoundaryTag(0),
            top_tag: BoundaryTag(1),
            side_tag: BoundaryTag(2),
        }
    }

    /// Set the number of vertical Z-slab subdivisions (`>= 1`).
    #[inline]
    pub const fn with_z_subdivisions(mut self, z_subdivisions: usize) -> Self {
        self.z_subdivisions = z_subdivisions;
        self
    }

    /// Override the bottom, top, and perimeter side [`BoundaryTag`] values.
    #[inline]
    pub const fn with_boundary_tags(
        mut self,
        bottom_tag: BoundaryTag,
        top_tag: BoundaryTag,
        side_tag: BoundaryTag,
    ) -> Self {
        self.bottom_tag = bottom_tag;
        self.top_tag = top_tag;
        self.side_tag = side_tag;
        self
    }
}

/// Dompierre global-vertex-index conforming 3-tetrahedron decomposition of a vertical triangular
/// prism extruded from CCW 2D triangle `tri` between Z-levels `k` and `k + 1`.
///
/// Every shared vertical quad diagonal connects the lower-index 2D vertex on the bottom slab to
/// the higher-index 2D vertex on the top slab (`min(u, v)_0 -> max(u, v)_1`), guaranteeing
/// conforming face diagonals across every adjacent prism and strictly positive signed volume on
/// all three tetrahedra.
#[inline]
pub(crate) fn dompierre_prism_tets(k: usize, tri: [usize; 3], n_poly: usize) -> [[usize; 4]; 3] {
    let [v0, v1, v2] = tri;

    let (a, b, c) = if v0 < v1 && v0 < v2 {
        (v0, v1, v2)
    } else if v1 < v0 && v1 < v2 {
        (v1, v2, v0)
    } else {
        (v2, v0, v1)
    };

    let base0 = k * n_poly;
    let base1 = (k + 1) * n_poly;

    let a0 = base0 + a;
    let b0 = base0 + b;
    let c0 = base0 + c;

    let a1 = base1 + a;
    let b1 = base1 + b;
    let c1 = base1 + c;

    if b < c {
        [[a0, b0, c0, c1], [a0, b0, c1, b1], [a0, b1, c1, a1]]
    } else {
        [[a0, b0, c0, b1], [a0, c0, c1, b1], [a0, b1, c1, a1]]
    }
}

/// Extrude a simple 2D [`Polygon2D`] along `+z` into a watertight, conforming, positively oriented
/// 3D tetrahedral [`Mesh`] in coordinate frame `F`.
///
/// Uses [`triangulate_polygon_2d`] on the 2D base contour and splits every extruded triangular
/// prism across `spec.z_subdivisions` slabs via Dompierre's global-vertex-index 3-tetrahedron
/// rule, attaching outward-oriented triangular [`BoundaryFace`]s on the bottom, top, and vertical
/// perimeter walls.
///
/// # Errors
///
/// Returns:
/// - [`MeshError::NonFiniteCoordinate`] if `spec.z_bottom` or `spec.z_bottom + spec.thickness` is
///   non-finite,
/// - [`MeshError::NonPositiveSpacing`] if `spec.thickness` is not finite and strictly positive,
/// - [`MeshError::InvalidGridDimensions`] if `spec.z_subdivisions == 0` or mesh counts overflow,
/// - [`MeshError::DegenerateCell`] if triangulation or tetrahedral validation fails.
pub fn extrude_polygon_to_tetrahedra<F>(
    polygon: &Polygon2D,
    spec: &LayerExtrusionSpec,
) -> Result<Mesh<F>, MeshError> {
    let z_bot = spec.z_bottom.into_si();
    let thick = spec.thickness.into_si();

    if !z_bot.is_finite() {
        return Err(MeshError::NonFiniteCoordinate);
    }

    if !thick.is_finite() || thick <= 0.0 {
        return Err(MeshError::NonPositiveSpacing);
    }

    let z_top = z_bot + thick;

    if !z_top.is_finite() {
        return Err(MeshError::NonFiniteCoordinate);
    }

    let nz = spec.z_subdivisions;

    if nz == 0 {
        return Err(MeshError::InvalidGridDimensions);
    }

    let triangles = triangulate_polygon_2d(polygon)?;
    let n = polygon.len();
    let m = triangles.len();

    let n_levels = nz.checked_add(1).ok_or(MeshError::InvalidGridDimensions)?;
    let vertex_count = n_levels
        .checked_mul(n)
        .ok_or(MeshError::InvalidGridDimensions)?;
    let cell_count = m
        .checked_mul(nz)
        .and_then(|c| c.checked_mul(3))
        .ok_or(MeshError::InvalidGridDimensions)?;
    let boundary_count = n
        .checked_mul(nz)
        .and_then(|s| s.checked_mul(2))
        .and_then(|s| s.checked_add(2 * m))
        .ok_or(MeshError::InvalidGridDimensions)?;

    let mut vertices = Vec::with_capacity(vertex_count);
    let poly_verts = polygon.vertices();

    for k in 0..=nz {
        let z = if k == 0 {
            z_bot
        } else if k == nz {
            z_top
        } else {
            z_bot + (k as f64 / nz as f64) * thick
        };

        for &[x, y] in poly_verts {
            vertices.push(point_from_si([x.into_si(), y.into_si(), z]));
        }
    }

    let mut cells = Vec::with_capacity(cell_count);

    for k in 0..nz {
        for &tri in &triangles {
            for tet in dompierre_prism_tets(k, tri, n) {
                cells.push(Cell::tetrahedron(tet, spec.region));
            }
        }
    }

    let mut boundary_faces = Vec::with_capacity(boundary_count);
    let top_base = nz * n;

    // Bottom (-z outward normal) and top (+z outward normal) caps.
    for &[v0, v1, v2] in &triangles {
        boundary_faces.push(BoundaryFace::triangle([v0, v2, v1], spec.bottom_tag));
        boundary_faces.push(BoundaryFace::triangle(
            [top_base + v0, top_base + v1, top_base + v2],
            spec.top_tag,
        ));
    }

    // Vertical perimeter walls following the exact Dompierre min(u, v)_0 -> max(u, v)_1 diagonal.
    for k in 0..nz {
        let base0 = k * n;
        let base1 = (k + 1) * n;

        for u in 0..n {
            let v = (u + 1) % n;

            let u0 = base0 + u;
            let v0 = base0 + v;
            let u1 = base1 + u;
            let v1 = base1 + v;

            if u < v {
                boundary_faces.push(BoundaryFace::triangle([u0, v0, v1], spec.side_tag));
                boundary_faces.push(BoundaryFace::triangle([u0, v1, u1], spec.side_tag));
            } else {
                boundary_faces.push(BoundaryFace::triangle([u0, v0, u1], spec.side_tag));
                boundary_faces.push(BoundaryFace::triangle([v0, v1, u1], spec.side_tag));
            }
        }
    }

    Mesh::new(vertices, cells, boundary_faces)
}

/// Axis-aligned 2D rectangular mask feature tagged with a physical material [`RegionId`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RectMaskBox {
    /// Minimum X coordinate of the mask rectangle.
    pub x_min: Length,
    /// Minimum Y coordinate of the mask rectangle.
    pub y_min: Length,
    /// Maximum X coordinate of the mask rectangle.
    pub x_max: Length,
    /// Maximum Y coordinate of the mask rectangle.
    pub y_max: Length,
    /// Material or subdomain [`RegionId`] assigned inside this rectangle.
    pub region: RegionId,
}

impl RectMaskBox {
    /// Construct and validate a rectangular mask box with `x_max > x_min` and `y_max > y_min`.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::NonFiniteCoordinate`] if any bound is non-finite or
    /// [`MeshError::NonPositiveSpacing`] if `x_max <= x_min` or `y_max <= y_min`.
    pub fn new(
        x_min: Length,
        y_min: Length,
        x_max: Length,
        y_max: Length,
        region: RegionId,
    ) -> Result<Self, MeshError> {
        let x0 = x_min.into_si();
        let y0 = y_min.into_si();
        let x1 = x_max.into_si();
        let y1 = y_max.into_si();

        if !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        if x1 <= x0 || y1 <= y0 {
            return Err(MeshError::NonPositiveSpacing);
        }

        Ok(Self {
            x_min,
            y_min,
            x_max,
            y_max,
            region,
        })
    }

    /// Construct a validated [`RectMaskBox`] from integer database-unit (DBU) coordinates scaled by
    /// a strictly positive physical `dbu_unit`.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::NonPositiveSpacing`] if `dbu_unit` is not finite and strictly positive
    /// or if `x_max <= x_min` or `y_max <= y_min`, or [`MeshError::NonFiniteCoordinate`] if any
    /// scaled coordinate overflows to infinity.
    pub fn from_i64_dbu(
        x_min: i64,
        y_min: i64,
        x_max: i64,
        y_max: i64,
        dbu_unit: Length,
        region: RegionId,
    ) -> Result<Self, MeshError> {
        let dbu = dbu_unit.into_si();

        if !dbu.is_finite() || dbu <= 0.0 || x_max <= x_min || y_max <= y_min {
            return Err(MeshError::NonPositiveSpacing);
        }

        Self::new(
            Length::from_si((x_min as f64) * dbu),
            Length::from_si((y_min as f64) * dbu),
            Length::from_si((x_max as f64) * dbu),
            Length::from_si((y_max as f64) * dbu),
            region,
        )
    }
}

/// Specification of one horizontal layer in a multi-layer rectilinear PDK stack.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StackLayerSpec {
    /// Bottom elevation `z_bottom` of this stack layer.
    pub z_bottom: Length,
    /// Strictly positive vertical thickness of this stack layer along `+z`.
    pub thickness: Length,
    /// Number of vertical Z subdivisions within this layer (`>= 1`).
    pub z_subdivisions: usize,
    /// Background material [`RegionId`] (for example SiO₂ ILD, substrate, or air) outside shapes.
    pub background_region: RegionId,
    /// Rectangular mask shapes placed in this layer; later shapes override earlier ones.
    pub shapes: Vec<RectMaskBox>,
}

impl StackLayerSpec {
    /// Create a stack layer with 1 vertical subdivision and no foreground mask shapes.
    #[inline]
    pub fn new(z_bottom: Length, thickness: Length, background_region: RegionId) -> Self {
        Self {
            z_bottom,
            thickness,
            z_subdivisions: 1,
            background_region,
            shapes: Vec::new(),
        }
    }

    /// Set the number of vertical Z subdivisions within this layer (`>= 1`).
    #[inline]
    pub fn with_z_subdivisions(mut self, z_subdivisions: usize) -> Self {
        self.z_subdivisions = z_subdivisions;
        self
    }

    /// Attach foreground rectangular mask features (later entries override earlier ones).
    #[inline]
    pub fn with_shapes(mut self, shapes: Vec<RectMaskBox>) -> Self {
        self.shapes = shapes;
        self
    }
}

fn dedup_sorted_axis(mut coords: Vec<f64>, min_val: f64, max_val: f64) -> Vec<f64> {
    let tol = GEOM_REL_TOL * (max_val - min_val);
    coords.sort_by(f64::total_cmp);

    let mut unique = Vec::with_capacity(coords.len());
    unique.push(min_val);

    for val in coords {
        if val <= min_val + tol || val >= max_val - tol {
            continue;
        }

        if unique.last().is_some_and(|&last| val - last > tol) {
            unique.push(val);
        }
    }

    unique.push(max_val);

    unique
}

fn nearest_index(axis: &[f64], target: f64) -> usize {
    let idx = axis.partition_point(|&v| v < target);

    if idx == 0 {
        0
    } else if idx >= axis.len() {
        axis.len() - 1
    } else if (axis[idx] - target) < (target - axis[idx - 1]) {
        idx
    } else {
        idx - 1
    }
}

/// Extrude a contiguous multi-layer rectilinear PDK layer stack into a single globally conforming,
/// multi-material 3D tetrahedral [`Mesh`] in coordinate frame `F`.
///
/// Collects all unique sorted X and Y mask breakpoints across all layers (clipped to
/// `domain_x × domain_y` and deduplicated within `1e-12 * span`), partitions each layer vertically
/// into `z_subdivisions`, assigns each rectilinear voxel the [`RegionId`] of the last
/// [`RectMaskBox`] covering its footprint (or `background_region` otherwise), and decomposes every
/// voxel via the conforming 6-tetrahedron Kuhn / Freudenthal rule.
///
/// Outer boundary faces carry the same 6 triangulated outward-oriented tags as
/// [`crate::StructuredGrid3D::into_tetrahedral_mesh`]: `0` (`-x`), `1` (`+x`), `2` (`-y`),
/// `3` (`+y`), `4` (`-z`), and `5` (`+z`).
///
/// # Errors
///
/// Returns:
/// - [`MeshError::EmptyMesh`] if `layers` is empty,
/// - [`MeshError::NonFiniteCoordinate`] if any domain bound, elevation, or mask coordinate is
///   non-finite,
/// - [`MeshError::NonPositiveSpacing`] if `domain_x`, `domain_y`, any layer thickness, or any mask
///   box has non-positive extent,
/// - [`MeshError::InvalidGridDimensions`] if any layer has `z_subdivisions == 0`, if adjacent
///   layers are unsorted, overlapping, or separated by a Z gap beyond `1e-12 * scale`, or if grid
///   counts overflow,
/// - [`MeshError::DegenerateCell`] if tetrahedral mesh validation fails.
pub fn extrude_rectilinear_stack<F>(
    domain_x: (Length, Length),
    domain_y: (Length, Length),
    layers: &[StackLayerSpec],
) -> Result<Mesh<F>, MeshError> {
    let x0 = domain_x.0.into_si();
    let x1 = domain_x.1.into_si();
    let y0 = domain_y.0.into_si();
    let y1 = domain_y.1.into_si();

    if !x0.is_finite() || !x1.is_finite() || !y0.is_finite() || !y1.is_finite() {
        return Err(MeshError::NonFiniteCoordinate);
    }

    if x1 <= x0 || y1 <= y0 {
        return Err(MeshError::NonPositiveSpacing);
    }

    let span_x = x1 - x0;
    let span_y = y1 - y0;

    if !span_x.is_finite() || !span_y.is_finite() {
        return Err(MeshError::NonFiniteCoordinate);
    }

    if layers.is_empty() {
        return Err(MeshError::EmptyMesh);
    }

    for layer in layers {
        let zb = layer.z_bottom.into_si();
        let th = layer.thickness.into_si();

        if !zb.is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        if !th.is_finite() || th <= 0.0 {
            return Err(MeshError::NonPositiveSpacing);
        }

        if !(zb + th).is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        if layer.z_subdivisions == 0 {
            return Err(MeshError::InvalidGridDimensions);
        }

        for shape in &layer.shapes {
            let sx0 = shape.x_min.into_si();
            let sy0 = shape.y_min.into_si();
            let sx1 = shape.x_max.into_si();
            let sy1 = shape.y_max.into_si();

            if !sx0.is_finite() || !sy0.is_finite() || !sx1.is_finite() || !sy1.is_finite() {
                return Err(MeshError::NonFiniteCoordinate);
            }

            if sx1 <= sx0 || sy1 <= sy0 {
                return Err(MeshError::NonPositiveSpacing);
            }
        }
    }

    // Validate sorted, contiguous Z-stack without gaps or overlaps.
    for pair in layers.windows(2) {
        let prev = &pair[0];
        let next = &pair[1];
        let prev_top = prev.z_bottom.into_si() + prev.thickness.into_si();
        let next_bot = next.z_bottom.into_si();
        let scale = Float::max(
            Float::max(Magnitude::abs(prev_top), Magnitude::abs(next_bot)),
            Float::max(prev.thickness.into_si(), next.thickness.into_si()),
        );

        if Magnitude::abs(next_bot - prev_top) > GEOM_REL_TOL * scale {
            return Err(MeshError::InvalidGridDimensions);
        }
    }

    let mut raw_xs = vec![x0, x1];
    let mut raw_ys = vec![y0, y1];

    for layer in layers {
        for shape in &layer.shapes {
            let sx0 = shape.x_min.into_si();
            let sy0 = shape.y_min.into_si();
            let sx1 = shape.x_max.into_si();
            let sy1 = shape.y_max.into_si();

            if sx1 <= x0 || sx0 >= x1 || sy1 <= y0 || sy0 >= y1 {
                continue;
            }

            raw_xs.push(Float::max(sx0, x0));
            raw_xs.push(Float::min(sx1, x1));
            raw_ys.push(Float::max(sy0, y0));
            raw_ys.push(Float::min(sy1, y1));
        }
    }

    let xs = dedup_sorted_axis(raw_xs, x0, x1);
    let ys = dedup_sorted_axis(raw_ys, y0, y1);

    let mut zs = Vec::new();
    let mut z_cell_layer = Vec::new();
    let mut z_prev = layers[0].z_bottom.into_si();
    zs.push(z_prev);

    for (layer_idx, layer) in layers.iter().enumerate() {
        let z_start = z_prev;
        let z_end = layer.z_bottom.into_si() + layer.thickness.into_si();
        let sub = layer.z_subdivisions;

        if !z_end.is_finite() || z_end <= z_start {
            return Err(MeshError::NonPositiveSpacing);
        }

        let dz_span = z_end - z_start;

        for s in 1..=sub {
            let z = if s == sub {
                z_end
            } else {
                z_start + (s as f64 / sub as f64) * dz_span
            };

            if z <= z_prev {
                return Err(MeshError::NonPositiveSpacing);
            }

            zs.push(z);
            z_cell_layer.push(layer_idx);
            z_prev = z;
        }
    }

    let nx = xs.len() - 1;
    let ny = ys.len() - 1;
    let nz = zs.len() - 1;

    let vx = nx.checked_add(1).ok_or(MeshError::InvalidGridDimensions)?;
    let vy = ny.checked_add(1).ok_or(MeshError::InvalidGridDimensions)?;
    let vz = nz.checked_add(1).ok_or(MeshError::InvalidGridDimensions)?;

    let vertex_count = vx
        .checked_mul(vy)
        .and_then(|v| v.checked_mul(vz))
        .ok_or(MeshError::InvalidGridDimensions)?;
    let cell_count = nx
        .checked_mul(ny)
        .and_then(|c| c.checked_mul(nz))
        .and_then(|c| c.checked_mul(6))
        .ok_or(MeshError::InvalidGridDimensions)?;

    let boundary_count = ny
        .checked_mul(nz)
        .and_then(|a| nx.checked_mul(nz).and_then(|b| a.checked_add(b)))
        .and_then(|ab| nx.checked_mul(ny).and_then(|c| ab.checked_add(c)))
        .and_then(|sum| sum.checked_mul(4))
        .ok_or(MeshError::InvalidGridDimensions)?;

    // Precompute 2D material region maps per layer (later shapes override earlier shapes).
    let tol_x = GEOM_REL_TOL * span_x;
    let tol_y = GEOM_REL_TOL * span_y;
    let mut layer_region_maps: Vec<Vec<RegionId>> = Vec::with_capacity(layers.len());

    for layer in layers {
        let mut grid_regions = vec![layer.background_region; nx * ny];

        for shape in &layer.shapes {
            let cx0 = Float::max(shape.x_min.into_si(), x0);
            let cx1 = Float::min(shape.x_max.into_si(), x1);
            let cy0 = Float::max(shape.y_min.into_si(), y0);
            let cy1 = Float::min(shape.y_max.into_si(), y1);

            if cx1 <= cx0 + tol_x || cy1 <= cy0 + tol_y {
                continue;
            }

            let ix0 = nearest_index(&xs, cx0);
            let ix1 = nearest_index(&xs, cx1);
            let iy0 = nearest_index(&ys, cy0);
            let iy1 = nearest_index(&ys, cy1);

            for j in iy0..iy1 {
                let row_start = j * nx;
                grid_regions[(row_start + ix0)..(row_start + ix1)].fill(shape.region);
            }
        }

        layer_region_maps.push(grid_regions);
    }

    let mut vertices = Vec::with_capacity(vertex_count);

    for &z in &zs {
        for &y in &ys {
            for &x in &xs {
                vertices.push(point_from_si([x, y, z]));
            }
        }
    }

    let vertex_index = |i: usize, j: usize, k: usize| (k * vy + j) * vx + i;
    let mut cells = Vec::with_capacity(cell_count);

    for (k, &layer_idx) in z_cell_layer.iter().enumerate() {
        let regions = &layer_region_maps[layer_idx];

        for j in 0..ny {
            for i in 0..nx {
                let region = regions[j * nx + i];
                let corners = [
                    vertex_index(i, j, k),
                    vertex_index(i + 1, j, k),
                    vertex_index(i + 1, j + 1, k),
                    vertex_index(i, j + 1, k),
                    vertex_index(i, j, k + 1),
                    vertex_index(i + 1, j, k + 1),
                    vertex_index(i + 1, j + 1, k + 1),
                    vertex_index(i, j + 1, k + 1),
                ];

                for tet in hex_kuhn_tets(corners) {
                    cells.push(Cell::tetrahedron(tet, region));
                }
            }
        }
    }

    let mut boundary_faces = Vec::with_capacity(boundary_count);

    // Tag 0: -x face (split along v0-v7, outward normal -x)
    for k in 0..nz {
        for j in 0..ny {
            let v0 = vertex_index(0, j, k);
            let v3 = vertex_index(0, j + 1, k);
            let v4 = vertex_index(0, j, k + 1);
            let v7 = vertex_index(0, j + 1, k + 1);

            boundary_faces.push(BoundaryFace::triangle([v0, v7, v3], BoundaryTag(0)));
            boundary_faces.push(BoundaryFace::triangle([v0, v4, v7], BoundaryTag(0)));
        }
    }

    // Tag 1: +x face (split along v1-v6, outward normal +x)
    for k in 0..nz {
        for j in 0..ny {
            let v1 = vertex_index(nx, j, k);
            let v2 = vertex_index(nx, j + 1, k);
            let v5 = vertex_index(nx, j, k + 1);
            let v6 = vertex_index(nx, j + 1, k + 1);

            boundary_faces.push(BoundaryFace::triangle([v1, v2, v6], BoundaryTag(1)));
            boundary_faces.push(BoundaryFace::triangle([v1, v6, v5], BoundaryTag(1)));
        }
    }

    // Tag 2: -y face (split along v0-v5, outward normal -y)
    for k in 0..nz {
        for i in 0..nx {
            let v0 = vertex_index(i, 0, k);
            let v1 = vertex_index(i + 1, 0, k);
            let v4 = vertex_index(i, 0, k + 1);
            let v5 = vertex_index(i + 1, 0, k + 1);

            boundary_faces.push(BoundaryFace::triangle([v0, v1, v5], BoundaryTag(2)));
            boundary_faces.push(BoundaryFace::triangle([v0, v5, v4], BoundaryTag(2)));
        }
    }

    // Tag 3: +y face (split along v3-v6, outward normal +y)
    for k in 0..nz {
        for i in 0..nx {
            let v3 = vertex_index(i, ny, k);
            let v2 = vertex_index(i + 1, ny, k);
            let v7 = vertex_index(i, ny, k + 1);
            let v6 = vertex_index(i + 1, ny, k + 1);

            boundary_faces.push(BoundaryFace::triangle([v3, v6, v2], BoundaryTag(3)));
            boundary_faces.push(BoundaryFace::triangle([v3, v7, v6], BoundaryTag(3)));
        }
    }

    // Tag 4: -z face (split along v0-v2, outward normal -z)
    for j in 0..ny {
        for i in 0..nx {
            let v0 = vertex_index(i, j, 0);
            let v1 = vertex_index(i + 1, j, 0);
            let v2 = vertex_index(i + 1, j + 1, 0);
            let v3 = vertex_index(i, j + 1, 0);

            boundary_faces.push(BoundaryFace::triangle([v0, v2, v1], BoundaryTag(4)));
            boundary_faces.push(BoundaryFace::triangle([v0, v3, v2], BoundaryTag(4)));
        }
    }

    // Tag 5: +z face (split along v4-v6, outward normal +z)
    for j in 0..ny {
        for i in 0..nx {
            let v4 = vertex_index(i, j, nz);
            let v5 = vertex_index(i + 1, j, nz);
            let v6 = vertex_index(i + 1, j + 1, nz);
            let v7 = vertex_index(i, j + 1, nz);

            boundary_faces.push(BoundaryFace::triangle([v4, v5, v6], BoundaryTag(5)));
            boundary_faces.push(BoundaryFace::triangle([v4, v6, v7], BoundaryTag(5)));
        }
    }

    Mesh::new(vertices, cells, boundary_faces)
}

/// Topological audit report for the extracted outer boundary surface of a tetrahedral [`Mesh`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoundaryTopologyReport {
    /// Number of unique vertices on the extracted boundary surface.
    pub boundary_vertices: usize,
    /// Number of unique undirected edges on the extracted boundary surface.
    pub boundary_edges: usize,
    /// Number of triangular faces on the extracted boundary surface.
    pub boundary_faces: usize,
    /// Number of boundary edges shared by more than two boundary triangles.
    pub non_manifold_edges: usize,
    /// Number of boundary edges belonging to only one boundary triangle (open cracks).
    pub open_edges: usize,
    /// Number of interior-face or boundary-edge orientation inconsistencies detected.
    pub orientation_mismatches: usize,
    /// Discrete Euler characteristic `V - E + F` of the boundary surface (`2` for a closed sphere).
    pub euler_characteristic: isize,
    /// `true` iff the boundary is a non-empty, closed, consistently oriented 2-manifold.
    pub is_watertight_manifold: bool,
}

#[derive(Default)]
struct FaceIncidence {
    pos_count: usize,
    neg_count: usize,
    sample_pos: Option<[usize; 3]>,
    sample_neg: Option<[usize; 3]>,
}

#[derive(Default)]
struct EdgeIncidence {
    forward: usize,
    reverse: usize,
}

#[inline]
fn canonical_face_orientation(tri: [usize; 3]) -> ([usize; 3], i8) {
    let [a, b, c] = tri;
    let mut sorted = tri;
    sorted.sort_unstable();
    let [s0, s1, s2] = sorted;

    let even = (a == s0 && b == s1 && c == s2)
        || (a == s1 && b == s2 && c == s0)
        || (a == s2 && b == s0 && c == s1);

    (sorted, if even { 1 } else { -1 })
}

/// Audit watertightness, manifoldness, winding consistency, and Euler characteristic `V - E + F`
/// of the boundary surface extracted from a 3D tetrahedral [`Mesh`].
///
/// Extracts all four outward-oriented faces of every tetrahedron (relative to positive signed
/// volume), cancels matched opposite-orientation interior faces, and verifies that every remaining
/// boundary edge is shared by exactly two boundary triangles with opposite half-edge directions.
///
/// # Errors
///
/// Returns [`MeshError::UnsupportedCellKind`] if any cell is not a
/// [`crate::CellKind::Tetrahedron`], or [`MeshError::DegenerateCell`] if any tetrahedron has
/// numerically singular volume.
pub fn check_watertight_surface<F>(mesh: &Mesh<F>) -> Result<BoundaryTopologyReport, MeshError> {
    let vertices: &[Point3<F>] = mesh.vertices();
    let mut face_map: BTreeMap<[usize; 3], FaceIncidence> = BTreeMap::new();

    for (cell_index, cell) in mesh.cells().iter().enumerate() {
        let [v0, v1, v2, v3] = match cell.vertices {
            CellVertices::Tetrahedron(idx) => idx,
            _ => {
                return Err(MeshError::UnsupportedCellKind {
                    expected: "Tetrahedron",
                    actual: cell.kind(),
                });
            }
        };

        let signed_vol = tet_signed_volume_si(
            point_si(vertices[v0]),
            point_si(vertices[v1]),
            point_si(vertices[v2]),
            point_si(vertices[v3]),
        )
        .ok_or(MeshError::DegenerateCell { cell_index })?;

        let [a, b, c, d] = if signed_vol > 0.0 {
            [v0, v1, v2, v3]
        } else {
            [v0, v1, v3, v2]
        };

        let outward_faces = [[a, c, b], [a, b, d], [a, d, c], [b, c, d]];

        for face in outward_faces {
            let (key, sign) = canonical_face_orientation(face);
            let entry = face_map.entry(key).or_default();

            if sign > 0 {
                entry.pos_count += 1;
                entry.sample_pos = Some(face);
            } else {
                entry.neg_count += 1;
                entry.sample_neg = Some(face);
            }
        }
    }

    let mut boundary_tris: Vec<[usize; 3]> = Vec::new();
    let mut orientation_mismatches = 0_usize;

    for incidence in face_map.values() {
        match (incidence.pos_count, incidence.neg_count) {
            (1, 1) => {}
            (1, 0) => {
                if let Some(face) = incidence.sample_pos {
                    boundary_tris.push(face);
                }
            }
            (0, 1) => {
                if let Some(face) = incidence.sample_neg {
                    boundary_tris.push(face);
                }
            }
            _ => {
                orientation_mismatches += 1;
            }
        }
    }

    let mut boundary_vertex_set: BTreeSet<usize> = BTreeSet::new();
    let mut edge_map: BTreeMap<[usize; 2], EdgeIncidence> = BTreeMap::new();

    for &[a, b, c] in &boundary_tris {
        boundary_vertex_set.insert(a);
        boundary_vertex_set.insert(b);
        boundary_vertex_set.insert(c);

        for [u, v] in [[a, b], [b, c], [c, a]] {
            if u < v {
                edge_map.entry([u, v]).or_default().forward += 1;
            } else {
                edge_map.entry([v, u]).or_default().reverse += 1;
            }
        }
    }

    let mut open_edges = 0_usize;
    let mut non_manifold_edges = 0_usize;

    for incidence in edge_map.values() {
        let total = incidence.forward + incidence.reverse;

        if total == 1 {
            open_edges += 1;
        } else if total > 2 {
            non_manifold_edges += 1;
        } else if incidence.forward != 1 || incidence.reverse != 1 {
            orientation_mismatches += 1;
        }
    }

    let boundary_vertices = boundary_vertex_set.len();
    let boundary_edges = edge_map.len();
    let boundary_faces = boundary_tris.len();
    let euler_characteristic =
        (boundary_vertices as isize) - (boundary_edges as isize) + (boundary_faces as isize);
    let is_watertight_manifold = boundary_faces > 0
        && open_edges == 0
        && non_manifold_edges == 0
        && orientation_mismatches == 0;

    Ok(BoundaryTopologyReport {
        boundary_vertices,
        boundary_edges,
        boundary_faces,
        non_manifold_edges,
        open_edges,
        orientation_mismatches,
        euler_characteristic,
        is_watertight_manifold,
    })
}

#[cfg(feature = "serde")]
mod serde_extrude {
    use alloc::vec::Vec;

    use serde::{Deserialize, Deserializer, de::Error as _};
    use thaum::f64::Length;

    use super::Polygon2D;

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct RawPolygon2D {
        vertices: Vec<[Length; 2]>,
    }

    impl<'de> Deserialize<'de> for Polygon2D {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            let raw = RawPolygon2D::deserialize(deserializer)?;

            Self::new(raw.vertices).map_err(D::Error::custom)
        }
    }
}
