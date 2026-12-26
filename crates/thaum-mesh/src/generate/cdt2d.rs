//! Pure-Rust 2D Constrained Delaunay Triangulation (CDT) with holes, internal constrained
//! segments, crossing-segment resolution, and Ruppert quality refinement.
//!
//! This module implements a `#![no_std]`-compatible, `#![forbid(unsafe_code)]` 2D CDT pipeline
//! built on exact adaptive geometric predicates ([`orient2d_exact`], [`incircle2d_exact`]):
//!
//! 1. **PSLG planarization**: merges near-duplicate vertices, splits constrained segments passing
//!    through existing vertices, and resolves all crossing constrained segments at their exact
//!    intersections so overlapping multi-material PDK mask contours form a valid planar graph.
//! 2. **Exact Bowyer–Watson Delaunay triangulation**: incrementally inserts all vertices inside an
//!    enclosing super-triangle with deterministic cocircular handling and star-shaped cavity
//!    validation.
//! 3. **Deterministic constrained edge recovery**: removes crossed triangles along each missing
//!    constrained segment, triangulates the upper and lower cavity chains via exact ear clipping,
//!    and restores the Constrained Delaunay property with Lawson edge flips.
//! 4. **Domain filtering & Ruppert refinement**: discards exterior and hole triangles, optionally
//!    refines encroached segments and low-quality/oversized triangles with constrained
//!    Bowyer–Watson insertions, compacts surviving vertices, and validates the output [`Mesh`].

use alloc::collections::{BTreeMap, BTreeSet, VecDeque};
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use thaum::f64::{Area, Length};
use thaum::{Coordinate, Elementary, Float, Magnitude};
use thaum_geometry::Point3;

use super::predicates::{
    TriMeshQualityReport, canonical_edge, incircle2d_exact, orient2d_exact, tri_quality_report,
};
use crate::extrude::Polygon2D;
use crate::mesh::{
    BoundaryFace, BoundaryTag, Cell, DEGENERACY_REL_TOL, Mesh, MeshError, RegionId, point_from_si,
};

const RAD_TO_DEG: f64 = 180.0 / core::f64::consts::PI;

/// Finalized star-shaped cavity triangles and ordered boundary half-edges `(edge, owner_tri)`.
type StarCavity = (BTreeSet<usize>, Vec<([usize; 2], usize)>);

/// Relative vertex-merging and point-on-segment tolerance during PSLG preprocessing.
const PSLG_MERGE_REL_TOL: f64 = 1e-11;

/// Relative diametral-circle encroachment tolerance avoiding spurious right-angle splits.
const ENCROACH_REL_TOL: f64 = 1e-12;

/// Minimum relative double-area threshold (`2 * DEGENERACY_REL_TOL`) protecting [`Mesh::new`].
const NON_DEGEN_REL_TOL: f64 = 2.0 * DEGENERACY_REL_TOL;

/// Default relative minimum feature length stopping Ruppert refinement near acute input corners.
const MIN_FEATURE_REL_TOL: f64 = 1e-8;

/// Bitflag marking an internal constrained segment.
const EDGE_INTERNAL: u8 = 1 << 0;

/// Bitflag marking a constrained edge originating from the outer domain perimeter.
const EDGE_OUTER: u8 = 1 << 1;

/// Bitflag marking a constrained edge originating from a hole contour perimeter.
const EDGE_HOLE: u8 = 1 << 2;

/// Canonical constrained edge map `[min_v, max_v] -> origin bitflags`.
type ConstrainedEdgeMap = BTreeMap<[usize; 2], u8>;

// ---------------------------------------------------------------------------
// Public configuration, domain, and result types
// ---------------------------------------------------------------------------

/// Configuration controlling 2D Constrained Delaunay Triangulation and Ruppert quality refinement.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Cdt2dOptions {
    /// Constant Z elevation assigned to all output 2D mesh vertices.
    pub z_elevation: Length,
    /// Material or subdomain [`RegionId`] assigned to all output triangular cells.
    pub region: RegionId,
    /// [`BoundaryTag`] assigned to constrained edges on the outer polygon perimeter.
    pub boundary_tag: BoundaryTag,
    /// [`BoundaryTag`] assigned to constrained edges on interior hole perimeters.
    pub hole_boundary_tag: BoundaryTag,
    /// Optional upper bound on triangle area enforced during Ruppert refinement.
    pub max_area: Option<Area>,
    /// Optional upper bound on triangle and segment edge length enforced during Ruppert refinement.
    pub max_edge_length: Option<Length>,
    /// Minimum interior triangle angle bound in degrees (`0.0..=30.0`); `0.0` disables angle
    /// refinement.
    pub min_angle_deg: f64,
    /// Maximum number of Steiner vertices inserted during Ruppert quality refinement.
    pub max_steiner_points: usize,
}

impl Default for Cdt2dOptions {
    fn default() -> Self {
        Self {
            z_elevation: Length::from_si(0.0),
            region: RegionId(0),
            boundary_tag: BoundaryTag(1),
            hole_boundary_tag: BoundaryTag(2),
            max_area: None,
            max_edge_length: None,
            min_angle_deg: 0.0,
            max_steiner_points: 4_096,
        }
    }
}

impl Cdt2dOptions {
    /// Create default 2D CDT options (`z = 0 m`, `RegionId(0)`, outer `BoundaryTag(1)`, hole
    /// `BoundaryTag(2)`, no refinement bounds, `max_steiner_points = 4_096`).
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the constant Z elevation assigned to all output mesh vertices.
    #[inline]
    pub fn with_z_elevation(mut self, z_elevation: Length) -> Self {
        self.z_elevation = z_elevation;
        self
    }

    /// Set the material or subdomain [`RegionId`] assigned to all output triangles.
    #[inline]
    pub fn with_region(mut self, region: RegionId) -> Self {
        self.region = region;
        self
    }

    /// Override the outer-perimeter and hole-perimeter [`BoundaryTag`] values.
    #[inline]
    pub fn with_boundary_tags(
        mut self,
        boundary_tag: BoundaryTag,
        hole_boundary_tag: BoundaryTag,
    ) -> Self {
        self.boundary_tag = boundary_tag;
        self.hole_boundary_tag = hole_boundary_tag;
        self
    }

    /// Set the maximum allowed triangle area for Ruppert quality refinement.
    #[inline]
    pub fn with_max_area(mut self, max_area: Area) -> Self {
        self.max_area = Some(max_area);
        self
    }

    /// Set the maximum allowed edge length for Ruppert quality refinement.
    #[inline]
    pub fn with_max_edge_length(mut self, max_edge_length: Length) -> Self {
        self.max_edge_length = Some(max_edge_length);
        self
    }

    /// Set the minimum interior triangle angle bound in degrees (`0.0..=30.0`).
    #[inline]
    pub fn with_min_angle_deg(mut self, min_angle_deg: f64) -> Self {
        self.min_angle_deg = min_angle_deg;
        self
    }

    /// Set the maximum number of Steiner points inserted during Ruppert quality refinement.
    #[inline]
    pub fn with_max_steiner_points(mut self, max_steiner_points: usize) -> Self {
        self.max_steiner_points = max_steiner_points;
        self
    }
}

/// 2D planar domain specification for Constrained Delaunay Triangulation.
///
/// Combines a required outer [`Polygon2D`] boundary with optional interior cutout holes,
/// arbitrary internal constrained line segments (including overlapping multi-material contours),
/// and pre-seeded Steiner points.
#[derive(Clone, Debug, PartialEq)]
pub struct Cdt2dDomain {
    /// Outer boundary polygon enclosing the meshed 2D domain.
    pub outer: Polygon2D,
    /// Optional interior cutout hole polygons subtracted from the domain.
    pub holes: Vec<Polygon2D>,
    /// Optional internal constrained line segments preserved conformally in the mesh.
    pub constrained_segments: Vec<([Length; 2], [Length; 2])>,
    /// Optional interior Steiner seed points inserted into the initial triangulation.
    pub steiner_points: Vec<[Length; 2]>,
}

impl Cdt2dDomain {
    /// Create a 2D CDT domain bounded by `outer` with no holes, internal segments, or seed points.
    #[inline]
    pub fn new(outer: Polygon2D) -> Self {
        Self {
            outer,
            holes: Vec::new(),
            constrained_segments: Vec::new(),
            steiner_points: Vec::new(),
        }
    }

    /// Add an interior cutout hole polygon to the domain.
    #[inline]
    pub fn with_hole(mut self, hole: Polygon2D) -> Self {
        self.holes.push(hole);
        self
    }

    /// Add multiple interior cutout hole polygons to the domain.
    #[inline]
    pub fn with_holes(mut self, holes: impl IntoIterator<Item = Polygon2D>) -> Self {
        self.holes.extend(holes);
        self
    }

    /// Add an internal constrained segment between endpoints `a` and `b`.
    #[inline]
    pub fn with_constrained_segment(mut self, a: [Length; 2], b: [Length; 2]) -> Self {
        self.constrained_segments.push((a, b));
        self
    }

    /// Add all perimeter edges of `poly` as internal constrained segments.
    ///
    /// Overlapping edges across multiple polygons are resolved automatically at their exact
    /// intersection points during PSLG preprocessing, enabling conforming multi-material planar
    /// mask overlays.
    pub fn with_constrained_polygon(mut self, poly: &Polygon2D) -> Self {
        let verts = poly.vertices();
        let n = verts.len();

        for i in 0..n {
            let a = verts[i];
            let b = verts[(i + 1) % n];

            self.constrained_segments.push((a, b));
        }

        self
    }

    /// Add a pre-seeded Steiner point to the domain.
    #[inline]
    pub fn with_steiner_point(mut self, p: [Length; 2]) -> Self {
        self.steiner_points.push(p);
        self
    }
}

/// Output of [`triangulate_cdt_2d`]: validated 2D triangular [`Mesh`], canonical surviving
/// constrained edges, and aggregate triangle quality diagnostics.
pub struct Cdt2dResult<F> {
    /// Validated, compacted, counter-clockwise 2D triangular mesh in coordinate frame `F`.
    pub mesh: Mesh<F>,
    /// Canonical undirected vertex-index pairs `[u, v]` (`u < v`) of all surviving constrained
    /// edges in `mesh`.
    pub constrained_edges: Vec<[usize; 2]>,
    /// Aggregate geometric quality report for `mesh`.
    pub quality: TriMeshQualityReport,
}

impl<F> Clone for Cdt2dResult<F> {
    fn clone(&self) -> Self {
        Self {
            mesh: self.mesh.clone(),
            constrained_edges: self.constrained_edges.clone(),
            quality: self.quality,
        }
    }
}

impl<F> fmt::Debug for Cdt2dResult<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Cdt2dResult")
            .field("mesh", &self.mesh)
            .field("constrained_edges", &self.constrained_edges)
            .field("quality", &self.quality)
            .finish()
    }
}

impl<F> PartialEq for Cdt2dResult<F> {
    fn eq(&self, other: &Self) -> bool {
        self.mesh == other.mesh
            && self.constrained_edges == other.constrained_edges
            && self.quality == other.quality
    }
}

// ---------------------------------------------------------------------------
// 2D geometric helpers & exact point-in-polygon predicate
// ---------------------------------------------------------------------------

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
fn dist_sq2(a: [f64; 2], b: [f64; 2]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];

    dx * dx + dy * dy
}

#[inline]
fn norm2(v: [f64; 2]) -> f64 {
    Float::hypot(v[0], v[1])
}

#[inline]
fn opposite_strict_signs(a: f64, b: f64) -> bool {
    (a > 0.0 && b < 0.0) || (a < 0.0 && b > 0.0)
}

#[inline]
fn is_non_degenerate_tri_2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> bool {
    let e1 = sub2(b, a);
    let e2 = sub2(c, a);
    let double_area = cross2(e1, e2);
    let scale = norm2(e1) * norm2(e2);

    double_area.is_finite() && scale > 0.0 && double_area > NON_DEGEN_REL_TOL * scale
}

#[inline]
fn is_encroached_by(u: [f64; 2], v: [f64; 2], q: [f64; 2]) -> bool {
    let len_sq = dist_sq2(u, v);

    if len_sq <= 0.0 {
        return false;
    }

    let qu = sub2(u, q);
    let qv = sub2(v, q);

    dot2(qu, qv) < -ENCROACH_REL_TOL * len_sq
}

fn triangle_circumcenter_2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> Option<[f64; 2]> {
    let ax = b[0] - a[0];
    let ay = b[1] - a[1];
    let bx = c[0] - a[0];
    let by = c[1] - a[1];

    let denom = 2.0 * (ax * by - ay * bx);

    if !denom.is_finite() || Magnitude::abs(denom) <= 0.0 {
        return None;
    }

    let a_sq = ax * ax + ay * ay;
    let b_sq = bx * bx + by * by;

    let ux = (by * a_sq - ay * b_sq) / denom;
    let uy = (ax * b_sq - bx * a_sq) / denom;

    let cx = a[0] + ux;
    let cy = a[1] + uy;

    if cx.is_finite() && cy.is_finite() {
        Some([cx, cy])
    } else {
        None
    }
}

#[derive(Clone, Copy)]
struct TriMetrics2d {
    area: f64,
    min_angle_deg: f64,
    min_edge: f64,
    max_edge: f64,
}

fn triangle_metrics_2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> Option<TriMetrics2d> {
    let e01 = sub2(b, a);
    let e12 = sub2(c, b);
    let e20 = sub2(a, c);

    let l01 = norm2(e01);
    let l12 = norm2(e12);
    let l20 = norm2(e20);

    let min_edge = Float::min(l01, Float::min(l12, l20));
    let max_edge = Float::max(l01, Float::max(l12, l20));

    if min_edge <= 0.0 || !max_edge.is_finite() {
        return None;
    }

    let double_area = cross2(e01, sub2(c, a));

    if !double_area.is_finite() || double_area <= 0.0 {
        return None;
    }

    let cos0 = Float::clamp(dot2(e01, sub2(c, a)) / (l01 * l20), -1.0, 1.0);
    let cos1 = Float::clamp(dot2(sub2(a, b), e12) / (l01 * l12), -1.0, 1.0);
    let cos2 = Float::clamp(dot2(sub2(b, c), e20) / (l12 * l20), -1.0, 1.0);

    let a0 = Elementary::acos(cos0) * RAD_TO_DEG;
    let a1 = Elementary::acos(cos1) * RAD_TO_DEG;
    let a2 = Elementary::acos(cos2) * RAD_TO_DEG;

    let min_angle_deg = Float::min(a0, Float::min(a1, a2));

    Some(TriMetrics2d {
        area: 0.5 * double_area,
        min_angle_deg,
        min_edge,
        max_edge,
    })
}

/// Exact winding-number strict interior test for a simple 2D polygon using [`orient2d_exact`].
///
/// Returns `true` iff `p` lies strictly inside `poly` (points lying on any polygon vertex or
/// edge return `false`). Works identically for counter-clockwise and clockwise simple contours,
/// including non-convex shapes and rays passing through polygon vertices.
pub(crate) fn point_in_polygon_2d(p: [f64; 2], poly: &[[f64; 2]]) -> bool {
    let n = poly.len();

    if n < 3 || !p[0].is_finite() || !p[1].is_finite() {
        return false;
    }

    let mut winding: i32 = 0;

    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];

        let o = orient2d_exact(a, b, p);

        if o == 0.0 {
            let min_x = Float::min(a[0], b[0]);
            let max_x = Float::max(a[0], b[0]);
            let min_y = Float::min(a[1], b[1]);
            let max_y = Float::max(a[1], b[1]);

            if p[0] >= min_x && p[0] <= max_x && p[1] >= min_y && p[1] <= max_y {
                return false;
            }
        }

        if a[1] <= p[1] {
            if b[1] > p[1] && o > 0.0 {
                winding += 1;
            }
        } else if b[1] <= p[1] && o < 0.0 {
            winding -= 1;
        }
    }

    winding != 0
}

#[inline]
fn point_in_domain(p: [f64; 2], outer: &[[f64; 2]], holes: &[Vec<[f64; 2]>]) -> bool {
    point_in_polygon_2d(p, outer) && !holes.iter().any(|h| point_in_polygon_2d(p, h))
}

// ---------------------------------------------------------------------------
// Phase 3: Planar Straight-Line Graph (PSLG) preprocessing
// ---------------------------------------------------------------------------

struct PslgData {
    pts: Vec<[f64; 2]>,
    constrained: ConstrainedEdgeMap,
    min_c: [f64; 2],
    max_c: [f64; 2],
    span: f64,
    merge_tol: f64,
}

fn get_or_insert_vertex(pts: &mut Vec<[f64; 2]>, p: [f64; 2], merge_tol_sq: f64) -> usize {
    let mut best: Option<(f64, usize)> = None;

    for (idx, &existing) in pts.iter().enumerate() {
        let d_sq = dist_sq2(existing, p);

        if d_sq <= merge_tol_sq {
            let is_closer = match best {
                None => true,
                Some((best_d, _)) => d_sq < best_d,
            };

            if is_closer {
                best = Some((d_sq, idx));
            }
        }
    }

    if let Some((_, idx)) = best {
        return idx;
    }

    let idx = pts.len();
    pts.push(p);

    idx
}

fn point_on_open_segment_param(
    p: [f64; 2],
    a: [f64; 2],
    b: [f64; 2],
    tol: f64,
    tol_sq: f64,
) -> Option<f64> {
    let min_x = Float::min(a[0], b[0]) - tol;
    let max_x = Float::max(a[0], b[0]) + tol;

    if p[0] < min_x || p[0] > max_x {
        return None;
    }

    let min_y = Float::min(a[1], b[1]) - tol;
    let max_y = Float::max(a[1], b[1]) + tol;

    if p[1] < min_y || p[1] > max_y {
        return None;
    }

    let ab = sub2(b, a);
    let len_sq = dot2(ab, ab);

    if len_sq <= 0.0 {
        return None;
    }

    let ap = sub2(p, a);
    let bp = sub2(p, b);
    let da_sq = dot2(ap, ap);
    let db_sq = dot2(bp, bp);

    if da_sq <= tol_sq || db_sq <= tol_sq || da_sq >= len_sq || db_sq >= len_sq {
        return None;
    }

    let t = dot2(ap, ab) / len_sq;

    if !t.is_finite() || t <= 0.0 || t >= 1.0 {
        return None;
    }

    if orient2d_exact(a, b, p) == 0.0 {
        return Some(t);
    }

    let proj = [a[0] + t * ab[0], a[1] + t * ab[1]];

    if dist_sq2(p, proj) <= tol_sq {
        Some(t)
    } else {
        None
    }
}

fn segment_proper_intersection(
    a: [f64; 2],
    b: [f64; 2],
    c: [f64; 2],
    d: [f64; 2],
) -> Option<[f64; 2]> {
    let ab_min_x = Float::min(a[0], b[0]);
    let ab_max_x = Float::max(a[0], b[0]);
    let cd_min_x = Float::min(c[0], d[0]);
    let cd_max_x = Float::max(c[0], d[0]);

    if ab_max_x < cd_min_x || cd_max_x < ab_min_x {
        return None;
    }

    let ab_min_y = Float::min(a[1], b[1]);
    let ab_max_y = Float::max(a[1], b[1]);
    let cd_min_y = Float::min(c[1], d[1]);
    let cd_max_y = Float::max(c[1], d[1]);

    if ab_max_y < cd_min_y || cd_max_y < ab_min_y {
        return None;
    }

    let o1 = orient2d_exact(a, b, c);
    let o2 = orient2d_exact(a, b, d);

    if !opposite_strict_signs(o1, o2) {
        return None;
    }

    let o3 = orient2d_exact(c, d, a);
    let o4 = orient2d_exact(c, d, b);

    if !opposite_strict_signs(o3, o4) {
        return None;
    }

    let half_o3 = 0.5 * o3;
    let half_o4 = 0.5 * o4;
    let denom = half_o3 - half_o4;

    if !denom.is_finite() || denom == 0.0 {
        return None;
    }

    let pt = if Magnitude::abs(o3) <= Magnitude::abs(o4) {
        let t = Float::clamp(half_o3 / denom, 0.0, 1.0);
        [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]
    } else {
        let s = Float::clamp(-half_o4 / denom, 0.0, 1.0);
        [b[0] + s * (a[0] - b[0]), b[1] + s * (a[1] - b[1])]
    };

    if pt[0].is_finite() && pt[1].is_finite() {
        Some(pt)
    } else {
        None
    }
}

fn split_segments_at_vertices(
    pts: &[[f64; 2]],
    edges: &mut ConstrainedEdgeMap,
    tol: f64,
    tol_sq: f64,
) -> bool {
    let mut changed = false;
    let mut next_edges: ConstrainedEdgeMap = BTreeMap::new();

    for (&[u, v], &flags) in edges.iter() {
        let a = pts[u];
        let b = pts[v];
        let mut splits: Vec<(f64, usize)> = Vec::new();

        for (w, &pw) in pts.iter().enumerate() {
            if w == u || w == v {
                continue;
            }

            if let Some(t) = point_on_open_segment_param(pw, a, b, tol, tol_sq) {
                splits.push((t, w));
            }
        }

        if splits.is_empty() {
            *next_edges.entry([u, v]).or_insert(0) |= flags;
            continue;
        }

        changed = true;
        splits.sort_by(|&(ta, wa), &(tb, wb)| ta.total_cmp(&tb).then_with(|| wa.cmp(&wb)));

        let mut chain: Vec<usize> = Vec::with_capacity(splits.len() + 2);
        chain.push(u);

        for (_, w) in splits {
            if chain.last() != Some(&w) && w != v {
                chain.push(w);
            }
        }

        chain.push(v);

        for pair in chain.windows(2) {
            if pair[0] != pair[1] {
                let ce = canonical_edge(pair[0], pair[1]);
                *next_edges.entry(ce).or_insert(0) |= flags;
            }
        }
    }

    if changed {
        *edges = next_edges;
    }

    changed
}

fn split_crossing_segments(
    pts: &mut Vec<[f64; 2]>,
    edges: &mut ConstrainedEdgeMap,
    merge_tol_sq: f64,
) -> bool {
    let seg_list: Vec<([usize; 2], u8)> = edges.iter().map(|(&e, &f)| (e, f)).collect();
    let m = seg_list.len();
    let mut splits: Vec<Vec<(f64, usize)>> = vec![Vec::new(); m];
    let mut any_split = false;

    for i in 0..m {
        let [u1, v1] = seg_list[i].0;

        for j in (i + 1)..m {
            let [u2, v2] = seg_list[j].0;

            if u1 == u2 || u1 == v2 || v1 == u2 || v1 == v2 {
                continue;
            }

            let a = pts[u1];
            let b = pts[v1];
            let c = pts[u2];
            let d = pts[v2];

            let Some(ix) = segment_proper_intersection(a, b, c, d) else {
                continue;
            };

            let w = get_or_insert_vertex(pts, ix, merge_tol_sq);
            let pw = pts[w];

            if w != u1 && w != v1 {
                let ab = sub2(b, a);
                let len_sq = dot2(ab, ab);
                let t1 = if len_sq > 0.0 {
                    dot2(sub2(pw, a), ab) / len_sq
                } else {
                    0.5
                };

                splits[i].push((t1, w));
                any_split = true;
            }

            if w != u2 && w != v2 {
                let cd = sub2(d, c);
                let len_sq = dot2(cd, cd);
                let t2 = if len_sq > 0.0 {
                    dot2(sub2(pw, c), cd) / len_sq
                } else {
                    0.5
                };

                splits[j].push((t2, w));
                any_split = true;
            }
        }
    }

    if !any_split {
        return false;
    }

    let mut next_edges: ConstrainedEdgeMap = BTreeMap::new();

    for (idx, &([u, v], flags)) in seg_list.iter().enumerate() {
        if splits[idx].is_empty() {
            *next_edges.entry([u, v]).or_insert(0) |= flags;
            continue;
        }

        splits[idx].sort_by(|&(ta, wa), &(tb, wb)| ta.total_cmp(&tb).then_with(|| wa.cmp(&wb)));

        let mut chain: Vec<usize> = Vec::with_capacity(splits[idx].len() + 2);
        chain.push(u);

        for &(_, w) in &splits[idx] {
            if chain.last() != Some(&w) && w != v {
                chain.push(w);
            }
        }

        chain.push(v);

        for pair in chain.windows(2) {
            if pair[0] != pair[1] {
                let ce = canonical_edge(pair[0], pair[1]);
                *next_edges.entry(ce).or_insert(0) |= flags;
            }
        }
    }

    *edges = next_edges;

    true
}

fn preprocess_pslg(
    outer_si: &[[f64; 2]],
    holes_si: &[Vec<[f64; 2]>],
    segments_si: &[([f64; 2], [f64; 2])],
    steiners_si: &[[f64; 2]],
) -> Result<PslgData, MeshError> {
    let mut min_c = outer_si[0];
    let mut max_c = outer_si[0];

    let mut update_bbox = |p: [f64; 2]| {
        min_c[0] = Float::min(min_c[0], p[0]);
        min_c[1] = Float::min(min_c[1], p[1]);
        max_c[0] = Float::max(max_c[0], p[0]);
        max_c[1] = Float::max(max_c[1], p[1]);
    };

    for &p in outer_si {
        update_bbox(p);
    }

    for hole in holes_si {
        for &p in hole {
            update_bbox(p);
        }
    }

    for &(a, b) in segments_si {
        update_bbox(a);
        update_bbox(b);
    }

    for &p in steiners_si {
        update_bbox(p);
    }

    let span = Float::max(max_c[0] - min_c[0], max_c[1] - min_c[1]);

    if !span.is_finite() || span <= 0.0 {
        return Err(MeshError::DegenerateCell { cell_index: 0 });
    }

    let merge_tol = PSLG_MERGE_REL_TOL * span;
    let merge_tol_sq = merge_tol * merge_tol;

    let mut pts: Vec<[f64; 2]> = Vec::new();
    let mut constrained: ConstrainedEdgeMap = BTreeMap::new();

    // Outer perimeter vertices and constrained edges.
    let mut outer_ids: Vec<usize> = Vec::with_capacity(outer_si.len());

    for &p in outer_si {
        outer_ids.push(get_or_insert_vertex(&mut pts, p, merge_tol_sq));
    }

    for i in 0..outer_ids.len() {
        let u = outer_ids[i];
        let v = outer_ids[(i + 1) % outer_ids.len()];

        if u != v {
            *constrained.entry(canonical_edge(u, v)).or_insert(0) |= EDGE_OUTER;
        }
    }

    // Hole perimeter vertices and constrained edges.
    for hole in holes_si {
        let mut hole_ids: Vec<usize> = Vec::with_capacity(hole.len());

        for &p in hole {
            hole_ids.push(get_or_insert_vertex(&mut pts, p, merge_tol_sq));
        }

        for i in 0..hole_ids.len() {
            let u = hole_ids[i];
            let v = hole_ids[(i + 1) % hole_ids.len()];

            if u != v {
                *constrained.entry(canonical_edge(u, v)).or_insert(0) |= EDGE_HOLE;
            }
        }
    }

    // Internal constrained segments.
    for &(a, b) in segments_si {
        let u = get_or_insert_vertex(&mut pts, a, merge_tol_sq);
        let v = get_or_insert_vertex(&mut pts, b, merge_tol_sq);

        if u != v {
            *constrained.entry(canonical_edge(u, v)).or_insert(0) |= EDGE_INTERNAL;
        }
    }

    // Pre-seeded Steiner points.
    for &p in steiners_si {
        let _ = get_or_insert_vertex(&mut pts, p, merge_tol_sq);
    }

    // Iteratively split segments passing through vertices and resolve all crossing segments.
    let max_passes = 64_usize.saturating_add(constrained.len().saturating_mul(2));

    for _ in 0..max_passes {
        let split_v = split_segments_at_vertices(&pts, &mut constrained, merge_tol, merge_tol_sq);
        let split_x = split_crossing_segments(&mut pts, &mut constrained, merge_tol_sq);

        if !split_v && !split_x {
            break;
        }
    }

    // Final vertex-on-segment cleanup after any last intersection pass.
    let _ = split_segments_at_vertices(&pts, &mut constrained, merge_tol, merge_tol_sq);

    Ok(PslgData {
        pts,
        constrained,
        min_c,
        max_c,
        span,
        merge_tol,
    })
}

// ---------------------------------------------------------------------------
// Spatial Morton ordering for deterministic fast Bowyer–Watson insertion
// ---------------------------------------------------------------------------

#[inline]
fn part1by1(mut x: u32) -> u32 {
    x &= 0x0000_ffff;
    x = (x ^ (x << 8)) & 0x00ff_00ff;
    x = (x ^ (x << 4)) & 0x0f0f_0f0f;
    x = (x ^ (x << 2)) & 0x3333_3333;
    x = (x ^ (x << 1)) & 0x5555_5555;
    x
}

fn morton_order(pts: &[[f64; 2]], min_c: [f64; 2], span: f64) -> Vec<usize> {
    let mut keyed: Vec<(u32, usize)> = Vec::with_capacity(pts.len());

    for (idx, &[x, y]) in pts.iter().enumerate() {
        let nx = Float::clamp((x - min_c[0]) / span, 0.0, 1.0);
        let ny = Float::clamp((y - min_c[1]) / span, 0.0, 1.0);

        let ix = (nx * 65_535.0) as u32;
        let iy = (ny * 65_535.0) as u32;
        let code = part1by1(ix) | (part1by1(iy) << 1);

        keyed.push((code, idx));
    }

    keyed.sort_unstable();

    keyed.into_iter().map(|(_, idx)| idx).collect()
}

// ---------------------------------------------------------------------------
// Phases 4, 5, 6: Dynamic 2D adjacency triangulation engine
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Tri {
    /// Counter-clockwise vertex indices `[v0, v1, v2]`.
    v: [usize; 3],
    /// Opposite neighbor triangle across edge opposite `v[slot]`.
    n: [Option<usize>; 3],
    /// Whether this triangle slot is currently active.
    alive: bool,
}

/// Directed counter-clockwise edge of triangle `v` opposite vertex slot `opp_slot`.
#[inline]
const fn tri_edge(v: [usize; 3], opp_slot: usize) -> [usize; 2] {
    [v[(opp_slot + 1) % 3], v[(opp_slot + 2) % 3]]
}

fn point_in_or_on_tri_exact(a: [f64; 2], b: [f64; 2], c: [f64; 2], p: [f64; 2]) -> bool {
    orient2d_exact(a, b, p) >= 0.0
        && orient2d_exact(b, c, p) >= 0.0
        && orient2d_exact(c, a, p) >= 0.0
}

/// Triangulate a simple CCW cavity polygon ring into strictly CCW triangles using exact
/// [`orient2d_exact`] ear clipping.
fn triangulate_cavity_polygon(
    pts: &[[f64; 2]],
    mut ring: Vec<usize>,
) -> Result<Vec<[usize; 3]>, MeshError> {
    if ring.len() < 3 {
        return Err(MeshError::DegenerateCell { cell_index: 0 });
    }

    let mut out: Vec<[usize; 3]> = Vec::with_capacity(ring.len() - 2);

    while ring.len() > 3 {
        let m = ring.len();
        let mut best: Option<(f64, usize, [usize; 3])> = None;

        for pos in 0..m {
            let prev = ring[(pos + m - 1) % m];
            let curr = ring[pos];
            let next = ring[(pos + 1) % m];

            let a = pts[prev];
            let b = pts[curr];
            let c = pts[next];

            let orient = orient2d_exact(a, b, c);

            if orient <= 0.0 {
                continue;
            }

            let mut contains_other = false;

            for &other in &ring {
                if other == prev || other == curr || other == next {
                    continue;
                }

                if point_in_or_on_tri_exact(a, b, c, pts[other]) {
                    contains_other = true;
                    break;
                }
            }

            if contains_other {
                continue;
            }

            let perim_sq = dist_sq2(a, b) + dist_sq2(b, c) + dist_sq2(c, a);
            let quality = if perim_sq > 0.0 {
                orient / perim_sq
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

        let Some((_, remove_pos, tri)) = best else {
            return Err(MeshError::DegenerateCell { cell_index: 0 });
        };

        out.push(tri);
        ring.remove(remove_pos);
    }

    let last = [ring[0], ring[1], ring[2]];

    if orient2d_exact(pts[last[0]], pts[last[1]], pts[last[2]]) <= 0.0 {
        return Err(MeshError::DegenerateCell { cell_index: 0 });
    }

    out.push(last);

    Ok(out)
}

struct CavityQuery<'a> {
    pts: &'a [[f64; 2]],
    p: [f64; 2],
    constrained: &'a ConstrainedEdgeMap,
    split_edge: Option<[usize; 2]>,
    check_non_degen: bool,
}

#[derive(Clone, Copy)]
struct FlipQuad {
    t1: usize,
    t2: usize,
    u: usize,
    v: usize,
    w1: usize,
    w2: usize,
}

struct Triangulation2d {
    tris: Vec<Tri>,
    free_list: Vec<usize>,
    hint: Option<usize>,
}

impl Triangulation2d {
    fn with_super_triangle(s0: usize, s1: usize, s2: usize) -> Self {
        let tris = vec![Tri {
            v: [s0, s1, s2],
            n: [None; 3],
            alive: true,
        }];

        Self {
            tris,
            free_list: Vec::new(),
            hint: Some(0),
        }
    }

    /// Replace `dead_tris` with `new_tris`, maintaining symmetric neighbor pointers across all
    /// internal and external boundary half-edges.
    fn replace_cavity(&mut self, dead_tris: &[usize], new_tris: &[[usize; 3]]) -> Vec<usize> {
        for &tid in dead_tris {
            self.tris[tid].alive = false;
        }

        // Map directed external neighbor half-edge `[b, a]` -> `(nb_tid, nb_slot)`.
        let mut half_edges: BTreeMap<[usize; 2], (usize, usize)> = BTreeMap::new();

        for &tid in dead_tris {
            for slot in 0..3 {
                let Some(nb) = self.tris[tid].n[slot] else {
                    continue;
                };

                if !self.tris[nb].alive {
                    continue;
                }

                if let Some(nb_slot) = self.tris[nb].n.iter().position(|&x| x == Some(tid)) {
                    let nb_edge = tri_edge(self.tris[nb].v, nb_slot);

                    self.tris[nb].n[nb_slot] = None;
                    half_edges.insert(nb_edge, (nb, nb_slot));
                }
            }
        }

        for &tid in dead_tris {
            self.free_list.push(tid);
        }

        let mut added: Vec<usize> = Vec::with_capacity(new_tris.len());

        for &tri_v in new_tris {
            let tid = if let Some(slot) = self.free_list.pop() {
                self.tris[slot] = Tri {
                    v: tri_v,
                    n: [None; 3],
                    alive: true,
                };
                slot
            } else {
                let slot = self.tris.len();

                self.tris.push(Tri {
                    v: tri_v,
                    n: [None; 3],
                    alive: true,
                });

                slot
            };

            added.push(tid);
        }

        for &tid in &added {
            let tri_v = self.tris[tid].v;

            for slot in 0..3 {
                let [a, b] = tri_edge(tri_v, slot);

                if let Some((other_tid, other_slot)) = half_edges.remove(&[b, a]) {
                    self.tris[tid].n[slot] = Some(other_tid);
                    self.tris[other_tid].n[other_slot] = Some(tid);
                } else {
                    half_edges.insert([a, b], (tid, slot));
                }
            }
        }

        if let Some(&first) = added.first() {
            self.hint = Some(first);
        }

        added
    }

    /// Locate an alive triangle containing point `p` (strictly inside or on its boundary) via
    /// directed adjacency walk with exact linear fallback across holes and concave boundaries.
    fn locate_triangle(&self, pts: &[[f64; 2]], p: [f64; 2]) -> Option<usize> {
        let start = match self.hint {
            Some(h) if h < self.tris.len() && self.tris[h].alive => Some(h),
            _ => self.tris.iter().position(|t| t.alive),
        };

        if let Some(mut curr) = start {
            let max_steps = self.tris.len();
            let mut prev: Option<usize> = None;

            for step in 0..max_steps {
                let tri = self.tris[curr];
                let [v0, v1, v2] = tri.v;

                let o = [
                    orient2d_exact(pts[v1], pts[v2], p),
                    orient2d_exact(pts[v2], pts[v0], p),
                    orient2d_exact(pts[v0], pts[v1], p),
                ];

                if o[0] >= 0.0 && o[1] >= 0.0 && o[2] >= 0.0 {
                    return Some(curr);
                }

                let mut next_choice: Option<(f64, usize)> = None;

                for offset in 0..3 {
                    let slot = (step + offset) % 3;

                    if o[slot] >= 0.0 {
                        continue;
                    }

                    let Some(nb) = tri.n[slot] else {
                        continue;
                    };

                    if !self.tris[nb].alive || Some(nb) == prev {
                        continue;
                    }

                    let is_worse = match next_choice {
                        None => true,
                        Some((min_o, _)) => o[slot] < min_o,
                    };

                    if is_worse {
                        next_choice = Some((o[slot], nb));
                    }
                }

                if let Some((_, nb)) = next_choice {
                    prev = Some(curr);
                    curr = nb;
                } else {
                    break;
                }
            }
        }

        for (idx, tri) in self.tris.iter().enumerate() {
            if !tri.alive {
                continue;
            }

            let [v0, v1, v2] = tri.v;

            if point_in_or_on_tri_exact(pts[v0], pts[v1], pts[v2], p) {
                return Some(idx);
            }
        }

        None
    }

    fn find_edge_triangles(&self, edge: [usize; 2]) -> Vec<usize> {
        let mut found = Vec::with_capacity(2);

        for (tid, tri) in self.tris.iter().enumerate() {
            if !tri.alive {
                continue;
            }

            for slot in 0..3 {
                let [a, b] = tri_edge(tri.v, slot);

                if canonical_edge(a, b) == edge {
                    found.push(tid);
                    break;
                }
            }
        }

        found
    }

    fn edge_exists(&self, edge: [usize; 2]) -> bool {
        for tri in &self.tris {
            if !tri.alive {
                continue;
            }

            for slot in 0..3 {
                let [a, b] = tri_edge(tri.v, slot);

                if canonical_edge(a, b) == edge {
                    return true;
                }
            }
        }

        false
    }

    fn collect_seed_triangles(
        &self,
        pts: &[[f64; 2]],
        p: [f64; 2],
        constrained: &ConstrainedEdgeMap,
        split_edge: Option<[usize; 2]>,
    ) -> Option<Vec<usize>> {
        if let Some(edge) = split_edge {
            let seeds = self.find_edge_triangles(edge);

            return if seeds.is_empty() { None } else { Some(seeds) };
        }

        let seed = self.locate_triangle(pts, p)?;
        let tri = self.tris[seed];

        for &v in &tri.v {
            if pts[v] == p {
                return None;
            }
        }

        let mut seeds = vec![seed];

        for slot in 0..3 {
            let [a, b] = tri_edge(tri.v, slot);

            if orient2d_exact(pts[a], pts[b], p) != 0.0 {
                continue;
            }

            let ce = canonical_edge(a, b);

            if constrained.contains_key(&ce) {
                return None;
            }

            let nb = tri.n[slot]?;

            if !self.tris[nb].alive {
                return None;
            }

            if !seeds.contains(&nb) {
                seeds.push(nb);
            }
        }

        Some(seeds)
    }

    /// Expand the constrained Bowyer–Watson Delaunay cavity from `seeds` via BFS without crossing
    /// any constrained edge other than `split_edge` and without admitting both sides of any other
    /// constrained edge.
    fn expand_cavity_bfs(
        &self,
        pts: &[[f64; 2]],
        p: [f64; 2],
        seeds: &[usize],
        constrained: &ConstrainedEdgeMap,
        split_edge: Option<[usize; 2]>,
    ) -> BTreeSet<usize> {
        let mut cavity: BTreeSet<usize> = BTreeSet::new();
        let mut queue: VecDeque<usize> = VecDeque::new();

        for &s in seeds {
            if cavity.insert(s) {
                queue.push_back(s);
            }
        }

        while let Some(tid) = queue.pop_front() {
            let tri = self.tris[tid];

            for slot in 0..3 {
                let [a, b] = tri_edge(tri.v, slot);
                let ce = canonical_edge(a, b);

                if constrained.contains_key(&ce) && Some(ce) != split_edge {
                    continue;
                }

                let Some(nb) = tri.n[slot] else {
                    continue;
                };

                if !self.tris[nb].alive || cavity.contains(&nb) {
                    continue;
                }

                // Never admit `nb` if it shares any other constrained edge with a triangle already
                // inside `cavity` (which would otherwise bury that constrained edge inside the
                // cavity).
                let nb_tri = self.tris[nb];
                let mut conflicts_constrained = false;

                for nb_slot in 0..3 {
                    let [na, nb_v] = tri_edge(nb_tri.v, nb_slot);
                    let nce = canonical_edge(na, nb_v);

                    if constrained.contains_key(&nce)
                        && Some(nce) != split_edge
                        && nb_tri.n[nb_slot].is_some_and(|opp| cavity.contains(&opp))
                    {
                        conflicts_constrained = true;
                        break;
                    }
                }

                if conflicts_constrained {
                    continue;
                }

                let [v0, v1, v2] = nb_tri.v;

                if incircle2d_exact(pts[v0], pts[v1], pts[v2], p) > 0.0 {
                    cavity.insert(nb);
                    queue.push_back(nb);
                }
            }
        }

        cavity
    }

    fn cavity_boundary_edges(
        &self,
        cavity: &BTreeSet<usize>,
        constrained: &ConstrainedEdgeMap,
        split_edge: Option<[usize; 2]>,
    ) -> Vec<([usize; 2], usize)> {
        let mut boundary: Vec<([usize; 2], usize)> = Vec::new();

        for &tid in cavity {
            let tri = self.tris[tid];

            for slot in 0..3 {
                let [a, b] = tri_edge(tri.v, slot);
                let ce = canonical_edge(a, b);
                let is_other_constrained = constrained.contains_key(&ce) && Some(ce) != split_edge;

                let is_boundary = match tri.n[slot] {
                    None => true,
                    Some(nb) => !cavity.contains(&nb) || is_other_constrained,
                };

                if is_boundary {
                    boundary.push(([a, b], tid));
                }
            }
        }

        boundary
    }

    fn keep_seed_component(
        &self,
        cavity: &mut BTreeSet<usize>,
        seed_set: &BTreeSet<usize>,
        constrained: &ConstrainedEdgeMap,
        split_edge: Option<[usize; 2]>,
    ) {
        let mut visited: BTreeSet<usize> = BTreeSet::new();
        let mut queue: VecDeque<usize> = VecDeque::new();

        for &s in seed_set {
            if cavity.contains(&s) && visited.insert(s) {
                queue.push_back(s);
            }
        }

        while let Some(tid) = queue.pop_front() {
            let tri = self.tris[tid];

            for slot in 0..3 {
                let [a, b] = tri_edge(tri.v, slot);
                let ce = canonical_edge(a, b);

                if constrained.contains_key(&ce) && Some(ce) != split_edge {
                    continue;
                }

                let Some(nb) = tri.n[slot] else {
                    continue;
                };

                if cavity.contains(&nb) && visited.insert(nb) {
                    queue.push_back(nb);
                }
            }
        }

        *cavity = visited;
    }

    /// Shrink `cavity` by dropping non-seed triangles until all four topological and geometric
    /// invariants hold:
    /// 1. Every cavity boundary edge (except `split_edge`) forms a strictly CCW (and optionally
    ///    non-degenerate) triangle with `p`.
    /// 2. No constrained edge other than `split_edge` has both sides inside `cavity`.
    /// 3. No vertex is swallowed strictly inside `cavity`.
    /// 4. The cavity boundary forms a single simple cycle (every boundary vertex has in-degree and
    ///    out-degree equal to `1`).
    fn shrink_cavity_to_star(
        &self,
        query: &CavityQuery<'_>,
        seed_set: &BTreeSet<usize>,
        mut cavity: BTreeSet<usize>,
    ) -> Option<StarCavity> {
        let max_iters = cavity.len() + 1;

        for _ in 0..max_iters {
            let boundary = self.cavity_boundary_edges(&cavity, query.constrained, query.split_edge);

            if boundary.is_empty() {
                return None;
            }

            // 1. Star-shaped CCW visibility from `p`.
            let mut bad_tri: Option<usize> = None;

            for &([a, b], tid) in &boundary {
                if Some(canonical_edge(a, b)) == query.split_edge {
                    continue;
                }

                let ccw = orient2d_exact(query.pts[a], query.pts[b], query.p) > 0.0;
                let non_degen = !query.check_non_degen
                    || is_non_degenerate_tri_2d(query.pts[a], query.pts[b], query.p);

                if !ccw || !non_degen {
                    if !seed_set.contains(&tid) {
                        bad_tri = Some(tid);
                        break;
                    }

                    return None;
                }
            }

            if let Some(rm) = bad_tri {
                cavity.remove(&rm);
                self.keep_seed_component(
                    &mut cavity,
                    seed_set,
                    query.constrained,
                    query.split_edge,
                );
                continue;
            }

            // 2. Ensure no other constrained edge has both incident triangles inside `cavity`.
            let mut conflict_rm: Option<usize> = None;

            'conflict_check: for &tid in &cavity {
                let tri = self.tris[tid];

                for slot in 0..3 {
                    let [a, b] = tri_edge(tri.v, slot);
                    let ce = canonical_edge(a, b);

                    if query.constrained.contains_key(&ce)
                        && Some(ce) != query.split_edge
                        && let Some(nb) = tri.n[slot]
                        && cavity.contains(&nb)
                    {
                        if !seed_set.contains(&tid) {
                            conflict_rm = Some(tid);
                        } else if !seed_set.contains(&nb) {
                            conflict_rm = Some(nb);
                        } else {
                            return None;
                        }

                        break 'conflict_check;
                    }
                }
            }

            if let Some(rm) = conflict_rm {
                cavity.remove(&rm);
                self.keep_seed_component(
                    &mut cavity,
                    seed_set,
                    query.constrained,
                    query.split_edge,
                );
                continue;
            }

            // 3. Ensure no existing mesh vertex is swallowed inside `cavity`.
            let mut all_verts: BTreeSet<usize> = BTreeSet::new();
            let mut bnd_verts: BTreeSet<usize> = BTreeSet::new();

            for &tid in &cavity {
                for v in self.tris[tid].v {
                    all_verts.insert(v);
                }
            }

            for &([a, b], _) in &boundary {
                bnd_verts.insert(a);
                bnd_verts.insert(b);
            }

            let mut swallowed_rm: Option<usize> = None;

            for v in all_verts {
                if !bnd_verts.contains(&v) {
                    swallowed_rm = cavity
                        .iter()
                        .copied()
                        .find(|&tid| !seed_set.contains(&tid) && self.tris[tid].v.contains(&v));

                    swallowed_rm?;

                    break;
                }
            }

            if let Some(rm) = swallowed_rm {
                cavity.remove(&rm);
                self.keep_seed_component(
                    &mut cavity,
                    seed_set,
                    query.constrained,
                    query.split_edge,
                );
                continue;
            }

            // 4. Ensure the cavity boundary has no pinched vertices (`in_deg == out_deg == 1`).
            let mut out_deg: BTreeMap<usize, usize> = BTreeMap::new();
            let mut in_deg: BTreeMap<usize, usize> = BTreeMap::new();

            for &([a, b], _) in &boundary {
                *out_deg.entry(a).or_insert(0) += 1;
                *in_deg.entry(b).or_insert(0) += 1;
            }

            let mut pinch_rm: Option<usize> = None;

            for (&v, &od) in &out_deg {
                let id = in_deg.get(&v).copied().unwrap_or(0);

                if od != 1 || id != 1 {
                    pinch_rm = boundary.iter().find_map(|&([a, b], tid)| {
                        if (a == v || b == v) && !seed_set.contains(&tid) {
                            Some(tid)
                        } else {
                            None
                        }
                    });

                    pinch_rm?;

                    break;
                }
            }

            if let Some(rm) = pinch_rm {
                cavity.remove(&rm);
                self.keep_seed_component(
                    &mut cavity,
                    seed_set,
                    query.constrained,
                    query.split_edge,
                );
                continue;
            }

            return Some((cavity, boundary));
        }

        None
    }

    fn insert_point_bowyer_watson(
        &mut self,
        pts: &[[f64; 2]],
        p_idx: usize,
        constrained: &ConstrainedEdgeMap,
        split_edge: Option<[usize; 2]>,
        check_non_degen: bool,
    ) -> bool {
        let p = pts[p_idx];

        let Some(seeds) = self.collect_seed_triangles(pts, p, constrained, split_edge) else {
            return false;
        };

        let seed_set: BTreeSet<usize> = seeds.iter().copied().collect();
        let raw_cavity = self.expand_cavity_bfs(pts, p, &seeds, constrained, split_edge);

        let query = CavityQuery {
            pts,
            p,
            constrained,
            split_edge,
            check_non_degen,
        };

        let Some((cavity, boundary)) = self.shrink_cavity_to_star(&query, &seed_set, raw_cavity)
        else {
            return false;
        };

        let mut new_tris: Vec<[usize; 3]> = Vec::with_capacity(boundary.len());

        for ([a, b], _) in boundary {
            if Some(canonical_edge(a, b)) == split_edge {
                continue;
            }

            new_tris.push([a, b, p_idx]);
        }

        if new_tris.is_empty() {
            return false;
        }

        let dead_tris: Vec<usize> = cavity.into_iter().collect();
        let _ = self.replace_cavity(&dead_tris, &new_tris);

        true
    }

    /// Run Lawson Delaunay edge flips strictly on unconstrained interior diagonals of
    /// `cavity_tids`.
    fn lawson_flip_cavity(
        &mut self,
        pts: &[[f64; 2]],
        cavity_tids: Vec<usize>,
        constrained: &ConstrainedEdgeMap,
    ) {
        let mut cavity_set: BTreeSet<usize> = cavity_tids.into_iter().collect();
        let mut queue: VecDeque<[usize; 2]> = VecDeque::new();
        let mut in_queue: BTreeSet<[usize; 2]> = BTreeSet::new();

        for &tid in &cavity_set {
            let tri = self.tris[tid];

            for slot in 0..3 {
                let [u, v] = tri_edge(tri.v, slot);
                let ce = canonical_edge(u, v);

                if constrained.contains_key(&ce) {
                    continue;
                }

                if let Some(nb) = tri.n[slot]
                    && cavity_set.contains(&nb)
                    && tid < nb
                    && in_queue.insert(ce)
                {
                    queue.push_back(ce);
                }
            }
        }

        let max_flips = cavity_set
            .len()
            .saturating_mul(cavity_set.len())
            .saturating_mul(16)
            .saturating_add(64);

        let mut flips = 0_usize;

        while let Some(edge) = queue.pop_front() {
            in_queue.remove(&edge);

            if flips >= max_flips {
                break;
            }

            if constrained.contains_key(&edge) {
                continue;
            }

            // Locate the two alive triangles inside `cavity_set` sharing `edge`.
            let mut found_pair: Option<FlipQuad> = None;

            for &tid in &cavity_set {
                if !self.tris[tid].alive {
                    continue;
                }

                let tri = self.tris[tid];

                for slot in 0..3 {
                    let [u, v] = tri_edge(tri.v, slot);

                    if canonical_edge(u, v) != edge {
                        continue;
                    }

                    let Some(nb) = tri.n[slot] else {
                        continue;
                    };

                    if !cavity_set.contains(&nb) || !self.tris[nb].alive {
                        continue;
                    }

                    let w1 = tri.v[slot];
                    let Some(nb_slot) = self.tris[nb].n.iter().position(|&x| x == Some(tid)) else {
                        continue;
                    };
                    let w2 = self.tris[nb].v[nb_slot];

                    found_pair = Some(FlipQuad {
                        t1: tid,
                        t2: nb,
                        u,
                        v,
                        w1,
                        w2,
                    });
                    break;
                }

                if found_pair.is_some() {
                    break;
                }
            }

            let Some(FlipQuad {
                t1,
                t2,
                u,
                v,
                w1,
                w2,
            }) = found_pair
            else {
                continue;
            };

            let new_diag = canonical_edge(w1, w2);

            if constrained.contains_key(&new_diag) {
                continue;
            }

            // Flip only strictly convex quadrilaterals violating the exact in-circle criterion.
            if orient2d_exact(pts[u], pts[w2], pts[w1]) <= 0.0
                || orient2d_exact(pts[v], pts[w1], pts[w2]) <= 0.0
            {
                continue;
            }

            if incircle2d_exact(pts[u], pts[v], pts[w1], pts[w2]) <= 0.0 {
                continue;
            }

            let added = self.replace_cavity(&[t1, t2], &[[u, w2, w1], [v, w1, w2]]);
            cavity_set.remove(&t1);
            cavity_set.remove(&t2);

            for nt in added {
                cavity_set.insert(nt);
            }

            flips += 1;

            for qe in [
                canonical_edge(u, w2),
                canonical_edge(w2, v),
                canonical_edge(v, w1),
                canonical_edge(w1, u),
            ] {
                if !constrained.contains_key(&qe) && in_queue.insert(qe) {
                    queue.push_back(qe);
                }
            }
        }
    }

    /// Recover a single constrained segment `[a, b]` into the triangulation.
    ///
    /// Returns `Ok(Some(w))` if a strictly collinear mesh vertex `w` lies on the open segment
    /// `(a, b)` so the caller can split `[a, b]` into `[a, w]` and `[w, b]`, or `Ok(None)` once
    /// `[a, b]` is present in the triangulation.
    fn recover_single_edge(
        &mut self,
        pts: &[[f64; 2]],
        a: usize,
        b: usize,
        constrained: &ConstrainedEdgeMap,
    ) -> Result<Option<usize>, MeshError> {
        let target = canonical_edge(a, b);

        if self.edge_exists(target) {
            return Ok(None);
        }

        let pa = pts[a];
        let pb = pts[b];
        let ab = sub2(pb, pa);
        let ab_len_sq = dot2(ab, ab);

        let mut start_tri: Option<(usize, usize, usize)> = None;

        for (tid, tri) in self.tris.iter().enumerate() {
            if !tri.alive {
                continue;
            }

            let Some(pos) = tri.v.iter().position(|&v| v == a) else {
                continue;
            };

            let v1 = tri.v[(pos + 1) % 3];
            let v2 = tri.v[(pos + 2) % 3];

            if v1 == b || v2 == b {
                return Ok(None);
            }

            let o1 = orient2d_exact(pa, pb, pts[v1]);
            let o2 = orient2d_exact(pa, pb, pts[v2]);

            if o1 == 0.0 && dot2(sub2(pts[v1], pa), ab) > 0.0 && dist_sq2(pa, pts[v1]) < ab_len_sq {
                return Ok(Some(v1));
            }

            if o2 == 0.0 && dot2(sub2(pts[v2], pa), ab) > 0.0 && dist_sq2(pa, pts[v2]) < ab_len_sq {
                return Ok(Some(v2));
            }

            if o1 < 0.0 && o2 > 0.0 {
                start_tri = Some((tid, v1, v2));
                break;
            }
        }

        let Some((mut curr, mut v_lower, mut v_upper)) = start_tri else {
            return Err(MeshError::DegenerateCell { cell_index: 0 });
        };

        let mut crossed: Vec<usize> = vec![curr];
        let mut lower_chain: Vec<usize> = vec![a, v_lower];
        let mut upper_chain: Vec<usize> = vec![a, v_upper];

        let max_walk = self.tris.len() + 1;

        loop {
            if crossed.len() > max_walk {
                return Err(MeshError::DegenerateCell { cell_index: 0 });
            }

            let curr_tri = self.tris[curr];
            let mut exit_slot: Option<usize> = None;

            for slot in 0..3 {
                if tri_edge(curr_tri.v, slot) == [v_lower, v_upper] {
                    exit_slot = Some(slot);
                    break;
                }
            }

            let Some(slot) = exit_slot else {
                return Err(MeshError::DegenerateCell { cell_index: 0 });
            };

            let Some(next_tid) = curr_tri.n[slot] else {
                return Err(MeshError::DegenerateCell { cell_index: 0 });
            };

            if !self.tris[next_tid].alive {
                return Err(MeshError::DegenerateCell { cell_index: 0 });
            }

            crossed.push(next_tid);

            let Some(w) = self.tris[next_tid]
                .v
                .iter()
                .copied()
                .find(|&v| v != v_lower && v != v_upper)
            else {
                return Err(MeshError::DegenerateCell { cell_index: 0 });
            };

            if w == b {
                lower_chain.push(b);
                upper_chain.push(b);
                break;
            }

            let o = orient2d_exact(pa, pb, pts[w]);

            if o > 0.0 {
                upper_chain.push(w);
                v_upper = w;
                curr = next_tid;
            } else if o < 0.0 {
                lower_chain.push(w);
                v_lower = w;
                curr = next_tid;
            } else {
                return Ok(Some(w));
            }
        }

        let upper_poly: Vec<usize> = upper_chain.into_iter().rev().collect();

        let mut new_tris = triangulate_cavity_polygon(pts, lower_chain)?;
        let upper_tris = triangulate_cavity_polygon(pts, upper_poly)?;
        new_tris.extend(upper_tris);

        let added = self.replace_cavity(&crossed, &new_tris);
        self.lawson_flip_cavity(pts, added, constrained);

        Ok(None)
    }

    fn recover_constrained_edges(
        &mut self,
        pts: &[[f64; 2]],
        constrained: &mut ConstrainedEdgeMap,
    ) -> Result<(), MeshError> {
        let mut pending: VecDeque<[usize; 2]> = constrained.keys().copied().collect();
        let max_steps = pending.len().saturating_mul(8).saturating_add(64);
        let mut steps = 0_usize;

        while let Some([a, b]) = pending.pop_front() {
            if steps >= max_steps {
                return Err(MeshError::DegenerateCell { cell_index: 0 });
            }

            steps += 1;

            if let Some(w) = self.recover_single_edge(pts, a, b, constrained)? {
                let flags = constrained
                    .remove(&canonical_edge(a, b))
                    .unwrap_or(EDGE_INTERNAL);

                let e1 = canonical_edge(a, w);
                let e2 = canonical_edge(w, b);

                *constrained.entry(e1).or_insert(0) |= flags;
                *constrained.entry(e2).or_insert(0) |= flags;

                pending.push_front(e2);
                pending.push_front(e1);
            }
        }

        // Verify every constrained segment is present in the triangulation.
        for &edge in constrained.keys() {
            if !self.edge_exists(edge) {
                return Err(MeshError::DegenerateCell { cell_index: 0 });
            }
        }

        Ok(())
    }

    /// Remove all triangles touching super-triangle vertices and all triangles whose centroid is
    /// not strictly inside `outer` or lies inside any hole contour.
    fn filter_domain(
        &mut self,
        pts: &[[f64; 2]],
        super_start: usize,
        outer: &[[f64; 2]],
        holes: &[Vec<[f64; 2]>],
    ) {
        let super_end = super_start + 3;

        for tri in &mut self.tris {
            if !tri.alive {
                continue;
            }

            let [a, b, c] = tri.v;

            if (a >= super_start && a < super_end)
                || (b >= super_start && b < super_end)
                || (c >= super_start && c < super_end)
            {
                tri.alive = false;
                continue;
            }

            let pa = pts[a];
            let pb = pts[b];
            let pc = pts[c];
            let centroid = [(pa[0] + pb[0] + pc[0]) / 3.0, (pa[1] + pb[1] + pc[1]) / 3.0];

            if !point_in_domain(centroid, outer, holes) {
                tri.alive = false;
            }
        }

        // Clear neighbor pointers referencing discarded triangles and refresh free list / hint.
        let mut alive_flags: Vec<bool> = Vec::with_capacity(self.tris.len());

        for tri in &self.tris {
            alive_flags.push(tri.alive);
        }

        self.free_list.clear();
        self.hint = None;

        for (tid, tri) in self.tris.iter_mut().enumerate() {
            if !tri.alive {
                tri.n = [None; 3];
                self.free_list.push(tid);
                continue;
            }

            if self.hint.is_none() {
                self.hint = Some(tid);
            }

            for nb_slot in &mut tri.n {
                if let Some(nb) = *nb_slot
                    && !alive_flags[nb]
                {
                    *nb_slot = None;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Phase 7: Ruppert quality refinement
// ---------------------------------------------------------------------------

struct RuppertConfig {
    min_angle_deg: f64,
    max_area_si: Option<f64>,
    max_edge_si: Option<f64>,
    max_steiner_points: usize,
    min_feature_len: f64,
    dup_tol_sq: f64,
}

fn find_priority_segment(
    tri: &Triangulation2d,
    pts: &[[f64; 2]],
    constrained: &ConstrainedEdgeMap,
    failed_segments: &BTreeSet<[usize; 2]>,
    cfg: &RuppertConfig,
) -> Option<[usize; 2]> {
    let min_split_len = 2.0 * cfg.min_feature_len;
    let min_split_len_sq = min_split_len * min_split_len;
    let max_edge_limit_sq = cfg
        .max_edge_si
        .map(|lim| (lim * (1.0 + ENCROACH_REL_TOL)) * (lim * (1.0 + ENCROACH_REL_TOL)));

    let mut best: Option<(f64, [usize; 2])> = None;

    for t in &tri.tris {
        if !t.alive {
            continue;
        }

        for slot in 0..3 {
            let [a, b] = tri_edge(t.v, slot);
            let ce = canonical_edge(a, b);

            if !constrained.contains_key(&ce) || failed_segments.contains(&ce) {
                continue;
            }

            let len_sq = dist_sq2(pts[ce[0]], pts[ce[1]]);

            if len_sq <= min_split_len_sq {
                continue;
            }

            let opp = t.v[slot];
            let encroached = is_encroached_by(pts[ce[0]], pts[ce[1]], pts[opp]);
            let too_long = max_edge_limit_sq.is_some_and(|lim_sq| len_sq > lim_sq);

            if !encroached && !too_long {
                continue;
            }

            let is_better = match best {
                None => true,
                Some((best_len_sq, best_ce)) => {
                    len_sq > best_len_sq || (len_sq == best_len_sq && ce < best_ce)
                }
            };

            if is_better {
                best = Some((len_sq, ce));
            }
        }
    }

    best.map(|(_, ce)| ce)
}

#[derive(Clone, Copy)]
struct WorstTriCandidate {
    score: f64,
    area: f64,
    tid: usize,
    verts: [usize; 3],
}

fn find_worst_triangle(
    tri: &Triangulation2d,
    pts: &[[f64; 2]],
    skipped_tris: &BTreeSet<[usize; 3]>,
    cfg: &RuppertConfig,
) -> Option<(usize, [usize; 3])> {
    let mut best: Option<WorstTriCandidate> = None;

    for (tid, t) in tri.tris.iter().enumerate() {
        if !t.alive || skipped_tris.contains(&t.v) {
            continue;
        }

        let [v0, v1, v2] = t.v;
        let Some(m) = triangle_metrics_2d(pts[v0], pts[v1], pts[v2]) else {
            continue;
        };

        if m.min_edge <= cfg.min_feature_len {
            continue;
        }

        let mut score = 0.0_f64;

        if cfg.min_angle_deg > 0.0 && m.min_angle_deg < cfg.min_angle_deg {
            let angle_score = (cfg.min_angle_deg - m.min_angle_deg) / cfg.min_angle_deg + 1.0;
            score = Float::max(score, angle_score);
        }

        if let Some(max_a) = cfg.max_area_si
            && m.area > max_a
        {
            score = Float::max(score, m.area / max_a);
        }

        if let Some(max_e) = cfg.max_edge_si
            && m.max_edge > max_e
        {
            score = Float::max(score, m.max_edge / max_e);
        }

        if score <= 0.0 {
            continue;
        }

        let is_better = match best {
            None => true,
            Some(prev) => {
                score > prev.score
                    || (score == prev.score
                        && (m.area > prev.area || (m.area == prev.area && t.v < prev.verts)))
            }
        };

        if is_better {
            best = Some(WorstTriCandidate {
                score,
                area: m.area,
                tid,
                verts: t.v,
            });
        }
    }

    best.map(|cand| (cand.tid, cand.verts))
}

fn find_first_crossed_constrained_edge(
    pts: &[[f64; 2]],
    constrained: &ConstrainedEdgeMap,
    start: [f64; 2],
    end: [f64; 2],
) -> Option<[usize; 2]> {
    let mut best: Option<(f64, [usize; 2])> = None;

    for &edge in constrained.keys() {
        let a = pts[edge[0]];
        let b = pts[edge[1]];

        let o1 = orient2d_exact(start, end, a);
        let o2 = orient2d_exact(start, end, b);

        if (o1 > 0.0 && o2 > 0.0) || (o1 < 0.0 && o2 < 0.0) {
            continue;
        }

        let o3 = orient2d_exact(a, b, start);
        let o4 = orient2d_exact(a, b, end);

        if !((o3 > 0.0 && o4 <= 0.0) || (o3 < 0.0 && o4 >= 0.0)) {
            continue;
        }

        let half_o3 = 0.5 * o3;
        let half_o4 = 0.5 * o4;
        let denom = half_o3 - half_o4;

        if !denom.is_finite() || denom == 0.0 {
            continue;
        }

        let t = half_o3 / denom;

        if !t.is_finite() || t <= 0.0 || t > 1.0 {
            continue;
        }

        let is_closer = match best {
            None => true,
            Some((best_t, best_e)) => t < best_t || (t == best_t && edge < best_e),
        };

        if is_closer {
            best = Some((t, edge));
        }
    }

    best.map(|(_, edge)| edge)
}

fn try_split_constrained_edge(
    tri: &mut Triangulation2d,
    pts: &mut Vec<[f64; 2]>,
    constrained: &mut ConstrainedEdgeMap,
    edge: [usize; 2],
) -> bool {
    let [u, v] = edge;
    let pu = pts[u];
    let pv = pts[v];
    let mid = [f64::midpoint(pu[0], pv[0]), f64::midpoint(pu[1], pv[1])];

    if !mid[0].is_finite() || !mid[1].is_finite() || mid == pu || mid == pv {
        return false;
    }

    let m_idx = pts.len();
    pts.push(mid);

    if tri.insert_point_bowyer_watson(pts, m_idx, constrained, Some(edge), true) {
        let flags = constrained.remove(&edge).unwrap_or(EDGE_INTERNAL);

        *constrained.entry(canonical_edge(u, m_idx)).or_insert(0) |= flags;
        *constrained.entry(canonical_edge(m_idx, v)).or_insert(0) |= flags;

        true
    } else {
        pts.pop();
        false
    }
}

fn find_blocking_encroached_edge(
    pts: &[[f64; 2]],
    constrained: &ConstrainedEdgeMap,
    failed_segments: &BTreeSet<[usize; 2]>,
    bad_verts: [usize; 3],
    c: [f64; 2],
    min_split_len_sq: f64,
) -> Option<[usize; 2]> {
    let p0 = pts[bad_verts[0]];
    let p1 = pts[bad_verts[1]];
    let p2 = pts[bad_verts[2]];
    let centroid = [(p0[0] + p1[0] + p2[0]) / 3.0, (p0[1] + p1[1] + p2[1]) / 3.0];

    if let Some(wall) = find_first_crossed_constrained_edge(pts, constrained, centroid, c)
        && is_encroached_by(pts[wall[0]], pts[wall[1]], c)
        && dist_sq2(pts[wall[0]], pts[wall[1]]) > min_split_len_sq
        && !failed_segments.contains(&wall)
    {
        return Some(wall);
    }

    // Fallback: check whether `c` encroaches any constrained edge of `bad_verts` itself.
    let mut best: Option<(f64, [usize; 2])> = None;

    for slot in 0..3 {
        let [a, b] = tri_edge(bad_verts, slot);
        let ce = canonical_edge(a, b);

        if !constrained.contains_key(&ce) || failed_segments.contains(&ce) {
            continue;
        }

        let len_sq = dist_sq2(pts[ce[0]], pts[ce[1]]);

        if len_sq <= min_split_len_sq || !is_encroached_by(pts[ce[0]], pts[ce[1]], c) {
            continue;
        }

        let is_better = match best {
            None => true,
            Some((best_len_sq, best_ce)) => {
                len_sq > best_len_sq || (len_sq == best_len_sq && ce < best_ce)
            }
        };

        if is_better {
            best = Some((len_sq, ce));
        }
    }

    best.map(|(_, ce)| ce)
}

fn refine_ruppert(
    tri: &mut Triangulation2d,
    pts: &mut Vec<[f64; 2]>,
    constrained: &mut ConstrainedEdgeMap,
    outer: &[[f64; 2]],
    holes: &[Vec<[f64; 2]>],
    cfg: &RuppertConfig,
) {
    let min_split_len = 2.0 * cfg.min_feature_len;
    let min_split_len_sq = min_split_len * min_split_len;

    let mut failed_segments: BTreeSet<[usize; 2]> = BTreeSet::new();
    let mut skipped_tris: BTreeSet<[usize; 3]> = BTreeSet::new();

    let mut inserted = 0_usize;
    let max_loop_iters = cfg
        .max_steiner_points
        .saturating_mul(4)
        .saturating_add(tri.tris.len().saturating_mul(4))
        .saturating_add(256);

    for _ in 0..max_loop_iters {
        if inserted >= cfg.max_steiner_points {
            break;
        }

        // Priority 1: split encroached or oversized constrained segments at their exact midpoint.
        if let Some(edge) = find_priority_segment(tri, pts, constrained, &failed_segments, cfg) {
            if try_split_constrained_edge(tri, pts, constrained, edge) {
                inserted += 1;
                skipped_tris.clear();
            } else {
                failed_segments.insert(edge);
            }

            continue;
        }

        // Priority 2: refine the worst triangle violating angle, area, or edge-length bounds.
        let Some((bad_tid, bad_verts)) = find_worst_triangle(tri, pts, &skipped_tris, cfg) else {
            break;
        };

        let [v0, v1, v2] = bad_verts;
        let Some(c) = triangle_circumcenter_2d(pts[v0], pts[v1], pts[v2]) else {
            skipped_tris.insert(bad_verts);
            continue;
        };

        // If `c` falls outside the domain or lies on a constrained edge, split any encroached
        // blocking constrained edge instead.
        let seeds_opt = if point_in_domain(c, outer, holes) {
            tri.collect_seed_triangles(pts, c, constrained, None)
        } else {
            None
        };

        let Some(seeds) = seeds_opt else {
            if let Some(wall) = find_blocking_encroached_edge(
                pts,
                constrained,
                &failed_segments,
                bad_verts,
                c,
                min_split_len_sq,
            ) {
                if try_split_constrained_edge(tri, pts, constrained, wall) {
                    inserted += 1;
                    skipped_tris.clear();
                } else {
                    failed_segments.insert(wall);
                    skipped_tris.insert(bad_verts);
                }
            } else {
                skipped_tris.insert(bad_verts);
            }

            continue;
        };

        let seed_set: BTreeSet<usize> = seeds.iter().copied().collect();
        let raw_cavity = tri.expand_cavity_bfs(pts, c, &seeds, constrained, None);

        // If a constrained wall separates `bad_tid` from `c` (for example across a narrow gap in
        // a spiral or C-shape), handle the separating wall rather than inserting into a
        // disconnected region.
        if !raw_cavity.contains(&bad_tid) {
            if let Some(wall) = find_blocking_encroached_edge(
                pts,
                constrained,
                &failed_segments,
                bad_verts,
                c,
                min_split_len_sq,
            ) {
                if try_split_constrained_edge(tri, pts, constrained, wall) {
                    inserted += 1;
                    skipped_tris.clear();
                } else {
                    failed_segments.insert(wall);
                    skipped_tris.insert(bad_verts);
                }
            } else {
                skipped_tris.insert(bad_verts);
            }

            continue;
        }

        // Check whether `c` encroaches any visible constrained edge bordering `raw_cavity`.
        let mut best_encroached: Option<(f64, [usize; 2])> = None;
        let mut blocked_by_tiny_segment = false;

        for &tid in &raw_cavity {
            let t = tri.tris[tid];

            for slot in 0..3 {
                let [a, b] = tri_edge(t.v, slot);
                let ce = canonical_edge(a, b);

                if !constrained.contains_key(&ce) {
                    continue;
                }

                if !is_encroached_by(pts[ce[0]], pts[ce[1]], c) {
                    continue;
                }

                let len_sq = dist_sq2(pts[ce[0]], pts[ce[1]]);

                if len_sq <= min_split_len_sq || failed_segments.contains(&ce) {
                    blocked_by_tiny_segment = true;
                    continue;
                }

                let is_better = match best_encroached {
                    None => true,
                    Some((best_len_sq, best_ce)) => {
                        len_sq > best_len_sq || (len_sq == best_len_sq && ce < best_ce)
                    }
                };

                if is_better {
                    best_encroached = Some((len_sq, ce));
                }
            }
        }

        if let Some((_, enc_edge)) = best_encroached {
            if try_split_constrained_edge(tri, pts, constrained, enc_edge) {
                inserted += 1;
                skipped_tris.clear();
            } else {
                failed_segments.insert(enc_edge);
                skipped_tris.insert(bad_verts);
            }

            continue;
        }

        if blocked_by_tiny_segment {
            skipped_tris.insert(bad_verts);
            continue;
        }

        // Reject `c` if it duplicates any existing vertex on the cavity.
        let mut duplicates_vertex = false;

        for &tid in &raw_cavity {
            for v in tri.tris[tid].v {
                if dist_sq2(pts[v], c) <= cfg.dup_tol_sq {
                    duplicates_vertex = true;
                    break;
                }
            }

            if duplicates_vertex {
                break;
            }
        }

        if duplicates_vertex {
            skipped_tris.insert(bad_verts);
            continue;
        }

        let query = CavityQuery {
            pts,
            p: c,
            constrained,
            split_edge: None,
            check_non_degen: true,
        };

        let Some((cavity, boundary)) = tri.shrink_cavity_to_star(&query, &seed_set, raw_cavity)
        else {
            skipped_tris.insert(bad_verts);
            continue;
        };

        if !cavity.contains(&bad_tid) {
            skipped_tris.insert(bad_verts);
            continue;
        }

        let c_idx = pts.len();
        pts.push(c);

        let mut new_tris: Vec<[usize; 3]> = Vec::with_capacity(boundary.len());

        for ([a, b], _) in boundary {
            new_tris.push([a, b, c_idx]);
        }

        let dead_tris: Vec<usize> = cavity.into_iter().collect();
        let _ = tri.replace_cavity(&dead_tris, &new_tris);

        inserted += 1;
        skipped_tris.clear();
    }
}

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

/// Compute a 2D Constrained Delaunay Triangulation of `domain` with optional Ruppert quality
/// refinement, returning a validated counter-clockwise triangular [`Mesh`] in frame `F`.
///
/// The algorithm resolves all crossing and vertex-incident constrained segments into a conforming
/// Planar Straight-Line Graph, triangulates via exact-predicate Bowyer–Watson insertion, recovers
/// every constrained segment deterministically, filters out exterior and hole triangles, optionally
/// refines encroached segments and poor-quality triangles via Ruppert's algorithm, and compacts
/// surviving vertices with tagged outer and hole [`BoundaryFace`] edges.
///
/// # Errors
///
/// Returns:
/// - [`MeshError::NonFiniteCoordinate`] if `options.z_elevation`, `options.min_angle_deg`, or any
///   domain coordinate is `NaN` or infinite, or if enclosing super-triangle coordinates overflow,
/// - [`MeshError::NonPositiveSpacing`] if `options.min_angle_deg` is outside `0.0..=30.0`, or if
///   `options.max_area` or `options.max_edge_length` is `Some` and not finite and strictly
///   positive,
/// - [`MeshError::DegenerateCell`] if the outer or any hole contour is degenerate, constrained
///   edge recovery encounters a singular geometry, or mesh validation detects a degenerate
///   triangle,
/// - [`MeshError::EmptyMesh`] if no valid triangle survives domain filtering.
pub fn triangulate_cdt_2d<F>(
    domain: &Cdt2dDomain,
    options: &Cdt2dOptions,
) -> Result<Cdt2dResult<F>, MeshError> {
    // 1. Validate options.
    let z_si = options.z_elevation.into_si();

    if !z_si.is_finite() {
        return Err(MeshError::NonFiniteCoordinate);
    }

    if !options.min_angle_deg.is_finite() {
        return Err(MeshError::NonFiniteCoordinate);
    }

    if !(0.0..=30.0).contains(&options.min_angle_deg) {
        return Err(MeshError::NonPositiveSpacing);
    }

    let max_area_si = match options.max_area {
        Some(area) => {
            let v = area.into_si();

            if !v.is_finite() || v <= 0.0 {
                return Err(MeshError::NonPositiveSpacing);
            }

            Some(v)
        }
        None => None,
    };

    let max_edge_si = match options.max_edge_length {
        Some(len) => {
            let v = len.into_si();

            if !v.is_finite() || v <= 0.0 {
                return Err(MeshError::NonPositiveSpacing);
            }

            Some(v)
        }
        None => None,
    };

    // 2. Validate and extract all domain coordinates in SI meters.
    let outer_verts = domain.outer.vertices();

    if outer_verts.len() < 3 {
        return Err(MeshError::DegenerateCell { cell_index: 0 });
    }

    let mut outer_si: Vec<[f64; 2]> = Vec::with_capacity(outer_verts.len());

    for &[x, y] in outer_verts {
        let xs = x.into_si();
        let ys = y.into_si();

        if !xs.is_finite() || !ys.is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        outer_si.push([xs, ys]);
    }

    let mut holes_si: Vec<Vec<[f64; 2]>> = Vec::with_capacity(domain.holes.len());

    for hole in &domain.holes {
        let hv = hole.vertices();

        if hv.len() < 3 {
            return Err(MeshError::DegenerateCell { cell_index: 0 });
        }

        let mut poly: Vec<[f64; 2]> = Vec::with_capacity(hv.len());

        for &[x, y] in hv {
            let xs = x.into_si();
            let ys = y.into_si();

            if !xs.is_finite() || !ys.is_finite() {
                return Err(MeshError::NonFiniteCoordinate);
            }

            poly.push([xs, ys]);
        }

        holes_si.push(poly);
    }

    let mut segments_si: Vec<([f64; 2], [f64; 2])> =
        Vec::with_capacity(domain.constrained_segments.len());

    for &(a, b) in &domain.constrained_segments {
        let ax = a[0].into_si();
        let ay = a[1].into_si();
        let bx = b[0].into_si();
        let by = b[1].into_si();

        if !ax.is_finite() || !ay.is_finite() || !bx.is_finite() || !by.is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        segments_si.push(([ax, ay], [bx, by]));
    }

    let mut steiners_si: Vec<[f64; 2]> = Vec::with_capacity(domain.steiner_points.len());

    for &[x, y] in &domain.steiner_points {
        let xs = x.into_si();
        let ys = y.into_si();

        if !xs.is_finite() || !ys.is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        steiners_si.push([xs, ys]);
    }

    // 3. Planar Straight-Line Graph preprocessing (vertex merging + crossing/vertex splitting).
    let PslgData {
        mut pts,
        mut constrained,
        min_c,
        max_c,
        span,
        merge_tol,
    } = preprocess_pslg(&outer_si, &holes_si, &segments_si, &steiners_si)?;

    let n_pslg = pts.len();

    if n_pslg < 3 {
        return Err(MeshError::DegenerateCell { cell_index: 0 });
    }

    // 4. Exact Bowyer–Watson Delaunay triangulation inside a large enclosing super-triangle.
    let cx = f64::midpoint(min_c[0], max_c[0]);
    let cy = f64::midpoint(min_c[1], max_c[1]);
    let d = 64.0 * span;

    let s0 = [cx - 3.0 * d, cy - d];
    let s1 = [cx + 3.0 * d, cy - d];
    let s2 = [cx, cy + 3.0 * d];

    for p in [s0, s1, s2] {
        if !p[0].is_finite() || !p[1].is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }
    }

    let super_start = pts.len();
    pts.push(s0);
    pts.push(s1);
    pts.push(s2);

    let mut triangulation =
        Triangulation2d::with_super_triangle(super_start, super_start + 1, super_start + 2);

    let insertion_order = morton_order(&pts[..n_pslg], min_c, span);
    let empty_constraints: ConstrainedEdgeMap = BTreeMap::new();

    for p_idx in insertion_order {
        if !triangulation.insert_point_bowyer_watson(&pts, p_idx, &empty_constraints, None, false) {
            return Err(MeshError::DegenerateCell { cell_index: 0 });
        }
    }

    // 5. Deterministic Constrained Edge Recovery.
    triangulation.recover_constrained_edges(&pts, &mut constrained)?;

    // 6. Remove super-triangle cells and triangles outside `outer` or inside any hole.
    triangulation.filter_domain(&pts, super_start, &outer_si, &holes_si);

    // Prune constrained edges not belonging to any surviving triangle.
    let mut surviving_edges: BTreeSet<[usize; 2]> = BTreeSet::new();

    for tri in &triangulation.tris {
        if !tri.alive {
            continue;
        }

        for slot in 0..3 {
            let [a, b] = tri_edge(tri.v, slot);
            surviving_edges.insert(canonical_edge(a, b));
        }
    }

    if surviving_edges.is_empty() {
        return Err(MeshError::EmptyMesh);
    }

    constrained.retain(|edge, _| surviving_edges.contains(edge));

    // 7. Ruppert quality refinement.
    let needs_refinement = options.max_steiner_points > 0
        && (options.min_angle_deg > 0.0 || max_area_si.is_some() || max_edge_si.is_some());

    if needs_refinement {
        let mut min_feature_len = MIN_FEATURE_REL_TOL * span;

        if let Some(max_e) = max_edge_si {
            min_feature_len = Float::min(min_feature_len, 0.01 * max_e);
        }

        if let Some(max_a) = max_area_si {
            min_feature_len = Float::min(min_feature_len, 0.01 * Elementary::sqrt(max_a));
        }

        min_feature_len = Float::max(min_feature_len, 10.0 * merge_tol);

        let ruppert_cfg = RuppertConfig {
            min_angle_deg: options.min_angle_deg,
            max_area_si,
            max_edge_si,
            max_steiner_points: options.max_steiner_points,
            min_feature_len,
            dup_tol_sq: merge_tol * merge_tol,
        };

        refine_ruppert(
            &mut triangulation,
            &mut pts,
            &mut constrained,
            &outer_si,
            &holes_si,
            &ruppert_cfg,
        );
    }

    // 8. Compact surviving vertices, build cells, constrained edges, and tagged boundary edges.
    let mut used = vec![false; pts.len()];
    let mut surviving_tris: Vec<[usize; 3]> = Vec::new();

    for tri in &triangulation.tris {
        if tri.alive {
            let [a, b, c] = tri.v;

            used[a] = true;
            used[b] = true;
            used[c] = true;

            surviving_tris.push([a, b, c]);
        }
    }

    if surviving_tris.is_empty() {
        return Err(MeshError::EmptyMesh);
    }

    let mut remap: Vec<Option<usize>> = vec![None; pts.len()];
    let mut vertices: Vec<Point3<F>> = Vec::new();

    for (old_idx, &is_used) in used.iter().enumerate() {
        if is_used {
            let new_idx = vertices.len();
            remap[old_idx] = Some(new_idx);

            vertices.push(point_from_si([pts[old_idx][0], pts[old_idx][1], z_si]));
        }
    }

    let mut cells: Vec<Cell> = Vec::with_capacity(surviving_tris.len());
    let mut edge_half_edges: BTreeMap<[usize; 2], Vec<[usize; 2]>> = BTreeMap::new();

    for &[a, b, c] in &surviving_tris {
        let na = remap[a].ok_or(MeshError::EmptyMesh)?;
        let nb = remap[b].ok_or(MeshError::EmptyMesh)?;
        let nc = remap[c].ok_or(MeshError::EmptyMesh)?;

        cells.push(Cell::triangle([na, nb, nc], options.region));

        for [u, v] in [[na, nb], [nb, nc], [nc, na]] {
            edge_half_edges
                .entry(canonical_edge(u, v))
                .or_default()
                .push([u, v]);
        }
    }

    let mut constrained_edges: Vec<[usize; 2]> = Vec::new();
    let mut boundary_faces: Vec<BoundaryFace> = Vec::new();

    for (&[old_u, old_v], &flags) in &constrained {
        let (Some(nu), Some(nv)) = (remap[old_u], remap[old_v]) else {
            continue;
        };

        let ce = canonical_edge(nu, nv);

        let Some(half_edges) = edge_half_edges.get(&ce) else {
            continue;
        };

        constrained_edges.push(ce);

        let directed = if half_edges.len() == 1 {
            half_edges[0]
        } else {
            ce
        };

        if (flags & EDGE_OUTER) != 0 {
            boundary_faces.push(BoundaryFace::edge(directed, options.boundary_tag));
        } else if (flags & EDGE_HOLE) != 0 {
            boundary_faces.push(BoundaryFace::edge(directed, options.hole_boundary_tag));
        }
    }

    constrained_edges.sort_unstable();
    constrained_edges.dedup();

    let mesh = Mesh::new(vertices, cells, boundary_faces)?;
    let quality = tri_quality_report(&mesh)?;

    Ok(Cdt2dResult {
        mesh,
        constrained_edges,
        quality,
    })
}
