//! Pure-Rust 2D Constrained Delaunay Triangulation (CDT) with holes, internal constrained
//! segments, crossing-segment resolution, and Ruppert quality refinement.
//!
//! This module implements a `#![no_std]`-compatible, `#![forbid(unsafe_code)]` 2D CDT pipeline
//! built on exact adaptive geometric predicates
//! ([`orient2d_exact`](super::orient2d_exact), [`incircle2d_exact`](super::incircle2d_exact)):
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

mod geom;
mod recovery;
mod ruppert;
mod triangulation;

use alloc::collections::BTreeMap;
use alloc::vec::Vec;
use core::fmt;

use thaum::Coordinate;
use thaum::f64::{Area, Length};

use geom::{PslgData, preprocess_pslg};
use ruppert::{RuppertConfig, assemble_cdt_result, refine_ruppert};
use triangulation::{Triangulation2d, morton_order};

use crate::extrude::Polygon2D;
use crate::generate::predicates::TriMeshQualityReport;
use crate::mesh::{BoundaryTag, Mesh, MeshError, RegionId};

pub(crate) use geom::point_in_polygon_2d;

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
// Public entry point
// ---------------------------------------------------------------------------

/// Compute a 2D Constrained Delaunay Triangulation of `domain` with optional Ruppert quality
/// refinement, returning a validated counter-clockwise triangular [`Mesh`] in frame `F`.
///
/// The algorithm resolves all crossing and vertex-incident constrained segments into a conforming
/// Planar Straight-Line Graph, triangulates via exact-predicate Bowyer–Watson insertion, recovers
/// every constrained segment deterministically, filters out exterior and hole triangles, optionally
/// refines encroached segments and poor-quality triangles via Ruppert's algorithm, and compacts
/// surviving vertices with tagged outer and hole [`BoundaryFace`](crate::mesh::BoundaryFace) edges.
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
    triangulation.prune_constrained_edges(&mut constrained)?;

    // 7. Ruppert quality refinement.
    if let Some(ruppert_cfg) =
        RuppertConfig::from_options(options, max_area_si, max_edge_si, span, merge_tol)
    {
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
    assemble_cdt_result(&triangulation, &pts, &constrained, z_si, options)
}
