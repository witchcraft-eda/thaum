//! Multi-layer 2.5D PDK mask stack specification and conforming 3D tetrahedral stack mesher.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;

use thaum::f64::Length;
use thaum::{Coordinate, Float, Magnitude};

use super::exudation::exude_slivers_3d;
use super::plc::TetGenResult;
use crate::extrude::{Polygon2D, check_watertight_surface, dompierre_prism_tets};
use crate::generate::cdt2d::{Cdt2dDomain, Cdt2dOptions, point_in_polygon_2d, triangulate_cdt_2d};
use crate::generate::predicates::{canonical_edge, tet_quality_report};
use crate::mesh::{
    BoundaryFace, BoundaryTag, Cell, CellVertices, Mesh, MeshError, RegionId, point_from_si,
    point_si,
};

const GEOM_REL_TOL: f64 = 1e-12;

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
