//! 2D and 3D mesh quality diagnostics and deterministic edge-length tie-breaking.

use core::cmp::Ordering;

use thaum::f64::{Area, Length, Volume};
use thaum::{Coordinate, Elementary, Float, Magnitude};

use crate::mesh::{
    CellVertices, Mesh, MeshError, cross3, dot3, norm3, point_si, sub3, tet_signed_volume_si,
    triangle_area_si,
};

use super::exact::{orient2d_exact, orient3d_exact};

const RAD_TO_DEG: f64 = 180.0 / core::f64::consts::PI;

/// Per-element geometric quality metrics for a 2D triangle.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TriQuality {
    /// Positive physical area of the triangle.
    pub area: Area,
    /// Minimum interior angle in degrees `(0, 60]`.
    pub min_angle_deg: f64,
    /// Maximum interior angle in degrees `[60, 180)`.
    pub max_angle_deg: f64,
    /// Shortest edge physical length.
    pub min_edge: Length,
    /// Longest edge physical length.
    pub max_edge: Length,
    /// Edge-length aspect ratio `max_edge / min_edge >= 1.0`.
    pub aspect_ratio: f64,
}

/// Aggregate geometric quality report across all triangles of a 2D triangular [`Mesh`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TriMeshQualityReport {
    /// Total number of triangular elements analyzed.
    pub triangle_count: usize,
    /// Number of triangles with non-positive XY orientation (`<= 0`, should be `0`).
    pub inverted_count: usize,
    /// Minimum interior angle across the entire mesh (degrees).
    pub min_angle_deg: f64,
    /// Maximum interior angle across the entire mesh (degrees).
    pub max_angle_deg: f64,
    /// Minimum triangle physical area.
    pub min_area: Area,
    /// Maximum triangle physical area.
    pub max_area: Area,
    /// Shortest edge physical length across the mesh.
    pub min_edge: Length,
    /// Longest edge physical length across the mesh.
    pub max_edge: Length,
    /// Maximum edge-length aspect ratio across all triangles.
    pub max_aspect_ratio: f64,
}

/// Per-element geometric quality metrics for a 3D tetrahedron.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TetQuality {
    /// Signed physical volume (`> 0` for positive right-handed Jacobian).
    pub signed_volume: Volume,
    /// Minimum dihedral angle across all 6 edges, in degrees `(0, 70.53]`.
    pub min_dihedral_deg: f64,
    /// Maximum dihedral angle across all 6 edges, in degrees `[70.53, 180)`.
    pub max_dihedral_deg: f64,
    /// Normalized radius ratio `3 * r_in / R_circ` in `(0, 1]` (`1.0` for regular tetrahedron).
    pub radius_ratio: f64,
    /// Shortest edge physical length across all 6 edges.
    pub min_edge: Length,
    /// Longest edge physical length across all 6 edges.
    pub max_edge: Length,
    /// Edge-length aspect ratio `max_edge / min_edge >= 1.0`.
    pub aspect_ratio: f64,
}

/// Aggregate geometric quality report across all tetrahedra of a 3D tetrahedral [`Mesh`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TetMeshQualityReport {
    /// Total number of tetrahedral elements analyzed.
    pub tet_count: usize,
    /// Number of tetrahedra with non-positive signed Jacobian volume (`<= 0`, should be `0`).
    pub inverted_count: usize,
    /// Worst (smallest) dihedral angle across all tetrahedra, in degrees.
    pub min_dihedral_deg: f64,
    /// Largest dihedral angle across all tetrahedra, in degrees.
    pub max_dihedral_deg: f64,
    /// Worst (smallest) normalized radius ratio `3 * r_in / R_circ` across all tetrahedra.
    pub min_radius_ratio: f64,
    /// Smallest absolute tetrahedral physical volume.
    pub min_volume: Volume,
    /// Largest absolute tetrahedral physical volume.
    pub max_volume: Volume,
    /// Shortest edge physical length across all tetrahedra.
    pub min_edge: Length,
    /// Longest edge physical length across all tetrahedra.
    pub max_edge: Length,
    /// Largest edge-length aspect ratio `max_edge / min_edge` across all tetrahedra.
    pub max_aspect_ratio: f64,
}

/// Compute exact geometric quality metrics for a 3D triangle `[p0, p1, p2]`.
pub(crate) fn compute_tri_quality(p0: [f64; 3], p1: [f64; 3], p2: [f64; 3]) -> Option<TriQuality> {
    let area = triangle_area_si(p0, p1, p2)?;

    let e01 = sub3(p1, p0);
    let e12 = sub3(p2, p1);
    let e20 = sub3(p0, p2);

    let l01 = norm3(e01);
    let l12 = norm3(e12);
    let l20 = norm3(e20);

    let min_e = Float::min(l01, Float::min(l12, l20));
    let max_e = Float::max(l01, Float::max(l12, l20));

    if min_e <= 0.0 || !max_e.is_finite() {
        return None;
    }

    let cos0 = Float::clamp(dot3(e01, sub3(p2, p0)) / (l01 * l20), -1.0, 1.0);
    let cos1 = Float::clamp(dot3(sub3(p0, p1), e12) / (l01 * l12), -1.0, 1.0);
    let cos2 = Float::clamp(dot3(sub3(p1, p2), e20) / (l12 * l20), -1.0, 1.0);

    let a0 = Elementary::acos(cos0) * RAD_TO_DEG;
    let a1 = Elementary::acos(cos1) * RAD_TO_DEG;
    let a2 = Elementary::acos(cos2) * RAD_TO_DEG;

    let min_angle_deg = Float::min(a0, Float::min(a1, a2));
    let max_angle_deg = Float::max(a0, Float::max(a1, a2));

    Some(TriQuality {
        area: Area::from_si(area),
        min_angle_deg,
        max_angle_deg,
        min_edge: Length::from_si(min_e),
        max_edge: Length::from_si(max_e),
        aspect_ratio: max_e / min_e,
    })
}

/// Compute exact geometric quality metrics (signed volume, all 6 dihedral angles, radius ratio,
/// edge lengths, and aspect ratio) for tetrahedron `[p0, p1, p2, p3]`.
pub(crate) fn compute_tet_quality(
    p0: [f64; 3],
    p1: [f64; 3],
    p2: [f64; 3],
    p3: [f64; 3],
) -> Option<TetQuality> {
    let signed_vol = tet_signed_volume_si(p0, p1, p2, p3)?;
    let abs_vol = Magnitude::abs(signed_vol);

    let edges = [
        norm3(sub3(p1, p0)),
        norm3(sub3(p2, p0)),
        norm3(sub3(p3, p0)),
        norm3(sub3(p2, p1)),
        norm3(sub3(p3, p1)),
        norm3(sub3(p3, p2)),
    ];

    let mut min_e = f64::INFINITY;
    let mut max_e = 0.0_f64;

    for l in edges {
        min_e = Float::min(min_e, l);
        max_e = Float::max(max_e, l);
    }

    if min_e <= 0.0 || !max_e.is_finite() {
        return None;
    }

    // Outward face normals (flipped if tet is negatively oriented so normals always point outward).
    let sign = if signed_vol >= 0.0 { 1.0 } else { -1.0 };

    // For positively oriented [p0, p1, p2, p3]:
    // face opp p0: [p1, p2, p3] -> (p2-p1) x (p3-p1) points outward
    // face opp p1: [p0, p3, p2] -> (p3-p0) x (p2-p0) points outward
    // face opp p2: [p0, p1, p3] -> (p1-p0) x (p3-p0) points outward
    // face opp p3: [p0, p2, p1] -> (p2-p0) x (p1-p0) points outward
    let raw_normals = [
        cross3(sub3(p2, p1), sub3(p3, p1)).map(|v| sign * v),
        cross3(sub3(p3, p0), sub3(p2, p0)).map(|v| sign * v),
        cross3(sub3(p1, p0), sub3(p3, p0)).map(|v| sign * v),
        cross3(sub3(p2, p0), sub3(p1, p0)).map(|v| sign * v),
    ];

    let mut unit_normals = [[0.0_f64; 3]; 4];
    let mut area_sum = 0.0_f64;

    for i in 0..4 {
        let double_area = norm3(raw_normals[i]);

        if !double_area.is_finite() || double_area <= 0.0 {
            return None;
        }

        area_sum += 0.5 * double_area;
        unit_normals[i] = raw_normals[i].map(|v| v / double_area);
    }

    let mut min_dihedral_deg = 180.0_f64;
    let mut max_dihedral_deg = 0.0_f64;

    for i in 0..4 {
        for j in (i + 1)..4 {
            let cos_theta = Float::clamp(-dot3(unit_normals[i], unit_normals[j]), -1.0, 1.0);
            let deg = Elementary::acos(cos_theta) * RAD_TO_DEG;

            min_dihedral_deg = Float::min(min_dihedral_deg, deg);
            max_dihedral_deg = Float::max(max_dihedral_deg, deg);
        }
    }

    // Exact circumradius via Crelle's formula:
    //   R = sqrt(p*(p - a*a')*(p - b*b')*(p - c*c')) / (6 * V)
    // where (a, a'), (b, b'), (c, c') are the 3 opposite edge pairs.
    let aa = edges[0] * edges[5]; // (01) * (23)
    let bb = edges[1] * edges[4]; // (02) * (13)
    let cc = edges[2] * edges[3]; // (03) * (12)
    let semi = 0.5 * (aa + bb + cc);
    let crelle_sq = Float::max(0.0, semi * (semi - aa) * (semi - bb) * (semi - cc));
    let circumradius = Elementary::sqrt(crelle_sq) / (6.0 * abs_vol);
    let inradius = 3.0 * abs_vol / area_sum;

    let radius_ratio = if circumradius > 0.0 && circumradius.is_finite() {
        Float::clamp(3.0 * inradius / circumradius, 0.0, 1.0)
    } else {
        0.0
    };

    Some(TetQuality {
        signed_volume: Volume::from_si(signed_vol),
        min_dihedral_deg,
        max_dihedral_deg,
        radius_ratio,
        min_edge: Length::from_si(min_e),
        max_edge: Length::from_si(max_e),
        aspect_ratio: max_e / min_e,
    })
}

/// Compute aggregate geometric quality diagnostics for a 2D triangular [`Mesh`].
///
/// # Errors
///
/// Returns [`MeshError::UnsupportedCellKind`] if any cell is not a [`crate::CellKind::Triangle`],
/// or [`MeshError::DegenerateCell`] if any triangle is degenerate.
pub fn tri_quality_report<F>(mesh: &Mesh<F>) -> Result<TriMeshQualityReport, MeshError> {
    let vertices = mesh.vertices();

    let mut inverted_count = 0_usize;
    let mut min_angle_deg = 180.0_f64;
    let mut max_angle_deg = 0.0_f64;
    let mut min_area = f64::INFINITY;
    let mut max_area = 0.0_f64;
    let mut min_edge = f64::INFINITY;
    let mut max_edge = 0.0_f64;
    let mut max_aspect_ratio = 0.0_f64;

    for (cell_index, cell) in mesh.cells().iter().enumerate() {
        let [i0, i1, i2] = match cell.vertices {
            CellVertices::Triangle(idx) => idx,
            _ => {
                return Err(MeshError::UnsupportedCellKind {
                    expected: "Triangle",
                    actual: cell.kind(),
                });
            }
        };

        let p0 = point_si(vertices[i0]);
        let p1 = point_si(vertices[i1]);
        let p2 = point_si(vertices[i2]);

        if orient2d_exact([p0[0], p0[1]], [p1[0], p1[1]], [p2[0], p2[1]]) <= 0.0 {
            inverted_count += 1;
        }

        let q = compute_tri_quality(p0, p1, p2).ok_or(MeshError::DegenerateCell { cell_index })?;

        min_angle_deg = Float::min(min_angle_deg, q.min_angle_deg);
        max_angle_deg = Float::max(max_angle_deg, q.max_angle_deg);
        min_area = Float::min(min_area, q.area.into_si());
        max_area = Float::max(max_area, q.area.into_si());
        min_edge = Float::min(min_edge, q.min_edge.into_si());
        max_edge = Float::max(max_edge, q.max_edge.into_si());
        max_aspect_ratio = Float::max(max_aspect_ratio, q.aspect_ratio);
    }

    Ok(TriMeshQualityReport {
        triangle_count: mesh.cell_count(),
        inverted_count,
        min_angle_deg,
        max_angle_deg,
        min_area: Area::from_si(min_area),
        max_area: Area::from_si(max_area),
        min_edge: Length::from_si(min_edge),
        max_edge: Length::from_si(max_edge),
        max_aspect_ratio,
    })
}

/// Compute aggregate geometric quality diagnostics for a 3D tetrahedral [`Mesh`].
///
/// # Errors
///
/// Returns [`MeshError::UnsupportedCellKind`] if any cell is not a
/// [`crate::CellKind::Tetrahedron`], or [`MeshError::DegenerateCell`] if any tetrahedron is
/// degenerate.
pub fn tet_quality_report<F>(mesh: &Mesh<F>) -> Result<TetMeshQualityReport, MeshError> {
    let vertices = mesh.vertices();

    let mut inverted_count = 0_usize;
    let mut min_dihedral_deg = 180.0_f64;
    let mut max_dihedral_deg = 0.0_f64;
    let mut min_radius_ratio = 1.0_f64;
    let mut min_volume = f64::INFINITY;
    let mut max_volume = 0.0_f64;
    let mut min_edge = f64::INFINITY;
    let mut max_edge = 0.0_f64;
    let mut max_aspect_ratio = 0.0_f64;

    for (cell_index, cell) in mesh.cells().iter().enumerate() {
        let [i0, i1, i2, i3] = match cell.vertices {
            CellVertices::Tetrahedron(idx) => idx,
            _ => {
                return Err(MeshError::UnsupportedCellKind {
                    expected: "Tetrahedron",
                    actual: cell.kind(),
                });
            }
        };

        let p0 = point_si(vertices[i0]);
        let p1 = point_si(vertices[i1]);
        let p2 = point_si(vertices[i2]);
        let p3 = point_si(vertices[i3]);

        if orient3d_exact(p0, p1, p2, p3) <= 0.0 {
            inverted_count += 1;
        }

        let q =
            compute_tet_quality(p0, p1, p2, p3).ok_or(MeshError::DegenerateCell { cell_index })?;

        let abs_v = Magnitude::abs(q.signed_volume.into_si());

        min_dihedral_deg = Float::min(min_dihedral_deg, q.min_dihedral_deg);
        max_dihedral_deg = Float::max(max_dihedral_deg, q.max_dihedral_deg);
        min_radius_ratio = Float::min(min_radius_ratio, q.radius_ratio);
        min_volume = Float::min(min_volume, abs_v);
        max_volume = Float::max(max_volume, abs_v);
        min_edge = Float::min(min_edge, q.min_edge.into_si());
        max_edge = Float::max(max_edge, q.max_edge.into_si());
        max_aspect_ratio = Float::max(max_aspect_ratio, q.aspect_ratio);
    }

    Ok(TetMeshQualityReport {
        tet_count: mesh.cell_count(),
        inverted_count,
        min_dihedral_deg,
        max_dihedral_deg,
        min_radius_ratio,
        min_volume: Volume::from_si(min_volume),
        max_volume: Volume::from_si(max_volume),
        min_edge: Length::from_si(min_edge),
        max_edge: Length::from_si(max_edge),
        max_aspect_ratio,
    })
}

/// Canonical squared length of undirected edge `[u, v]` evaluated in canonical index order so
/// every adjacent cell computes bit-identical IEEE-754 bits.
#[inline]
pub(crate) fn canonical_edge_len_sq(pts: &[[f64; 3]], u: usize, v: usize) -> f64 {
    let [a, b] = canonical_edge(u, v);
    let d = sub3(pts[b], pts[a]);

    dot3(d, d)
}

/// Deterministic strict total order on edges by `(canonical_len_sq, canonical_pair)` so Rivara
/// longest-edge propagation paths are provably acyclic and agree identically across all adjacent
/// cells sharing an edge.
#[inline]
pub(crate) fn compare_edge_length_tiebreak(
    len_sq_a: f64,
    edge_a: [usize; 2],
    len_sq_b: f64,
    edge_b: [usize; 2],
) -> Ordering {
    let ca = canonical_edge(edge_a[0], edge_a[1]);
    let cb = canonical_edge(edge_b[0], edge_b[1]);

    len_sq_a.total_cmp(&len_sq_b).then_with(|| ca.cmp(&cb))
}

/// Canonical undirected edge `[min(u, v), max(u, v)]`.
#[inline]
pub(crate) const fn canonical_edge(u: usize, v: usize) -> [usize; 2] {
    if u < v { [u, v] } else { [v, u] }
}
