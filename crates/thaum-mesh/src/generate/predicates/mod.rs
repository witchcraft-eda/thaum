//! Exact adaptive floating-point geometric predicates and 2D/3D mesh quality diagnostics.
//!
//! All orientation, in-circle, and in-sphere predicates combine a fast floating-point filter with
//! exact Shewchuk non-overlapping expansion arithmetic (`two_sum`, `two_diff`, `two_prod` via FMA)
//! so every geometric decision in 2D CDT, 3D Bowyer–Watson tetrahedralization, boundary recovery,
//! and sliver exudation has a provably exact sign with `#![forbid(unsafe_code)]`.

mod exact;
mod expansion;
mod quality;
#[cfg(test)]
mod tests;

pub(crate) use exact::{dot_diff_exact, orient3d_vec_exact, triangle_solid_angle};
pub use exact::{incircle2d_exact, insphere3d_exact, orient2d_exact, orient3d_exact};
pub use quality::{
    TetMeshQualityReport, TetQuality, TriMeshQualityReport, TriQuality, tet_quality_report,
    tri_quality_report,
};
pub(crate) use quality::{
    canonical_edge, canonical_edge_len_sq, compare_edge_length_tiebreak, compute_tet_quality,
    compute_tri_quality,
};
