//! Pure-Rust conforming 2D CDT, 3D Bowyer–Watson tetrahedralization, sliver exudation, and
//! Rivara longest-edge h-adaptive refinement.
//!
//! All mesh generation and refinement routines are `#![no_std]` + `alloc` and
//! `#![forbid(unsafe_code)]`, using exact adaptive Shewchuk geometric predicates
//! ([`orient2d_exact`], [`incircle2d_exact`], [`orient3d_exact`], [`insphere3d_exact`]) and
//! producing validated right-handed [`crate::Mesh`]es with zero inverted elements.

mod cdt2d;
mod predicates;
mod refine;
mod tet3d;

pub use cdt2d::{Cdt2dDomain, Cdt2dOptions, Cdt2dResult, triangulate_cdt_2d};
pub use predicates::{
    TetMeshQualityReport, TetQuality, TriMeshQualityReport, TriQuality, incircle2d_exact,
    insphere3d_exact, orient2d_exact, orient3d_exact, tet_quality_report, tri_quality_report,
};
pub use refine::{
    RefinementOptions, RefinementReport, refine_tetrahedra_rivara, refine_triangles_rivara,
};
pub use tet3d::{
    PdkStackLayer3D, SurfacePlc3D, TetGenOptions, TetGenResult, exude_slivers_3d,
    mesh_pdk_layer_stack_3d, tetrahedralize_point_cloud_3d, tetrahedralize_surface_plc_3d,
};
