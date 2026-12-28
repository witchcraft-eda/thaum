//! Structured and unstructured 1D/2D/3D finite-element meshes with physical units and frame tags.

mod geometry;
#[cfg(feature = "serde")]
mod serde_impl;
mod structured;
mod types;
mod unstructured;

pub(crate) use geometry::{
    DEGENERACY_REL_TOL, cross3, dot3, hex_kuhn_tets, norm3, point_from_si, point_si, sub3,
    tet_signed_volume_si, triangle_area_si,
};
pub use structured::{StructuredGrid1D, StructuredGrid2D, StructuredGrid3D};
pub use types::{
    BoundaryFace, BoundaryTag, BoundaryVertices, Cell, CellKind, CellVertices, MeshError, RegionId,
};
pub use unstructured::Mesh;
