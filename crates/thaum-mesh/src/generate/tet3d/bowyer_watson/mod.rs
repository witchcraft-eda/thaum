//! 3D Bowyer–Watson incremental Delaunay tetrahedralization engine, bistellar boundary recovery
//! flips, mesh extraction, and point-cloud / PLC tetrahedralization entry points.

mod engine;
mod flips;
mod hilbert;
mod recovery;
mod symbolic;
#[cfg(test)]
mod tests;

pub(super) use engine::{sorted_face_key, tet_outward_faces};
pub use recovery::{tetrahedralize_point_cloud_3d, tetrahedralize_surface_plc_3d};
