//! Pure-Rust 3D Bowyer–Watson Delaunay tetrahedralization, PLC boundary recovery, multi-layer
//! PDK stack meshing, and volume-preserving sliver exudation.
//!
//! All algorithms are `#![no_std]` + `alloc` and `#![forbid(unsafe_code)]`, using exact adaptive
//! predicates from [`super::predicates`] and producing validated right-handed tetrahedral
//! [`crate::Mesh`]es with zero inverted elements.

mod bowyer_watson;
mod exudation;
mod pdk_stack;
mod plc;

pub use bowyer_watson::{tetrahedralize_point_cloud_3d, tetrahedralize_surface_plc_3d};
pub use exudation::exude_slivers_3d;
pub use pdk_stack::{PdkStackLayer3D, mesh_pdk_layer_stack_3d};
pub use plc::{SurfacePlc3D, TetGenOptions, TetGenResult};
