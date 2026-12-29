//! Complete 2D $hp$-Adaptive Mesh Refinement (`hp`-AMR) framework: non-conforming quadtree mesh
//! with 2:1 balance and coarsening ([`AmrQuadMesh`]), exact hanging-node and variable-order
//! prolongation/restriction constraint operators ($P$, $P^\top A P$, [`AmrDofSpace`]), Kelly /
//! residual face-jump a-posteriori error estimation + Dörfler marking + Legendre smoothness
//! indicators, and an end-to-end [`HpAmrSolver`].
//!
//! All modules are `#![no_std]` + `alloc` and `#![forbid(unsafe_code)]`.

mod constraints;
mod estimator;
mod quadtree;
mod solver;

pub use constraints::AmrDofSpace;
pub use estimator::{
    KellyEstimate, dorfler_mark, estimate_kelly_residual_error, estimate_legendre_smoothness,
    mark_for_coarsening,
};
pub use quadtree::{AmrQuadCell, AmrQuadMesh, FaceAdjacency, FaceNeighbor, QuadSide};
pub use solver::{AmrStrategy, HpAmrConfig, HpAmrResult, HpAmrSolver, HpAmrStepReport};
