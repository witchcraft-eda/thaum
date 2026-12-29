//! High-order spectral-element (`p`-FEM) matrix-free sum-factorization and Low-Order-Refined
//! (`LOR`) preconditioning on 2D quadrilateral and 3D hexahedral meshes (`p = 1..=6`).
//!
//! All Gauss–Lobatto–Legendre (`GLL`) collocation rules, tensor-product mesh topology builders,
//! $O(p^{d+1})$ matrix-free sum-factorization operators, and spectrally equivalent `LOR`
//! preconditioners are `#![no_std]` + `alloc` and `#![forbid(unsafe_code)]`, performing zero heap
//! allocations (`alloc_count == 0`) inside warm operator evaluations.

mod gll;
mod lor;
mod mesh;
mod operator;

/// Minimum supported spectral-element polynomial order (`p = 1`).
pub const MIN_SPECTRAL_ORDER: usize = 1;

/// Maximum supported spectral-element polynomial order (`p = 6`).
pub const MAX_SPECTRAL_ORDER: usize = 6;

/// Maximum 1D Gauss–Lobatto–Legendre node count (`p + 1 = 7`).
pub const MAX_GLL_NODES_1D: usize = MAX_SPECTRAL_ORDER + 1;

pub use gll::GllRule1D;
pub use lor::{
    IdentitySpectralPreconditioner, JacobiSpectralPreconditioner, LorBackend, LorPreconditioner2D,
    LorPreconditioner3D, SpectralLinearOperator, SpectralPreconditioner, solve_spectral_pcg,
    solve_spectral_pcg_into,
};
pub use mesh::{HexSpectralMesh, QuadSpectralMesh};
pub use operator::{
    SpectralElementOperator2D, SpectralElementOperator3D, SumFactorWorkspace,
    assemble_spectral_load_2d, assemble_spectral_load_3d, spectral_solution_errors_2d,
    spectral_solution_errors_3d,
};
