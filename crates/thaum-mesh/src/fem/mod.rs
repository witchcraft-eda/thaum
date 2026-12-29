//! Discrete Exterior Calculus (`DEC`) Hodge stars and typed 3D finite-element spaces
//! (`H^1` `P1`/`P2`, `H(curl)` 1st/2nd-order Nédélec, and `H(div)` Raviart–Thomas `RT_0`) with
//! Hiptmair–Xu `AMS` discrete gradient/prolongation export.
//!
//! All bases, quadrature rules, sparse CSR assemblers, and iterative solvers are `#![no_std]` +
//! `alloc` and `#![forbid(unsafe_code)]`, forming the pure-Rust finite-element foundation for 3D
//! Maxwell electromagnetics and electro-thermal/MEMS simulation.

mod assemble;
mod basis;
pub mod coloring;
#[cfg(feature = "linalg")]
pub mod gemmstone_bridge;
mod sparse;
pub mod spectral_elem;

pub use assemble::{
    AmsOperatorData, DecHodgeStars, assemble_dec_hodge_stars, assemble_h1_load,
    assemble_h1_stiffness_and_mass, assemble_nedelec_curl_curl_and_mass, assemble_nedelec_load,
    assemble_raviart_thomas_div_and_mass, assemble_raviart_thomas_load, build_ams_operator_data,
    exterior_boundary_entities, h1_boundary_dofs, h1_dof_count, h1_solution_errors,
    nedelec_boundary_dofs, nedelec_dof_count, nedelec_solution_errors,
    raviart_thomas_boundary_dofs, raviart_thomas_dof_count, raviart_thomas_solution_errors,
};
pub use basis::{
    H1Order, NedelecOrder, TET_LOCAL_EDGES, TET_LOCAL_FACES, TetGeometry, TetQuadPoint,
    TetQuadratureOrder, h1_basis_gradients, h1_basis_values, h1_element_stiffness_and_mass,
    nedelec_basis_values_and_curls, nedelec_element_curl_curl_and_mass,
    raviart_thomas_basis_values_and_divs, raviart_thomas_element_div_and_mass,
    simplex_monomial_integral, tet_quadrature_rule,
};
pub use coloring::{
    AoSoAWorkspace, ColoringDistance, ElementColoring, ElementGeoAoSoA,
    color_elements_by_shared_dofs, color_elements_by_shared_dofs_flat,
};
#[cfg(feature = "linalg")]
pub use gemmstone_bridge::{
    GemmstoneAmsReport, GemmstoneSolveReport, gemmstone_to_sparse_csr,
    solve_curl_curl_gemmstone_ams, solve_curl_curl_gemmstone_ams_with_options,
    solve_spd_gemmstone_amg, solve_spd_gemmstone_amg_with_options, sparse_csr_to_gemmstone,
};
pub use sparse::{
    CgReport, CooBuilder, LobpcgOptions, LobpcgReport, SparseCsrMatrix, SpdPreconditioner,
    jacobi_symmetric_eigen, solve_generalized_spd_eigen, solve_generalized_spd_lobpcg,
    solve_spd_cg, solve_spd_pcg, symmetric_tridiag_eigen,
};
pub use spectral_elem::{
    GllRule1D, HexSpectralMesh, IdentitySpectralPreconditioner, JacobiSpectralPreconditioner,
    LorBackend, LorPreconditioner2D, LorPreconditioner3D, MAX_GLL_NODES_1D, MAX_SPECTRAL_ORDER,
    MIN_SPECTRAL_ORDER, QuadSpectralMesh, SpectralElementOperator2D, SpectralElementOperator3D,
    SpectralLinearOperator, SpectralPreconditioner, SumFactorWorkspace, assemble_spectral_load_2d,
    assemble_spectral_load_3d, solve_spectral_pcg, solve_spectral_pcg_into,
    spectral_solution_errors_2d, spectral_solution_errors_3d,
};
