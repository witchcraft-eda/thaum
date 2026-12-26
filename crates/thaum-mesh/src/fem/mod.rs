//! Discrete Exterior Calculus (`DEC`) Hodge stars and typed 3D finite-element spaces
//! (`H^1` `P1`/`P2`, `H(curl)` 1st/2nd-order Nédélec, and `H(div)` Raviart–Thomas `RT_0`) with
//! Hiptmair–Xu `AMS` discrete gradient/prolongation export.
//!
//! All bases, quadrature rules, sparse CSR assemblers, and iterative solvers are `#![no_std]` +
//! `alloc` and `#![forbid(unsafe_code)]`, forming the pure-Rust finite-element foundation for 3D
//! Maxwell electromagnetics and electro-thermal/MEMS simulation.

mod assemble;
mod basis;
mod sparse;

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
pub use sparse::{
    CgReport, CooBuilder, LobpcgOptions, LobpcgReport, SparseCsrMatrix, SpdPreconditioner,
    jacobi_symmetric_eigen, solve_generalized_spd_eigen, solve_generalized_spd_lobpcg,
    solve_spd_cg, solve_spd_pcg, symmetric_tridiag_eigen,
};
