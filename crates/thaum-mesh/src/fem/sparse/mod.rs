//! Pure-Rust compressed sparse row (CSR) linear algebra, COO triplet assembly, Dirichlet
//! elimination, Jacobi / SSOR / IC(0) preconditioned Conjugate Gradient, Householder–QL dense
//! symmetric / generalized SPD eigensolvers, and sparse preconditioned LOBPCG for finite-element
//! discretizations.
//!
//! All routines are `#![no_std]` + `alloc` and `#![forbid(unsafe_code)]`, using cross-ISA
//! `thaum` scalar math traits (`Elementary`, `Float`, `Magnitude`) so finite-element
//! assembly, solves, and eigenmode extraction behave identically across platforms.

mod csr;
mod dense_eigen;
mod linalg;
mod lobpcg;
mod pcg;
mod precond;
#[cfg(test)]
mod tests;

pub use csr::{CooBuilder, SparseCsrMatrix};
pub use dense_eigen::{
    jacobi_symmetric_eigen, solve_generalized_spd_eigen, symmetric_tridiag_eigen,
};
pub use lobpcg::{LobpcgOptions, LobpcgReport, solve_generalized_spd_lobpcg};
pub use pcg::{CgReport, solve_spd_cg, solve_spd_pcg};
pub use precond::SpdPreconditioner;
