//! Low-Order-Refined (`LOR`) spectrally equivalent $p = 1$ preconditioning and matrix-free
//! Preconditioned Conjugate Gradient (`solve_spectral_pcg`) for high-order spectral elements.
//!
//! By the Orszag–Deville–Mund spectral equivalence theorem, assembling the sparse $Q_1$ FEM
//! operator on the GLL sub-grid nodes yields a low-order matrix $A_{\text{LOR}}$ with at most
//! $3^d$ nonzeros per row whose spectrum is uniformly equivalent to the high-order $Q_p$ operator
//! with condition number $\kappa(A_{\text{LOR}}^{-1} A_{\text{HO}}) \le \pi^2 / 4$, independent
//! of polynomial order `p = 2..=6`.

use alloc::vec;
use alloc::vec::Vec;

use thaum::{Elementary, Float, Magnitude};

use crate::fem::sparse::{CgReport, CooBuilder, SparseCsrMatrix};
use crate::mesh::{MeshError, RegionId};

use super::mesh::{HexSpectralMesh, QuadSpectralMesh};
use super::operator::{SpectralElementOperator2D, SpectralElementOperator3D, SumFactorWorkspace};

/// 2-point Gauss–Lobatto abscissas on `[-1, 1]` (`±1.0`, weight `1.0`), yielding Pazner's
/// (2020) lumped-transverse `Q_1` Low-Order-Refined operator whose tensor-product mass structure
/// matches `GLL` spectral elements identically in 2D and 3D (condition number `κ ≤ π²/4`, M-matrix
/// 5-point/7-point stencil on rectilinear grids, zero hourglass modes on curved grids).
const LOR_GLL_PT: f64 = 1.0;

/// Linear operator interface for matrix-free spectral-element PCG solvers.
pub trait SpectralLinearOperator {
    /// Global dimension (number of DOFs).
    fn dim(&self) -> usize;

    /// Allocate a matching reusable [`SumFactorWorkspace`].
    fn create_workspace(&self) -> SumFactorWorkspace;

    /// Apply `y = A x` into `y` using reusable `ws` with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::FieldLengthMismatch`] if `x` or `y` has the wrong length.
    fn apply_into(
        &self,
        x: &[f64],
        y: &mut [f64],
        ws: &mut SumFactorWorkspace,
    ) -> Result<(), MeshError>;
}

impl SpectralLinearOperator for SpectralElementOperator2D {
    #[inline]
    fn dim(&self) -> usize {
        self.num_dofs()
    }

    #[inline]
    fn create_workspace(&self) -> SumFactorWorkspace {
        SumFactorWorkspace::for_operator_2d(self)
    }

    #[inline]
    fn apply_into(
        &self,
        x: &[f64],
        y: &mut [f64],
        ws: &mut SumFactorWorkspace,
    ) -> Result<(), MeshError> {
        SpectralElementOperator2D::apply_into(self, x, y, ws)
    }
}

impl SpectralLinearOperator for SpectralElementOperator3D {
    #[inline]
    fn dim(&self) -> usize {
        self.num_dofs()
    }

    #[inline]
    fn create_workspace(&self) -> SumFactorWorkspace {
        SumFactorWorkspace::for_operator_3d(self)
    }

    #[inline]
    fn apply_into(
        &self,
        x: &[f64],
        y: &mut [f64],
        ws: &mut SumFactorWorkspace,
    ) -> Result<(), MeshError> {
        SpectralElementOperator3D::apply_into(self, x, y, ws)
    }
}

/// Symmetric positive-definite preconditioner interface for [`solve_spectral_pcg`].
pub trait SpectralPreconditioner {
    /// Global dimension (number of DOFs).
    fn dim(&self) -> usize;

    /// Minimum `f64` scratch buffer length required by [`Self::apply_into`].
    fn scratch_len(&self) -> usize;

    /// Apply `z = M⁻¹ r` into `z` using caller-supplied `scratch` with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::FieldLengthMismatch`] if `r`, `z`, or `scratch` has invalid length.
    fn apply_into(&self, r: &[f64], z: &mut [f64], scratch: &mut [f64]) -> Result<(), MeshError>;
}

/// Unpreconditioned identity preconditioner (`M = I`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IdentitySpectralPreconditioner {
    dim: usize,
}

impl IdentitySpectralPreconditioner {
    /// Construct an identity preconditioner of dimension `dim`.
    #[inline]
    pub const fn new(dim: usize) -> Self {
        Self { dim }
    }
}

impl SpectralPreconditioner for IdentitySpectralPreconditioner {
    #[inline]
    fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    fn scratch_len(&self) -> usize {
        0
    }

    fn apply_into(&self, r: &[f64], z: &mut [f64], _scratch: &mut [f64]) -> Result<(), MeshError> {
        if r.len() != self.dim || z.len() != self.dim {
            return Err(MeshError::FieldLengthMismatch {
                expected: self.dim,
                actual: if r.len() != self.dim {
                    r.len()
                } else {
                    z.len()
                },
            });
        }

        z.copy_from_slice(r);
        Ok(())
    }
}

/// Diagonal Jacobi preconditioner built from a spectral-element operator's exact main diagonal.
#[derive(Clone, Debug, PartialEq)]
pub struct JacobiSpectralPreconditioner {
    inv_diag: Vec<f64>,
}

impl JacobiSpectralPreconditioner {
    /// Construct a diagonal Jacobi preconditioner from an explicit positive diagonal vector.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::DegenerateCell`] if any diagonal entry is non-finite or `<= 0.0`.
    pub fn from_diagonal(diag: &[f64]) -> Result<Self, MeshError> {
        let mut inv_diag = Vec::with_capacity(diag.len());

        for (i, &d) in diag.iter().enumerate() {
            if !d.is_finite() || d <= 0.0 {
                return Err(MeshError::DegenerateCell { cell_index: i });
            }

            inv_diag.push(1.0 / d);
        }

        Ok(Self { inv_diag })
    }
}

impl SpectralPreconditioner for JacobiSpectralPreconditioner {
    #[inline]
    fn dim(&self) -> usize {
        self.inv_diag.len()
    }

    #[inline]
    fn scratch_len(&self) -> usize {
        0
    }

    fn apply_into(&self, r: &[f64], z: &mut [f64], _scratch: &mut [f64]) -> Result<(), MeshError> {
        let n = self.inv_diag.len();

        if r.len() != n || z.len() != n {
            return Err(MeshError::FieldLengthMismatch {
                expected: n,
                actual: if r.len() != n { r.len() } else { z.len() },
            });
        }

        for ((zi, &ri), &inv_d) in z.iter_mut().zip(r.iter()).zip(self.inv_diag.iter()) {
            *zi = inv_d * ri;
        }

        Ok(())
    }
}

/// Strategy used by [`LorPreconditioner2D`] and [`LorPreconditioner3D`] to invert the sparse
/// $Q_1$ Low-Order-Refined operator $A_{\text{LOR}}$.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum LorBackend {
    /// Symmetric Smoothed-Aggregation Algebraic Multigrid (`AMG`) V-cycle on $A_{\text{LOR}}$
    /// (`O(N)` per apply, zero warm allocations, $O(1)$ outer PCG iterations independent of `p`).
    AmgVcycle {
        /// Number of symmetric V-cycles applied per preconditioner call (default `1`).
        cycles: usize,
    },
    /// Exact inner AMG-preconditioned CG solve of $A_{\text{LOR}} z = r$ to relative tolerance
    /// `tol`, reproducing the exact theoretical Orszag–Deville–Mund condition bound
    /// `κ(A_LOR⁻¹ A_HO) ≤ π² / 4`.
    ExactInner {
        /// Relative inner CG residual tolerance (e.g. `1e-8`).
        tol: f64,
        /// Maximum inner AMG-PCG iterations (e.g. `64`).
        max_iters: usize,
    },
}

impl Default for LorBackend {
    #[inline]
    fn default() -> Self {
        Self::AmgVcycle { cycles: 1 }
    }
}

/// Low-Order-Refined (`LOR`) preconditioner for a 2D high-order spectral-element operator.
///
/// Assembles the spectrally equivalent sparse $Q_1$ stiffness + mass matrix on the $p^2$
/// micro-quads per spectral element and applies a pure-Rust symmetric smoothed-aggregation AMG
/// hierarchy (`#![no_std]` + `alloc`, zero heap allocations in [`Self::apply_into`]).
#[derive(Clone, Debug)]
pub struct LorPreconditioner2D {
    lor_matrix: SparseCsrMatrix,
    solver: PureLorSolver,
}

impl LorPreconditioner2D {
    /// Assemble the 2D `LOR` preconditioner with default [`LorBackend::AmgVcycle`] (`cycles = 1`).
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::NonFiniteCoordinate`] if any material weight is non-finite,
    /// [`MeshError::DegenerateCell`] if any micro-quad is degenerate or singular, or
    /// [`MeshError::InvalidVertexIndex`] if any Dirichlet DOF is out of bounds.
    pub fn new(
        mesh: &QuadSpectralMesh,
        stiffness_weight: impl Fn(RegionId) -> f64,
        mass_weight: impl Fn(RegionId) -> f64,
        dirichlet_dofs: &[usize],
    ) -> Result<Self, MeshError> {
        Self::with_backend(
            mesh,
            stiffness_weight,
            mass_weight,
            dirichlet_dofs,
            LorBackend::default(),
        )
    }

    /// Assemble the 2D `LOR` preconditioner with an explicit [`LorBackend`].
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::new`], or [`MeshError::NonPositiveSpacing`] if
    /// `backend` options are invalid.
    pub fn with_backend(
        mesh: &QuadSpectralMesh,
        stiffness_weight: impl Fn(RegionId) -> f64,
        mass_weight: impl Fn(RegionId) -> f64,
        dirichlet_dofs: &[usize],
        backend: LorBackend,
    ) -> Result<Self, MeshError> {
        let lor_matrix =
            assemble_lor_2d_matrix(mesh, stiffness_weight, mass_weight, dirichlet_dofs)?;
        let solver = PureLorSolver::build(&lor_matrix, backend)?;

        Ok(Self { lor_matrix, solver })
    }

    /// Borrow the assembled sparse $Q_1$ Low-Order-Refined matrix $A_{\text{LOR}}$.
    #[inline]
    pub fn lor_matrix(&self) -> &SparseCsrMatrix {
        &self.lor_matrix
    }

    /// Number of levels in the internal AMG hierarchy (`1` means exact direct coarse solve).
    #[inline]
    pub fn amg_levels(&self) -> usize {
        self.solver.amg.num_levels()
    }
}

impl SpectralPreconditioner for LorPreconditioner2D {
    #[inline]
    fn dim(&self) -> usize {
        self.lor_matrix.nrows()
    }

    #[inline]
    fn scratch_len(&self) -> usize {
        self.solver.scratch_len()
    }

    #[inline]
    fn apply_into(&self, r: &[f64], z: &mut [f64], scratch: &mut [f64]) -> Result<(), MeshError> {
        self.solver.apply_into(&self.lor_matrix, r, z, scratch)
    }
}

/// Low-Order-Refined (`LOR`) preconditioner for a 3D high-order spectral-element operator.
///
/// Assembles the spectrally equivalent sparse $Q_1$ stiffness + mass matrix on the $p^3$
/// micro-hexahedra per spectral element and applies a pure-Rust symmetric smoothed-aggregation
/// AMG hierarchy (`#![no_std]` + `alloc`, zero heap allocations in [`Self::apply_into`]).
#[derive(Clone, Debug)]
pub struct LorPreconditioner3D {
    lor_matrix: SparseCsrMatrix,
    solver: PureLorSolver,
}

impl LorPreconditioner3D {
    /// Assemble the 3D `LOR` preconditioner with default [`LorBackend::AmgVcycle`] (`cycles = 1`).
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::NonFiniteCoordinate`] if any material weight is non-finite,
    /// [`MeshError::DegenerateCell`] if any micro-hex is degenerate or singular, or
    /// [`MeshError::InvalidVertexIndex`] if any Dirichlet DOF is out of bounds.
    pub fn new(
        mesh: &HexSpectralMesh,
        stiffness_weight: impl Fn(RegionId) -> f64,
        mass_weight: impl Fn(RegionId) -> f64,
        dirichlet_dofs: &[usize],
    ) -> Result<Self, MeshError> {
        Self::with_backend(
            mesh,
            stiffness_weight,
            mass_weight,
            dirichlet_dofs,
            LorBackend::default(),
        )
    }

    /// Assemble the 3D `LOR` preconditioner with an explicit [`LorBackend`].
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::new`], or [`MeshError::NonPositiveSpacing`] if
    /// `backend` options are invalid.
    pub fn with_backend(
        mesh: &HexSpectralMesh,
        stiffness_weight: impl Fn(RegionId) -> f64,
        mass_weight: impl Fn(RegionId) -> f64,
        dirichlet_dofs: &[usize],
        backend: LorBackend,
    ) -> Result<Self, MeshError> {
        let lor_matrix =
            assemble_lor_3d_matrix(mesh, stiffness_weight, mass_weight, dirichlet_dofs)?;
        let solver = PureLorSolver::build(&lor_matrix, backend)?;

        Ok(Self { lor_matrix, solver })
    }

    /// Borrow the assembled sparse $Q_1$ Low-Order-Refined matrix $A_{\text{LOR}}$.
    #[inline]
    pub fn lor_matrix(&self) -> &SparseCsrMatrix {
        &self.lor_matrix
    }

    /// Number of levels in the internal AMG hierarchy (`1` means exact direct coarse solve).
    #[inline]
    pub fn amg_levels(&self) -> usize {
        self.solver.amg.num_levels()
    }
}

impl SpectralPreconditioner for LorPreconditioner3D {
    #[inline]
    fn dim(&self) -> usize {
        self.lor_matrix.nrows()
    }

    #[inline]
    fn scratch_len(&self) -> usize {
        self.solver.scratch_len()
    }

    #[inline]
    fn apply_into(&self, r: &[f64], z: &mut [f64], scratch: &mut [f64]) -> Result<(), MeshError> {
        self.solver.apply_into(&self.lor_matrix, r, z, scratch)
    }
}

/// Solve a matrix-free SPD spectral-element linear system `A x = rhs` via Preconditioned
/// Conjugate Gradient (`PCG`) paired with any [`SpectralPreconditioner`] (such as
/// [`LorPreconditioner2D`] or [`LorPreconditioner3D`]).
///
/// Convergence is verified against the true recomputed residual `‖rhs - A x‖₂ <= tol * ‖rhs‖₂`.
///
/// # Errors
///
/// Returns [`MeshError::FieldLengthMismatch`] if `op`, `precond`, and `rhs` disagree in length,
/// [`MeshError::NonFiniteCoordinate`] if `tol` or any entry of `rhs` or an iterate is non-finite,
/// [`MeshError::NonPositiveSpacing`] if `tol <= 0.0`, or [`MeshError::DegenerateCell`] if
/// non-positive curvature `pᵀ A p <= 0` or `rᵀ z < 0` is encountered.
pub fn solve_spectral_pcg<Op: SpectralLinearOperator, Pre: SpectralPreconditioner>(
    op: &Op,
    precond: &Pre,
    rhs: &[f64],
    tol: f64,
    max_iters: usize,
) -> Result<(Vec<f64>, CgReport), MeshError> {
    let n = op.dim();
    let mut x = vec![0.0_f64; n];
    let report = solve_spectral_pcg_into(op, precond, rhs, &mut x, tol, max_iters)?;
    Ok((x, report))
}

/// Solve `A x = rhs` in place using Preconditioned Conjugate Gradient starting from zero initial
/// guess in `x`.
///
/// # Errors
///
/// Returns the same errors as [`solve_spectral_pcg`].
pub fn solve_spectral_pcg_into<Op: SpectralLinearOperator, Pre: SpectralPreconditioner>(
    op: &Op,
    precond: &Pre,
    rhs: &[f64],
    x: &mut [f64],
    tol: f64,
    max_iters: usize,
) -> Result<CgReport, MeshError> {
    let n = op.dim();

    if precond.dim() != n {
        return Err(MeshError::FieldLengthMismatch {
            expected: n,
            actual: precond.dim(),
        });
    }

    if rhs.len() != n {
        return Err(MeshError::FieldLengthMismatch {
            expected: n,
            actual: rhs.len(),
        });
    }

    if x.len() != n {
        return Err(MeshError::FieldLengthMismatch {
            expected: n,
            actual: x.len(),
        });
    }

    if !tol.is_finite() || rhs.iter().any(|v| !v.is_finite()) {
        return Err(MeshError::NonFiniteCoordinate);
    }

    if tol <= 0.0 {
        return Err(MeshError::NonPositiveSpacing);
    }

    x.fill(0.0);

    if n == 0 {
        return Ok(CgReport {
            iterations: 0,
            residual_norm: 0.0,
            converged: true,
        });
    }

    let b_norm = vec_norm2(rhs);

    if b_norm == 0.0 {
        return Ok(CgReport {
            iterations: 0,
            residual_norm: 0.0,
            converged: true,
        });
    }

    let mut ws = op.create_workspace();
    let mut pre_scratch = vec![0.0_f64; precond.scratch_len()];
    let mut b_scaled = Vec::with_capacity(n);

    for &bi in rhs {
        b_scaled.push(bi / b_norm);
    }

    let mut r = b_scaled.clone();
    let mut z = vec![0.0_f64; n];
    let mut ap = vec![0.0_f64; n];

    precond.apply_into(&r, &mut z, &mut pre_scratch)?;
    let mut rz_old = vec_dot(&r, &z);

    if !rz_old.is_finite() || rz_old < 0.0 {
        return Err(MeshError::DegenerateCell { cell_index: 0 });
    }

    let mut p = z.clone();

    for iter in 1..=max_iters {
        op.apply_into(&p, &mut ap, &mut ws)?;
        let pap = vec_dot(&p, &ap);

        if !pap.is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        if pap <= 0.0 {
            let true_scaled = recompute_op_residual(op, x, &b_scaled, &mut ap, &mut r, &mut ws)?;

            if true_scaled <= tol {
                for xi in x.iter_mut() {
                    *xi *= b_norm;
                }

                let true_norm = recompute_op_residual(op, x, rhs, &mut ap, &mut r, &mut ws)?;

                return Ok(CgReport {
                    iterations: iter - 1,
                    residual_norm: true_norm,
                    converged: true,
                });
            }

            return Err(MeshError::DegenerateCell { cell_index: 0 });
        }

        let alpha = rz_old / pap;

        if !alpha.is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        let mut r_sq = 0.0_f64;

        for i in 0..n {
            x[i] += alpha * p[i];
            let ri = r[i] - alpha * ap[i];
            r[i] = ri;
            r_sq += ri * ri;
        }

        let r_norm = if r_sq.is_finite() && r_sq > 1e-280 && r_sq < 1e280 {
            Elementary::sqrt(r_sq)
        } else {
            vec_norm2(&r)
        };

        if !r_norm.is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        if r_norm <= tol {
            let true_scaled = recompute_op_residual(op, x, &b_scaled, &mut ap, &mut r, &mut ws)?;

            if !true_scaled.is_finite() {
                return Err(MeshError::NonFiniteCoordinate);
            }

            if true_scaled <= tol {
                for xi in x.iter_mut() {
                    *xi *= b_norm;
                }

                let true_norm = recompute_op_residual(op, x, rhs, &mut ap, &mut r, &mut ws)?;

                return Ok(CgReport {
                    iterations: iter,
                    residual_norm: true_norm,
                    converged: true,
                });
            }

            precond.apply_into(&r, &mut z, &mut pre_scratch)?;
            rz_old = vec_dot(&r, &z);

            if !rz_old.is_finite() || rz_old < 0.0 {
                return Err(MeshError::DegenerateCell { cell_index: 0 });
            }

            p.copy_from_slice(&z);
            continue;
        }

        precond.apply_into(&r, &mut z, &mut pre_scratch)?;
        let rz_new = vec_dot(&r, &z);

        if !rz_new.is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        if rz_new <= 0.0 {
            for xi in x.iter_mut() {
                *xi *= b_norm;
            }

            let true_norm = recompute_op_residual(op, x, rhs, &mut ap, &mut r, &mut ws)?;

            return Ok(CgReport {
                iterations: iter,
                residual_norm: true_norm,
                converged: true_norm <= tol * b_norm,
            });
        }

        let beta = rz_new / rz_old;

        for (pi, &zi) in p.iter_mut().zip(z.iter()) {
            *pi = zi + beta * *pi;
        }

        rz_old = rz_new;
    }

    for xi in x.iter_mut() {
        *xi *= b_norm;
    }

    let final_norm = recompute_op_residual(op, x, rhs, &mut ap, &mut r, &mut ws)?;

    Ok(CgReport {
        iterations: max_iters,
        residual_norm: final_norm,
        converged: final_norm <= tol * b_norm,
    })
}

fn recompute_op_residual<Op: SpectralLinearOperator>(
    op: &Op,
    x: &[f64],
    b: &[f64],
    ax: &mut [f64],
    r: &mut [f64],
    ws: &mut SumFactorWorkspace,
) -> Result<f64, MeshError> {
    op.apply_into(x, ax, ws)?;

    for ((ri, &bi), &axi) in r.iter_mut().zip(b.iter()).zip(ax.iter()) {
        *ri = bi - axi;
    }

    Ok(vec_norm2(r))
}

// ---------------------------------------------------------------------------
// Q1 Low-Order-Refined (LOR) Sparse Matrix Assemblers
// ---------------------------------------------------------------------------

fn assemble_lor_2d_matrix(
    mesh: &QuadSpectralMesh,
    stiffness_weight: impl Fn(RegionId) -> f64,
    mass_weight: impl Fn(RegionId) -> f64,
    dirichlet_dofs: &[usize],
) -> Result<SparseCsrMatrix, MeshError> {
    let (sub_quads, sub_regions) = mesh.lor_sub_quads();
    let coords = mesh.dof_coords();
    let n_dofs = mesh.num_dofs();
    let mut coo = CooBuilder::with_capacity(n_dofs, n_dofs, sub_quads.len() * 16);

    let gp = [-LOR_GLL_PT, LOR_GLL_PT];

    for (q_idx, (&quad, &region)) in sub_quads.iter().zip(sub_regions.iter()).enumerate() {
        let alpha = stiffness_weight(region);
        let beta = mass_weight(region);

        if !alpha.is_finite() || !beta.is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        let p = [
            coords[quad[0]],
            coords[quad[1]],
            coords[quad[2]],
            coords[quad[3]],
        ];

        let mut ke = [0.0_f64; 16];

        for &eta in &gp {
            let e0 = 0.5 * (1.0 - eta);
            let e1 = f64::midpoint(1.0, eta);

            for &xi in &gp {
                let s0 = 0.5 * (1.0 - xi);
                let s1 = f64::midpoint(1.0, xi);

                let n_val = [s0 * e0, s1 * e0, s1 * e1, s0 * e1];
                let d_xi = [-0.5 * e0, 0.5 * e0, 0.5 * e1, -0.5 * e1];
                let d_eta = [-0.5 * s0, -0.5 * s1, 0.5 * s1, 0.5 * s0];

                let mut x_xi = 0.0_f64;
                let mut y_xi = 0.0_f64;
                let mut x_eta = 0.0_f64;
                let mut y_eta = 0.0_f64;

                for a in 0..4 {
                    x_xi += d_xi[a] * p[a][0];
                    y_xi += d_xi[a] * p[a][1];
                    x_eta += d_eta[a] * p[a][0];
                    y_eta += d_eta[a] * p[a][1];
                }

                let det_j = x_xi * y_eta - x_eta * y_xi;

                if !det_j.is_finite() || det_j <= 0.0 {
                    return Err(MeshError::DegenerateCell { cell_index: q_idx });
                }

                let inv_det = 1.0 / det_j;
                let mut gx = [0.0_f64; 4];
                let mut gy = [0.0_f64; 4];

                for a in 0..4 {
                    gx[a] = (y_eta * d_xi[a] - y_xi * d_eta[a]) * inv_det;
                    gy[a] = (-x_eta * d_xi[a] + x_xi * d_eta[a]) * inv_det;
                }

                for a in 0..4 {
                    for b in 0..4 {
                        let stiff = alpha * (gx[a] * gx[b] + gy[a] * gy[b]);
                        let mass = beta * n_val[a] * n_val[b];
                        ke[a * 4 + b] += (stiff + mass) * det_j;
                    }
                }
            }
        }

        coo.add_local_matrix(&quad, &ke);
    }

    let mat = coo.build()?;

    if dirichlet_dofs.is_empty() {
        Ok(mat)
    } else {
        let mut dummy = vec![0.0_f64; n_dofs];
        mat.apply_homogeneous_dirichlet(&mut dummy, dirichlet_dofs)
    }
}

fn assemble_lor_3d_matrix(
    mesh: &HexSpectralMesh,
    stiffness_weight: impl Fn(RegionId) -> f64,
    mass_weight: impl Fn(RegionId) -> f64,
    dirichlet_dofs: &[usize],
) -> Result<SparseCsrMatrix, MeshError> {
    // Reference corner signs (sx, sy, sz) for hex nodes 0..8.
    const CORNERS: [[f64; 3]; 8] = [
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ];

    let (sub_hexes, sub_regions) = mesh.lor_sub_hexes();
    let coords = mesh.dof_coords();
    let n_dofs = mesh.num_dofs();
    let mut coo = CooBuilder::with_capacity(n_dofs, n_dofs, sub_hexes.len() * 64);

    let gp = [-LOR_GLL_PT, LOR_GLL_PT];

    for (h_idx, (&hex, &region)) in sub_hexes.iter().zip(sub_regions.iter()).enumerate() {
        let alpha = stiffness_weight(region);
        let beta = mass_weight(region);

        if !alpha.is_finite() || !beta.is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        let mut p = [[0.0_f64; 3]; 8];

        for a in 0..8 {
            p[a] = coords[hex[a]];
        }

        let mut ke = [0.0_f64; 64];

        for &zeta in &gp {
            for &eta in &gp {
                for &xi in &gp {
                    let mut n_val = [0.0_f64; 8];
                    let mut d_xi = [0.0_f64; 8];
                    let mut d_eta = [0.0_f64; 8];
                    let mut d_zeta = [0.0_f64; 8];

                    let mut c0 = [0.0_f64; 3];
                    let mut c1 = [0.0_f64; 3];
                    let mut c2 = [0.0_f64; 3];

                    for a in 0..8 {
                        let [sx, sy, sz] = CORNERS[a];
                        let fx = f64::midpoint(1.0, sx * xi);
                        let fy = f64::midpoint(1.0, sy * eta);
                        let fz = f64::midpoint(1.0, sz * zeta);

                        n_val[a] = fx * fy * fz;
                        d_xi[a] = 0.5 * sx * fy * fz;
                        d_eta[a] = 0.5 * sy * fx * fz;
                        d_zeta[a] = 0.5 * sz * fx * fy;

                        for axis in 0..3 {
                            c0[axis] += d_xi[a] * p[a][axis];
                            c1[axis] += d_eta[a] * p[a][axis];
                            c2[axis] += d_zeta[a] * p[a][axis];
                        }
                    }

                    let a0 = cross3(c1, c2);
                    let a1 = cross3(c2, c0);
                    let a2 = cross3(c0, c1);
                    let det_j = dot3(c0, a0);

                    if !det_j.is_finite() || det_j <= 0.0 {
                        return Err(MeshError::DegenerateCell { cell_index: h_idx });
                    }

                    let inv_det = 1.0 / det_j;
                    let mut gx = [0.0_f64; 8];
                    let mut gy = [0.0_f64; 8];
                    let mut gz = [0.0_f64; 8];

                    for a in 0..8 {
                        gx[a] = (a0[0] * d_xi[a] + a1[0] * d_eta[a] + a2[0] * d_zeta[a]) * inv_det;
                        gy[a] = (a0[1] * d_xi[a] + a1[1] * d_eta[a] + a2[1] * d_zeta[a]) * inv_det;
                        gz[a] = (a0[2] * d_xi[a] + a1[2] * d_eta[a] + a2[2] * d_zeta[a]) * inv_det;
                    }

                    for a in 0..8 {
                        for b in 0..8 {
                            let stiff = alpha * (gx[a] * gx[b] + gy[a] * gy[b] + gz[a] * gz[b]);
                            let mass = beta * n_val[a] * n_val[b];
                            ke[a * 8 + b] += (stiff + mass) * det_j;
                        }
                    }
                }
            }
        }

        coo.add_local_matrix(&hex, &ke);
    }

    let mat = coo.build()?;

    if dirichlet_dofs.is_empty() {
        Ok(mat)
    } else {
        let mut dummy = vec![0.0_f64; n_dofs];
        mat.apply_homogeneous_dirichlet(&mut dummy, dirichlet_dofs)
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust Symmetric Smoothed-Aggregation AMG V-Cycle (#![no_std] + alloc)
// ---------------------------------------------------------------------------

const AMG_MAX_LEVELS: usize = 8;
const AMG_COARSE_LIMIT: usize = 96;
const AMG_STRENGTH_THETA: f64 = 0.25;
const AMG_PRE_POST_SWEEPS: usize = 2;

#[derive(Clone, Debug)]
struct PureLorSolver {
    backend: LorBackend,
    amg: PureAmgHierarchy,
}

impl PureLorSolver {
    fn build(mat: &SparseCsrMatrix, backend: LorBackend) -> Result<Self, MeshError> {
        match backend {
            LorBackend::AmgVcycle { cycles } => {
                if cycles == 0 {
                    return Err(MeshError::NonPositiveSpacing);
                }
            }
            LorBackend::ExactInner { tol, max_iters } => {
                if !tol.is_finite() {
                    return Err(MeshError::NonFiniteCoordinate);
                }

                if tol <= 0.0 || max_iters == 0 {
                    return Err(MeshError::NonPositiveSpacing);
                }
            }
        }

        let amg = PureAmgHierarchy::build(mat)?;

        Ok(Self { backend, amg })
    }

    fn scratch_len(&self) -> usize {
        let amg_need = self.amg.scratch_len();
        let n = self.amg.fine_dim();

        match self.backend {
            LorBackend::AmgVcycle { cycles } => {
                if cycles <= 1 {
                    amg_need
                } else {
                    n + amg_need
                }
            }
            LorBackend::ExactInner { .. } => 4 * n + amg_need,
        }
    }

    fn apply_into(
        &self,
        a: &SparseCsrMatrix,
        r: &[f64],
        z: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), MeshError> {
        let n = a.nrows();

        if r.len() != n || z.len() != n {
            return Err(MeshError::FieldLengthMismatch {
                expected: n,
                actual: if r.len() != n { r.len() } else { z.len() },
            });
        }

        let need = self.scratch_len();

        if scratch.len() < need {
            return Err(MeshError::FieldLengthMismatch {
                expected: need,
                actual: scratch.len(),
            });
        }

        if n == 0 {
            return Ok(());
        }

        match self.backend {
            LorBackend::AmgVcycle { cycles } => {
                z.fill(0.0);
                self.amg.v_cycle(0, r, z, scratch);

                if cycles > 1 {
                    let (res_buf, amg_scratch) = scratch.split_at_mut(n);

                    for _ in 1..cycles {
                        // res = r - A z; z += B res
                        csr_residual(a, z, r, res_buf);
                        self.amg.v_cycle_add(0, res_buf, z, amg_scratch);
                    }
                }
            }
            LorBackend::ExactInner { tol, max_iters } => {
                let r_norm = vec_norm2(r);

                if r_norm == 0.0 {
                    z.fill(0.0);
                    return Ok(());
                }

                let (r_in, rest) = scratch.split_at_mut(n);
                let (z_in, rest) = rest.split_at_mut(n);
                let (p_in, rest) = rest.split_at_mut(n);
                let (ap_in, amg_scratch) = rest.split_at_mut(n);

                z.fill(0.0);
                r_in.copy_from_slice(r);
                z_in.fill(0.0);
                self.amg.v_cycle(0, r_in, z_in, amg_scratch);
                p_in.copy_from_slice(z_in);

                let mut rz_old = vec_dot(r_in, z_in);
                let target = tol * r_norm;

                if rz_old <= 0.0 {
                    z.copy_from_slice(z_in);
                    return Ok(());
                }

                for _ in 0..max_iters {
                    let pap = csr_matvec_and_dot(a, p_in, ap_in);

                    if pap <= 0.0 || !pap.is_finite() {
                        break;
                    }

                    let alpha = rz_old / pap;
                    let mut r_sq = 0.0_f64;

                    for i in 0..n {
                        z[i] += alpha * p_in[i];
                        let ri = r_in[i] - alpha * ap_in[i];
                        r_in[i] = ri;
                        r_sq += ri * ri;
                    }

                    if Elementary::sqrt(r_sq) <= target {
                        break;
                    }

                    z_in.fill(0.0);
                    self.amg.v_cycle(0, r_in, z_in, amg_scratch);
                    let rz_new = vec_dot(r_in, z_in);

                    if rz_new <= 0.0 || !rz_new.is_finite() {
                        break;
                    }

                    let beta = rz_new / rz_old;

                    for i in 0..n {
                        p_in[i] = z_in[i] + beta * p_in[i];
                    }

                    rz_old = rz_new;
                }
            }
        }

        Ok(())
    }
}

#[derive(Clone, Debug)]
struct AmgLevel {
    a: SparseCsrMatrix,
    diag_pos: Vec<usize>,
    inv_diag: Vec<f64>,
    p: SparseCsrMatrix,
    pt: SparseCsrMatrix,
    n_coarse: usize,
}

#[derive(Clone, Debug)]
enum CoarseSolve {
    DenseCholesky {
        n: usize,
        /// Lower-triangular Cholesky factor `L` stored row-major (`n × n`).
        l_factor: Vec<f64>,
    },
    Sgs {
        a: SparseCsrMatrix,
        diag_pos: Vec<usize>,
        inv_diag: Vec<f64>,
        sweeps: usize,
    },
}

#[derive(Clone, Debug)]
struct PureAmgHierarchy {
    fine_dim: usize,
    levels: Vec<AmgLevel>,
    coarse: CoarseSolve,
}

impl PureAmgHierarchy {
    fn build(fine: &SparseCsrMatrix) -> Result<Self, MeshError> {
        let fine_dim = fine.nrows();

        if fine_dim == 0 {
            return Ok(Self {
                fine_dim: 0,
                levels: Vec::new(),
                coarse: CoarseSolve::DenseCholesky {
                    n: 0,
                    l_factor: Vec::new(),
                },
            });
        }

        let mut cur = fine.clone();
        let mut levels = Vec::new();

        while cur.nrows() > AMG_COARSE_LIMIT && levels.len() < AMG_MAX_LEVELS {
            let (diag_pos, inv_diag) = extract_diag_info(&cur)?;
            let (agg_of, n_coarse) = build_aggregates(&cur, &inv_diag, AMG_STRENGTH_THETA);

            if n_coarse == 0 || n_coarse >= cur.nrows() - cur.nrows() / 5 {
                break;
            }

            let omega = estimate_prolongator_damping(&cur, &inv_diag);
            let p = build_smoothed_prolongator(&cur, &inv_diag, &agg_of, n_coarse, omega)?;
            let pt = p.transpose();
            let ap = cur.matmat(&p)?;
            let next = pt.matmat(&ap)?;

            if next.nrows() != n_coarse || next.nnz() == 0 {
                break;
            }

            levels.push(AmgLevel {
                a: cur,
                diag_pos,
                inv_diag,
                p,
                pt,
                n_coarse,
            });
            cur = next;
        }

        let coarse = build_coarse_solver(&cur)?;

        Ok(Self {
            fine_dim,
            levels,
            coarse,
        })
    }

    #[inline]
    fn fine_dim(&self) -> usize {
        self.fine_dim
    }

    #[inline]
    fn num_levels(&self) -> usize {
        self.levels.len() + 1
    }

    fn scratch_len(&self) -> usize {
        // Per level we need: res (n_lvl) + b_c (n_coarse) + x_c (n_coarse), plus temporary x_tmp
        // for `v_cycle_add`.
        let mut total = self.fine_dim;

        for lvl in &self.levels {
            total += lvl.a.nrows() + 2 * lvl.n_coarse;
        }

        total
    }

    fn v_cycle_add(&self, lvl_idx: usize, b: &[f64], x: &mut [f64], scratch: &mut [f64]) {
        let n = b.len();
        let (dx, rest) = scratch.split_at_mut(n);
        dx.fill(0.0);
        self.v_cycle(lvl_idx, b, dx, rest);

        for (xi, &dxi) in x.iter_mut().zip(dx.iter()) {
            *xi += dxi;
        }
    }

    fn v_cycle(&self, lvl_idx: usize, b: &[f64], x: &mut [f64], scratch: &mut [f64]) {
        if lvl_idx >= self.levels.len() {
            match &self.coarse {
                CoarseSolve::DenseCholesky { n, l_factor } => {
                    dense_cholesky_solve(*n, l_factor, b, x);
                }
                CoarseSolve::Sgs {
                    a,
                    diag_pos,
                    inv_diag,
                    sweeps,
                } => {
                    for _ in 0..*sweeps {
                        gs_forward(a, diag_pos, inv_diag, b, x);
                    }

                    for _ in 0..*sweeps {
                        gs_backward(a, diag_pos, inv_diag, b, x);
                    }
                }
            }

            return;
        }

        let lvl = &self.levels[lvl_idx];
        let n = lvl.a.nrows();
        let nc = lvl.n_coarse;

        // 1. Pre-smoothing: forward Gauss–Seidel sweeps.
        for _ in 0..AMG_PRE_POST_SWEEPS {
            gs_forward(&lvl.a, &lvl.diag_pos, &lvl.inv_diag, b, x);
        }

        // 2. Fine residual and restriction b_c = Pᵀ (b - A x).
        let (res, rest) = scratch.split_at_mut(n);
        let (b_c, rest) = rest.split_at_mut(nc);
        let (x_c, child_scratch) = rest.split_at_mut(nc);

        csr_residual(&lvl.a, x, b, res);
        csr_matvec(&lvl.pt, res, b_c);

        // 3. Coarse-grid solve.
        x_c.fill(0.0);
        self.v_cycle(lvl_idx + 1, b_c, x_c, child_scratch);

        // 4. Prolongation correction x += P x_c.
        csr_matvec_add(&lvl.p, x_c, x);

        // 5. Post-smoothing: adjoint backward Gauss–Seidel sweeps.
        for _ in 0..AMG_PRE_POST_SWEEPS {
            gs_backward(&lvl.a, &lvl.diag_pos, &lvl.inv_diag, b, x);
        }
    }
}

fn extract_diag_info(a: &SparseCsrMatrix) -> Result<(Vec<usize>, Vec<f64>), MeshError> {
    let n = a.nrows();
    let row_ptr = a.row_ptr();
    let col_idx = a.col_idx();
    let values = a.values();

    let mut diag_pos = Vec::with_capacity(n);
    let mut inv_diag = Vec::with_capacity(n);

    for r in 0..n {
        let start = row_ptr[r];
        let end = row_ptr[r + 1];
        let mut found = None;

        for (offset, &c) in col_idx[start..end].iter().enumerate() {
            if c == r {
                found = Some(start + offset);
                break;
            }

            if c > r {
                break;
            }
        }

        let Some(p) = found else {
            return Err(MeshError::DegenerateCell { cell_index: r });
        };

        let d = values[p];

        if !d.is_finite() || d <= 0.0 {
            return Err(MeshError::DegenerateCell { cell_index: r });
        }

        diag_pos.push(p);
        inv_diag.push(1.0 / d);
    }

    Ok((diag_pos, inv_diag))
}

/// Build symmetric strong-connection aggregates for smoothed aggregation AMG.
fn build_aggregates(a: &SparseCsrMatrix, inv_diag: &[f64], theta: f64) -> (Vec<usize>, usize) {
    let n = a.nrows();
    let mut sqrt_diag = Vec::with_capacity(n);

    for &inv_d in inv_diag {
        sqrt_diag.push(Elementary::sqrt(1.0 / inv_d));
    }

    // Build symmetric strong-neighbor adjacency list.
    let mut strong_adj: Vec<Vec<usize>> = vec![Vec::new(); n];

    for i in 0..n {
        let mut max_off = 0.0_f64;

        for (j, val) in a.row_entries(i) {
            if j != i {
                let s = Magnitude::abs(val) / (sqrt_diag[i] * sqrt_diag[j]);
                max_off = Float::max(max_off, s);
            }
        }

        if max_off <= 0.0 {
            continue;
        }

        let cutoff = theta * max_off;

        for (j, val) in a.row_entries(i) {
            if j != i {
                let s = Magnitude::abs(val) / (sqrt_diag[i] * sqrt_diag[j]);

                if s >= cutoff {
                    strong_adj[i].push(j);
                }
            }
        }
    }

    let mut agg_of = vec![usize::MAX; n];
    let mut n_agg = 0_usize;

    // Phase 1: Seed independent root aggregates whose entire strong neighborhood is free.
    for i in 0..n {
        if agg_of[i] != usize::MAX || strong_adj[i].is_empty() {
            continue;
        }

        if strong_adj[i].iter().all(|&nb| agg_of[nb] == usize::MAX) {
            let id = n_agg;
            n_agg += 1;
            agg_of[i] = id;

            for &nb in &strong_adj[i] {
                agg_of[nb] = id;
            }
        }
    }

    // Phase 2: Attach remaining nodes to the aggregate of their strongest neighbor.
    for i in 0..n {
        if agg_of[i] != usize::MAX || strong_adj[i].is_empty() {
            continue;
        }

        let mut best_agg = usize::MAX;
        let mut best_strength = -1.0_f64;

        for (j, val) in a.row_entries(i) {
            if j != i && agg_of[j] != usize::MAX {
                let s = Magnitude::abs(val) / (sqrt_diag[i] * sqrt_diag[j]);

                if s > best_strength {
                    best_strength = s;
                    best_agg = agg_of[j];
                }
            }
        }

        if best_agg != usize::MAX {
            agg_of[i] = best_agg;
        }
    }

    // Phase 3: Group leftover connected nodes into new aggregates; keep isolated Dirichlet rows
    // unaggregated (`usize::MAX`) so coarse grids drop trivial boundary identity rows!
    for i in 0..n {
        if agg_of[i] != usize::MAX || strong_adj[i].is_empty() {
            continue;
        }

        let id = n_agg;
        n_agg += 1;
        agg_of[i] = id;

        for &nb in &strong_adj[i] {
            if agg_of[nb] == usize::MAX {
                agg_of[nb] = id;
            }
        }
    }

    (agg_of, n_agg)
}

fn estimate_prolongator_damping(a: &SparseCsrMatrix, inv_diag: &[f64]) -> f64 {
    let mut max_row_sum = 0.0_f64;

    for (i, &inv_d) in inv_diag.iter().enumerate().take(a.nrows()) {
        let mut sum = 0.0_f64;

        for (_, val) in a.row_entries(i) {
            sum += Magnitude::abs(val);
        }

        let scaled = sum * inv_d;
        max_row_sum = Float::max(max_row_sum, scaled);
    }

    if max_row_sum <= 0.0 || !max_row_sum.is_finite() {
        return 0.0;
    }

    let omega = 4.0 / (3.0 * max_row_sum);
    Float::min(omega, 0.8)
}

fn build_smoothed_prolongator(
    a: &SparseCsrMatrix,
    inv_diag: &[f64],
    agg_of: &[usize],
    n_coarse: usize,
    omega: f64,
) -> Result<SparseCsrMatrix, MeshError> {
    let n = a.nrows();
    let mut triplets = Vec::with_capacity(a.nnz().min(n * 8) + n);

    for i in 0..n {
        let agg_i = agg_of[i];

        if agg_i == usize::MAX {
            // Isolated Dirichlet identity row: zero prolongation weight keeps coarse operator SPD.
            continue;
        }

        triplets.push((i, agg_i, 1.0));

        if omega > 0.0 {
            let scale = -omega * inv_diag[i];

            for (j, val) in a.row_entries(i) {
                let agg_j = agg_of[j];

                if agg_j != usize::MAX {
                    triplets.push((i, agg_j, scale * val));
                }
            }
        }
    }

    SparseCsrMatrix::from_triplets(n, n_coarse, triplets)
}

fn build_coarse_solver(a: &SparseCsrMatrix) -> Result<CoarseSolve, MeshError> {
    let n = a.nrows();

    if n <= AMG_COARSE_LIMIT {
        let mut dense = vec![0.0_f64; n * n];

        for r in 0..n {
            for (c, val) in a.row_entries(r) {
                dense[r * n + c] = val;
            }
        }

        // Symmetrize numerically before Cholesky.
        for r in 0..n {
            for c in (r + 1)..n {
                let avg = f64::midpoint(dense[r * n + c], dense[c * n + r]);
                dense[r * n + c] = avg;
                dense[c * n + r] = avg;
            }
        }

        if let Some(l_factor) = dense_cholesky_factor(n, &dense) {
            return Ok(CoarseSolve::DenseCholesky { n, l_factor });
        }
    }

    let (diag_pos, inv_diag) = extract_diag_info(a)?;

    Ok(CoarseSolve::Sgs {
        a: a.clone(),
        diag_pos,
        inv_diag,
        sweeps: 16,
    })
}

fn dense_cholesky_factor(n: usize, a: &[f64]) -> Option<Vec<f64>> {
    let mut l = vec![0.0_f64; n * n];

    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];

            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }

            if i == j {
                if !sum.is_finite() || sum <= 1e-15 * Float::max(a[i * n + i], 1.0) {
                    return None;
                }

                l[i * n + j] = Elementary::sqrt(sum);
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }

    Some(l)
}

fn dense_cholesky_solve(n: usize, l: &[f64], b: &[f64], x: &mut [f64]) {
    // Forward solve L y = b
    for i in 0..n {
        let mut sum = b[i];

        for k in 0..i {
            sum -= l[i * n + k] * x[k];
        }

        x[i] = sum / l[i * n + i];
    }

    // Backward solve Lᵀ x = y
    for i in (0..n).rev() {
        let mut sum = x[i];

        for k in (i + 1)..n {
            sum -= l[k * n + i] * x[k];
        }

        x[i] = sum / l[i * n + i];
    }
}

#[inline]
fn gs_forward(a: &SparseCsrMatrix, diag_pos: &[usize], inv_diag: &[f64], b: &[f64], x: &mut [f64]) {
    let n = a.nrows();
    let row_ptr = a.row_ptr();
    let col_idx = a.col_idx();
    let values = a.values();

    for i in 0..n {
        let start = row_ptr[i];
        let d_pos = diag_pos[i];
        let end = row_ptr[i + 1];
        let mut sum = b[i];

        for p in start..d_pos {
            sum -= values[p] * x[col_idx[p]];
        }

        for p in (d_pos + 1)..end {
            sum -= values[p] * x[col_idx[p]];
        }

        x[i] = sum * inv_diag[i];
    }
}

#[inline]
fn gs_backward(
    a: &SparseCsrMatrix,
    diag_pos: &[usize],
    inv_diag: &[f64],
    b: &[f64],
    x: &mut [f64],
) {
    let n = a.nrows();
    let row_ptr = a.row_ptr();
    let col_idx = a.col_idx();
    let values = a.values();

    for i in (0..n).rev() {
        let start = row_ptr[i];
        let d_pos = diag_pos[i];
        let end = row_ptr[i + 1];
        let mut sum = b[i];

        for p in start..d_pos {
            sum -= values[p] * x[col_idx[p]];
        }

        for p in (d_pos + 1)..end {
            sum -= values[p] * x[col_idx[p]];
        }

        x[i] = sum * inv_diag[i];
    }
}

#[inline]
fn csr_residual(a: &SparseCsrMatrix, x: &[f64], b: &[f64], res: &mut [f64]) {
    let row_ptr = a.row_ptr();
    let col_idx = a.col_idx();
    let values = a.values();

    for (r, res_slot) in res.iter_mut().enumerate() {
        let start = row_ptr[r];
        let end = row_ptr[r + 1];
        let mut ax = 0.0_f64;

        for p in start..end {
            ax += values[p] * x[col_idx[p]];
        }

        *res_slot = b[r] - ax;
    }
}

#[inline]
fn csr_matvec(a: &SparseCsrMatrix, x: &[f64], y: &mut [f64]) {
    let row_ptr = a.row_ptr();
    let col_idx = a.col_idx();
    let values = a.values();

    for (r, y_slot) in y.iter_mut().enumerate() {
        let start = row_ptr[r];
        let end = row_ptr[r + 1];
        let mut sum = 0.0_f64;

        for p in start..end {
            sum += values[p] * x[col_idx[p]];
        }

        *y_slot = sum;
    }
}

#[inline]
fn csr_matvec_add(a: &SparseCsrMatrix, x: &[f64], y: &mut [f64]) {
    let row_ptr = a.row_ptr();
    let col_idx = a.col_idx();
    let values = a.values();

    for (r, y_slot) in y.iter_mut().enumerate() {
        let start = row_ptr[r];
        let end = row_ptr[r + 1];
        let mut sum = 0.0_f64;

        for p in start..end {
            sum += values[p] * x[col_idx[p]];
        }

        *y_slot += sum;
    }
}

#[inline]
fn csr_matvec_and_dot(a: &SparseCsrMatrix, x: &[f64], ax: &mut [f64]) -> f64 {
    let row_ptr = a.row_ptr();
    let col_idx = a.col_idx();
    let values = a.values();
    let mut xax = 0.0_f64;

    for (r, ax_slot) in ax.iter_mut().enumerate() {
        let start = row_ptr[r];
        let end = row_ptr[r + 1];
        let mut sum = 0.0_f64;

        for p in start..end {
            sum += values[p] * x[col_idx[p]];
        }

        *ax_slot = sum;
        xax += x[r] * sum;
    }

    xax
}

#[inline]
fn vec_dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .fold(0.0_f64, |acc, (&x, &y)| acc + x * y)
}

fn vec_norm2(v: &[f64]) -> f64 {
    let scale = v
        .iter()
        .fold(0.0_f64, |acc, &x| Float::max(acc, Magnitude::abs(x)));

    if scale == 0.0 {
        return 0.0;
    }

    let mut sum_sq = 0.0_f64;

    for &x in v {
        let s = x / scale;
        sum_sq += s * s;
    }

    scale * Elementary::sqrt(sum_sq)
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
