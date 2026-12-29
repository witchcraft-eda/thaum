//! End-to-end $hp$-Adaptive Mesh Refinement (`hp`-AMR) solver driver (`HpAmrSolver`) executing
//! `SOLVE -> ESTIMATE -> MARK -> REFINE/ENRICH/COARSEN` loops for 2D elliptic PDEs.

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use crate::fem::spectral_elem::{MAX_SPECTRAL_ORDER, MIN_SPECTRAL_ORDER};
use crate::fem::{SpdPreconditioner, solve_spd_pcg};
use crate::mesh::{MeshError, RegionId};

use super::constraints::AmrDofSpace;
use super::estimator::{
    amr_solution_errors, dorfler_mark, estimate_kelly_residual_error, estimate_legendre_smoothness,
    mark_for_coarsening,
};
use super::quadtree::AmrQuadMesh;

/// Refinement strategy executed at each adaptive step of [`HpAmrSolver`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum AmrStrategy {
    /// Uniform isotropic 1-to-4 $h$-refinement of all active cells (baseline reference).
    UniformH,
    /// Error-driven adaptive $h$-AMR using Kelly/residual indicators + Dörfler marking + 2:1
    /// balance (and optional coarsening).
    AdaptiveH,
    /// Full smoothness-guided $hp$-AMR: Legendre modal decay selects $p$-enrichment on locally
    /// analytic cells and 2:1 balanced $h$-refinement near singularities or steep layers.
    AdaptiveHp,
}

/// Configuration for [`HpAmrSolver`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HpAmrConfig {
    /// Adaptive strategy (`UniformH`, `AdaptiveH`, or `AdaptiveHp`).
    pub strategy: AmrStrategy,
    /// Maximum number of adaptive solve steps (including step `0` on the initial mesh).
    pub max_steps: usize,
    /// Dörfler bulk-marking fraction `θ ∈ (0, 1]` (default `0.6`).
    pub dorfler_theta: f64,
    /// Maximum quadtree refinement level permitted (default `8`).
    pub max_level: u8,
    /// Maximum spectral polynomial order permitted (`1..=6`, default `6`).
    pub max_order: usize,
    /// Legendre `$H^1$`-weighted modal decay ratio threshold `σ_thresh` below which a marked cell
    /// is classified as locally smooth and receives `$p$-enrichment` instead of `$h$-refinement`
    /// (default `0.15`).
    pub smoothness_threshold: f64,
    /// Optional coarsening fraction relative to mean squared error (`0.0` disables coarsening).
    pub coarsen_fraction: f64,
    /// Relative PCG residual tolerance for each linear solve (default `1e-12`).
    pub solver_tol: f64,
    /// Maximum PCG iterations per adaptive step (default `4000`).
    pub solver_max_iters: usize,
    /// Optional early-stopping target for the global Kelly/residual error estimate.
    pub target_estimate: f64,
}

impl Default for HpAmrConfig {
    fn default() -> Self {
        Self {
            strategy: AmrStrategy::AdaptiveHp,
            max_steps: 6,
            dorfler_theta: 0.6,
            max_level: 8,
            max_order: MAX_SPECTRAL_ORDER,
            smoothness_threshold: 0.15,
            coarsen_fraction: 0.0,
            solver_tol: 1e-12,
            solver_max_iters: 4000,
            target_estimate: 0.0,
        }
    }
}

impl HpAmrConfig {
    /// Validate configuration parameters.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::InvalidGridDimensions`] if `max_steps == 0` or `max_order` is outside
    /// `1..=6`, [`MeshError::NonFiniteCoordinate`] if any floating parameter is non-finite, or
    /// [`MeshError::NonPositiveSpacing`] if tolerances or thresholds are out of range.
    pub fn validate(&self) -> Result<(), MeshError> {
        if self.max_steps == 0
            || !(MIN_SPECTRAL_ORDER..=MAX_SPECTRAL_ORDER).contains(&self.max_order)
        {
            return Err(MeshError::InvalidGridDimensions);
        }

        if !self.dorfler_theta.is_finite()
            || !self.smoothness_threshold.is_finite()
            || !self.coarsen_fraction.is_finite()
            || !self.solver_tol.is_finite()
            || !self.target_estimate.is_finite()
        {
            return Err(MeshError::NonFiniteCoordinate);
        }

        if self.dorfler_theta <= 0.0
            || self.dorfler_theta > 1.0
            || self.smoothness_threshold < 0.0
            || self.coarsen_fraction < 0.0
            || self.solver_tol <= 0.0
            || self.target_estimate < 0.0
            || self.solver_max_iters == 0
        {
            return Err(MeshError::NonPositiveSpacing);
        }

        Ok(())
    }
}

/// Convergence and mesh-adaptation telemetry recorded at each step of [`HpAmrSolver`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HpAmrStepReport {
    /// Zero-based adaptive iteration index.
    pub step: usize,
    /// Number of active quadtree leaf cells.
    pub num_active_cells: usize,
    /// Number of unconstrained $H^1$-conforming master true DOFs.
    pub num_true_dofs: usize,
    /// Total element-local GLL DOFs (`∑ (p_K + 1)²`).
    pub num_local_dofs: usize,
    /// Number of constrained hanging T-junction vertices.
    pub hanging_vertices: usize,
    /// `(min_level, max_level)` among active leaves.
    pub level_range: (u8, u8),
    /// `(min_order, max_order)` among active leaves.
    pub order_range: (usize, usize),
    /// Global Kelly / residual a-posteriori error estimate.
    pub error_estimate: f64,
    /// Exact `L²` error (populated by [`HpAmrSolver::solve_with_exact`]).
    pub l2_error: Option<f64>,
    /// Exact `H¹` seminorm error (populated by [`HpAmrSolver::solve_with_exact`]).
    pub h1_error: Option<f64>,
    /// IC(0)-PCG iterations used on the constrained Galerkin system.
    pub cg_iterations: usize,
    /// Number of cells $h$-refined after this step (including 2:1 balance ripples).
    pub h_refined_count: usize,
    /// Number of cells $p$-enriched after this step.
    pub p_enriched_count: usize,
    /// Number of parent cells restored by coarsening after this step.
    pub coarsened_count: usize,
}

/// Complete output of an [`HpAmrSolver`] run.
#[derive(Clone, Debug)]
pub struct HpAmrResult {
    /// Final adapted 2:1 balanced non-conforming $hp$ mesh.
    pub mesh: AmrQuadMesh,
    /// Conforming $hp$-FEM DOF space and prolongation matrix `P` for the final mesh.
    pub dof_space: AmrDofSpace,
    /// Final conforming true-DOF solution vector `u_true`.
    pub u_true: Vec<f64>,
    /// Final element-local GLL solution vector `u_local = P u_true`.
    pub u_local: Vec<f64>,
    /// Per-step convergence and refinement history.
    pub history: Vec<HpAmrStepReport>,
}

/// Complete 2D $hp$-AMR Poisson/reaction solver executing the adaptive loop
/// `SOLVE -> ESTIMATE -> MARK -> REFINE/ENRICH/COARSEN`.
#[derive(Clone, Copy, Debug)]
pub struct HpAmrSolver {
    config: HpAmrConfig,
}

impl HpAmrSolver {
    /// Construct an [`HpAmrSolver`] with validated [`HpAmrConfig`].
    ///
    /// # Errors
    ///
    /// Returns any validation error from [`HpAmrConfig::validate`].
    pub fn new(config: HpAmrConfig) -> Result<Self, MeshError> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Active solver configuration.
    #[inline]
    pub const fn config(&self) -> HpAmrConfig {
        self.config
    }

    /// Run the adaptive $hp$-AMR loop for `-∇ · (α ∇u) + β u = f` with Dirichlet boundary data
    /// `u|_{∂Ω} = dirichlet_bc(x, y)`.
    ///
    /// # Errors
    ///
    /// Returns any mesh, constraint, assembly, estimator, or linear-solver [`MeshError`].
    pub fn solve(
        &self,
        initial_mesh: AmrQuadMesh,
        stiffness_weight: impl Fn(RegionId) -> f64,
        mass_weight: impl Fn(RegionId) -> f64,
        rhs: impl Fn([f64; 2], RegionId) -> f64,
        dirichlet_bc: impl Fn([f64; 2]) -> f64,
    ) -> Result<HpAmrResult, MeshError> {
        self.run_loop(
            initial_mesh,
            stiffness_weight,
            mass_weight,
            rhs,
            dirichlet_bc,
            None::<(fn([f64; 2]) -> f64, fn([f64; 2]) -> [f64; 2])>,
        )
    }

    /// Run the adaptive $hp$-AMR loop while evaluating exact `L²` and `H¹` seminorm errors
    /// against `(exact_u, exact_grad_u)` at every adaptive step.
    ///
    /// # Errors
    ///
    /// Returns any mesh, constraint, assembly, estimator, or linear-solver [`MeshError`].
    #[allow(clippy::too_many_arguments)]
    pub fn solve_with_exact(
        &self,
        initial_mesh: AmrQuadMesh,
        stiffness_weight: impl Fn(RegionId) -> f64,
        mass_weight: impl Fn(RegionId) -> f64,
        rhs: impl Fn([f64; 2], RegionId) -> f64,
        dirichlet_bc: impl Fn([f64; 2]) -> f64,
        exact_u: impl Fn([f64; 2]) -> f64,
        exact_grad_u: impl Fn([f64; 2]) -> [f64; 2],
    ) -> Result<HpAmrResult, MeshError> {
        self.run_loop(
            initial_mesh,
            stiffness_weight,
            mass_weight,
            rhs,
            dirichlet_bc,
            Some((exact_u, exact_grad_u)),
        )
    }

    fn run_loop<EU, EG>(
        &self,
        mut mesh: AmrQuadMesh,
        stiffness_weight: impl Fn(RegionId) -> f64,
        mass_weight: impl Fn(RegionId) -> f64,
        rhs: impl Fn([f64; 2], RegionId) -> f64,
        dirichlet_bc: impl Fn([f64; 2]) -> f64,
        exact: Option<(EU, EG)>,
    ) -> Result<HpAmrResult, MeshError>
    where
        EU: Fn([f64; 2]) -> f64,
        EG: Fn([f64; 2]) -> [f64; 2],
    {
        let mut history = Vec::with_capacity(self.config.max_steps);
        let mut last_dof_space = None;
        let mut last_u_true = Vec::new();
        let mut last_u_local = Vec::new();

        for step in 0..self.config.max_steps {
            // 1. SOLVE: build exact P, assemble Pᵀ A P and Pᵀ b, lift inhomogeneous Dirichlet BC.
            let dof_space = AmrDofSpace::build(&mesh)?;
            let (a_true, b_true) = dof_space.assemble_constrained_system(
                &mesh,
                &stiffness_weight,
                &mass_weight,
                &rhs,
            )?;

            let n_true = dof_space.num_true_dofs();
            let bnd_dofs = dof_space.boundary_true_dofs();
            let coords = dof_space.true_coords();

            let mut u_bc = vec![0.0_f64; n_true];

            for &d in bnd_dofs {
                let val = dirichlet_bc(coords[d]);

                if !val.is_finite() {
                    return Err(MeshError::NonFiniteCoordinate);
                }

                u_bc[d] = val;
            }

            let a_ubc = a_true.matvec(&u_bc)?;
            let mut b_free: Vec<f64> = b_true
                .iter()
                .zip(a_ubc.iter())
                .map(|(&bi, &au)| bi - au)
                .collect();

            let a_bc = a_true.apply_homogeneous_dirichlet(&mut b_free, bnd_dofs)?;
            let (delta, cg_rep) = solve_spd_pcg(
                &a_bc,
                &b_free,
                SpdPreconditioner::Ic0,
                self.config.solver_tol,
                self.config.solver_max_iters,
            )?;

            let u_true: Vec<f64> = delta
                .iter()
                .zip(u_bc.iter())
                .map(|(&du, &ub)| du + ub)
                .collect();
            let u_local = dof_space.prolongate(&u_true)?;

            // 2. ESTIMATE: Kelly/residual face-jump indicator + optional exact L2/H1 errors.
            let estimate = estimate_kelly_residual_error(
                &mesh,
                &dof_space,
                &u_local,
                &stiffness_weight,
                &mass_weight,
                &rhs,
            )?;

            let (l2_error, h1_error) = if let Some((ref eu, ref eg)) = exact {
                let (l2, h1) = amr_solution_errors(&mesh, &dof_space, &u_local, eu, eg)?;
                (Some(l2), Some(h1))
            } else {
                (None, None)
            };

            let mut report = HpAmrStepReport {
                step,
                num_active_cells: mesh.active_cell_count(),
                num_true_dofs: n_true,
                num_local_dofs: dof_space.num_local_dofs(),
                hanging_vertices: dof_space.hanging_vertex_count(),
                level_range: mesh.level_range(),
                order_range: mesh.order_range(),
                error_estimate: estimate.global_estimate,
                l2_error,
                h1_error,
                cg_iterations: cg_rep.iterations,
                h_refined_count: 0,
                p_enriched_count: 0,
                coarsened_count: 0,
            };

            let is_last = step + 1 == self.config.max_steps
                || (self.config.target_estimate > 0.0
                    && estimate.global_estimate <= self.config.target_estimate);

            if is_last {
                history.push(report);
                last_dof_space = Some(dof_space);
                last_u_true = u_true;
                last_u_local = u_local;
                break;
            }

            // 3. MARK & 4. ADAPT: UniformH, AdaptiveH, or smoothness-guided AdaptiveHp.
            match self.config.strategy {
                AmrStrategy::UniformH => {
                    let (_, max_lvl) = mesh.level_range();

                    if max_lvl < self.config.max_level {
                        report.h_refined_count = mesh.refine_uniform();
                    }
                }
                AmrStrategy::AdaptiveH => {
                    let marked =
                        dorfler_mark(&estimate.cell_indicators, self.config.dorfler_theta)?;
                    let h_cells: Vec<usize> = marked
                        .into_iter()
                        .filter(|&cid| mesh.cells()[cid].level < self.config.max_level)
                        .collect();

                    if !h_cells.is_empty() {
                        report.h_refined_count = mesh.refine_cells(&h_cells)?;
                    }

                    if self.config.coarsen_fraction > 0.0 {
                        let coarsen_candidates = mark_for_coarsening(
                            &estimate.cell_indicators,
                            self.config.coarsen_fraction,
                        )?;
                        report.coarsened_count = mesh.coarsen_cells(&coarsen_candidates)?;
                    }
                }
                AmrStrategy::AdaptiveHp => {
                    let marked =
                        dorfler_mark(&estimate.cell_indicators, self.config.dorfler_theta)?;
                    let smoothness = estimate_legendre_smoothness(&mesh, &dof_space, &u_local)?;
                    let smooth_map: BTreeMap<usize, f64> = smoothness.into_iter().collect();
                    let eta_map: BTreeMap<usize, f64> =
                        estimate.cell_indicators.iter().copied().collect();
                    let max_eta = estimate
                        .cell_indicators
                        .iter()
                        .map(|&(_, e)| e)
                        .fold(0.0_f64, f64::max);

                    let mut h_cells = Vec::new();
                    let mut p_cells = Vec::new();

                    for cid in marked {
                        let cell = &mesh.cells()[cid];
                        let sigma = smooth_map.get(&cid).copied().unwrap_or(1.0);
                        let eta = eta_map.get(&cid).copied().unwrap_or(0.0);

                        let prefer_p = if cell.order >= 2 {
                            sigma < self.config.smoothness_threshold
                        } else {
                            // For p = 1, lift non-peak marked cells to p = 2 to activate modal decay.
                            eta < 0.5 * max_eta
                        };

                        if prefer_p && cell.order < self.config.max_order {
                            p_cells.push(cid);
                        } else if cell.level < self.config.max_level {
                            h_cells.push(cid);
                        } else if cell.order < self.config.max_order {
                            p_cells.push(cid);
                        }
                    }

                    if !p_cells.is_empty() {
                        report.p_enriched_count =
                            mesh.enrich_order(&p_cells, self.config.max_order)?;
                    }

                    if !h_cells.is_empty() {
                        report.h_refined_count = mesh.refine_cells(&h_cells)?;
                    }

                    if self.config.coarsen_fraction > 0.0 {
                        let coarsen_candidates = mark_for_coarsening(
                            &estimate.cell_indicators,
                            self.config.coarsen_fraction,
                        )?;
                        report.coarsened_count = mesh.coarsen_cells(&coarsen_candidates)?;
                    }
                }
            }

            history.push(report);

            if report.h_refined_count == 0
                && report.p_enriched_count == 0
                && report.coarsened_count == 0
            {
                last_dof_space = Some(dof_space);
                last_u_true = u_true;
                last_u_local = u_local;
                break;
            }
        }

        let dof_space = match last_dof_space {
            Some(ds) => ds,
            None => AmrDofSpace::build(&mesh)?,
        };

        Ok(HpAmrResult {
            mesh,
            dof_space,
            u_true: last_u_true,
            u_local: last_u_local,
            history,
        })
    }
}
