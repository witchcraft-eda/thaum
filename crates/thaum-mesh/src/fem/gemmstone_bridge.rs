//! Opt-in `gemmstone` + `cauldrun` sparse solver bridge for `thaum-mesh` (`feature = "linalg"`).
//!
//! Converts [`SparseCsrMatrix`] directly into [`gemmstone::sparse::CompressedMat<f64, usize>`]
//! and exposes live end-to-end SPD Algebraic Multigrid (`solve_spd_gemmstone_amg`) and
//! Hiptmair–Xu Auxiliary-Space Maxwell Solver (`solve_curl_curl_gemmstone_ams`) routines
//! consuming [`AmsOperatorData`].

use alloc::vec;
use alloc::vec::Vec;

use cauldrun::{Executor, MemBuffer};
use gemmstone::iterative::{Cg, IterativeOptions};
use gemmstone::sparse::{
    AmgOptions, AmsOptions, AmsPreconditioner, AmsStats, CompressedMat, Major, SpdMethod,
    SpdSolver, SpdSolverOptions, VectorView, VectorViewMut,
};
use thaum::{Elementary, Float, Magnitude};

use crate::fem::assemble::AmsOperatorData;
use crate::fem::sparse::SparseCsrMatrix;
use crate::mesh::MeshError;

/// Convergence diagnostics returned by [`solve_spd_gemmstone_amg`] and
/// [`solve_spd_gemmstone_amg_with_options`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GemmstoneSolveReport {
    /// Number of Krylov iterations executed.
    pub iterations: usize,
    /// True recomputed Euclidean residual norm `‖b - A x‖₂`.
    pub residual_norm: f64,
    /// Whether the true residual met `residual_norm <= tol * ‖b‖₂`.
    pub converged: bool,
}

/// Convergence and multigrid hierarchy diagnostics returned by [`solve_curl_curl_gemmstone_ams`]
/// and [`solve_curl_curl_gemmstone_ams_with_options`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GemmstoneAmsReport {
    /// Number of AMS-preconditioned CG iterations executed.
    pub iterations: usize,
    /// True recomputed Euclidean residual norm `‖b - A x‖₂`.
    pub residual_norm: f64,
    /// Whether the true residual met `residual_norm <= tol * ‖b‖₂`.
    pub converged: bool,
    /// Structural and auxiliary multigrid-level diagnostics from `gemmstone::sparse::AmsPreconditioner`.
    pub stats: AmsStats,
}

/// Convert a `thaum-mesh` [`SparseCsrMatrix`] into an owned
/// [`gemmstone::sparse::CompressedMat<f64, usize>`] in row-major (`CSR`) layout.
///
/// # Errors
///
/// Returns [`MeshError::DegenerateCell`] if the CSR structure fails `gemmstone` pattern
/// validation.
pub fn sparse_csr_to_gemmstone(
    mat: &SparseCsrMatrix,
) -> Result<CompressedMat<f64, usize>, MeshError> {
    CompressedMat::new(
        Major::Row,
        mat.nrows(),
        mat.ncols(),
        mat.row_ptr().to_vec(),
        mat.col_idx().to_vec(),
        mat.values().to_vec(),
    )
    .map_err(|_| MeshError::DegenerateCell { cell_index: 0 })
}

/// Convert a [`gemmstone::sparse::CompressedMat<f64, usize>`] (CSR or CSC) back into a
/// `thaum-mesh` [`SparseCsrMatrix`].
///
/// # Errors
///
/// Returns [`MeshError::NonFiniteCoordinate`] if any entry is non-finite, or
/// [`MeshError::DegenerateCell`] if format conversion fails.
pub fn gemmstone_to_sparse_csr(
    mat: &CompressedMat<f64, usize>,
) -> Result<SparseCsrMatrix, MeshError> {
    let csr = mat
        .to_csr()
        .map_err(|_| MeshError::DegenerateCell { cell_index: 0 })?;
    let view = csr.as_view();
    let mut triplets = Vec::with_capacity(csr.nnz());

    for r in 0..csr.nrows() {
        let (cols, vals) = view.lane(r);

        for (&c, &v) in cols.iter().zip(vals.iter()) {
            triplets.push((r, c, v));
        }
    }

    SparseCsrMatrix::from_triplets(csr.nrows(), csr.ncols(), triplets)
}

impl SparseCsrMatrix {
    /// Convert this CSR matrix into an owned [`gemmstone::sparse::CompressedMat<f64, usize>`].
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::DegenerateCell`] if pattern validation fails.
    #[inline]
    pub fn to_gemmstone_csr(&self) -> Result<CompressedMat<f64, usize>, MeshError> {
        sparse_csr_to_gemmstone(self)
    }
}

/// Solve an SPD sparse linear system `A x = b` end-to-end using `gemmstone`'s equilibrated
/// mixed-precision Flexible PCG with Aggregation Algebraic Multigrid (`AMG`) preconditioning.
///
/// # Errors
///
/// Returns [`MeshError::FieldLengthMismatch`] if `a` is not square or `b.len() != a.nrows()`,
/// [`MeshError::NonFiniteCoordinate`] if `tol` or any entry of `b` is non-finite,
/// [`MeshError::NonPositiveSpacing`] if `tol <= 0.0`, or [`MeshError::DegenerateCell`] if the
/// matrix is not SPD or solver setup fails.
pub fn solve_spd_gemmstone_amg(
    a: &SparseCsrMatrix,
    b: &[f64],
    tol: f64,
    max_iters: usize,
) -> Result<(Vec<f64>, GemmstoneSolveReport), MeshError> {
    solve_spd_gemmstone_amg_with_options(a, b, AmgOptions::default(), tol, max_iters, Executor::Seq)
}

/// Solve an SPD sparse linear system `A x = b` using `gemmstone` AMG-preconditioned PCG with
/// explicit [`AmgOptions`] and a `cauldrun` [`Executor`].
///
/// # Errors
///
/// Returns the same [`MeshError`] variants as [`solve_spd_gemmstone_amg`].
pub fn solve_spd_gemmstone_amg_with_options(
    a: &SparseCsrMatrix,
    b: &[f64],
    amg_options: AmgOptions,
    tol: f64,
    max_iters: usize,
    exec: Executor<'_>,
) -> Result<(Vec<f64>, GemmstoneSolveReport), MeshError> {
    validate_square_system(a, b, tol)?;

    let n = a.nrows();

    if n == 0 {
        return Ok((
            Vec::new(),
            GemmstoneSolveReport {
                iterations: 0,
                residual_norm: 0.0,
                converged: true,
            },
        ));
    }

    let b_norm = vec_norm2(b);

    if b_norm == 0.0 {
        return Ok((
            vec![0.0; n],
            GemmstoneSolveReport {
                iterations: 0,
                residual_norm: 0.0,
                converged: true,
            },
        ));
    }

    let a_gm = sparse_csr_to_gemmstone(a)?;
    let opts = SpdSolverOptions::default()
        .with_method(SpdMethod::MixedPcgAmg)
        .with_amg(amg_options)
        .with_rtol(tol)
        .with_atol(0.0)
        .with_max_iterations(max_iters);

    let mut solver = SpdSolver::prepare(a_gm.as_view(), opts)
        .map_err(|_| MeshError::DegenerateCell { cell_index: 0 })?;

    let mut x = vec![0.0_f64; n];
    let report = solver
        .solve_with_executor(
            VectorView::from_slice(b),
            VectorViewMut::from_slice(&mut x),
            exec,
        )
        .map_err(|_| MeshError::DegenerateCell { cell_index: 0 })?;

    let true_res = true_residual_norm(a, &x, b)?;

    Ok((
        x,
        GemmstoneSolveReport {
            iterations: report.iterations(),
            residual_norm: true_res,
            converged: report.is_converged() && true_res <= tol * b_norm * (1.0 + 1e-6),
        },
    ))
}

/// Solve a 3D `H(curl)` curl-curl + mass linear system `A e = b` end-to-end using `gemmstone`'s
/// Hiptmair–Xu Auxiliary-Space Maxwell Solver (`AmsPreconditioner`) + `Cg`, directly consuming
/// the [`AmsOperatorData`] exported by [`crate::fem::build_ams_operator_data`].
///
/// Automatically handles both natural (PMC) boundary systems and homogeneous PEC Dirichlet
/// boundary systems produced by [`SparseCsrMatrix::apply_homogeneous_dirichlet`] (extracting the
/// exact free interior subspace and interior `G`, `Π_x`, `Π_y`, `Π_z` operators when PEC boundary
/// rows are identity-constrained).
///
/// # Errors
///
/// Returns [`MeshError::FieldLengthMismatch`] if `a`, `b`, or `ams_data` have incompatible
/// dimensions, [`MeshError::NonFiniteCoordinate`] if `tol` or any entry of `b` is non-finite,
/// [`MeshError::NonPositiveSpacing`] if `tol <= 0.0`, or [`MeshError::DegenerateCell`] if `a` is
/// not SPD or AMS setup/solve fails.
pub fn solve_curl_curl_gemmstone_ams(
    a: &SparseCsrMatrix,
    b: &[f64],
    ams_data: &AmsOperatorData,
    tol: f64,
    max_iters: usize,
) -> Result<(Vec<f64>, GemmstoneAmsReport), MeshError> {
    solve_curl_curl_gemmstone_ams_with_options(
        a,
        b,
        ams_data,
        AmsOptions::default(),
        tol,
        max_iters,
        Executor::Seq,
    )
}

/// Solve a 3D `H(curl)` curl-curl + mass linear system `A e = b` using `gemmstone` Hiptmair–Xu
/// `AMS` + `Cg` with explicit [`AmsOptions`] and a `cauldrun` [`Executor`].
///
/// # Errors
///
/// Returns the same [`MeshError`] variants as [`solve_curl_curl_gemmstone_ams`].
pub fn solve_curl_curl_gemmstone_ams_with_options(
    a: &SparseCsrMatrix,
    b: &[f64],
    ams_data: &AmsOperatorData,
    ams_options: AmsOptions,
    tol: f64,
    max_iters: usize,
    exec: Executor<'_>,
) -> Result<(Vec<f64>, GemmstoneAmsReport), MeshError> {
    validate_square_system(a, b, tol)?;

    let n_edges = a.nrows();
    let n_nodes = ams_data.discrete_gradient.ncols();

    if ams_data.discrete_gradient.nrows() != n_edges {
        return Err(MeshError::FieldLengthMismatch {
            expected: n_edges,
            actual: ams_data.discrete_gradient.nrows(),
        });
    }

    if n_edges == 0 {
        return Ok((
            Vec::new(),
            GemmstoneAmsReport {
                iterations: 0,
                residual_norm: 0.0,
                converged: true,
                stats: AmsStats {
                    num_edges: 0,
                    num_nodes: 0,
                    has_potential_subspace: false,
                    potential_amg_levels: 0,
                    vector_amg_levels: [0, 0, 0],
                },
            },
        ));
    }

    // Pad Π_x, Π_y, Π_z if targeting 2nd-order Nédélec where Π covers lowest-order block.
    let pi_x_full = pad_csr_to_shape(&ams_data.pi_x, n_edges, n_nodes)?;
    let pi_y_full = pad_csr_to_shape(&ams_data.pi_y, n_edges, n_nodes)?;
    let pi_z_full = pad_csr_to_shape(&ams_data.pi_z, n_edges, n_nodes)?;

    // Detect if homogeneous PEC Dirichlet boundary conditions were symmetrically eliminated on `a`.
    let pec_eliminated = !ams_data.boundary_edge_dofs.is_empty()
        && ams_data.boundary_edge_dofs.iter().all(|&d| {
            d < n_edges
                && b[d] == 0.0
                && a.row_ptr()[d + 1] == a.row_ptr()[d] + 1
                && a.col_idx()[a.row_ptr()[d]] == d
                && a.values()[a.row_ptr()[d]] == 1.0
        });

    let b_norm = vec_norm2(b);

    let (a_solve, g_solve, pi_solve, b_solve, free_edges_opt) = if pec_eliminated {
        let free_edges = complement_indices(n_edges, &ams_data.boundary_edge_dofs);
        let free_nodes = complement_indices(n_nodes, &ams_data.boundary_h1_dofs);

        if free_edges.is_empty() {
            let x = vec![0.0_f64; n_edges];
            let res = true_residual_norm(a, &x, b)?;

            return Ok((
                x,
                GemmstoneAmsReport {
                    iterations: 0,
                    residual_norm: res,
                    converged: true,
                    stats: AmsStats {
                        num_edges: 0,
                        num_nodes: free_nodes.len(),
                        has_potential_subspace: false,
                        potential_amg_levels: 0,
                        vector_amg_levels: [0, 0, 0],
                    },
                },
            ));
        }

        let a_sub = a.extract_submatrix(&free_edges, &free_edges)?;
        let g_sub = ams_data
            .discrete_gradient
            .extract_submatrix(&free_edges, &free_nodes)?;
        let px_sub = pi_x_full.extract_submatrix(&free_edges, &free_nodes)?;
        let py_sub = pi_y_full.extract_submatrix(&free_edges, &free_nodes)?;
        let pz_sub = pi_z_full.extract_submatrix(&free_edges, &free_nodes)?;
        let b_sub: Vec<f64> = free_edges.iter().map(|&e| b[e]).collect();

        (
            a_sub,
            g_sub,
            [px_sub, py_sub, pz_sub],
            b_sub,
            Some(free_edges),
        )
    } else {
        (
            a.clone(),
            ams_data.discrete_gradient.clone(),
            [pi_x_full, pi_y_full, pi_z_full],
            b.to_vec(),
            None,
        )
    };

    let a_gm = sparse_csr_to_gemmstone(&a_solve)?;
    let g_gm = sparse_csr_to_gemmstone(&g_solve)?;
    let px_gm = sparse_csr_to_gemmstone(&pi_solve[0])?;
    let py_gm = sparse_csr_to_gemmstone(&pi_solve[1])?;
    let pz_gm = sparse_csr_to_gemmstone(&pi_solve[2])?;

    let ams = AmsPreconditioner::build_with_pi_and_executor(
        a_gm.as_view(),
        g_gm.as_view(),
        [px_gm.as_view(), py_gm.as_view(), pz_gm.as_view()],
        ams_options,
        exec,
    )
    .map_err(|_| MeshError::DegenerateCell { cell_index: 0 })?;

    let stats = ams.stats();

    if b_norm == 0.0 {
        return Ok((
            vec![0.0_f64; n_edges],
            GemmstoneAmsReport {
                iterations: 0,
                residual_norm: 0.0,
                converged: true,
                stats,
            },
        ));
    }

    let a_view = a_gm.as_view();
    let iter_opts = IterativeOptions {
        rtol: tol,
        atol: 0.0,
        max_iterations: max_iters,
        ..IterativeOptions::default()
    };

    let scratch_req = Cg::scratch_req(&a_view, &ams, exec);
    let mut scratch = MemBuffer::new(scratch_req);
    let mut x_solve = vec![0.0_f64; a_solve.nrows()];

    let outcome = Cg::solve_in_place(
        &a_view,
        &ams,
        VectorView::from_slice(&b_solve),
        VectorViewMut::from_slice(&mut x_solve),
        iter_opts,
        exec,
        &mut scratch,
    )
    .map_err(|_| MeshError::DegenerateCell { cell_index: 0 })?;

    let x_full = if let Some(free_edges) = free_edges_opt {
        let mut full = vec![0.0_f64; n_edges];

        for (local_i, &global_e) in free_edges.iter().enumerate() {
            full[global_e] = x_solve[local_i];
        }

        full
    } else {
        x_solve
    };

    let true_res = true_residual_norm(a, &x_full, b)?;

    Ok((
        x_full,
        GemmstoneAmsReport {
            iterations: outcome.iterations(),
            residual_norm: true_res,
            converged: outcome.is_converged() && true_res <= tol * b_norm * (1.0 + 1e-6),
            stats,
        },
    ))
}

fn validate_square_system(a: &SparseCsrMatrix, b: &[f64], tol: f64) -> Result<(), MeshError> {
    if a.nrows() != a.ncols() {
        return Err(MeshError::FieldLengthMismatch {
            expected: a.nrows(),
            actual: a.ncols(),
        });
    }

    if b.len() != a.nrows() {
        return Err(MeshError::FieldLengthMismatch {
            expected: a.nrows(),
            actual: b.len(),
        });
    }

    if !tol.is_finite() || b.iter().any(|v| !v.is_finite()) {
        return Err(MeshError::NonFiniteCoordinate);
    }

    if tol <= 0.0 {
        return Err(MeshError::NonPositiveSpacing);
    }

    Ok(())
}

fn pad_csr_to_shape(
    mat: &SparseCsrMatrix,
    nrows: usize,
    ncols: usize,
) -> Result<SparseCsrMatrix, MeshError> {
    if mat.nrows() == nrows && mat.ncols() == ncols {
        return Ok(mat.clone());
    }

    if mat.nrows() > nrows || mat.ncols() > ncols {
        return Err(MeshError::FieldLengthMismatch {
            expected: nrows,
            actual: mat.nrows(),
        });
    }

    let mut triplets = Vec::with_capacity(mat.nnz());

    for r in 0..mat.nrows() {
        for (c, v) in mat.row_entries(r) {
            triplets.push((r, c, v));
        }
    }

    SparseCsrMatrix::from_triplets(nrows, ncols, triplets)
}

fn complement_indices(total: usize, excluded: &[usize]) -> Vec<usize> {
    let mut is_excl = vec![false; total];

    for &idx in excluded {
        if idx < total {
            is_excl[idx] = true;
        }
    }

    is_excl
        .iter()
        .enumerate()
        .filter_map(|(i, &e)| (!e).then_some(i))
        .collect()
}

fn true_residual_norm(a: &SparseCsrMatrix, x: &[f64], b: &[f64]) -> Result<f64, MeshError> {
    let ax = a.matvec(x)?;
    let mut r = Vec::with_capacity(b.len());

    for (&bi, &axi) in b.iter().zip(ax.iter()) {
        r.push(bi - axi);
    }

    Ok(vec_norm2(&r))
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
