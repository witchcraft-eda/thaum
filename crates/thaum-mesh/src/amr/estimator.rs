//! A-posteriori Kelly / residual face-jump error estimation, Dörfler bulk marking, coarsening
//! marking, and discrete Legendre modal smoothness estimation for 2D $hp$-AMR.

use alloc::vec;
use alloc::vec::Vec;

use thaum::{Elementary, Float, Magnitude};

use crate::fem::spectral_elem::GllRule1D;
use crate::mesh::{MeshError, RegionId};

use super::constraints::AmrDofSpace;
use super::quadtree::{AmrQuadCell, AmrQuadMesh, FaceNeighbor, QuadSide};

/// Element-wise and global Kelly / residual a-posteriori error estimates.
#[derive(Clone, Debug, PartialEq)]
pub struct KellyEstimate {
    /// Per-active-cell error indicators `(cell_id, eta_K)` in active leaf order.
    pub cell_indicators: Vec<(usize, f64)>,
    /// Global `L²`-aggregated error estimate `sqrt(∑_K eta_K²)`.
    pub global_estimate: f64,
}

/// Evaluate combined interior-residual and Kelly normal-flux face-jump a-posteriori error
/// indicators `η_K` across all active leaves of `mesh` for
/// `-∇ · (α ∇u) + β u = f`.
///
/// Handles both conforming faces and 2:1 non-conforming hanging-node / variable-order faces
/// using exact 1D Lagrange basis evaluation along shared face segments.
///
/// # Errors
///
/// Returns [`MeshError::FieldLengthMismatch`] if `u_local.len() != dof_space.num_local_dofs()`,
/// or [`MeshError::NonFiniteCoordinate`] if any material weight or RHS value is non-finite.
pub fn estimate_kelly_residual_error(
    mesh: &AmrQuadMesh,
    dof_space: &AmrDofSpace,
    u_local: &[f64],
    stiffness_weight: impl Fn(RegionId) -> f64,
    mass_weight: impl Fn(RegionId) -> f64,
    rhs: impl Fn([f64; 2], RegionId) -> f64,
) -> Result<KellyEstimate, MeshError> {
    if u_local.len() != dof_space.num_local_dofs() {
        return Err(MeshError::FieldLengthMismatch {
            expected: dof_space.num_local_dofs(),
            actual: u_local.len(),
        });
    }

    let mut rules: Vec<Option<GllRule1D>> = vec![None; 7];

    for (p, slot) in rules.iter_mut().enumerate().skip(1) {
        *slot = Some(GllRule1D::new(p)?);
    }

    let adj = mesh.face_adjacency();
    let active = dof_space.active_cells();
    let mut cell_indicators = Vec::with_capacity(active.len());
    let mut total_sq = 0.0_f64;

    for (leaf_idx, &cid) in active.iter().enumerate() {
        let cell = &mesh.cells()[cid];
        let p = cell.order;
        let n = p + 1;
        let Some(rule) = &rules[p] else {
            return Err(MeshError::InvalidGridDimensions);
        };

        let alpha = stiffness_weight(cell.region);
        let beta = mass_weight(cell.region);

        if !alpha.is_finite() || !beta.is_finite() || alpha <= 0.0 {
            return Err(MeshError::NonFiniteCoordinate);
        }

        let u_cell = &u_local[dof_space.local_range(leaf_idx)];
        let [x0, y0, x1, y1] = cell.bounds;
        let hx = x1 - x0;
        let hy = y1 - y0;
        let h_diam = cell.diameter();
        let det_j = 0.25 * hx * hy;

        // 1. Interior element residual: (h_K^2 / (p_K^2 α)) ∫_K |f + α Δu_h - β u_h|² dA.
        let nodes = rule.nodes();
        let weights = rule.weights();
        let d = rule.diff_matrix();

        let mut u_xi = vec![0.0_f64; n * n];
        let mut u_eta = vec![0.0_f64; n * n];

        for j in 0..n {
            for i in 0..n {
                let mut sx = 0.0_f64;
                let mut sy = 0.0_f64;

                for m in 0..n {
                    sx += d[i * n + m] * u_cell[j * n + m];
                    sy += d[j * n + m] * u_cell[m * n + i];
                }

                u_xi[j * n + i] = sx;
                u_eta[j * n + i] = sy;
            }
        }

        let inv_hx2_4 = 4.0 / (hx * hx);
        let inv_hy2_4 = 4.0 / (hy * hy);
        let mut int_res_sq = 0.0_f64;

        for j in 0..n {
            let ty = f64::midpoint(1.0, nodes[j]);
            let y = (1.0 - ty) * y0 + ty * y1;

            for i in 0..n {
                let tx = f64::midpoint(1.0, nodes[i]);
                let x = (1.0 - tx) * x0 + tx * x1;

                let mut u_xx_ref = 0.0_f64;
                let mut u_yy_ref = 0.0_f64;

                for m in 0..n {
                    u_xx_ref += d[i * n + m] * u_xi[j * n + m];
                    u_yy_ref += d[j * n + m] * u_eta[m * n + i];
                }

                let lap_u = inv_hx2_4 * u_xx_ref + inv_hy2_4 * u_yy_ref;
                let f_val = rhs([x, y], cell.region);

                if !f_val.is_finite() {
                    return Err(MeshError::NonFiniteCoordinate);
                }

                let res = f_val + alpha * lap_u - beta * u_cell[j * n + i];
                int_res_sq += det_j * weights[i] * weights[j] * res * res;
            }
        }

        let pf = p as f64;
        let eta_int_sq = (h_diam * h_diam) / (pf * pf * alpha) * int_res_sq;

        // 2. Kelly normal-flux jump across every interior face segment (conforming & hanging).
        let mut eta_jump_sq = 0.0_f64;

        for side in QuadSide::ALL {
            match adj.side(cid, side) {
                FaceNeighbor::Boundary => {}
                FaceNeighbor::Conforming(nb_id) => {
                    let nb_cell = &mesh.cells()[nb_id];
                    let alpha_nb = stiffness_weight(nb_cell.region);

                    if !alpha_nb.is_finite() || alpha_nb <= 0.0 {
                        return Err(MeshError::NonFiniteCoordinate);
                    }

                    let nb_leaf = dof_space
                        .leaf_index(nb_id)
                        .ok_or(MeshError::DegenerateCell { cell_index: nb_id })?;
                    let u_nb = &u_local[dof_space.local_range(nb_leaf)];

                    eta_jump_sq += integrate_face_jump(
                        cell,
                        u_cell,
                        alpha,
                        side,
                        nb_cell,
                        u_nb,
                        alpha_nb,
                        FaceSegmentMap::FullToFull,
                        &rules,
                    )?;
                }
                FaceNeighbor::Coarse {
                    neighbor: nb_id,
                    half,
                } => {
                    let nb_cell = &mesh.cells()[nb_id];
                    let alpha_nb = stiffness_weight(nb_cell.region);

                    if !alpha_nb.is_finite() || alpha_nb <= 0.0 {
                        return Err(MeshError::NonFiniteCoordinate);
                    }

                    let nb_leaf = dof_space
                        .leaf_index(nb_id)
                        .ok_or(MeshError::DegenerateCell { cell_index: nb_id })?;
                    let u_nb = &u_local[dof_space.local_range(nb_leaf)];

                    eta_jump_sq += integrate_face_jump(
                        cell,
                        u_cell,
                        alpha,
                        side,
                        nb_cell,
                        u_nb,
                        alpha_nb,
                        FaceSegmentMap::FineToCoarseHalf(half),
                        &rules,
                    )?;
                }
                FaceNeighbor::Fine([c0, c1]) => {
                    for (half, nb_id) in [(0_u8, c0), (1_u8, c1)] {
                        let nb_cell = &mesh.cells()[nb_id];
                        let alpha_nb = stiffness_weight(nb_cell.region);

                        if !alpha_nb.is_finite() || alpha_nb <= 0.0 {
                            return Err(MeshError::NonFiniteCoordinate);
                        }

                        let nb_leaf = dof_space
                            .leaf_index(nb_id)
                            .ok_or(MeshError::DegenerateCell { cell_index: nb_id })?;
                        let u_nb = &u_local[dof_space.local_range(nb_leaf)];

                        eta_jump_sq += integrate_face_jump(
                            cell,
                            u_cell,
                            alpha,
                            side,
                            nb_cell,
                            u_nb,
                            alpha_nb,
                            FaceSegmentMap::CoarseHalfToFine(half),
                            &rules,
                        )?;
                    }
                }
            }
        }

        let eta_sq = Float::max(eta_int_sq + eta_jump_sq, 0.0);
        total_sq += eta_sq;
        cell_indicators.push((cid, Elementary::sqrt(eta_sq)));
    }

    Ok(KellyEstimate {
        cell_indicators,
        global_estimate: Elementary::sqrt(total_sq),
    })
}

/// Dörfler bulk marking: select the smallest subset of elements whose squared error indicators
/// capture at least a fraction `theta ∈ (0, 1]` of the total squared error `∑ η_K²`.
///
/// # Errors
///
/// Returns [`MeshError::NonFiniteCoordinate`] if `theta` or any indicator is non-finite, or
/// [`MeshError::NonPositiveSpacing`] if `theta <= 0.0` or `theta > 1.0`.
pub fn dorfler_mark(indicators: &[(usize, f64)], theta: f64) -> Result<Vec<usize>, MeshError> {
    if !theta.is_finite() {
        return Err(MeshError::NonFiniteCoordinate);
    }

    if theta <= 0.0 || theta > 1.0 {
        return Err(MeshError::NonPositiveSpacing);
    }

    if indicators.is_empty() {
        return Ok(Vec::new());
    }

    let mut sorted = Vec::with_capacity(indicators.len());
    let mut total_sq = 0.0_f64;

    for &(cid, eta) in indicators {
        if !eta.is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        let sq = eta * eta;
        total_sq += sq;
        sorted.push((cid, sq));
    }

    if total_sq == 0.0 {
        return Ok(Vec::new());
    }

    sorted.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let target = theta * total_sq;
    let mut acc = 0.0_f64;
    let mut marked = Vec::new();

    for (cid, sq) in sorted {
        marked.push(cid);
        acc += sq;

        if acc >= target {
            break;
        }
    }

    Ok(marked)
}

/// Mark active cells whose squared error indicator falls below `coarsen_fraction` of the mean
/// squared error for candidate coarsening.
///
/// # Errors
///
/// Returns [`MeshError::NonFiniteCoordinate`] if `coarsen_fraction` or any indicator is
/// non-finite, or [`MeshError::NonPositiveSpacing`] if `coarsen_fraction < 0.0`.
pub fn mark_for_coarsening(
    indicators: &[(usize, f64)],
    coarsen_fraction: f64,
) -> Result<Vec<usize>, MeshError> {
    if !coarsen_fraction.is_finite() {
        return Err(MeshError::NonFiniteCoordinate);
    }

    if coarsen_fraction < 0.0 {
        return Err(MeshError::NonPositiveSpacing);
    }

    if indicators.is_empty() || coarsen_fraction == 0.0 {
        return Ok(Vec::new());
    }

    let mut total_sq = 0.0_f64;

    for &(_, eta) in indicators {
        if !eta.is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        total_sq += eta * eta;
    }

    let mean_sq = total_sq / (indicators.len() as f64);
    let threshold = coarsen_fraction * mean_sq;

    let marked = indicators
        .iter()
        .filter_map(|&(cid, eta)| (eta * eta < threshold).then_some(cid))
        .collect();

    Ok(marked)
}

/// Estimate local solution roughness on each active leaf via the shift-invariant `$H^1$`-weighted
/// discrete 2D Legendre modal decay ratio:
///
/// Let `E_k = ∑_{max(m, n) = k} (m(m + 1) + n(n + 1)) û_{m,n}²` be the `$H^1$`-weighted Legendre
/// shell energy at polynomial degree `k ∈ 1..=p_K`. For `p_K >= 2`, returns
/// `σ_K = clamp(E_{p_K} / E_{p_K - 1}, 0.0, 1.0)` (and `1.0` for `p_K == 1`).
///
/// On locally analytic cells, `E_k` decays exponentially so `σ_K` is small (`< 0.1`, favoring
/// `$p$-enrichment`); on cells touching a corner singularity (`r^{2/3}`) or steep layer, `E_k`
/// decays slowly so `σ_K` remains large (`> 0.15`, favoring geometric `$h$-refinement`).
///
/// # Errors
///
/// Returns [`MeshError::FieldLengthMismatch`] if `u_local.len() != dof_space.num_local_dofs()`.
pub fn estimate_legendre_smoothness(
    mesh: &AmrQuadMesh,
    dof_space: &AmrDofSpace,
    u_local: &[f64],
) -> Result<Vec<(usize, f64)>, MeshError> {
    if u_local.len() != dof_space.num_local_dofs() {
        return Err(MeshError::FieldLengthMismatch {
            expected: dof_space.num_local_dofs(),
            actual: u_local.len(),
        });
    }

    // Precompute discrete GLL-orthonormal 1D Legendre transform matrices V[m * n + i] for p = 1..=6.
    let mut transforms: Vec<Vec<f64>> = vec![Vec::new(); 7];

    for (p, slot) in transforms.iter_mut().enumerate().skip(1) {
        let rule = GllRule1D::new(p)?;
        let n = p + 1;
        let nodes = rule.nodes();
        let weights = rule.weights();
        let mut mat = vec![0.0_f64; n * n];

        for m in 0..n {
            let mut norm_sq = 0.0_f64;

            for (i, (&xi, &wi)) in nodes.iter().zip(weights.iter()).enumerate() {
                let val = eval_legendre(m, xi);
                mat[m * n + i] = val;
                norm_sq += wi * val * val;
            }

            let inv_norm = 1.0 / Elementary::sqrt(norm_sq);

            for (i, &wi) in weights.iter().enumerate() {
                // Store quadrature projection weight `w_i * P_m(xi_i) / ||P_m||`.
                mat[m * n + i] *= wi * inv_norm;
            }
        }

        *slot = mat;
    }

    let active = dof_space.active_cells();
    let mut out = Vec::with_capacity(active.len());

    for (leaf_idx, &cid) in active.iter().enumerate() {
        let p = mesh.cells()[cid].order;

        if p < 2 {
            out.push((cid, 1.0));
            continue;
        }

        let n = p + 1;
        let u_cell = &u_local[dof_space.local_range(leaf_idx)];
        let v = &transforms[p];

        let mut tmp = vec![0.0_f64; n * n];

        for j in 0..n {
            for m in 0..n {
                let mut sum = 0.0_f64;

                for i in 0..n {
                    sum += v[m * n + i] * u_cell[j * n + i];
                }

                tmp[j * n + m] = sum;
            }
        }

        let mut shell_energy = [0.0_f64; 7];

        for k in 0..n {
            for m in 0..n {
                let mut c = 0.0_f64;

                for j in 0..n {
                    c += v[k * n + j] * tmp[j * n + m];
                }

                let deg = k.max(m);

                if deg > 0 {
                    let h1_weight = (k * (k + 1) + m * (m + 1)) as f64;
                    shell_energy[deg] += h1_weight * c * c;
                }
            }
        }

        let prev = shell_energy[p - 1];
        let top = shell_energy[p];

        let sigma = if prev > 1e-30 {
            Float::clamp(top / prev, 0.0, 1.0)
        } else if top > 1e-30 {
            1.0
        } else {
            0.0
        };

        out.push((cid, sigma));
    }

    Ok(out)
}

#[derive(Clone, Copy)]
enum FaceSegmentMap {
    FullToFull,
    FineToCoarseHalf(u8),
    CoarseHalfToFine(u8),
}

#[allow(clippy::too_many_arguments)]
fn integrate_face_jump(
    cell: &AmrQuadCell,
    u_cell: &[f64],
    alpha_cell: f64,
    side: QuadSide,
    nb: &AmrQuadCell,
    u_nb: &[f64],
    alpha_nb: f64,
    map: FaceSegmentMap,
    rules: &[Option<GllRule1D>],
) -> Result<f64, MeshError> {
    let q_order = cell.order.max(nb.order).clamp(2, 6);
    let Some(q_rule) = &rules[q_order] else {
        return Err(MeshError::InvalidGridDimensions);
    };
    let Some(cell_rule) = &rules[cell.order] else {
        return Err(MeshError::InvalidGridDimensions);
    };
    let Some(nb_rule) = &rules[nb.order] else {
        return Err(MeshError::InvalidGridDimensions);
    };

    let full_len = match side {
        QuadSide::South | QuadSide::North => cell.hx(),
        QuadSide::East | QuadSide::West => cell.hy(),
    };
    let seg_len = match map {
        FaceSegmentMap::CoarseHalfToFine(_) => 0.5 * full_len,
        FaceSegmentMap::FullToFull | FaceSegmentMap::FineToCoarseHalf(_) => full_len,
    };

    let normal = side.outward_normal();
    let opp = side.opposite();
    let mut integral = 0.0_f64;

    for (&s, &ws) in q_rule.nodes().iter().zip(q_rule.weights().iter()) {
        let (s_cell, s_nb) = match map {
            FaceSegmentMap::FullToFull => (s, s),
            FaceSegmentMap::FineToCoarseHalf(half) => {
                let offset = if half == 0 { -0.5 } else { 0.5 };
                (s, offset + 0.5 * s)
            }
            FaceSegmentMap::CoarseHalfToFine(half) => {
                let offset = if half == 0 { -0.5 } else { 0.5 };
                (offset + 0.5 * s, s)
            }
        };

        let (xi_c, eta_c) = side_param_to_ref(side, s_cell);
        let (xi_n, eta_n) = side_param_to_ref(opp, s_nb);

        let g_c = eval_cell_grad(cell, u_cell, cell_rule, xi_c, eta_c)?;
        let g_n = eval_cell_grad(nb, u_nb, nb_rule, xi_n, eta_n)?;

        let flux_c = alpha_cell * (g_c[0] * normal[0] + g_c[1] * normal[1]);
        let flux_n = alpha_nb * (g_n[0] * normal[0] + g_n[1] * normal[1]);
        let jump = flux_c - flux_n;

        integral += (0.5 * seg_len) * ws * jump * jump;
    }

    let p_face = cell.order.min(nb.order) as f64;
    let weight = seg_len / (24.0 * p_face * alpha_cell);

    Ok(weight * integral)
}

#[inline]
fn side_param_to_ref(side: QuadSide, s: f64) -> (f64, f64) {
    match side {
        QuadSide::South => (s, -1.0),
        QuadSide::East => (1.0, s),
        QuadSide::North => (s, 1.0),
        QuadSide::West => (-1.0, s),
    }
}

/// Evaluate exact gradient `[∂u/∂x, ∂u/∂y]` of a `Q_p` local element solution at `(xi, eta)`.
pub(crate) fn eval_cell_grad(
    cell: &AmrQuadCell,
    u_cell: &[f64],
    rule: &GllRule1D,
    xi: f64,
    eta: f64,
) -> Result<[f64; 2], MeshError> {
    let n = rule.node_count();
    let mut lx = [0.0_f64; 7];
    let mut dlx = [0.0_f64; 7];
    let mut ly = [0.0_f64; 7];
    let mut dly = [0.0_f64; 7];

    rule.eval_lagrange_and_deriv_into(xi, &mut lx[..n], &mut dlx[..n])?;
    rule.eval_lagrange_and_deriv_into(eta, &mut ly[..n], &mut dly[..n])?;

    let mut u_xi = 0.0_f64;
    let mut u_eta = 0.0_f64;

    for j in 0..n {
        let ly_j = ly[j];
        let dly_j = dly[j];
        let row = j * n;

        for i in 0..n {
            let u = u_cell[row + i];
            u_xi += dlx[i] * ly_j * u;
            u_eta += lx[i] * dly_j * u;
        }
    }

    Ok([2.0 * u_xi / cell.hx(), 2.0 * u_eta / cell.hy()])
}

/// Evaluate exact value `u(xi, eta)` and gradient `[∂u/∂x, ∂u/∂y]` of a `Q_p` local element
/// solution at `(xi, eta)`.
pub(crate) fn eval_cell_val_and_grad(
    cell: &AmrQuadCell,
    u_cell: &[f64],
    rule: &GllRule1D,
    xi: f64,
    eta: f64,
) -> Result<(f64, [f64; 2]), MeshError> {
    let n = rule.node_count();
    let mut lx = [0.0_f64; 7];
    let mut dlx = [0.0_f64; 7];
    let mut ly = [0.0_f64; 7];
    let mut dly = [0.0_f64; 7];

    rule.eval_lagrange_and_deriv_into(xi, &mut lx[..n], &mut dlx[..n])?;
    rule.eval_lagrange_and_deriv_into(eta, &mut ly[..n], &mut dly[..n])?;

    let mut val = 0.0_f64;
    let mut u_xi = 0.0_f64;
    let mut u_eta = 0.0_f64;

    for j in 0..n {
        let ly_j = ly[j];
        let dly_j = dly[j];
        let row = j * n;

        for i in 0..n {
            let u = u_cell[row + i];
            val += lx[i] * ly_j * u;
            u_xi += dlx[i] * ly_j * u;
            u_eta += lx[i] * dly_j * u;
        }
    }

    let grad = [2.0 * u_xi / cell.hx(), 2.0 * u_eta / cell.hy()];
    Ok((val, grad))
}

#[inline]
fn eval_legendre(n: usize, x: f64) -> f64 {
    if n == 0 {
        return 1.0;
    }

    if n == 1 {
        return x;
    }

    let mut p0 = 1.0_f64;
    let mut p1 = x;

    for k in 2..=n {
        let kf = k as f64;
        let p2 = ((2.0 * kf - 1.0) * x * p1 - (kf - 1.0) * p0) / kf;
        p0 = p1;
        p1 = p2;
    }

    p1
}

/// Evaluate exact `L²` and `H¹` seminorm errors across an [`AmrQuadMesh`] using strictly interior
/// 8×8 Gauss–Legendre quadrature (safe for corner singularities where `∇u` diverges at a vertex).
///
/// # Errors
///
/// Returns [`MeshError::FieldLengthMismatch`] if `u_local.len() != dof_space.num_local_dofs()`.
pub fn amr_solution_errors(
    mesh: &AmrQuadMesh,
    dof_space: &AmrDofSpace,
    u_local: &[f64],
    exact_u: impl Fn([f64; 2]) -> f64,
    exact_grad_u: impl Fn([f64; 2]) -> [f64; 2],
) -> Result<(f64, f64), MeshError> {
    // Exact 8-point Gauss–Legendre abscissas and weights on [-1, 1] (integrates deg <= 15).
    const GL8_X: [f64; 8] = [
        -0.960_289_856_497_536_3,
        -0.796_666_477_413_626_7,
        -0.525_532_409_916_329,
        -0.183_434_642_495_649_8,
        0.183_434_642_495_649_8,
        0.525_532_409_916_329,
        0.796_666_477_413_626_7,
        0.960_289_856_497_536_3,
    ];
    const GL8_W: [f64; 8] = [
        0.101_228_536_290_376_3,
        0.222_381_034_453_374_5,
        0.313_706_645_877_887_3,
        0.362_683_783_378_362,
        0.362_683_783_378_362,
        0.313_706_645_877_887_3,
        0.222_381_034_453_374_5,
        0.101_228_536_290_376_3,
    ];

    if u_local.len() != dof_space.num_local_dofs() {
        return Err(MeshError::FieldLengthMismatch {
            expected: dof_space.num_local_dofs(),
            actual: u_local.len(),
        });
    }

    let mut rules: Vec<Option<GllRule1D>> = vec![None; 7];

    for (p, slot) in rules.iter_mut().enumerate().skip(1) {
        *slot = Some(GllRule1D::new(p)?);
    }

    let mut l2_sq = 0.0_f64;
    let mut h1_sq = 0.0_f64;

    for (leaf_idx, &cid) in dof_space.active_cells().iter().enumerate() {
        let cell = &mesh.cells()[cid];
        let Some(rule) = &rules[cell.order] else {
            return Err(MeshError::InvalidGridDimensions);
        };
        let u_cell = &u_local[dof_space.local_range(leaf_idx)];
        let [x0, y0, x1, y1] = cell.bounds;
        let det_j = 0.25 * (x1 - x0) * (y1 - y0);

        for (&eta, &wy) in GL8_X.iter().zip(GL8_W.iter()) {
            let ty = f64::midpoint(1.0, eta);
            let y = (1.0 - ty) * y0 + ty * y1;

            for (&xi, &wx) in GL8_X.iter().zip(GL8_W.iter()) {
                let tx = f64::midpoint(1.0, xi);
                let x = (1.0 - tx) * x0 + tx * x1;

                let (uh, guh) = eval_cell_val_and_grad(cell, u_cell, rule, xi, eta)?;
                let du = uh - exact_u([x, y]);
                let gex = exact_grad_u([x, y]);
                let dgx = guh[0] - gex[0];
                let dgy = guh[1] - gex[1];

                let w = det_j * wx * wy;
                l2_sq += w * du * du;
                h1_sq += w * (dgx * dgx + dgy * dgy);
            }
        }
    }

    Ok((
        Elementary::sqrt(Magnitude::abs(l2_sq)),
        Elementary::sqrt(Magnitude::abs(h1_sq)),
    ))
}
