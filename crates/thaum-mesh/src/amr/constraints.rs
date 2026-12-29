//! Global $hp$-conforming DOF space ([`AmrDofSpace`]), exact hanging-node and variable-order
//! prolongation/restriction constraint operator ($P$, $P^\top A P$), and Galerkin system assembly.
//!
//! Resolves arbitrary multi-level 2:1 hanging-node chains (`T_l -> E_{l-1} -> ... -> E_0`) and
//! simultaneous polynomial-order jumps (`p_K != p_K'`) via an exact coarse-to-fine level-ordered
//! DAG expansion over 1D Gauss–Lobatto–Legendre Lagrange bases.

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use thaum::Magnitude;

use crate::fem::spectral_elem::GllRule1D;
use crate::fem::{CooBuilder, SparseCsrMatrix};
use crate::mesh::{MeshError, RegionId};

use super::quadtree::{AmrQuadMesh, FaceAdjacency, FaceNeighbor, QuadSide};

/// Master edge record covering an exterior boundary face, a conforming shared face, or the
/// coarse side of a 2:1 non-conforming face.
#[derive(Clone, Debug)]
struct MasterEdge {
    /// Quadtree refinement level of this master edge (`0` = coarsest root level).
    level: u8,
    /// Axis along which this edge varies (`0 = x`, `1 = y`).
    axis: usize,
    /// Start coordinate along `axis`.
    start_coord: f64,
    /// End coordinate along `axis`.
    end_coord: f64,
    /// Canonical quantized coordinate key of the start endpoint.
    start_key: (i64, i64),
    /// Canonical quantized coordinate key of the end endpoint.
    end_key: (i64, i64),
    /// Optional hanging T-junction midpoint vertex key when this edge borders two finer children.
    hanging_mid_key: Option<(i64, i64)>,
    /// Conforming polynomial order `p_E` along this master edge.
    order: usize,
    /// Unconstrained true DOF indices for the `p_E - 1` strictly interior edge nodes.
    interior_dofs: Vec<usize>,
    /// Whether this master edge lies on the exterior domain boundary.
    is_boundary: bool,
}

/// Complete $H^1$-conforming finite-element DOF space built over a 2:1 balanced non-conforming
/// variable-order [`AmrQuadMesh`].
///
/// Encodes the exact sparse prolongation matrix $P \in \mathbb{R}^{N_{\text{local}} \times
/// N_{\text{true}}}$ mapping unconstrained conforming ("true") DOFs to element-local GLL DOFs
/// across all active leaves, handling multi-level 2:1 hanging T-junctions and adjacent
/// polynomial-order jumps (`p_K != p_K'`) to machine precision.
#[derive(Clone, Debug)]
pub struct AmrDofSpace {
    active_cells: Vec<usize>,
    cell_to_leaf: BTreeMap<usize, usize>,
    local_offsets: Vec<usize>,
    num_local_dofs: usize,
    num_true_dofs: usize,
    true_coords: Vec<[f64; 2]>,
    boundary_true_dofs: Vec<usize>,
    hanging_vertex_count: usize,
    prolongation: SparseCsrMatrix,
}

impl AmrDofSpace {
    /// Build the exact $H^1$-conforming $hp$-FEM DOF space and prolongation matrix `P` for `mesh`.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::DegenerateCell`] if `mesh` is not 2:1 balanced or topology resolution
    /// fails, [`MeshError::EmptyMesh`] if `mesh` has no active leaves, or any sparse matrix
    /// construction error.
    pub fn build(mesh: &AmrQuadMesh) -> Result<Self, MeshError> {
        if !mesh.is_2_to_1_balanced() {
            return Err(MeshError::DegenerateCell { cell_index: 0 });
        }

        let active_cells = mesh.active_cell_ids();

        if active_cells.is_empty() {
            return Err(MeshError::EmptyMesh);
        }

        let adj = mesh.face_adjacency();

        let mut cell_to_leaf = BTreeMap::new();
        let mut local_offsets = Vec::with_capacity(active_cells.len() + 1);
        let mut num_local_dofs = 0_usize;

        for (leaf_idx, &cid) in active_cells.iter().enumerate() {
            cell_to_leaf.insert(cid, leaf_idx);
            local_offsets.push(num_local_dofs);
            let n1d = mesh.cells()[cid].order + 1;
            num_local_dofs += n1d * n1d;
        }

        local_offsets.push(num_local_dofs);

        // Precompute GLL rules for p = 1..=6.
        let mut rules: Vec<Option<GllRule1D>> = vec![None; 7];

        for (p, slot) in rules.iter_mut().enumerate().skip(1) {
            *slot = Some(GllRule1D::new(p)?);
        }

        // 1. Collect all hanging T-junction vertex keys (midpoints of coarse `Fine` sides).
        let mut hanging_vert_keys: BTreeMap<(i64, i64), ()> = BTreeMap::new();

        for &cid in &active_cells {
            let cell = &mesh.cells()[cid];

            for side in QuadSide::ALL {
                if matches!(adj.side(cid, side), FaceNeighbor::Fine(_)) {
                    let (p0, p1) = side_endpoints(cell.bounds, side);
                    let mid = [f64::midpoint(p0[0], p1[0]), f64::midpoint(p0[1], p1[1])];
                    let mid_key = mesh.quantize_coord(mid[0], mid[1]);
                    hanging_vert_keys.insert(mid_key, ());
                }
            }
        }

        // 2. Assign master true DOFs to all non-hanging corner vertices and initialize their
        //    DAG constraint expressions `vert_expr[key] = [(true_dof, 1.0)]`.
        let mut true_coords: Vec<[f64; 2]> = Vec::new();
        let mut vert_expr: BTreeMap<(i64, i64), Vec<(usize, f64)>> = BTreeMap::new();

        for &cid in &active_cells {
            let cell = &mesh.cells()[cid];

            for pt in cell.corners() {
                let key = mesh.quantize_coord(pt[0], pt[1]);

                if !hanging_vert_keys.contains_key(&key) {
                    vert_expr.entry(key).or_insert_with(|| {
                        let id = true_coords.len();
                        true_coords.push(pt);
                        alloc::vec![(id, 1.0)]
                    });
                }
            }
        }

        // 3. Build all master edges (`Boundary`, `Conforming`, and coarse side of `Fine`),
        //    allocating unconstrained interior edge true DOFs for `p_edge > 1`.
        let mut master_edges: BTreeMap<[(i64, i64); 2], MasterEdge> = BTreeMap::new();

        for &cid in &active_cells {
            let cell = &mesh.cells()[cid];

            for side in QuadSide::ALL {
                let nb = adj.side(cid, side);

                if matches!(nb, FaceNeighbor::Coarse { .. }) {
                    continue;
                }

                let (p0, p1) = side_endpoints(cell.bounds, side);
                let k0 = mesh.quantize_coord(p0[0], p0[1]);
                let k1 = mesh.quantize_coord(p1[0], p1[1]);
                let edge_key = canonical_edge_key(k0, k1);

                let (p_edge, is_boundary, hanging_mid_key) = match nb {
                    FaceNeighbor::Boundary => (cell.order, true, None),
                    FaceNeighbor::Conforming(nb_id) => {
                        (cell.order.min(mesh.cells()[nb_id].order), false, None)
                    }
                    FaceNeighbor::Fine([c0, c1]) => {
                        let o0 = mesh.cells()[c0].order;
                        let o1 = mesh.cells()[c1].order;
                        let mid = [f64::midpoint(p0[0], p1[0]), f64::midpoint(p0[1], p1[1])];
                        let mid_key = mesh.quantize_coord(mid[0], mid[1]);
                        (cell.order.min(o0).min(o1), false, Some(mid_key))
                    }
                    FaceNeighbor::Coarse { .. } => unreachable!(),
                };

                master_edges.entry(edge_key).or_insert_with(|| {
                    let axis = match side {
                        QuadSide::South | QuadSide::North => 0,
                        QuadSide::East | QuadSide::West => 1,
                    };
                    let (start_pt, end_pt, start_key, end_key) = if p0[axis] <= p1[axis] {
                        (p0, p1, k0, k1)
                    } else {
                        (p1, p0, k1, k0)
                    };

                    let mut interior_dofs = Vec::with_capacity(p_edge.saturating_sub(1));

                    if p_edge > 1
                        && let Some(rule) = &rules[p_edge]
                    {
                        for &xi in &rule.nodes()[1..p_edge] {
                            let t = f64::midpoint(1.0, xi);
                            let pt = [
                                (1.0 - t) * start_pt[0] + t * end_pt[0],
                                (1.0 - t) * start_pt[1] + t * end_pt[1],
                            ];
                            let id = true_coords.len();
                            true_coords.push(pt);
                            interior_dofs.push(id);
                        }
                    }

                    MasterEdge {
                        level: cell.level,
                        axis,
                        start_coord: start_pt[axis],
                        end_coord: end_pt[axis],
                        start_key,
                        end_key,
                        hanging_mid_key,
                        order: p_edge,
                        interior_dofs,
                        is_boundary,
                    }
                });
            }
        }

        // 4. Resolve all hanging T-junction vertex expressions in coarse-to-fine level order
        //    (guaranteed strict DAG because every hanging vertex sits on a strictly coarser edge).
        let mut edges_by_level: Vec<[(i64, i64); 2]> = master_edges.keys().copied().collect();
        edges_by_level.sort_unstable_by_key(|k| master_edges[k].level);

        let mut lagrange_buf = [0.0_f64; 7];

        for edge_key in &edges_by_level {
            let edge = &master_edges[edge_key];

            let Some(mid_key) = edge.hanging_mid_key else {
                continue;
            };

            let start_expr = vert_expr
                .get(&edge.start_key)
                .ok_or(MeshError::DegenerateCell { cell_index: 0 })?
                .clone();
            let end_expr = vert_expr
                .get(&edge.end_key)
                .ok_or(MeshError::DegenerateCell { cell_index: 0 })?
                .clone();

            let Some(m_rule) = &rules[edge.order] else {
                return Err(MeshError::InvalidGridDimensions);
            };
            let m_n = edge.order + 1;
            m_rule.eval_lagrange_into(0.0, &mut lagrange_buf[..m_n])?;

            let expr = combine_edge_lagrange_expr(
                &start_expr,
                &edge.interior_dofs,
                &end_expr,
                &lagrange_buf[..m_n],
            );
            vert_expr.insert(mid_key, expr);
        }

        // 5. Mark exterior boundary true DOFs (endpoints + interior nodes of every boundary edge).
        let mut is_bnd_true = vec![false; true_coords.len()];

        for edge in master_edges.values() {
            if edge.is_boundary {
                if let Some(s_expr) = vert_expr.get(&edge.start_key) {
                    for &(d, _) in s_expr {
                        is_bnd_true[d] = true;
                    }
                }

                if let Some(e_expr) = vert_expr.get(&edge.end_key) {
                    for &(d, _) in e_expr {
                        is_bnd_true[d] = true;
                    }
                }

                for &d in &edge.interior_dofs {
                    is_bnd_true[d] = true;
                }
            }
        }

        // 6. Assign element-interior true DOFs and assemble exact sparse prolongation matrix `P`.
        let mut p_triplets: Vec<(usize, usize, f64)> = Vec::with_capacity(num_local_dofs * 2);

        for (leaf_idx, &cid) in active_cells.iter().enumerate() {
            let cell = &mesh.cells()[cid];
            let p = cell.order;
            let n1d = p + 1;
            let base = local_offsets[leaf_idx];
            let Some(rule) = &rules[p] else {
                return Err(MeshError::InvalidGridDimensions);
            };
            let nodes = rule.nodes();
            let [x0, y0, x1, y1] = cell.bounds;

            // 6a. Interior nodes (0 < i < p, 0 < j < p): 1-to-1 identity rows in P.
            for (j, &node_j) in nodes.iter().enumerate().take(p).skip(1) {
                let ty = f64::midpoint(1.0, node_j);
                let y = (1.0 - ty) * y0 + ty * y1;

                for (i, &node_i) in nodes.iter().enumerate().take(p).skip(1) {
                    let tx = f64::midpoint(1.0, node_i);
                    let x = (1.0 - tx) * x0 + tx * x1;

                    let true_id = true_coords.len();
                    true_coords.push([x, y]);
                    is_bnd_true.push(false);

                    let loc = base + j * n1d + i;
                    p_triplets.push((loc, true_id, 1.0));
                }
            }

            // 6b. 4 corners: emit resolved `vert_expr` (master or multi-level hanging expression).
            let corner_slots = [
                (0_usize, 0_usize, [x0, y0]),
                (p, 0, [x1, y0]),
                (p, p, [x1, y1]),
                (0, p, [x0, y1]),
            ];

            for (ci, cj, pt) in corner_slots {
                let loc = base + cj * n1d + ci;
                let key = mesh.quantize_coord(pt[0], pt[1]);
                let expr = vert_expr
                    .get(&key)
                    .ok_or(MeshError::DegenerateCell { cell_index: cid })?;

                for &(col, w) in expr {
                    if Magnitude::abs(w) > 1e-15 {
                        p_triplets.push((loc, col, w));
                    }
                }
            }

            // 6c. 4 side interiors (k = 1..p): interpolate from covering master edge!
            if p > 1 {
                for side in QuadSide::ALL {
                    let master_edge =
                        find_covering_master_edge(mesh, &adj, cid, side, &master_edges)
                            .ok_or(MeshError::DegenerateCell { cell_index: cid })?;
                    let start_expr = vert_expr
                        .get(&master_edge.start_key)
                        .ok_or(MeshError::DegenerateCell { cell_index: cid })?;
                    let end_expr = vert_expr
                        .get(&master_edge.end_key)
                        .ok_or(MeshError::DegenerateCell { cell_index: cid })?;
                    let Some(m_rule) = &rules[master_edge.order] else {
                        return Err(MeshError::InvalidGridDimensions);
                    };
                    let m_n = master_edge.order + 1;

                    for (k, &node_k) in nodes.iter().enumerate().take(p).skip(1) {
                        let t = f64::midpoint(1.0, node_k);
                        let (loc, pt) = match side {
                            QuadSide::South => (base + k, [(1.0 - t) * x0 + t * x1, y0]),
                            QuadSide::East => (base + k * n1d + p, [x1, (1.0 - t) * y0 + t * y1]),
                            QuadSide::North => (base + p * n1d + k, [(1.0 - t) * x0 + t * x1, y1]),
                            QuadSide::West => (base + k * n1d, [x0, (1.0 - t) * y0 + t * y1]),
                        };

                        let xi_e = 2.0 * (pt[master_edge.axis] - master_edge.start_coord)
                            / (master_edge.end_coord - master_edge.start_coord)
                            - 1.0;

                        m_rule.eval_lagrange_into(xi_e, &mut lagrange_buf[..m_n])?;

                        let w_start = lagrange_buf[0];

                        if Magnitude::abs(w_start) > 1e-15 {
                            for &(col, sw) in start_expr {
                                let coeff = w_start * sw;

                                if Magnitude::abs(coeff) > 1e-15 {
                                    p_triplets.push((loc, col, coeff));
                                }
                            }
                        }

                        for (m_idx, &dof_m) in master_edge.interior_dofs.iter().enumerate() {
                            let wm = lagrange_buf[m_idx + 1];

                            if Magnitude::abs(wm) > 1e-15 {
                                p_triplets.push((loc, dof_m, wm));
                            }
                        }

                        let w_end = lagrange_buf[master_edge.order];

                        if Magnitude::abs(w_end) > 1e-15 {
                            for &(col, ew) in end_expr {
                                let coeff = w_end * ew;

                                if Magnitude::abs(coeff) > 1e-15 {
                                    p_triplets.push((loc, col, coeff));
                                }
                            }
                        }
                    }
                }
            }
        }

        let num_true_dofs = true_coords.len();
        let prolongation =
            SparseCsrMatrix::from_triplets(num_local_dofs, num_true_dofs, p_triplets)?;

        let boundary_true_dofs = is_bnd_true
            .iter()
            .enumerate()
            .filter_map(|(d, &b)| b.then_some(d))
            .collect();

        Ok(Self {
            active_cells,
            cell_to_leaf,
            local_offsets,
            num_local_dofs,
            num_true_dofs,
            true_coords,
            boundary_true_dofs,
            hanging_vertex_count: hanging_vert_keys.len(),
            prolongation,
        })
    }

    /// Sorted active leaf cell IDs corresponding to `leaf_idx = 0..active_cells().len()`.
    #[inline]
    pub fn active_cells(&self) -> &[usize] {
        &self.active_cells
    }

    /// Map an active cell ID to its compact leaf index `0..active_cells().len()`.
    #[inline]
    pub fn leaf_index(&self, cell_id: usize) -> Option<usize> {
        self.cell_to_leaf.get(&cell_id).copied()
    }

    /// Start offset of leaf `leaf_idx`'s local GLL DOFs in local-vector storage.
    #[inline]
    pub fn local_offset(&self, leaf_idx: usize) -> usize {
        self.local_offsets[leaf_idx]
    }

    /// Local DOF slice range `start..end` for `leaf_idx`.
    #[inline]
    pub fn local_range(&self, leaf_idx: usize) -> core::ops::Range<usize> {
        self.local_offsets[leaf_idx]..self.local_offsets[leaf_idx + 1]
    }

    /// Total number of element-local GLL DOFs (`∑_K (p_K + 1)²`).
    #[inline]
    pub const fn num_local_dofs(&self) -> usize {
        self.num_local_dofs
    }

    /// Total number of unconstrained $H^1$-conforming ("true") master DOFs.
    #[inline]
    pub const fn num_true_dofs(&self) -> usize {
        self.num_true_dofs
    }

    /// Physical `[x, y]` coordinates of every master true DOF.
    #[inline]
    pub fn true_coords(&self) -> &[[f64; 2]] {
        &self.true_coords
    }

    /// Sorted master true DOF indices lying on the exterior domain boundary.
    #[inline]
    pub fn boundary_true_dofs(&self) -> &[usize] {
        &self.boundary_true_dofs
    }

    /// Number of non-conforming T-junction hanging vertices constrained by `P`.
    #[inline]
    pub const fn hanging_vertex_count(&self) -> usize {
        self.hanging_vertex_count
    }

    /// Borrow the sparse prolongation matrix `P` (`num_local_dofs × num_true_dofs`).
    #[inline]
    pub fn prolongation(&self) -> &SparseCsrMatrix {
        &self.prolongation
    }

    /// Prolongate a conforming true-DOF vector `u_true` to element-local GLL vectors
    /// `u_local = P u_true`.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::FieldLengthMismatch`] if `u_true.len() != self.num_true_dofs()`, or
    /// [`MeshError::NonFiniteCoordinate`] if any entry is non-finite.
    pub fn prolongate(&self, u_true: &[f64]) -> Result<Vec<f64>, MeshError> {
        self.prolongation.matvec(u_true)
    }

    /// Restrict an element-local residual or load vector `b_local` to the conforming true-DOF
    /// space via `b_true = Pᵀ b_local`.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::FieldLengthMismatch`] if `b_local.len() != self.num_local_dofs()`, or
    /// [`MeshError::NonFiniteCoordinate`] if any entry is non-finite.
    pub fn restrict(&self, b_local: &[f64]) -> Result<Vec<f64>, MeshError> {
        self.prolongation.matvec_transpose(b_local)
    }

    /// Assemble the unconstrained block-diagonal element matrix `A_local` and load vector
    /// `b_local`, then form the exact constrained conforming Galerkin system
    /// `(A_true = Pᵀ A_local P, b_true = Pᵀ b_local)`.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::NonFiniteCoordinate`] if any material weight or RHS value is
    /// non-finite, or any sparse matrix construction error.
    pub fn assemble_constrained_system(
        &self,
        mesh: &AmrQuadMesh,
        stiffness_weight: impl Fn(RegionId) -> f64,
        mass_weight: impl Fn(RegionId) -> f64,
        rhs: impl Fn([f64; 2], RegionId) -> f64,
    ) -> Result<(SparseCsrMatrix, Vec<f64>), MeshError> {
        let mut rules: Vec<Option<GllRule1D>> = vec![None; 7];

        for (p, slot) in rules.iter_mut().enumerate().skip(1) {
            *slot = Some(GllRule1D::new(p)?);
        }

        let mut coo = CooBuilder::with_capacity(
            self.num_local_dofs,
            self.num_local_dofs,
            self.num_local_dofs * 16,
        );
        let mut b_local = vec![0.0_f64; self.num_local_dofs];

        for (leaf_idx, &cid) in self.active_cells.iter().enumerate() {
            let cell = &mesh.cells()[cid];
            let p = cell.order;
            let n = p + 1;
            let base = self.local_offsets[leaf_idx];
            let Some(rule) = &rules[p] else {
                return Err(MeshError::InvalidGridDimensions);
            };

            let alpha = stiffness_weight(cell.region);
            let beta = mass_weight(cell.region);

            if !alpha.is_finite() || !beta.is_finite() {
                return Err(MeshError::NonFiniteCoordinate);
            }

            let [x0, y0, x1, y1] = cell.bounds;
            let hx = x1 - x0;
            let hy = y1 - y0;
            let gx_scale = alpha * (hy / hx);
            let gy_scale = alpha * (hx / hy);
            let det_j = 0.25 * hx * hy;

            let nodes = rule.nodes();
            let weights = rule.weights();
            let d = rule.diff_matrix();

            // Precompute 1D GLL stiffness S1D[a, b] = sum_q w_q D[q, a] D[q, b].
            let mut s1d = vec![0.0_f64; n * n];

            for a in 0..n {
                for b in 0..n {
                    let mut sum = 0.0_f64;

                    for (q, &wq) in weights.iter().enumerate() {
                        sum += wq * d[q * n + a] * d[q * n + b];
                    }

                    s1d[a * n + b] = sum;
                }
            }

            // Local element stiffness + diagonal GLL mass (exact separable Kronecker form).
            for j in 0..n {
                let wj = weights[j];
                let ty = f64::midpoint(1.0, nodes[j]);
                let y = (1.0 - ty) * y0 + ty * y1;

                for i in 0..n {
                    let wi = weights[i];
                    let tx = f64::midpoint(1.0, nodes[i]);
                    let x = (1.0 - tx) * x0 + tx * x1;
                    let row = base + j * n + i;

                    let f_val = rhs([x, y], cell.region);

                    if !f_val.is_finite() {
                        return Err(MeshError::NonFiniteCoordinate);
                    }

                    b_local[row] = det_j * wi * wj * f_val;

                    if beta != 0.0 {
                        coo.add(row, row, beta * det_j * wi * wj);
                    }

                    for ib in 0..n {
                        let val = gx_scale * wj * s1d[i * n + ib];

                        if val != 0.0 {
                            coo.add(row, base + j * n + ib, val);
                        }
                    }

                    for jb in 0..n {
                        let val = gy_scale * wi * s1d[j * n + jb];

                        if val != 0.0 {
                            coo.add(row, base + jb * n + i, val);
                        }
                    }
                }
            }
        }

        let a_local = coo.build()?;
        let pt = self.prolongation.transpose();
        let ap = a_local.matmat(&self.prolongation)?;
        let a_true = pt.matmat(&ap)?;
        let b_true = pt.matvec(&b_local)?;

        Ok((a_true, b_true))
    }
}

fn combine_edge_lagrange_expr(
    start_expr: &[(usize, f64)],
    interior_dofs: &[usize],
    end_expr: &[(usize, f64)],
    weights: &[f64],
) -> Vec<(usize, f64)> {
    let mut combined: BTreeMap<usize, f64> = BTreeMap::new();

    let w_start = weights[0];

    if Magnitude::abs(w_start) > 1e-15 {
        for &(col, sw) in start_expr {
            *combined.entry(col).or_insert(0.0) += w_start * sw;
        }
    }

    for (idx, &dof_m) in interior_dofs.iter().enumerate() {
        let wm = weights[idx + 1];

        if Magnitude::abs(wm) > 1e-15 {
            *combined.entry(dof_m).or_insert(0.0) += wm;
        }
    }

    let w_end = weights[weights.len() - 1];

    if Magnitude::abs(w_end) > 1e-15 {
        for &(col, ew) in end_expr {
            *combined.entry(col).or_insert(0.0) += w_end * ew;
        }
    }

    combined
        .into_iter()
        .filter(|&(_, v)| Magnitude::abs(v) > 1e-15)
        .collect()
}

#[inline]
fn side_endpoints(bounds: [f64; 4], side: QuadSide) -> ([f64; 2], [f64; 2]) {
    let [x0, y0, x1, y1] = bounds;

    match side {
        QuadSide::South => ([x0, y0], [x1, y0]),
        QuadSide::East => ([x1, y0], [x1, y1]),
        QuadSide::North => ([x0, y1], [x1, y1]),
        QuadSide::West => ([x0, y0], [x0, y1]),
    }
}

#[inline]
fn canonical_edge_key(a: (i64, i64), b: (i64, i64)) -> [(i64, i64); 2] {
    if a <= b { [a, b] } else { [b, a] }
}

fn find_covering_master_edge<'a>(
    mesh: &AmrQuadMesh,
    adj: &FaceAdjacency,
    cell_id: usize,
    side: QuadSide,
    master_edges: &'a BTreeMap<[(i64, i64); 2], MasterEdge>,
) -> Option<&'a MasterEdge> {
    let (owner_id, owner_side) = match adj.side(cell_id, side) {
        FaceNeighbor::Coarse { neighbor, .. } => (neighbor, side.opposite()),
        _ => (cell_id, side),
    };

    let (p0, p1) = side_endpoints(mesh.cells()[owner_id].bounds, owner_side);
    let k0 = mesh.quantize_coord(p0[0], p0[1]);
    let k1 = mesh.quantize_coord(p1[0], p1[1]);
    let key = canonical_edge_key(k0, k1);

    master_edges.get(&key)
}
