//! Matrix-free $O(p^{d+1})$ sum-factorization spectral-element operators (`2D` quad and `3D`
//! hex), reusable zero-allocation [`SumFactorWorkspace`], explicit CSR assembly for parity
//! verification, load-vector assembly, and `L²`/`H¹` manufactured-solution error norms.

use alloc::vec;
use alloc::vec::Vec;

use thaum::{Elementary, Magnitude};

use crate::fem::sparse::{CooBuilder, SparseCsrMatrix};
use crate::mesh::{MeshError, RegionId};

use super::mesh::{HexSpectralMesh, QuadSpectralMesh};

/// Reusable element-local scratch buffers for zero-allocation (`alloc_count == 0`) evaluation of
/// [`SpectralElementOperator2D::apply_into`] and [`SpectralElementOperator3D::apply_into`].
#[derive(Clone, Debug, Default)]
pub struct SumFactorWorkspace {
    u_loc: Vec<f64>,
    du0: Vec<f64>,
    du1: Vec<f64>,
    du2: Vec<f64>,
    f0: Vec<f64>,
    f1: Vec<f64>,
    f2: Vec<f64>,
    y_loc: Vec<f64>,
}

impl SumFactorWorkspace {
    /// Pre-allocate scratch space for a 2D spectral-element operator of polynomial order `p`.
    #[inline]
    pub fn for_2d(order: usize) -> Self {
        let n1d = order + 1;
        Self::with_elem_dofs(n1d * n1d, false)
    }

    /// Pre-allocate scratch space for a 3D spectral-element operator of polynomial order `p`.
    #[inline]
    pub fn for_3d(order: usize) -> Self {
        let n1d = order + 1;
        Self::with_elem_dofs(n1d * n1d * n1d, true)
    }

    /// Pre-allocate scratch space matching `op`.
    #[inline]
    pub fn for_operator_2d(op: &SpectralElementOperator2D) -> Self {
        Self::for_2d(op.order())
    }

    /// Pre-allocate scratch space matching `op`.
    #[inline]
    pub fn for_operator_3d(op: &SpectralElementOperator3D) -> Self {
        Self::for_3d(op.order())
    }

    fn with_elem_dofs(n_loc: usize, is_3d: bool) -> Self {
        let third_len = if is_3d { n_loc } else { 0 };

        Self {
            u_loc: vec![0.0_f64; n_loc],
            du0: vec![0.0_f64; n_loc],
            du1: vec![0.0_f64; n_loc],
            du2: vec![0.0_f64; third_len],
            f0: vec![0.0_f64; n_loc],
            f1: vec![0.0_f64; n_loc],
            f2: vec![0.0_f64; third_len],
            y_loc: vec![0.0_f64; n_loc],
        }
    }

    #[inline]
    fn ensure_2d(&mut self, n_loc: usize) {
        if self.u_loc.len() < n_loc {
            self.u_loc.resize(n_loc, 0.0);
            self.du0.resize(n_loc, 0.0);
            self.du1.resize(n_loc, 0.0);
            self.f0.resize(n_loc, 0.0);
            self.f1.resize(n_loc, 0.0);
            self.y_loc.resize(n_loc, 0.0);
        }
    }

    #[inline]
    fn ensure_3d(&mut self, n_loc: usize) {
        if self.u_loc.len() < n_loc || self.du2.len() < n_loc {
            self.u_loc.resize(n_loc, 0.0);
            self.du0.resize(n_loc, 0.0);
            self.du1.resize(n_loc, 0.0);
            self.du2.resize(n_loc, 0.0);
            self.f0.resize(n_loc, 0.0);
            self.f1.resize(n_loc, 0.0);
            self.f2.resize(n_loc, 0.0);
            self.y_loc.resize(n_loc, 0.0);
        }
    }
}

/// Matrix-free 2D spectral-element operator evaluating
/// `(A u, v) = Σ_e ∫_e (α_e ∇v · ∇u + β_e v u) dA` via $O(p^3)$ sum-factorization.
///
/// Stores only quadrature-point geometric factors (`G = α W |J| J⁻¹ J⁻ᵀ` and `m = β W |J|`,
/// $O(p^2)$ per element) instead of $O(p^4)$ dense element stiffness matrices.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SpectralElementOperator2D {
    order: usize,
    n1d: usize,
    num_elements: usize,
    num_dofs: usize,
    diff: Vec<f64>,
    diff_t: Vec<f64>,
    elem_dofs: Vec<usize>,
    /// Symmetric 2×2 quadrature-point metric factors `[g00, g01, g11]` per GLL point.
    q_metric: Vec<[f64; 3]>,
    /// Quadrature-point mass weights `β_e w_i w_j |J_q|` per GLL point.
    q_mass: Vec<f64>,
    /// Quadrature-point Jacobian determinant weights `w_i w_j |J_q|` per GLL point.
    q_det_w: Vec<f64>,
    /// Optional homogeneous Dirichlet boundary mask (`true` if constrained).
    is_dirichlet: Vec<bool>,
    /// Sorted list of constrained Dirichlet DOF indices.
    dirichlet_dofs: Vec<usize>,
}

impl SpectralElementOperator2D {
    /// Construct a matrix-free 2D spectral-element operator from `mesh` and per-region diffusion
    /// (`stiffness_weight = α`) and reaction/mass (`mass_weight = β`) coefficients.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::NonFiniteCoordinate`] if any region coefficient is non-finite, or
    /// [`MeshError::DegenerateCell`] if any element has a non-positive Jacobian determinant at a
    /// GLL quadrature point.
    pub fn new(
        mesh: &QuadSpectralMesh,
        stiffness_weight: impl Fn(RegionId) -> f64,
        mass_weight: impl Fn(RegionId) -> f64,
    ) -> Result<Self, MeshError> {
        let order = mesh.order();
        let n1d = mesh.n1d();
        let n_loc = n1d * n1d;
        let num_elements = mesh.num_elements();
        let num_dofs = mesh.num_dofs();
        let rule = mesh.rule();
        let weights = rule.weights();
        let diff = rule.diff_matrix();
        let coords = mesh.dof_coords();

        let total_qpts = num_elements * n_loc;
        let mut q_metric = Vec::with_capacity(total_qpts);
        let mut q_mass = Vec::with_capacity(total_qpts);
        let mut q_det_w = Vec::with_capacity(total_qpts);

        let mut xe = vec![0.0_f64; n_loc];
        let mut ye = vec![0.0_f64; n_loc];

        for e in 0..num_elements {
            let region = mesh.elem_regions()[e];
            let alpha = stiffness_weight(region);
            let beta = mass_weight(region);

            if !alpha.is_finite() || !beta.is_finite() {
                return Err(MeshError::NonFiniteCoordinate);
            }

            let dofs = mesh.element_dofs(e);

            for q in 0..n_loc {
                let p = coords[dofs[q]];
                xe[q] = p[0];
                ye[q] = p[1];
            }

            for j in 0..n1d {
                let wj = weights[j];

                for i in 0..n1d {
                    let mut x_xi = 0.0_f64;
                    let mut y_xi = 0.0_f64;
                    let mut x_eta = 0.0_f64;
                    let mut y_eta = 0.0_f64;

                    for m in 0..n1d {
                        let d_im = diff[i * n1d + m];
                        let d_jm = diff[j * n1d + m];
                        x_xi += d_im * xe[j * n1d + m];
                        y_xi += d_im * ye[j * n1d + m];
                        x_eta += d_jm * xe[m * n1d + i];
                        y_eta += d_jm * ye[m * n1d + i];
                    }

                    let det_j = x_xi * y_eta - x_eta * y_xi;

                    if !det_j.is_finite() || det_j <= 0.0 {
                        return Err(MeshError::DegenerateCell { cell_index: e });
                    }

                    // Adjugate A = |J| J⁻¹ = [[y_eta, -x_eta], [-y_xi, x_xi]].
                    // G_q = α W_q |J| J⁻¹ J⁻ᵀ = (α W_q / |J|) A Aᵀ.
                    let wq = weights[i] * wj;
                    let scale = alpha * wq / det_j;
                    let g00 = scale * (y_eta * y_eta + x_eta * x_eta);
                    let g01 = scale * (-(y_eta * y_xi + x_eta * x_xi));
                    let g11 = scale * (y_xi * y_xi + x_xi * x_xi);

                    if !g00.is_finite() || !g01.is_finite() || !g11.is_finite() {
                        return Err(MeshError::NonFiniteCoordinate);
                    }

                    let det_w = wq * det_j;

                    q_metric.push([g00, g01, g11]);
                    q_mass.push(beta * det_w);
                    q_det_w.push(det_w);
                }
            }
        }

        Ok(Self {
            order,
            n1d,
            num_elements,
            num_dofs,
            diff: rule.diff_matrix().to_vec(),
            diff_t: rule.diff_transpose().to_vec(),
            elem_dofs: mesh.elem_dofs_flat().to_vec(),
            q_metric,
            q_mass,
            q_det_w,
            is_dirichlet: vec![false; num_dofs],
            dirichlet_dofs: Vec::new(),
        })
    }

    /// Return a copy of this operator with symmetric homogeneous Dirichlet boundary conditions
    /// enforced on `dirichlet_dofs` (identical to [`SparseCsrMatrix::apply_homogeneous_dirichlet`]).
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::InvalidVertexIndex`] if any DOF index is `>= self.num_dofs()`.
    pub fn with_homogeneous_dirichlet(&self, dirichlet_dofs: &[usize]) -> Result<Self, MeshError> {
        let mut copy = self.clone();
        copy.set_homogeneous_dirichlet(dirichlet_dofs)?;
        Ok(copy)
    }

    /// Enforce symmetric homogeneous Dirichlet boundary conditions on `dirichlet_dofs` in place.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::InvalidVertexIndex`] if any DOF index is `>= self.num_dofs()`.
    pub fn set_homogeneous_dirichlet(&mut self, dirichlet_dofs: &[usize]) -> Result<(), MeshError> {
        let mut mask = vec![false; self.num_dofs];

        for &d in dirichlet_dofs {
            if d >= self.num_dofs {
                return Err(MeshError::InvalidVertexIndex {
                    index: d,
                    vertex_count: self.num_dofs,
                });
            }

            mask[d] = true;
        }

        let sorted: Vec<usize> = mask
            .iter()
            .enumerate()
            .filter_map(|(i, &b)| b.then_some(i))
            .collect();

        self.is_dirichlet = mask;
        self.dirichlet_dofs = sorted;

        Ok(())
    }

    /// Polynomial order `p`.
    #[inline]
    pub const fn order(&self) -> usize {
        self.order
    }

    /// 1D GLL node count `n = p + 1`.
    #[inline]
    pub const fn n1d(&self) -> usize {
        self.n1d
    }

    /// Number of spectral elements.
    #[inline]
    pub const fn num_elements(&self) -> usize {
        self.num_elements
    }

    /// Global DOF count.
    #[inline]
    pub const fn num_dofs(&self) -> usize {
        self.num_dofs
    }

    /// Quadrature-point symmetric metric factors `[g00, g01, g11]` (length `num_elements * (p+1)²`).
    #[inline]
    pub fn q_metric(&self) -> &[[f64; 3]] {
        &self.q_metric
    }

    /// Quadrature-point mass weights `β W_q |J_q|` (length `num_elements * (p+1)²`).
    #[inline]
    pub fn q_mass(&self) -> &[f64] {
        &self.q_mass
    }

    /// Quadrature-point volume weights `W_q |J_q|` (length `num_elements * (p+1)²`).
    #[inline]
    pub fn q_det_weights(&self) -> &[f64] {
        &self.q_det_w
    }

    /// Sorted constrained Dirichlet DOF indices.
    #[inline]
    pub fn dirichlet_dofs(&self) -> &[usize] {
        &self.dirichlet_dofs
    }

    /// Evaluate `y = A x` in place using $O(p^3)$ matrix-free sum-factorization with **zero heap
    /// allocations** when `ws` was pre-sized via [`SumFactorWorkspace::for_2d`] or
    /// [`SumFactorWorkspace::for_operator_2d`].
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::FieldLengthMismatch`] if `x.len() != self.num_dofs()` or
    /// `y.len() != self.num_dofs()`.
    pub fn apply_into(
        &self,
        x: &[f64],
        y: &mut [f64],
        ws: &mut SumFactorWorkspace,
    ) -> Result<(), MeshError> {
        if x.len() != self.num_dofs {
            return Err(MeshError::FieldLengthMismatch {
                expected: self.num_dofs,
                actual: x.len(),
            });
        }

        if y.len() != self.num_dofs {
            return Err(MeshError::FieldLengthMismatch {
                expected: self.num_dofs,
                actual: y.len(),
            });
        }

        let n_loc = self.n1d * self.n1d;
        ws.ensure_2d(n_loc);
        y.fill(0.0);

        match self.n1d {
            2 => self.apply_2d_const::<2>(x, y, ws),
            3 => self.apply_2d_const::<3>(x, y, ws),
            4 => self.apply_2d_const::<4>(x, y, ws),
            5 => self.apply_2d_const::<5>(x, y, ws),
            6 => self.apply_2d_const::<6>(x, y, ws),
            7 => self.apply_2d_const::<7>(x, y, ws),
            _ => unreachable!("order is validated in 1..=6"),
        }

        for &d in &self.dirichlet_dofs {
            y[d] = x[d];
        }

        Ok(())
    }

    #[inline(never)]
    fn apply_2d_const<const N: usize>(
        &self,
        x: &[f64],
        y: &mut [f64],
        ws: &mut SumFactorWorkspace,
    ) {
        let n_loc = N * N;
        let has_bc = !self.dirichlet_dofs.is_empty();
        let d = &self.diff;
        let dt = &self.diff_t;

        let u_loc = &mut ws.u_loc[..n_loc];
        let du0 = &mut ws.du0[..n_loc];
        let du1 = &mut ws.du1[..n_loc];
        let f0 = &mut ws.f0[..n_loc];
        let f1 = &mut ws.f1[..n_loc];
        let y_loc = &mut ws.y_loc[..n_loc];

        for e in 0..self.num_elements {
            let base = e * n_loc;
            let dofs = &self.elem_dofs[base..base + n_loc];
            let g_elem = &self.q_metric[base..base + n_loc];
            let m_elem = &self.q_mass[base..base + n_loc];

            // 1. Gather element DOFs (zeroing Dirichlet DOFs on gather).
            if has_bc {
                for q in 0..n_loc {
                    let g = dofs[q];
                    u_loc[q] = if self.is_dirichlet[g] { 0.0 } else { x[g] };
                }
            } else {
                for q in 0..n_loc {
                    u_loc[q] = x[dofs[q]];
                }
            }

            // 2. Forward 1D tensor contractions: du0 = (I ⊗ D) u, du1 = (D ⊗ I) u.
            for j in 0..N {
                let row_off = j * N;

                for i in 0..N {
                    let d_row = &d[i * N..(i + 1) * N];
                    let mut sum = 0.0_f64;

                    for m in 0..N {
                        sum += d_row[m] * u_loc[row_off + m];
                    }

                    du0[row_off + i] = sum;
                }
            }

            for j in 0..N {
                let d_row = &d[j * N..(j + 1) * N];
                let dst = &mut du1[j * N..(j + 1) * N];
                dst.fill(0.0);

                for m in 0..N {
                    let coeff = d_row[m];
                    let src = &u_loc[m * N..(m + 1) * N];

                    for i in 0..N {
                        dst[i] += coeff * src[i];
                    }
                }
            }

            // 3. Pointwise symmetric metric tensor & diagonal mass scaling.
            for q in 0..n_loc {
                let [g00, g01, g11] = g_elem[q];
                let r0 = du0[q];
                let r1 = du1[q];

                f0[q] = g00 * r0 + g01 * r1;
                f1[q] = g01 * r0 + g11 * r1;
                y_loc[q] = m_elem[q] * u_loc[q];
            }

            // 4. Adjoint 1D tensor contractions: y_loc += (I ⊗ Dᵀ) f0 + (Dᵀ ⊗ I) f1.
            for j in 0..N {
                let row_off = j * N;

                for i in 0..N {
                    let dt_row = &dt[i * N..(i + 1) * N];
                    let mut sum = 0.0_f64;

                    for m in 0..N {
                        sum += dt_row[m] * f0[row_off + m];
                    }

                    y_loc[row_off + i] += sum;
                }
            }

            for j in 0..N {
                let dt_row = &dt[j * N..(j + 1) * N];
                let dst = &mut y_loc[j * N..(j + 1) * N];

                for m in 0..N {
                    let coeff = dt_row[m];
                    let src = &f1[m * N..(m + 1) * N];

                    for i in 0..N {
                        dst[i] += coeff * src[i];
                    }
                }
            }

            // 5. Scatter-add into global vector (skipping Dirichlet DOFs).
            if has_bc {
                for q in 0..n_loc {
                    let g = dofs[q];

                    if !self.is_dirichlet[g] {
                        y[g] += y_loc[q];
                    }
                }
            } else {
                for q in 0..n_loc {
                    y[dofs[q]] += y_loc[q];
                }
            }
        }
    }

    /// Compute the exact main diagonal of the operator in $O(N_{\text{elem}} p^3)$ without
    /// assembling the global sparse matrix.
    pub fn diagonal(&self) -> Vec<f64> {
        let n = self.n1d;
        let n_loc = n * n;
        let d = &self.diff;
        let mut diag = vec![0.0_f64; self.num_dofs];

        for e in 0..self.num_elements {
            let base = e * n_loc;
            let dofs = &self.elem_dofs[base..base + n_loc];
            let g_elem = &self.q_metric[base..base + n_loc];
            let m_elem = &self.q_mass[base..base + n_loc];

            for j in 0..n {
                for i in 0..n {
                    let q = j * n + i;
                    let dof = dofs[q];

                    if self.is_dirichlet[dof] {
                        continue;
                    }

                    let mut val = m_elem[q];

                    for a in 0..n {
                        let dai = d[a * n + i];
                        val += g_elem[j * n + a][0] * dai * dai;
                    }

                    for b in 0..n {
                        let dbj = d[b * n + j];
                        val += g_elem[b * n + i][2] * dbj * dbj;
                    }

                    val += 2.0 * g_elem[q][1] * d[i * n + i] * d[j * n + j];
                    diag[dof] += val;
                }
            }
        }

        for &dof in &self.dirichlet_dofs {
            diag[dof] = 1.0;
        }

        diag
    }

    /// Explicitly assemble the global high-order `Q_p` stiffness + mass matrix in CSR format
    /// directly from basis-function gradients (useful for exact verification and CSR comparison).
    ///
    /// # Errors
    ///
    /// Returns any [`MeshError`] encountered during sparse CSR construction.
    pub fn assemble_csr(&self) -> Result<SparseCsrMatrix, MeshError> {
        let n = self.n1d;
        let n_loc = n * n;
        let d = &self.diff;
        let mut coo = CooBuilder::with_capacity(
            self.num_dofs,
            self.num_dofs,
            self.num_elements * n_loc * n_loc,
        );
        let mut ke = vec![0.0_f64; n_loc * n_loc];

        for e in 0..self.num_elements {
            let base = e * n_loc;
            let dofs = &self.elem_dofs[base..base + n_loc];
            let g_elem = &self.q_metric[base..base + n_loc];
            let m_elem = &self.q_mass[base..base + n_loc];

            ke.fill(0.0);

            for ja in 0..n {
                for ia in 0..n {
                    let a = ja * n + ia;
                    ke[a * n_loc + a] += m_elem[a];

                    // Same-row (jb == ja) contribution from G00: sum_q D[q, ia] * D[q, ib] * G00[ja, q]
                    for ib in 0..n {
                        let b = ja * n + ib;
                        let mut sum = 0.0_f64;

                        for qx in 0..n {
                            sum += d[qx * n + ia] * d[qx * n + ib] * g_elem[ja * n + qx][0];
                        }

                        ke[a * n_loc + b] += sum;
                    }

                    // Same-col (ib == ia) contribution from G11: sum_q D[q, ja] * D[q, jb] * G11[q, ia]
                    for jb in 0..n {
                        let b = jb * n + ia;
                        let mut sum = 0.0_f64;

                        for qy in 0..n {
                            sum += d[qy * n + ja] * d[qy * n + jb] * g_elem[qy * n + ia][2];
                        }

                        ke[a * n_loc + b] += sum;
                    }

                    // Cross-derivative G01: (∂_ξ φ_a)(∂_η φ_b) at (ib, ja) + (∂_η φ_a)(∂_ξ φ_b) at (ia, jb)
                    for jb in 0..n {
                        for ib in 0..n {
                            let b = jb * n + ib;
                            let term1 = d[ib * n + ia] * d[ja * n + jb] * g_elem[ja * n + ib][1];
                            let term2 = d[jb * n + ja] * d[ia * n + ib] * g_elem[jb * n + ia][1];
                            ke[a * n_loc + b] += term1 + term2;
                        }
                    }
                }
            }

            coo.add_local_matrix(dofs, &ke);
        }

        let mat = coo.build()?;

        if self.dirichlet_dofs.is_empty() {
            Ok(mat)
        } else {
            let mut dummy_rhs = vec![0.0_f64; self.num_dofs];
            mat.apply_homogeneous_dirichlet(&mut dummy_rhs, &self.dirichlet_dofs)
        }
    }
}

/// Matrix-free 3D spectral-element operator evaluating
/// `(A u, v) = Σ_e ∫_e (α_e ∇v · ∇u + β_e v u) dV` via $O(p^4)$ sum-factorization.
///
/// Stores only quadrature-point geometric factors (`G = α W |J| J⁻¹ J⁻ᵀ` and `m = β W |J|`,
/// $O(p^3)$ per element) instead of $O(p^6)$ dense element stiffness matrices.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SpectralElementOperator3D {
    order: usize,
    n1d: usize,
    num_elements: usize,
    num_dofs: usize,
    diff: Vec<f64>,
    diff_t: Vec<f64>,
    elem_dofs: Vec<usize>,
    /// Symmetric 3×3 quadrature-point metric factors `[g00, g01, g02, g11, g12, g22]` per GLL point.
    q_metric: Vec<[f64; 6]>,
    /// Quadrature-point mass weights `β_e w_i w_j w_k |J_q|` per GLL point.
    q_mass: Vec<f64>,
    /// Quadrature-point volume weights `w_i w_j w_k |J_q|` per GLL point.
    q_det_w: Vec<f64>,
    /// Optional homogeneous Dirichlet boundary mask (`true` if constrained).
    is_dirichlet: Vec<bool>,
    /// Sorted list of constrained Dirichlet DOF indices.
    dirichlet_dofs: Vec<usize>,
}

impl SpectralElementOperator3D {
    /// Construct a matrix-free 3D spectral-element operator from `mesh` and per-region diffusion
    /// (`stiffness_weight = α`) and reaction/mass (`mass_weight = β`) coefficients.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::NonFiniteCoordinate`] if any region coefficient is non-finite, or
    /// [`MeshError::DegenerateCell`] if any element has a non-positive Jacobian determinant at a
    /// GLL quadrature point.
    pub fn new(
        mesh: &HexSpectralMesh,
        stiffness_weight: impl Fn(RegionId) -> f64,
        mass_weight: impl Fn(RegionId) -> f64,
    ) -> Result<Self, MeshError> {
        let order = mesh.order();
        let n1d = mesh.n1d();
        let n2d = n1d * n1d;
        let n_loc = n1d * n2d;
        let num_elements = mesh.num_elements();
        let num_dofs = mesh.num_dofs();
        let rule = mesh.rule();
        let weights = rule.weights();
        let diff = rule.diff_matrix();
        let coords = mesh.dof_coords();

        let total_qpts = num_elements * n_loc;
        let mut q_metric = Vec::with_capacity(total_qpts);
        let mut q_mass = Vec::with_capacity(total_qpts);
        let mut q_det_w = Vec::with_capacity(total_qpts);

        let mut xe = vec![0.0_f64; n_loc];
        let mut ye = vec![0.0_f64; n_loc];
        let mut ze = vec![0.0_f64; n_loc];

        for e in 0..num_elements {
            let region = mesh.elem_regions()[e];
            let alpha = stiffness_weight(region);
            let beta = mass_weight(region);

            if !alpha.is_finite() || !beta.is_finite() {
                return Err(MeshError::NonFiniteCoordinate);
            }

            let dofs = mesh.element_dofs(e);

            for q in 0..n_loc {
                let p = coords[dofs[q]];
                xe[q] = p[0];
                ye[q] = p[1];
                ze[q] = p[2];
            }

            for k in 0..n1d {
                let wk = weights[k];

                for j in 0..n1d {
                    let wjk = weights[j] * wk;

                    for i in 0..n1d {
                        let mut c0 = [0.0_f64; 3];
                        let mut c1 = [0.0_f64; 3];
                        let mut c2 = [0.0_f64; 3];

                        for m in 0..n1d {
                            let d_im = diff[i * n1d + m];
                            let qx = (k * n1d + j) * n1d + m;
                            c0[0] += d_im * xe[qx];
                            c0[1] += d_im * ye[qx];
                            c0[2] += d_im * ze[qx];

                            let d_jm = diff[j * n1d + m];
                            let qy = (k * n1d + m) * n1d + i;
                            c1[0] += d_jm * xe[qy];
                            c1[1] += d_jm * ye[qy];
                            c1[2] += d_jm * ze[qy];

                            let d_km = diff[k * n1d + m];
                            let qz = (m * n1d + j) * n1d + i;
                            c2[0] += d_km * xe[qz];
                            c2[1] += d_km * ye[qz];
                            c2[2] += d_km * ze[qz];
                        }

                        // Rows of adjugate A = |J| J⁻¹: a0 = c1 × c2, a1 = c2 × c0, a2 = c0 × c1.
                        let a0 = cross(c1, c2);
                        let a1 = cross(c2, c0);
                        let a2 = cross(c0, c1);
                        let det_j = dot(c0, a0);

                        if !det_j.is_finite() || det_j <= 0.0 {
                            return Err(MeshError::DegenerateCell { cell_index: e });
                        }

                        let wq = weights[i] * wjk;
                        let scale = alpha * wq / det_j;
                        let g = [
                            scale * dot(a0, a0),
                            scale * dot(a0, a1),
                            scale * dot(a0, a2),
                            scale * dot(a1, a1),
                            scale * dot(a1, a2),
                            scale * dot(a2, a2),
                        ];

                        if g.iter().any(|v| !v.is_finite()) {
                            return Err(MeshError::NonFiniteCoordinate);
                        }

                        let det_w = wq * det_j;

                        q_metric.push(g);
                        q_mass.push(beta * det_w);
                        q_det_w.push(det_w);
                    }
                }
            }
        }

        Ok(Self {
            order,
            n1d,
            num_elements,
            num_dofs,
            diff: rule.diff_matrix().to_vec(),
            diff_t: rule.diff_transpose().to_vec(),
            elem_dofs: mesh.elem_dofs_flat().to_vec(),
            q_metric,
            q_mass,
            q_det_w,
            is_dirichlet: vec![false; num_dofs],
            dirichlet_dofs: Vec::new(),
        })
    }

    /// Return a copy of this operator with symmetric homogeneous Dirichlet boundary conditions
    /// enforced on `dirichlet_dofs`.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::InvalidVertexIndex`] if any DOF index is `>= self.num_dofs()`.
    pub fn with_homogeneous_dirichlet(&self, dirichlet_dofs: &[usize]) -> Result<Self, MeshError> {
        let mut copy = self.clone();
        copy.set_homogeneous_dirichlet(dirichlet_dofs)?;
        Ok(copy)
    }

    /// Enforce symmetric homogeneous Dirichlet boundary conditions on `dirichlet_dofs` in place.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::InvalidVertexIndex`] if any DOF index is `>= self.num_dofs()`.
    pub fn set_homogeneous_dirichlet(&mut self, dirichlet_dofs: &[usize]) -> Result<(), MeshError> {
        let mut mask = vec![false; self.num_dofs];

        for &d in dirichlet_dofs {
            if d >= self.num_dofs {
                return Err(MeshError::InvalidVertexIndex {
                    index: d,
                    vertex_count: self.num_dofs,
                });
            }

            mask[d] = true;
        }

        let sorted: Vec<usize> = mask
            .iter()
            .enumerate()
            .filter_map(|(i, &b)| b.then_some(i))
            .collect();

        self.is_dirichlet = mask;
        self.dirichlet_dofs = sorted;

        Ok(())
    }

    /// Polynomial order `p`.
    #[inline]
    pub const fn order(&self) -> usize {
        self.order
    }

    /// 1D GLL node count `n = p + 1`.
    #[inline]
    pub const fn n1d(&self) -> usize {
        self.n1d
    }

    /// Number of spectral elements.
    #[inline]
    pub const fn num_elements(&self) -> usize {
        self.num_elements
    }

    /// Global DOF count.
    #[inline]
    pub const fn num_dofs(&self) -> usize {
        self.num_dofs
    }

    /// Quadrature-point symmetric 3×3 metric factors `[g00, g01, g02, g11, g12, g22]`.
    #[inline]
    pub fn q_metric(&self) -> &[[f64; 6]] {
        &self.q_metric
    }

    /// Quadrature-point mass weights `β W_q |J_q|`.
    #[inline]
    pub fn q_mass(&self) -> &[f64] {
        &self.q_mass
    }

    /// Quadrature-point volume weights `W_q |J_q|`.
    #[inline]
    pub fn q_det_weights(&self) -> &[f64] {
        &self.q_det_w
    }

    /// Sorted constrained Dirichlet DOF indices.
    #[inline]
    pub fn dirichlet_dofs(&self) -> &[usize] {
        &self.dirichlet_dofs
    }

    /// Evaluate `y = A x` in place using $O(p^4)$ matrix-free sum-factorization with **zero heap
    /// allocations** when `ws` was pre-sized via [`SumFactorWorkspace::for_3d`] or
    /// [`SumFactorWorkspace::for_operator_3d`].
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::FieldLengthMismatch`] if `x.len() != self.num_dofs()` or
    /// `y.len() != self.num_dofs()`.
    pub fn apply_into(
        &self,
        x: &[f64],
        y: &mut [f64],
        ws: &mut SumFactorWorkspace,
    ) -> Result<(), MeshError> {
        if x.len() != self.num_dofs {
            return Err(MeshError::FieldLengthMismatch {
                expected: self.num_dofs,
                actual: x.len(),
            });
        }

        if y.len() != self.num_dofs {
            return Err(MeshError::FieldLengthMismatch {
                expected: self.num_dofs,
                actual: y.len(),
            });
        }

        let n_loc = self.n1d * self.n1d * self.n1d;
        ws.ensure_3d(n_loc);
        y.fill(0.0);

        match self.n1d {
            2 => self.apply_3d_const::<2>(x, y, ws),
            3 => self.apply_3d_const::<3>(x, y, ws),
            4 => self.apply_3d_const::<4>(x, y, ws),
            5 => self.apply_3d_const::<5>(x, y, ws),
            6 => self.apply_3d_const::<6>(x, y, ws),
            7 => self.apply_3d_const::<7>(x, y, ws),
            _ => unreachable!("order is validated in 1..=6"),
        }

        for &d in &self.dirichlet_dofs {
            y[d] = x[d];
        }

        Ok(())
    }

    #[inline(never)]
    fn apply_3d_const<const N: usize>(
        &self,
        x: &[f64],
        y: &mut [f64],
        ws: &mut SumFactorWorkspace,
    ) {
        let n2 = N * N;
        let n_loc = N * n2;
        let has_bc = !self.dirichlet_dofs.is_empty();
        let d = &self.diff;
        let dt = &self.diff_t;

        let u_loc = &mut ws.u_loc[..n_loc];
        let du0 = &mut ws.du0[..n_loc];
        let du1 = &mut ws.du1[..n_loc];
        let du2 = &mut ws.du2[..n_loc];
        let f0 = &mut ws.f0[..n_loc];
        let f1 = &mut ws.f1[..n_loc];
        let f2 = &mut ws.f2[..n_loc];
        let y_loc = &mut ws.y_loc[..n_loc];

        for e in 0..self.num_elements {
            let base = e * n_loc;
            let dofs = &self.elem_dofs[base..base + n_loc];
            let g_elem = &self.q_metric[base..base + n_loc];
            let m_elem = &self.q_mass[base..base + n_loc];

            // 1. Gather element DOFs.
            if has_bc {
                for q in 0..n_loc {
                    let g = dofs[q];
                    u_loc[q] = if self.is_dirichlet[g] { 0.0 } else { x[g] };
                }
            } else {
                for q in 0..n_loc {
                    u_loc[q] = x[dofs[q]];
                }
            }

            // 2. Forward 1D contractions along ξ, η, ζ (3 * 2 * N^4 FLOPs).
            // du0: contract along i (innermost axis).
            for kj in 0..n2 {
                let row_off = kj * N;

                for i in 0..N {
                    let d_row = &d[i * N..(i + 1) * N];
                    let mut sum = 0.0_f64;

                    for m in 0..N {
                        sum += d_row[m] * u_loc[row_off + m];
                    }

                    du0[row_off + i] = sum;
                }
            }

            // du1: contract along j (middle axis).
            for k in 0..N {
                let slab = k * n2;

                for j in 0..N {
                    let d_row = &d[j * N..(j + 1) * N];
                    let dst = &mut du1[slab + j * N..slab + (j + 1) * N];
                    dst.fill(0.0);

                    for m in 0..N {
                        let coeff = d_row[m];
                        let src = &u_loc[slab + m * N..slab + (m + 1) * N];

                        for i in 0..N {
                            dst[i] += coeff * src[i];
                        }
                    }
                }
            }

            // du2: contract along k (outermost axis, contiguous slabs of length N^2).
            for k in 0..N {
                let d_row = &d[k * N..(k + 1) * N];
                let dst = &mut du2[k * n2..(k + 1) * n2];
                dst.fill(0.0);

                for m in 0..N {
                    let coeff = d_row[m];
                    let src = &u_loc[m * n2..(m + 1) * n2];

                    for q in 0..n2 {
                        dst[q] += coeff * src[q];
                    }
                }
            }

            // 3. Pointwise symmetric 3×3 metric tensor & diagonal mass scaling.
            for q in 0..n_loc {
                let [g00, g01, g02, g11, g12, g22] = g_elem[q];
                let r0 = du0[q];
                let r1 = du1[q];
                let r2 = du2[q];

                f0[q] = g00 * r0 + g01 * r1 + g02 * r2;
                f1[q] = g01 * r0 + g11 * r1 + g12 * r2;
                f2[q] = g02 * r0 + g12 * r1 + g22 * r2;
                y_loc[q] = m_elem[q] * u_loc[q];
            }

            // 4. Adjoint 1D contractions along ξ, η, ζ.
            for kj in 0..n2 {
                let row_off = kj * N;

                for i in 0..N {
                    let dt_row = &dt[i * N..(i + 1) * N];
                    let mut sum = 0.0_f64;

                    for m in 0..N {
                        sum += dt_row[m] * f0[row_off + m];
                    }

                    y_loc[row_off + i] += sum;
                }
            }

            for k in 0..N {
                let slab = k * n2;

                for j in 0..N {
                    let dt_row = &dt[j * N..(j + 1) * N];
                    let dst = &mut y_loc[slab + j * N..slab + (j + 1) * N];

                    for m in 0..N {
                        let coeff = dt_row[m];
                        let src = &f1[slab + m * N..slab + (m + 1) * N];

                        for i in 0..N {
                            dst[i] += coeff * src[i];
                        }
                    }
                }
            }

            for k in 0..N {
                let dt_row = &dt[k * N..(k + 1) * N];
                let dst = &mut y_loc[k * n2..(k + 1) * n2];

                for m in 0..N {
                    let coeff = dt_row[m];
                    let src = &f2[m * n2..(m + 1) * n2];

                    for q in 0..n2 {
                        dst[q] += coeff * src[q];
                    }
                }
            }

            // 5. Scatter-add into global output vector.
            if has_bc {
                for q in 0..n_loc {
                    let g = dofs[q];

                    if !self.is_dirichlet[g] {
                        y[g] += y_loc[q];
                    }
                }
            } else {
                for q in 0..n_loc {
                    y[dofs[q]] += y_loc[q];
                }
            }
        }
    }

    /// Compute the exact main diagonal of the 3D operator in $O(N_{\text{elem}} p^4)$ without
    /// assembling the global sparse matrix.
    pub fn diagonal(&self) -> Vec<f64> {
        let n = self.n1d;
        let n_loc = n * n * n;
        let d = &self.diff;
        let mut diag = vec![0.0_f64; self.num_dofs];

        for e in 0..self.num_elements {
            let base = e * n_loc;
            let dofs = &self.elem_dofs[base..base + n_loc];
            let g_elem = &self.q_metric[base..base + n_loc];
            let m_elem = &self.q_mass[base..base + n_loc];

            for k in 0..n {
                let dkk = d[k * n + k];

                for j in 0..n {
                    let djj = d[j * n + j];

                    for i in 0..n {
                        let q = (k * n + j) * n + i;
                        let dof = dofs[q];

                        if self.is_dirichlet[dof] {
                            continue;
                        }

                        let dii = d[i * n + i];
                        let mut val = m_elem[q];

                        for a in 0..n {
                            let dai = d[a * n + i];
                            val += g_elem[(k * n + j) * n + a][0] * dai * dai;
                        }

                        for b in 0..n {
                            let dbj = d[b * n + j];
                            val += g_elem[(k * n + b) * n + i][3] * dbj * dbj;
                        }

                        for c in 0..n {
                            let dck = d[c * n + k];
                            val += g_elem[(c * n + j) * n + i][5] * dck * dck;
                        }

                        let gq = g_elem[q];
                        val += 2.0 * (gq[1] * dii * djj + gq[2] * dii * dkk + gq[4] * djj * dkk);

                        diag[dof] += val;
                    }
                }
            }
        }

        for &dof in &self.dirichlet_dofs {
            diag[dof] = 1.0;
        }

        diag
    }

    /// Explicitly assemble the global high-order 3D `Q_p` stiffness + mass matrix in CSR format
    /// directly from basis-function gradients (useful for exact verification and CSR comparison).
    ///
    /// # Errors
    ///
    /// Returns any [`MeshError`] encountered during sparse CSR construction.
    pub fn assemble_csr(&self) -> Result<SparseCsrMatrix, MeshError> {
        let n = self.n1d;
        let n_loc = n * n * n;
        let d = &self.diff;
        let mut coo = CooBuilder::with_capacity(
            self.num_dofs,
            self.num_dofs,
            self.num_elements * n_loc * n_loc,
        );
        let mut ke = vec![0.0_f64; n_loc * n_loc];

        for e in 0..self.num_elements {
            let base = e * n_loc;
            let dofs = &self.elem_dofs[base..base + n_loc];
            let g_elem = &self.q_metric[base..base + n_loc];
            let m_elem = &self.q_mass[base..base + n_loc];

            ke.fill(0.0);

            for ka in 0..n {
                for ja in 0..n {
                    for ia in 0..n {
                        let a = (ka * n + ja) * n + ia;
                        ke[a * n_loc + a] += m_elem[a];

                        // G00: same (j, k)
                        for ib in 0..n {
                            let b = (ka * n + ja) * n + ib;
                            let mut sum = 0.0_f64;

                            for qx in 0..n {
                                sum += d[qx * n + ia]
                                    * d[qx * n + ib]
                                    * g_elem[(ka * n + ja) * n + qx][0];
                            }

                            ke[a * n_loc + b] += sum;
                        }

                        // G11: same (i, k)
                        for jb in 0..n {
                            let b = (ka * n + jb) * n + ia;
                            let mut sum = 0.0_f64;

                            for qy in 0..n {
                                sum += d[qy * n + ja]
                                    * d[qy * n + jb]
                                    * g_elem[(ka * n + qy) * n + ia][3];
                            }

                            ke[a * n_loc + b] += sum;
                        }

                        // G22: same (i, j)
                        for kb in 0..n {
                            let b = (kb * n + ja) * n + ia;
                            let mut sum = 0.0_f64;

                            for qz in 0..n {
                                sum += d[qz * n + ka]
                                    * d[qz * n + kb]
                                    * g_elem[(qz * n + ja) * n + ia][5];
                            }

                            ke[a * n_loc + b] += sum;
                        }

                        // G01: same k
                        for jb in 0..n {
                            for ib in 0..n {
                                let b = (ka * n + jb) * n + ib;
                                let t1 = d[ib * n + ia]
                                    * d[ja * n + jb]
                                    * g_elem[(ka * n + ja) * n + ib][1];
                                let t2 = d[jb * n + ja]
                                    * d[ia * n + ib]
                                    * g_elem[(ka * n + jb) * n + ia][1];
                                ke[a * n_loc + b] += t1 + t2;
                            }
                        }

                        // G02: same j
                        for kb in 0..n {
                            for ib in 0..n {
                                let b = (kb * n + ja) * n + ib;
                                let t1 = d[ib * n + ia]
                                    * d[ka * n + kb]
                                    * g_elem[(ka * n + ja) * n + ib][2];
                                let t2 = d[kb * n + ka]
                                    * d[ia * n + ib]
                                    * g_elem[(kb * n + ja) * n + ia][2];
                                ke[a * n_loc + b] += t1 + t2;
                            }
                        }

                        // G12: same i
                        for kb in 0..n {
                            for jb in 0..n {
                                let b = (kb * n + jb) * n + ia;
                                let t1 = d[jb * n + ja]
                                    * d[ka * n + kb]
                                    * g_elem[(ka * n + jb) * n + ia][4];
                                let t2 = d[kb * n + ka]
                                    * d[ja * n + jb]
                                    * g_elem[(kb * n + ja) * n + ia][4];
                                ke[a * n_loc + b] += t1 + t2;
                            }
                        }
                    }
                }
            }

            coo.add_local_matrix(dofs, &ke);
        }

        let mat = coo.build()?;

        if self.dirichlet_dofs.is_empty() {
            Ok(mat)
        } else {
            let mut dummy_rhs = vec![0.0_f64; self.num_dofs];
            mat.apply_homogeneous_dirichlet(&mut dummy_rhs, &self.dirichlet_dofs)
        }
    }
}

/// Assemble the GLL-collocated 2D spectral-element load vector `b_i = ∫_Ω f(x, y) φ_i dA`.
///
/// If `op` has homogeneous Dirichlet constraints set, constrained entries are zeroed in `b`.
///
/// # Errors
///
/// Returns [`MeshError::FieldLengthMismatch`] if `mesh` and `op` disagree in size, or
/// [`MeshError::NonFiniteCoordinate`] if `rhs` returns a non-finite value.
pub fn assemble_spectral_load_2d(
    mesh: &QuadSpectralMesh,
    op: &SpectralElementOperator2D,
    rhs: impl Fn([f64; 2], RegionId) -> f64,
) -> Result<Vec<f64>, MeshError> {
    if mesh.num_dofs() != op.num_dofs() || mesh.num_elements() != op.num_elements() {
        return Err(MeshError::FieldLengthMismatch {
            expected: op.num_dofs(),
            actual: mesh.num_dofs(),
        });
    }

    let n_loc = mesh.elem_dof_count();
    let coords = mesh.dof_coords();
    let det_w = op.q_det_weights();
    let mut b = vec![0.0_f64; mesh.num_dofs()];

    for e in 0..mesh.num_elements() {
        let base = e * n_loc;
        let dofs = mesh.element_dofs(e);
        let region = mesh.elem_regions()[e];

        for q in 0..n_loc {
            let dof = dofs[q];
            let f_val = rhs(coords[dof], region);

            if !f_val.is_finite() {
                return Err(MeshError::NonFiniteCoordinate);
            }

            b[dof] += det_w[base + q] * f_val;
        }
    }

    for &d in op.dirichlet_dofs() {
        b[d] = 0.0;
    }

    Ok(b)
}

/// Assemble the GLL-collocated 3D spectral-element load vector `b_i = ∫_Ω f(x, y, z) φ_i dV`.
///
/// If `op` has homogeneous Dirichlet constraints set, constrained entries are zeroed in `b`.
///
/// # Errors
///
/// Returns [`MeshError::FieldLengthMismatch`] if `mesh` and `op` disagree in size, or
/// [`MeshError::NonFiniteCoordinate`] if `rhs` returns a non-finite value.
pub fn assemble_spectral_load_3d(
    mesh: &HexSpectralMesh,
    op: &SpectralElementOperator3D,
    rhs: impl Fn([f64; 3], RegionId) -> f64,
) -> Result<Vec<f64>, MeshError> {
    if mesh.num_dofs() != op.num_dofs() || mesh.num_elements() != op.num_elements() {
        return Err(MeshError::FieldLengthMismatch {
            expected: op.num_dofs(),
            actual: mesh.num_dofs(),
        });
    }

    let n_loc = mesh.elem_dof_count();
    let coords = mesh.dof_coords();
    let det_w = op.q_det_weights();
    let mut b = vec![0.0_f64; mesh.num_dofs()];

    for e in 0..mesh.num_elements() {
        let base = e * n_loc;
        let dofs = mesh.element_dofs(e);
        let region = mesh.elem_regions()[e];

        for q in 0..n_loc {
            let dof = dofs[q];
            let f_val = rhs(coords[dof], region);

            if !f_val.is_finite() {
                return Err(MeshError::NonFiniteCoordinate);
            }

            b[dof] += det_w[base + q] * f_val;
        }
    }

    for &d in op.dirichlet_dofs() {
        b[d] = 0.0;
    }

    Ok(b)
}

/// Compute `(L²_error, H¹_seminorm_error)` of a 2D spectral-element solution against an
/// analytical reference `(exact_u, exact_grad_u)` using GLL quadrature.
///
/// # Errors
///
/// Returns [`MeshError::FieldLengthMismatch`] if `u.len() != mesh.num_dofs()`, or
/// [`MeshError::DegenerateCell`] if an element Jacobian is non-positive.
pub fn spectral_solution_errors_2d(
    mesh: &QuadSpectralMesh,
    u: &[f64],
    exact_u: impl Fn([f64; 2]) -> f64,
    exact_grad_u: impl Fn([f64; 2]) -> [f64; 2],
) -> Result<(f64, f64), MeshError> {
    if u.len() != mesh.num_dofs() {
        return Err(MeshError::FieldLengthMismatch {
            expected: mesh.num_dofs(),
            actual: u.len(),
        });
    }

    let n = mesh.n1d();
    let n_loc = n * n;
    let weights = mesh.rule().weights();
    let diff = mesh.rule().diff_matrix();
    let coords = mesh.dof_coords();

    let mut l2_sq = 0.0_f64;
    let mut h1_sq = 0.0_f64;
    let mut ue = vec![0.0_f64; n_loc];
    let mut xe = vec![0.0_f64; n_loc];
    let mut ye = vec![0.0_f64; n_loc];

    for e in 0..mesh.num_elements() {
        let dofs = mesh.element_dofs(e);

        for q in 0..n_loc {
            let g = dofs[q];
            ue[q] = u[g];
            xe[q] = coords[g][0];
            ye[q] = coords[g][1];
        }

        for j in 0..n {
            for i in 0..n {
                let mut x_xi = 0.0_f64;
                let mut y_xi = 0.0_f64;
                let mut x_eta = 0.0_f64;
                let mut y_eta = 0.0_f64;
                let mut u_xi = 0.0_f64;
                let mut u_eta = 0.0_f64;

                for m in 0..n {
                    let d_im = diff[i * n + m];
                    let d_jm = diff[j * n + m];
                    x_xi += d_im * xe[j * n + m];
                    y_xi += d_im * ye[j * n + m];
                    u_xi += d_im * ue[j * n + m];
                    x_eta += d_jm * xe[m * n + i];
                    y_eta += d_jm * ye[m * n + i];
                    u_eta += d_jm * ue[m * n + i];
                }

                let det_j = x_xi * y_eta - x_eta * y_xi;

                if !det_j.is_finite() || det_j <= 0.0 {
                    return Err(MeshError::DegenerateCell { cell_index: e });
                }

                let inv_det = 1.0 / det_j;
                let ux = (y_eta * u_xi - y_xi * u_eta) * inv_det;
                let uy = (-x_eta * u_xi + x_xi * u_eta) * inv_det;

                let q = j * n + i;
                let pt = [xe[q], ye[q]];
                let du = ue[q] - exact_u(pt);
                let g_ex = exact_grad_u(pt);
                let dgx = ux - g_ex[0];
                let dgy = uy - g_ex[1];

                let w = weights[i] * weights[j] * det_j;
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

/// Compute `(L²_error, H¹_seminorm_error)` of a 3D spectral-element solution against an
/// analytical reference `(exact_u, exact_grad_u)` using GLL quadrature.
///
/// # Errors
///
/// Returns [`MeshError::FieldLengthMismatch`] if `u.len() != mesh.num_dofs()`, or
/// [`MeshError::DegenerateCell`] if an element Jacobian is non-positive.
pub fn spectral_solution_errors_3d(
    mesh: &HexSpectralMesh,
    u: &[f64],
    exact_u: impl Fn([f64; 3]) -> f64,
    exact_grad_u: impl Fn([f64; 3]) -> [f64; 3],
) -> Result<(f64, f64), MeshError> {
    if u.len() != mesh.num_dofs() {
        return Err(MeshError::FieldLengthMismatch {
            expected: mesh.num_dofs(),
            actual: u.len(),
        });
    }

    let n = mesh.n1d();
    let n_loc = n * n * n;
    let weights = mesh.rule().weights();
    let diff = mesh.rule().diff_matrix();
    let coords = mesh.dof_coords();

    let mut l2_sq = 0.0_f64;
    let mut h1_sq = 0.0_f64;
    let mut ue = vec![0.0_f64; n_loc];
    let mut xe = vec![0.0_f64; n_loc];
    let mut ye = vec![0.0_f64; n_loc];
    let mut ze = vec![0.0_f64; n_loc];

    for e in 0..mesh.num_elements() {
        let dofs = mesh.element_dofs(e);

        for q in 0..n_loc {
            let g = dofs[q];
            ue[q] = u[g];
            xe[q] = coords[g][0];
            ye[q] = coords[g][1];
            ze[q] = coords[g][2];
        }

        for k in 0..n {
            for j in 0..n {
                for i in 0..n {
                    let mut c0 = [0.0_f64; 3];
                    let mut c1 = [0.0_f64; 3];
                    let mut c2 = [0.0_f64; 3];
                    let mut u_xi = 0.0_f64;
                    let mut u_eta = 0.0_f64;
                    let mut u_zeta = 0.0_f64;

                    for m in 0..n {
                        let d_im = diff[i * n + m];
                        let qx = (k * n + j) * n + m;
                        c0[0] += d_im * xe[qx];
                        c0[1] += d_im * ye[qx];
                        c0[2] += d_im * ze[qx];
                        u_xi += d_im * ue[qx];

                        let d_jm = diff[j * n + m];
                        let qy = (k * n + m) * n + i;
                        c1[0] += d_jm * xe[qy];
                        c1[1] += d_jm * ye[qy];
                        c1[2] += d_jm * ze[qy];
                        u_eta += d_jm * ue[qy];

                        let d_km = diff[k * n + m];
                        let qz = (m * n + j) * n + i;
                        c2[0] += d_km * xe[qz];
                        c2[1] += d_km * ye[qz];
                        c2[2] += d_km * ze[qz];
                        u_zeta += d_km * ue[qz];
                    }

                    let a0 = cross(c1, c2);
                    let a1 = cross(c2, c0);
                    let a2 = cross(c0, c1);
                    let det_j = dot(c0, a0);

                    if !det_j.is_finite() || det_j <= 0.0 {
                        return Err(MeshError::DegenerateCell { cell_index: e });
                    }

                    let inv_det = 1.0 / det_j;
                    // ∇_x u = J⁻ᵀ ∇_ξ u = (Aᵀ / det_j) [u_xi, u_eta, u_zeta]ᵀ
                    let gx = (a0[0] * u_xi + a1[0] * u_eta + a2[0] * u_zeta) * inv_det;
                    let gy = (a0[1] * u_xi + a1[1] * u_eta + a2[1] * u_zeta) * inv_det;
                    let gz = (a0[2] * u_xi + a1[2] * u_eta + a2[2] * u_zeta) * inv_det;

                    let q = (k * n + j) * n + i;
                    let pt = [xe[q], ye[q], ze[q]];
                    let du = ue[q] - exact_u(pt);
                    let g_ex = exact_grad_u(pt);
                    let dgx = gx - g_ex[0];
                    let dgy = gy - g_ex[1];
                    let dgz = gz - g_ex[2];

                    let w = weights[i] * weights[j] * weights[k] * det_j;
                    l2_sq += w * du * du;
                    h1_sq += w * (dgx * dgx + dgy * dgy + dgz * dgz);
                }
            }
        }
    }

    Ok((
        Elementary::sqrt(Magnitude::abs(l2_sq)),
        Elementary::sqrt(Magnitude::abs(h1_sq)),
    ))
}

#[inline]
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
