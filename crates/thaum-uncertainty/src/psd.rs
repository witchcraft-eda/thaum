//! Symmetry and positive-semidefinite validation for covariance matrices.
//!
//! Equilibrate by powers of two so that testing a principal minor never
//! squares a subnormal or divides by a rounded product of square roots.

use super::{SourceId, UncertaintyError, binary_scale};

#[derive(Clone, Debug)]
pub(crate) struct ValidatedCovariance {
    pub(crate) dim: usize,
    pub(crate) std_devs: Vec<f64>,
    /// Symmetrized canonical SI covariance matrix, row-major.
    pub(crate) matrix: Vec<f64>,
    /// C = S F Fᵀ S. S contains the coordinate scales. Each column of F
    /// keeps its normalization separate until after the dot product.
    scales: Vec<f64>,
    columns: Vec<f64>,
    weights: Vec<f64>,
}

/// Difference of two products, retaining the rounding error of c*d.
/// All operands are equilibrated before the minor is evaluated.
fn minor(a: f64, b: f64, c: f64, d: f64) -> f64 {
    let cd = c * d;
    a.mul_add(b, -cd) - c.mul_add(d, -cd)
}

impl ValidatedCovariance {
    pub(crate) fn validate(dim: usize, raw: Vec<f64>) -> Result<Self, UncertaintyError> {
        if raw.len()
            != dim
                .checked_mul(dim)
                .ok_or(UncertaintyError::DimensionMismatch)?
        {
            return Err(UncertaintyError::DimensionMismatch);
        }
        if raw.iter().any(|v| !v.is_finite()) {
            return Err(UncertaintyError::NonFinite);
        }

        let mut std_devs = Vec::with_capacity(dim);
        let mut scales = Vec::with_capacity(dim);
        let mut scaled = super::input::covariance_buffer(dim)?;
        scaled.resize(raw.len(), 0.0);

        for i in 0..dim {
            let diag = raw[i * dim + i];
            if diag < 0.0 {
                return Err(UncertaintyError::NegativeUncertainty);
            }
            let sigma = diag.sqrt();
            let scale = if sigma == 0.0 {
                1.0
            } else {
                binary_scale(sigma)
            };
            std_devs.push(sigma);
            scales.push(scale);
            scaled[i * dim + i] = diag / scale / scale;
        }

        let mut matrix = raw;
        for i in 0..dim {
            for j in i + 1..dim {
                let cij = matrix[i * dim + j];
                let cji = matrix[j * dim + i];
                let sym_scale = (std_devs[i] * std_devs[j]).max(cij.abs()).max(cji.abs());
                if (cij - cji).abs() > 32.0 * f64::EPSILON * sym_scale {
                    return Err(UncertaintyError::AsymmetricCovariance);
                }
                let sym = cij.midpoint(cji);
                // Divide by the smaller scale first to keep the intermediate
                // representable even when the coordinates have opposite scales.
                let cross = sym / scales[i].min(scales[j]) / scales[i].max(scales[j]);
                let a = scaled[i * dim + i];
                let b = scaled[j * dim + j];
                // Test the original 2x2 minor before any elimination. A zero
                // variance also forbids off-diagonals too small to square.
                // When a == b, sqrt(a * b) == a is exact so |cross| > a is genuinely
                // non-PSD; when a != b, forming sa^2, sa*sb, sb^2 in f64 can round
                // an exact rank-1 minor to a tiny negative value (-1..-2 ULP).
                let m = minor(a, b, cross, cross);
                let rank1_tol = if a == b {
                    0.0
                } else {
                    4.0 * f64::EPSILON * a * b
                };
                if (sym != 0.0 && (a == 0.0 || b == 0.0)) || cross.abs() > 4.0 || m < -rank1_tol {
                    return Err(UncertaintyError::NotPositiveSemidefinite);
                }
                matrix[i * dim + j] = sym;
                matrix[j * dim + i] = sym;
                scaled[i * dim + j] = cross;
                scaled[j * dim + i] = cross;
            }
        }

        Self::factor(std_devs, matrix, scales, scaled)
    }

    /// Preserve the input standard deviations even when their squares round
    /// to zero in the SI covariance matrix.
    pub(crate) fn from_pair(sa: f64, sb: f64, rho: f64) -> Result<Self, UncertaintyError> {
        let ab = (rho * sa.max(sb)) * sa.min(sb);
        let matrix = vec![sa * sa, ab, ab, sb * sb];
        if matrix.iter().any(|v| !v.is_finite()) {
            return Err(UncertaintyError::NonFinite);
        }
        let std_devs = vec![sa, sb];
        Self::factor(std_devs.clone(), matrix, std_devs, vec![1.0, rho, rho, 1.0])
    }

    /// Diagonally pivoted Cholesky using compensated Schur complements.
    /// The pivot column is removed only after it has updated *all* remaining
    /// entries, so a zero pivot with an inconsistent row fails the PSD test.
    fn factor(
        std_devs: Vec<f64>,
        matrix: Vec<f64>,
        mut scales: Vec<f64>,
        mut residual: Vec<f64>,
    ) -> Result<Self, UncertaintyError> {
        let dim = scales.len();
        let tolerance = 64.0 * dim as f64 * f64::EPSILON;
        // An exactly singular 2x2 minor forces proportionality of the
        // entire two rows. Test it here, before the first Schur complement
        // can round proportional rows differently. Apply the ratio to the
        // coordinate scale so aliases use identical factor entries.
        let mut active = Vec::<usize>::new();
        let mut aliases = Vec::new();
        for i in 0..dim {
            let a = residual[i * dim + i];
            if a == 0.0 {
                continue;
            }
            let alias = active.iter().copied().find(|&j| {
                let b = residual[j * dim + j];
                let cross = residual[i * dim + j];
                let m = minor(a, b, cross, cross);
                m == 0.0 || (a != b && m < 0.0 && m >= -4.0 * f64::EPSILON * a * b)
            });
            if let Some(j) = alias {
                let b = residual[j * dim + j];
                let cross = residual[i * dim + j];
                let row_tol = 16.0 * f64::EPSILON * (a * b).sqrt().max(1.0);
                if (0..dim).any(|k| {
                    let row_scale = residual[i * dim + k]
                        .abs()
                        .max(residual[j * dim + k].abs())
                        .max(1.0);
                    minor(residual[i * dim + k], b, residual[j * dim + k], cross).abs()
                        > row_tol * row_scale
                }) {
                    return Err(UncertaintyError::NotPositiveSemidefinite);
                }
                scales[i] *= cross / b;
                aliases.push((i, j));
            } else {
                active.push(i);
            }
        }
        let mut columns = Vec::new();
        let mut weights = Vec::new();
        while !active.is_empty() {
            let mut pivot_pos = 0;
            for (pos, &i) in active.iter().enumerate() {
                let p = active[pivot_pos];
                if residual[i * dim + i] > residual[p * dim + p] {
                    pivot_pos = pos;
                }
            }
            let p = active[pivot_pos];
            let pivot = residual[p * dim + p];
            if pivot <= 0.0 {
                if active.iter().any(|&i| {
                    active
                        .iter()
                        .any(|&j| residual[i * dim + j].abs() > tolerance)
                }) {
                    return Err(UncertaintyError::NotPositiveSemidefinite);
                }
                break;
            }

            // Scale the column by a power of two. Dividing each entry by
            // sqrt(pivot) independently can destroy an exact linear relation.
            let root = pivot.sqrt();
            let mut scale = binary_scale(root);
            if scale < root {
                scale *= 2.0;
            }
            let start = columns.len();
            columns
                .try_reserve(dim)
                .map_err(|_| UncertaintyError::CovarianceAllocation { dimension: dim })?;
            columns.resize(start + dim, 0.0);
            for &i in &active {
                columns[start + i] = residual[i * dim + p] / scale;
            }
            for &(i, j) in &aliases {
                columns[start + i] = columns[start + j];
            }
            weights.push(scale / root);

            active.swap_remove(pivot_pos);
            for (pos, &i) in active.iter().enumerate() {
                for &j in &active[pos..] {
                    let next = minor(
                        residual[i * dim + j],
                        pivot,
                        residual[i * dim + p],
                        residual[j * dim + p],
                    ) / pivot;
                    if !next.is_finite() || (i == j && next < -tolerance) {
                        return Err(UncertaintyError::NotPositiveSemidefinite);
                    }
                    residual[i * dim + j] = next;
                    residual[j * dim + i] = next;
                }
            }
        }
        Ok(Self {
            dim,
            std_devs,
            matrix,
            scales,
            columns,
            weights,
        })
    }

    pub(crate) fn rank(&self) -> usize {
        self.weights.len()
    }

    /// Project only the active coefficients of this group onto one column.
    pub(crate) fn project(
        &self,
        k: usize,
        start: usize,
        sens: &[(SourceId, f64)],
        scale: f64,
    ) -> f64 {
        let terms = sens.iter().flat_map(|&(id, coeff)| {
            let i = id.index - start;
            let u = super::scaled_product(coeff, self.scales[i], scale);
            let f = self.columns[k * self.dim + i];
            let product = u * f;
            [[product], [u.mul_add(f, -product)]]
        });
        thaum::sum_products(terms) * self.weights[k]
    }

    /// Factors of `g_i (S F)_ik` for variance attribution, kept separate so
    /// `thaum::sum_products` avoids premature overflow or underflow.
    pub(crate) fn contribution(&self, i: usize, coeff: f64, k: usize) -> [f64; 4] {
        [
            coeff,
            self.scales[i],
            self.columns[k * self.dim + i],
            self.weights[k],
        ]
    }
}
