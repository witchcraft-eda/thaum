//! 1D Gauss–Lobatto–Legendre (`GLL`) nodes, quadrature weights, and Lagrange differentiation
//! matrices for polynomial orders `p = 1..=6`.

use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::PI;

use thaum::{Elementary, Magnitude};

use crate::mesh::MeshError;

use super::{MAX_SPECTRAL_ORDER, MIN_SPECTRAL_ORDER};

/// Precomputed 1D Gauss–Lobatto–Legendre (`GLL`) collocation rule of polynomial order `p`
/// (`n = p + 1` nodes on `[-1, 1]`).
///
/// Integrates polynomials of degree up to `2p - 1` exactly and differentiates polynomials of
/// degree up to `p` exactly via the collocation differentiation matrix `D[i, j] = l'_j(ξ_i)`.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GllRule1D {
    order: usize,
    nodes: Vec<f64>,
    weights: Vec<f64>,
    diff: Vec<f64>,
    diff_t: Vec<f64>,
}

impl GllRule1D {
    /// Construct the exact 1D GLL quadrature and differentiation rule for polynomial order `p`
    /// (`1 <= order <= 6`).
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::InvalidGridDimensions`] if `order < 1` or `order > 6`.
    pub fn new(order: usize) -> Result<Self, MeshError> {
        if !(MIN_SPECTRAL_ORDER..=MAX_SPECTRAL_ORDER).contains(&order) {
            return Err(MeshError::InvalidGridDimensions);
        }

        let n = order + 1;
        let mut nodes = vec![0.0_f64; n];
        nodes[0] = -1.0;
        nodes[order] = 1.0;

        // Compute interior roots of P'_p(ξ) = 0 via Newton–Raphson on half the symmetric interval.
        let half = n / 2;

        for k in 1..half {
            let mut x = -Elementary::cos(PI * (k as f64) / (order as f64));

            for _ in 0..32 {
                let (p_val, dp_val, d2p_val) = legendre_p_dp_d2p(order, x);
                let _ = p_val;

                if Magnitude::abs(d2p_val) == 0.0 {
                    break;
                }

                let step = dp_val / d2p_val;
                x -= step;

                if Magnitude::abs(step) <= 1e-16 {
                    break;
                }
            }

            nodes[k] = x;
            nodes[order - k] = -x;
        }

        if order.is_multiple_of(2) {
            nodes[order / 2] = 0.0;
        }

        let mut p_at_nodes = vec![0.0_f64; n];
        let mut weights = vec![0.0_f64; n];
        let denom_factor = (order * (order + 1)) as f64;

        for i in 0..n {
            let (p_val, _, _) = legendre_p_dp_d2p(order, nodes[i]);
            p_at_nodes[i] = p_val;
            weights[i] = 2.0 / (denom_factor * p_val * p_val);
        }

        // Exact GLL differentiation matrix D[i, j] = l'_j(ξ_i) and its transpose Dᵀ[j, i].
        let mut diff = vec![0.0_f64; n * n];
        let mut diff_t = vec![0.0_f64; n * n];

        for i in 0..n {
            for j in 0..n {
                let val = if i == j {
                    if i == 0 {
                        -0.25 * denom_factor
                    } else if i == order {
                        0.25 * denom_factor
                    } else {
                        0.0
                    }
                } else {
                    p_at_nodes[i] / (p_at_nodes[j] * (nodes[i] - nodes[j]))
                };

                diff[i * n + j] = val;
                diff_t[j * n + i] = val;
            }
        }

        Ok(Self {
            order,
            nodes,
            weights,
            diff,
            diff_t,
        })
    }

    /// Polynomial order `p`.
    #[inline]
    pub const fn order(&self) -> usize {
        self.order
    }

    /// Number of 1D GLL nodes `n = p + 1`.
    #[inline]
    pub const fn node_count(&self) -> usize {
        self.order + 1
    }

    /// Strictly ascending GLL nodes `ξ_0 = -1 < ... < ξ_p = 1`.
    #[inline]
    pub fn nodes(&self) -> &[f64] {
        &self.nodes
    }

    /// Positive GLL quadrature weights summing to `2.0`.
    #[inline]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// Row-major `n × n` differentiation matrix `D[i * n + j] = l'_j(ξ_i)`.
    #[inline]
    pub fn diff_matrix(&self) -> &[f64] {
        &self.diff
    }

    /// Transposed differentiation matrix `Dᵀ[j * n + i] = l'_j(ξ_i)`.
    #[inline]
    pub fn diff_transpose(&self) -> &[f64] {
        &self.diff_t
    }

    /// Evaluate all `n = p + 1` 1D Lagrange basis functions `l_j(ξ)` at an arbitrary point `ξ`
    /// into `out` (zero heap allocations).
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::FieldLengthMismatch`] if `out.len() != self.node_count()`, or
    /// [`MeshError::NonFiniteCoordinate`] if `xi` is not finite.
    pub fn eval_lagrange_into(&self, xi: f64, out: &mut [f64]) -> Result<(), MeshError> {
        let n = self.node_count();

        if out.len() != n {
            return Err(MeshError::FieldLengthMismatch {
                expected: n,
                actual: out.len(),
            });
        }

        if !xi.is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        for (j, out_j) in out.iter_mut().enumerate() {
            let xj = self.nodes[j];
            let mut prod = 1.0_f64;

            for (m, &xm) in self.nodes.iter().enumerate() {
                if m != j {
                    prod *= (xi - xm) / (xj - xm);
                }
            }

            *out_j = prod;
        }

        Ok(())
    }

    /// Evaluate all `n = p + 1` 1D Lagrange basis values `l_j(ξ)` and first derivatives
    /// `l'_j(ξ)` at an arbitrary point `ξ` into `vals` and `derivs` (zero heap allocations).
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::FieldLengthMismatch`] if `vals.len() != self.node_count()` or
    /// `derivs.len() != self.node_count()`, or [`MeshError::NonFiniteCoordinate`] if `xi` is not
    /// finite.
    pub fn eval_lagrange_and_deriv_into(
        &self,
        xi: f64,
        vals: &mut [f64],
        derivs: &mut [f64],
    ) -> Result<(), MeshError> {
        let n = self.node_count();

        if vals.len() != n {
            return Err(MeshError::FieldLengthMismatch {
                expected: n,
                actual: vals.len(),
            });
        }

        if derivs.len() != n {
            return Err(MeshError::FieldLengthMismatch {
                expected: n,
                actual: derivs.len(),
            });
        }

        if !xi.is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        for j in 0..n {
            let xj = self.nodes[j];
            let mut val = 1.0_f64;
            let mut dval = 0.0_f64;

            for (m, &xm) in self.nodes.iter().enumerate() {
                if m != j {
                    let inv_denom = 1.0 / (xj - xm);
                    let factor = (xi - xm) * inv_denom;
                    dval = dval * factor + val * inv_denom;
                    val *= factor;
                }
            }

            vals[j] = val;
            derivs[j] = dval;
        }

        Ok(())
    }
}

/// Evaluate Legendre polynomial `P_n(x)` along with `P'_n(x)` and `P''_n(x)` via the exact
/// three-term Bonnet recurrence.
#[inline]
fn legendre_p_dp_d2p(n: usize, x: f64) -> (f64, f64, f64) {
    if n == 0 {
        return (1.0, 0.0, 0.0);
    }

    if n == 1 {
        return (x, 1.0, 0.0);
    }

    let mut p_prev = 1.0_f64;
    let mut p_curr = x;
    let mut dp_prev = 0.0_f64;
    let mut dp_curr = 1.0_f64;
    let mut d2p_prev = 0.0_f64;
    let mut d2p_curr = 0.0_f64;

    for k in 2..=n {
        let kf = k as f64;
        let a = (2.0 * kf - 1.0) / kf;
        let b = (kf - 1.0) / kf;

        let p_next = a * x * p_curr - b * p_prev;
        let dp_next = a * (p_curr + x * dp_curr) - b * dp_prev;
        let d2p_next = a * (2.0 * dp_curr + x * d2p_curr) - b * d2p_prev;

        p_prev = p_curr;
        p_curr = p_next;
        dp_prev = dp_curr;
        dp_curr = dp_next;
        d2p_prev = d2p_curr;
        d2p_curr = d2p_next;
    }

    (p_curr, dp_curr, d2p_curr)
}
