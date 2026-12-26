use crate::UncertaintyError;

use super::distributions::McInputSet;
use super::samplers::{
    MonteCarloConfig, SamplingPlan, evaluate_multivariate_batch, validate_confidence,
};

/// Relative diagonal pivot threshold for inverting correlation-equilibrated output
/// covariance matrices in [`multivariate_monte_carlo`].
const CHOLESKY_REL_TOL: f64 = 1.0e-14;

/// Ellipsoidal multivariate coverage region (JCGM 102:2011 §7.7.2).
///
/// Defined by `{ y : (y - mean)ᵀ C_y⁻¹ (y - mean) <= radius_squared }` where
/// `radius_squared = k_p²` is the empirical `confidence`-quantile of squared
/// Mahalanobis distances across the simulated trials.
#[must_use]
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EllipsoidalRegion {
    /// Center of the ellipsoid (sample mean vector in canonical SI units).
    pub mean_si: Vec<f64>,
    /// Row-major `m × m` sample covariance matrix `C_y` in canonical SI units.
    pub covariance_si: Vec<f64>,
    /// Row-major `m × m` inverse covariance matrix `C_y⁻¹` in canonical SI units.
    pub inverse_covariance_si: Vec<f64>,
    /// Empirical `confidence`-quantile `k_p²` of squared Mahalanobis distances.
    pub radius_squared: f64,
    /// Target simultaneous coverage probability `p ∈ (0, 1)`.
    pub confidence: f64,
}

impl EllipsoidalRegion {
    /// Squared Mahalanobis distance `(point - mean)ᵀ C_y⁻¹ (point - mean)` in canonical SI units.
    ///
    /// # Errors
    ///
    /// Returns [`UncertaintyError::DimensionMismatch`] if `point_si.len() != self.mean_si.len()`,
    /// or [`UncertaintyError::NonFinite`] if `point_si` or the quadratic form is non-finite.
    pub fn mahalanobis_squared_si(&self, point_si: &[f64]) -> Result<f64, UncertaintyError> {
        let dim = self.mean_si.len();

        if point_si.len() != dim {
            return Err(UncertaintyError::DimensionMismatch);
        }

        if point_si.iter().any(|v| !v.is_finite()) {
            return Err(UncertaintyError::NonFinite);
        }

        let mut quad = 0.0_f64;

        for r in 0..dim {
            let dr = point_si[r] - self.mean_si[r];
            let row_offset = r * dim;
            let mut row_dot = 0.0_f64;

            for c in 0..dim {
                row_dot +=
                    self.inverse_covariance_si[row_offset + c] * (point_si[c] - self.mean_si[c]);
            }

            quad += dr * row_dot;
        }

        if !quad.is_finite() {
            return Err(UncertaintyError::NonFinite);
        }

        Ok(quad.max(0.0))
    }

    /// Returns `true` when `point_si` lies inside or on the boundary of this ellipsoid.
    ///
    /// # Errors
    ///
    /// Returns [`UncertaintyError::DimensionMismatch`] if `point_si.len() != self.mean_si.len()`,
    /// or [`UncertaintyError::NonFinite`] if `point_si` or the evaluated distance is non-finite.
    pub fn contains_si(&self, point_si: &[f64]) -> Result<bool, UncertaintyError> {
        Ok(self.mahalanobis_squared_si(point_si)? <= self.radius_squared)
    }
}

/// Hyper-rectangular multivariate coverage region (JCGM 102:2011 §7.7.3).
///
/// Defined by `[mean_j - scale_factor * u_j, mean_j + scale_factor * u_j]` for each
/// output coordinate `j`, where `scale_factor` is the empirical `confidence`-quantile of
/// `max_j |y_{i, j} - mean_j| / u_j`.
#[must_use]
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HyperRectangularRegion {
    /// Lower bounds `mean_j - half_widths_si[j]` in canonical SI units.
    pub lower_si: Vec<f64>,
    /// Upper bounds `mean_j + half_widths_si[j]` in canonical SI units.
    pub upper_si: Vec<f64>,
    /// Half-widths `scale_factor * u_j` in canonical SI units.
    pub half_widths_si: Vec<f64>,
    /// Simultaneous coverage scale factor `k_rect`.
    pub scale_factor: f64,
    /// Target simultaneous coverage probability `p ∈ (0, 1)`.
    pub confidence: f64,
}

impl HyperRectangularRegion {
    /// Returns `true` when every coordinate of `point_si` lies within `[lower_si[j], upper_si[j]]`.
    ///
    /// # Errors
    ///
    /// Returns [`UncertaintyError::DimensionMismatch`] if `point_si.len() != self.lower_si.len()`,
    /// or [`UncertaintyError::NonFinite`] if any coordinate of `point_si` is non-finite.
    pub fn contains_si(&self, point_si: &[f64]) -> Result<bool, UncertaintyError> {
        if point_si.len() != self.lower_si.len() {
            return Err(UncertaintyError::DimensionMismatch);
        }

        if point_si.iter().any(|v| !v.is_finite()) {
            return Err(UncertaintyError::NonFinite);
        }

        Ok(point_si
            .iter()
            .enumerate()
            .all(|(j, &v)| v >= self.lower_si[j] && v <= self.upper_si[j]))
    }
}

/// Result of multivariate GUM Supplement 2 (JCGM 102:2011) Monte Carlo propagation.
#[must_use]
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MultivariateMcReport {
    /// Output dimensionality `m`.
    pub dim: usize,
    /// Number of Monte Carlo trials `M`.
    pub trials: usize,
    /// Requested simultaneous coverage probability `p ∈ (0, 1)`.
    pub confidence: f64,
    /// Sample mean vector in canonical SI units (length `dim`).
    pub mean_si: Vec<f64>,
    /// Marginal standard uncertainties `u_j = sqrt(C_y[j, j])` in canonical SI units (length `dim`).
    pub std_uncertainties_si: Vec<f64>,
    /// Row-major `dim × dim` sample covariance matrix `C_y` in canonical SI units.
    pub covariance_si: Vec<f64>,
    /// Row-major `dim × dim` Pearson correlation matrix.
    pub correlation: Vec<f64>,
    /// Empirical ellipsoidal coverage region (JCGM 102 §7.7.2).
    pub ellipsoidal: EllipsoidalRegion,
    /// Empirical hyper-rectangular coverage region (JCGM 102 §7.7.3).
    pub hyper_rectangular: HyperRectangularRegion,
    /// Empirical fraction of simulated trials contained in [`Self::ellipsoidal`].
    pub empirical_ellipsoidal_coverage: f64,
    /// Empirical fraction of simulated trials contained in [`Self::hyper_rectangular`].
    pub empirical_rectangular_coverage: f64,
}

/// Propagate input uncertainty distributions through a multivariate physical model using
/// GUM Supplement 2 (JCGM 102:2011) Monte Carlo simulation.
///
/// The closure `model(x_si, y_si)` maps `inputs.dim()` canonical SI input coordinates into
/// `output_dim` canonical SI output coordinates. Computes the output mean vector, full
/// covariance and correlation matrices, empirical ellipsoidal coverage region (JCGM 102
/// §7.7.2), and empirical hyper-rectangular coverage region (JCGM 102 §7.7.3).
///
/// # Errors
///
/// Returns [`UncertaintyError::DimensionMismatch`] if `inputs` is empty, `output_dim == 0`,
/// `config.trials <= output_dim`, or `inputs.dim()` exceeds the selected QMC generator's
/// maximum dimension; [`UncertaintyError::InvalidConfidence`] if `config.confidence` is
/// not in `(0, 1)`; [`UncertaintyError::CovarianceAllocation`] if sample or covariance
/// buffers cannot be allocated; [`UncertaintyError::NotPositiveSemidefinite`] if the
/// empirical output covariance matrix is singular or numerically non-positive-definite; or
/// [`UncertaintyError::NonFinite`] if any transformation, model evaluation, or statistic
/// is non-finite.
pub fn multivariate_monte_carlo(
    inputs: &McInputSet,
    output_dim: usize,
    config: &MonteCarloConfig,
    model: impl Fn(&[f64], &mut [f64]) + Sync,
) -> Result<MultivariateMcReport, UncertaintyError> {
    validate_multivariate_config(inputs, output_dim, config)?;

    let plan = SamplingPlan::new(config.strategy, inputs.dim(), config.trials, 0, 0)?;
    let samples = evaluate_multivariate_batch(
        inputs,
        &plan,
        config.trials,
        output_dim,
        config.execution,
        &model,
    )?;

    let (mean_si, covariance_si, std_uncertainties_si, correlation) =
        multivariate_moments(&samples, config.trials, output_dim)?;

    let inverse_covariance_si =
        invert_spd_covariance(output_dim, &covariance_si, &std_uncertainties_si)?;

    let mut maha_sq = Vec::with_capacity(config.trials);
    let mut linf_norms = Vec::with_capacity(config.trials);

    let probe_ellipsoid = EllipsoidalRegion {
        mean_si: mean_si.clone(),
        covariance_si: covariance_si.clone(),
        inverse_covariance_si: inverse_covariance_si.clone(),
        radius_squared: 0.0,
        confidence: config.confidence,
    };

    for row in samples.chunks_exact(output_dim) {
        let d2 = probe_ellipsoid.mahalanobis_squared_si(row)?;
        maha_sq.push(d2);

        let mut max_norm = 0.0_f64;

        for j in 0..output_dim {
            let scaled = (row[j] - mean_si[j]).abs() / std_uncertainties_si[j];

            if scaled > max_norm {
                max_norm = scaled;
            }
        }

        linf_norms.push(max_norm);
    }

    maha_sq.sort_unstable_by(f64::total_cmp);
    linf_norms.sort_unstable_by(f64::total_cmp);

    let q_count =
        ((config.confidence * (config.trials as f64)).round() as usize).clamp(1, config.trials);
    let radius_squared = maha_sq[q_count - 1];
    let scale_factor = linf_norms[q_count - 1];

    let ellipsoidal = EllipsoidalRegion {
        mean_si: mean_si.clone(),
        covariance_si: covariance_si.clone(),
        inverse_covariance_si,
        radius_squared,
        confidence: config.confidence,
    };

    let mut half_widths_si = Vec::with_capacity(output_dim);
    let mut lower_si = Vec::with_capacity(output_dim);
    let mut upper_si = Vec::with_capacity(output_dim);

    for j in 0..output_dim {
        let hw = scale_factor * std_uncertainties_si[j];
        let lo = mean_si[j] - hw;
        let hi = mean_si[j] + hw;

        if !hw.is_finite() || !lo.is_finite() || !hi.is_finite() {
            return Err(UncertaintyError::NonFinite);
        }

        half_widths_si.push(hw);
        lower_si.push(lo);
        upper_si.push(hi);
    }

    let hyper_rectangular = HyperRectangularRegion {
        lower_si,
        upper_si,
        half_widths_si,
        scale_factor,
        confidence: config.confidence,
    };

    let mut inside_ellipsoid = 0_usize;
    let mut inside_rect = 0_usize;

    for row in samples.chunks_exact(output_dim) {
        if ellipsoidal.contains_si(row)? {
            inside_ellipsoid += 1;
        }

        if hyper_rectangular.contains_si(row)? {
            inside_rect += 1;
        }
    }

    let inv_m = 1.0 / (config.trials as f64);

    Ok(MultivariateMcReport {
        dim: output_dim,
        trials: config.trials,
        confidence: config.confidence,
        mean_si,
        std_uncertainties_si,
        covariance_si,
        correlation,
        ellipsoidal,
        hyper_rectangular,
        empirical_ellipsoidal_coverage: (inside_ellipsoid as f64) * inv_m,
        empirical_rectangular_coverage: (inside_rect as f64) * inv_m,
    })
}

// --- Statistical reductions & linear algebra helpers ---

type MultivariateMoments = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

/// Compute multivariate sample mean, covariance, marginal standard uncertainties, and
/// Pearson correlation matrix from row-major `trials × dim` output samples.
fn multivariate_moments(
    samples: &[f64],
    trials: usize,
    dim: usize,
) -> Result<MultivariateMoments, UncertaintyError> {
    let nf = trials as f64;
    let inv_dof = 1.0 / ((trials - 1) as f64);

    let mut mean_si = vec![0.0_f64; dim];
    let mut comp = vec![0.0_f64; dim];

    for row in samples.chunks_exact(dim) {
        for j in 0..dim {
            let x = row[j];
            let t = mean_si[j] + x;
            if mean_si[j].abs() >= x.abs() {
                comp[j] += (mean_si[j] - t) + x;
            } else {
                comp[j] += (x - t) + mean_si[j];
            }
            mean_si[j] = t;
        }
    }

    for j in 0..dim {
        mean_si[j] = (mean_si[j] + comp[j]) / nf;

        if !mean_si[j].is_finite() {
            return Err(UncertaintyError::NonFinite);
        }
    }

    let mat_len = dim
        .checked_mul(dim)
        .ok_or(UncertaintyError::CovarianceAllocation { dimension: dim })?;
    let mut covariance_si = vec![0.0_f64; mat_len];
    let mut cov_comp = vec![0.0_f64; mat_len];
    let mut dev_sum = vec![0.0_f64; dim];

    for row in samples.chunks_exact(dim) {
        for r in 0..dim {
            let dr = row[r] - mean_si[r];
            dev_sum[r] += dr;

            for c in r..dim {
                let prod = dr * (row[c] - mean_si[c]);
                let idx = r * dim + c;
                let t = covariance_si[idx] + prod;
                if covariance_si[idx].abs() >= prod.abs() {
                    cov_comp[idx] += (covariance_si[idx] - t) + prod;
                } else {
                    cov_comp[idx] += (prod - t) + covariance_si[idx];
                }
                covariance_si[idx] = t;
            }
        }
    }

    let mut std_uncertainties_si = vec![0.0_f64; dim];

    for r in 0..dim {
        for c in r..dim {
            let idx = r * dim + c;
            let corrected = (covariance_si[idx] + cov_comp[idx]) - (dev_sum[r] * dev_sum[c]) / nf;
            let mut val = corrected * inv_dof;

            if r == c {
                val = val.max(0.0);
                std_uncertainties_si[r] = val.sqrt();
            }

            if !val.is_finite() {
                return Err(UncertaintyError::NonFinite);
            }

            covariance_si[idx] = val;
            covariance_si[c * dim + r] = val;
        }
    }

    let mut correlation = vec![0.0_f64; mat_len];

    for r in 0..dim {
        correlation[r * dim + r] = 1.0;

        for c in (r + 1)..dim {
            let corr = if std_uncertainties_si[r] > 0.0 && std_uncertainties_si[c] > 0.0 {
                ((covariance_si[r * dim + c] / std_uncertainties_si[r]) / std_uncertainties_si[c])
                    .clamp(-1.0, 1.0)
            } else {
                0.0
            };

            correlation[r * dim + c] = corr;
            correlation[c * dim + r] = corr;
        }
    }

    Ok((mean_si, covariance_si, std_uncertainties_si, correlation))
}

/// Invert a symmetric positive-definite covariance matrix via correlation-equilibrated
/// Cholesky factorization (`C = D R D`, `R = L_R L_Rᵀ`, `C⁻¹ = D⁻¹ L_R⁻ᵀ L_R⁻¹ D⁻¹`).
fn invert_spd_covariance(
    dim: usize,
    covariance_si: &[f64],
    std_devs: &[f64],
) -> Result<Vec<f64>, UncertaintyError> {
    if std_devs.iter().any(|&u| !u.is_finite() || u <= 0.0) {
        return Err(UncertaintyError::NotPositiveSemidefinite);
    }

    let mat_len = dim
        .checked_mul(dim)
        .ok_or(UncertaintyError::CovarianceAllocation { dimension: dim })?;
    let mut corr = vec![0.0_f64; mat_len];

    for i in 0..dim {
        corr[i * dim + i] = 1.0;

        for j in (i + 1)..dim {
            let entry = (covariance_si[i * dim + j] / std_devs[i]) / std_devs[j];

            if !entry.is_finite() {
                return Err(UncertaintyError::NonFinite);
            }

            corr[i * dim + j] = entry;
            corr[j * dim + i] = entry;
        }
    }

    let mut l = vec![0.0_f64; mat_len];

    for i in 0..dim {
        for j in 0..=i {
            let mut sum = corr[i * dim + j];

            for k in 0..j {
                sum -= l[i * dim + k] * l[j * dim + k];
            }

            if i == j {
                if !sum.is_finite() || sum <= CHOLESKY_REL_TOL {
                    return Err(UncertaintyError::NotPositiveSemidefinite);
                }

                l[i * dim + j] = sum.sqrt();
            } else {
                l[i * dim + j] = sum / l[j * dim + j];
            }
        }
    }

    let mut inv_l = vec![0.0_f64; mat_len];

    for i in 0..dim {
        inv_l[i * dim + i] = 1.0 / l[i * dim + i];

        for j in 0..i {
            let mut sum = 0.0_f64;

            for k in j..i {
                sum += l[i * dim + k] * inv_l[k * dim + j];
            }

            inv_l[i * dim + j] = -sum / l[i * dim + i];
        }
    }

    let mut inv_cov = vec![0.0_f64; mat_len];

    for i in 0..dim {
        for j in i..dim {
            let mut sum = 0.0_f64;

            for k in j..dim {
                sum += inv_l[k * dim + i] * inv_l[k * dim + j];
            }

            let entry = (sum / std_devs[i]) / std_devs[j];

            if !entry.is_finite() {
                return Err(UncertaintyError::NonFinite);
            }

            inv_cov[i * dim + j] = entry;
            inv_cov[j * dim + i] = entry;
        }
    }

    Ok(inv_cov)
}

// --- Configuration validation helpers ---

fn validate_multivariate_config(
    inputs: &McInputSet,
    output_dim: usize,
    config: &MonteCarloConfig,
) -> Result<(), UncertaintyError> {
    if inputs.is_empty() || output_dim == 0 || config.trials < 2 || config.trials <= output_dim {
        return Err(UncertaintyError::DimensionMismatch);
    }

    validate_confidence(config.confidence)
}
