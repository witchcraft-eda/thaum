use std::fmt;

use thaum::{Coordinate, RealScalar};

use crate::{UncertainValue, UncertaintyError};

use super::distributions::McInputSet;
use super::samplers::{
    AdaptiveConfig, MonteCarloConfig, SamplingPlan, evaluate_univariate_batch, validate_confidence,
};

/// Result of univariate GUM Supplement 1 (JCGM 101:2008) Monte Carlo propagation.
#[must_use]
pub struct MonteCarloReport<Q: UncertainValue> {
    /// Sample mean `y = (1 / M) Σ y_r` of the simulated output distribution.
    pub mean: Q,
    /// Sample standard uncertainty `u(y)` (sample standard deviation with `M - 1` denominator).
    pub std_uncertainty: Q::Difference,
    /// Empirical median of the simulated output distribution.
    pub median: Q,
    /// Probabilistically symmetric `confidence` coverage interval `(y_low, y_high)` (JCGM 101 §7.7.2).
    pub symmetric_interval: (Q, Q),
    /// Shortest `confidence` coverage interval `(y_low, y_high)` (JCGM 101 §7.7.4).
    pub shortest_interval: (Q, Q),
    /// Requested coverage probability `p ∈ (0, 1)`.
    pub confidence: f64,
    /// Total number of Monte Carlo trials `M`.
    pub trials: usize,
}

impl<Q: UncertainValue> Clone for MonteCarloReport<Q> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<Q: UncertainValue> Copy for MonteCarloReport<Q> {}

impl<Q: UncertainValue + fmt::Debug> fmt::Debug for MonteCarloReport<Q>
where
    Q::Difference: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MonteCarloReport")
            .field("mean", &self.mean)
            .field("std_uncertainty", &self.std_uncertainty)
            .field("median", &self.median)
            .field("symmetric_interval", &self.symmetric_interval)
            .field("shortest_interval", &self.shortest_interval)
            .field("confidence", &self.confidence)
            .field("trials", &self.trials)
            .finish()
    }
}

impl<Q: UncertainValue + PartialEq> PartialEq for MonteCarloReport<Q>
where
    Q::Difference: PartialEq,
{
    fn eq(&self, other: &Self) -> bool {
        self.mean == other.mean
            && self.std_uncertainty == other.std_uncertainty
            && self.median == other.median
            && self.symmetric_interval == other.symmetric_interval
            && self.shortest_interval == other.shortest_interval
            && self.confidence == other.confidence
            && self.trials == other.trials
    }
}

impl<Q: UncertainValue> MonteCarloReport<Q> {
    /// Width `y_high - y_low` of [`Self::symmetric_interval`] as a typed difference.
    #[inline]
    #[must_use]
    pub fn symmetric_width(&self) -> Q::Difference {
        let width_si = (self.symmetric_interval.1.nominal_si_f64()
            - self.symmetric_interval.0.nominal_si_f64())
        .max(0.0);

        Q::Difference::from_si(<Q::Scalar as RealScalar>::from_f64(width_si))
    }

    /// Width `y_high - y_low` of [`Self::shortest_interval`] as a typed difference.
    #[inline]
    #[must_use]
    pub fn shortest_width(&self) -> Q::Difference {
        let width_si = (self.shortest_interval.1.nominal_si_f64()
            - self.shortest_interval.0.nominal_si_f64())
        .max(0.0);

        Q::Difference::from_si(<Q::Scalar as RealScalar>::from_f64(width_si))
    }
}

/// Result of adaptive GUM Supplement 1 Monte Carlo propagation (JCGM 101:2008 §7.9).
#[must_use]
pub struct AdaptiveMonteCarloReport<Q: UncertainValue> {
    /// Final Monte Carlo report pooled across all `batches * batch_size` trials.
    pub report: MonteCarloReport<Q>,
    /// Number of adaptive batches `h` executed.
    pub batches: usize,
    /// `true` when the JCGM 101 §7.9.4 stopping criterion `2 * max_s < delta` was met.
    pub converged: bool,
    /// JCGM 101 §7.9.2 numerical tolerance `delta = 0.5 * 10^l` in canonical SI units.
    pub numerical_tolerance_si: f64,
    /// Maximum `2 * s_z` across `(mean, u(y), y_low, y_high)` over the `h` batches in SI units.
    pub max_twice_std_err_si: f64,
}

impl<Q: UncertainValue> Clone for AdaptiveMonteCarloReport<Q> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<Q: UncertainValue> Copy for AdaptiveMonteCarloReport<Q> {}

impl<Q: UncertainValue + fmt::Debug> fmt::Debug for AdaptiveMonteCarloReport<Q>
where
    Q::Difference: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AdaptiveMonteCarloReport")
            .field("report", &self.report)
            .field("batches", &self.batches)
            .field("converged", &self.converged)
            .field("numerical_tolerance_si", &self.numerical_tolerance_si)
            .field("max_twice_std_err_si", &self.max_twice_std_err_si)
            .finish()
    }
}

impl<Q: UncertainValue + PartialEq> PartialEq for AdaptiveMonteCarloReport<Q>
where
    Q::Difference: PartialEq,
{
    fn eq(&self, other: &Self) -> bool {
        self.report == other.report
            && self.batches == other.batches
            && self.converged == other.converged
            && self.numerical_tolerance_si == other.numerical_tolerance_si
            && self.max_twice_std_err_si == other.max_twice_std_err_si
    }
}

/// Propagate input uncertainty distributions through a scalar physical model using
/// GUM Supplement 1 (JCGM 101:2008) fixed-trial Monte Carlo simulation.
///
/// The closure `model` receives canonical SI input coordinates in registration order
/// (`inputs.dim()` elements) and returns the scalar output in canonical SI units.
///
/// # Errors
///
/// Returns [`UncertaintyError::DimensionMismatch`] if `inputs` is empty, `config.trials < 2`,
/// or `inputs.dim()` exceeds the selected QMC generator's maximum dimension;
/// [`UncertaintyError::InvalidConfidence`] if `config.confidence` is not in `(0, 1)`;
/// [`UncertaintyError::CovarianceAllocation`] if sample buffers cannot be allocated; or
/// [`UncertaintyError::NonFinite`] if any sample transformation, model evaluation, or
/// summary statistic is non-finite.
pub fn monte_carlo<Q: UncertainValue>(
    inputs: &McInputSet,
    config: &MonteCarloConfig,
    model: impl Fn(&[f64]) -> f64 + Sync,
) -> Result<MonteCarloReport<Q>, UncertaintyError> {
    validate_univariate_config(inputs, config)?;

    let plan = SamplingPlan::new(config.strategy, inputs.dim(), config.trials, 0, 0)?;
    let values = evaluate_univariate_batch(inputs, &plan, config.trials, config.execution, &model)?;

    summarize_univariate::<Q>(values, config.confidence)
}

/// Propagate input uncertainty distributions through a scalar physical model using the
/// GUM Supplement 1 (JCGM 101:2008 §7.9) adaptive Monte Carlo procedure.
///
/// Executes disjoint batches of `config.batch_size` trials until `h >= 2` and twice the
/// largest batch standard error across `(mean, u(y), y_low, y_high)` falls below the
/// JCGM 101 §7.9.2 numerical tolerance `delta = 0.5 * 10^l`, or until `config.max_batches`
/// batches have completed. The returned [`AdaptiveMonteCarloReport::report`] is computed
/// from all `batches * batch_size` pooled trials.
///
/// # Errors
///
/// Returns [`UncertaintyError::DimensionMismatch`] if `inputs` is empty,
/// `config.significant_digits` is outside `1..=6`, `config.batch_size < 100`,
/// `config.max_batches < 2`, or `inputs.dim()` / total trial count exceeds the selected
/// QMC generator's limits; [`UncertaintyError::InvalidConfidence`] if `config.confidence`
/// is not in `(0, 1)`; [`UncertaintyError::CovarianceAllocation`] if sample storage cannot
/// be allocated; or [`UncertaintyError::NonFinite`] if any evaluation or summary statistic
/// is non-finite.
pub fn adaptive_monte_carlo<Q: UncertainValue>(
    inputs: &McInputSet,
    config: &AdaptiveConfig,
    model: impl Fn(&[f64]) -> f64 + Sync,
) -> Result<AdaptiveMonteCarloReport<Q>, UncertaintyError> {
    validate_adaptive_config(inputs, config)?;

    let batch_size = config.batch_size;
    let mut all_values = Vec::new();
    all_values
        .try_reserve(batch_size.saturating_mul(2))
        .map_err(|_| UncertaintyError::CovarianceAllocation {
            dimension: batch_size,
        })?;

    let mut batch_means = Vec::with_capacity(config.max_batches);
    let mut batch_stds = Vec::with_capacity(config.max_batches);
    let mut batch_lows = Vec::with_capacity(config.max_batches);
    let mut batch_highs = Vec::with_capacity(config.max_batches);

    // Exact running Chan parallel-variance state across pooled batches.
    let mut pooled_count = 0_usize;
    let mut pooled_mean = 0.0_f64;
    let mut pooled_m2 = 0.0_f64;

    let mut converged = false;
    let mut last_max_twice_se = f64::INFINITY;

    for batch_idx in 0..config.max_batches {
        let batch_offset = batch_idx
            .checked_mul(batch_size)
            .ok_or(UncertaintyError::DimensionMismatch)?;
        let plan = SamplingPlan::new(
            config.strategy,
            inputs.dim(),
            batch_size,
            batch_offset,
            batch_idx,
        )?;
        let batch_values =
            evaluate_univariate_batch(inputs, &plan, batch_size, config.execution, &model)?;

        all_values
            .try_reserve(batch_size)
            .map_err(|_| UncertaintyError::CovarianceAllocation {
                dimension: all_values.len().saturating_add(batch_size),
            })?;
        all_values.extend_from_slice(&batch_values);

        let stats = batch_summary_si(batch_values, config.confidence)?;

        batch_means.push(stats.mean);
        batch_stds.push(stats.std_dev);
        batch_lows.push(stats.sym_low);
        batch_highs.push(stats.sym_high);

        // Merge batch variance into exact running pooled variance via Chan's formula.
        let nb = batch_size as f64;
        if pooled_count == 0 {
            pooled_count = batch_size;
            pooled_mean = stats.mean;
            pooled_m2 = stats.sum_sq_dev;
        } else {
            let na = pooled_count as f64;
            let n_tot = na + nb;
            let delta = stats.mean - pooled_mean;

            pooled_mean += delta * (nb / n_tot);
            pooled_m2 += stats.sum_sq_dev + delta * delta * (na * nb / n_tot);
            pooled_count += batch_size;
        }

        let batches_done = batch_idx + 1;

        if batches_done >= 2 {
            let u_pooled = (pooled_m2 / ((pooled_count - 1) as f64)).sqrt();
            let tol = jcgm_numerical_tolerance(u_pooled, config.significant_digits);

            let s_mean = standard_error_of_mean(&batch_means);
            let s_u = standard_error_of_mean(&batch_stds);
            let s_low = standard_error_of_mean(&batch_lows);
            let s_high = standard_error_of_mean(&batch_highs);
            let max_twice_se = 2.0 * s_mean.max(s_u).max(s_low).max(s_high);

            last_max_twice_se = max_twice_se;

            let met = if tol == 0.0 {
                max_twice_se == 0.0
            } else {
                max_twice_se < tol
            };

            if met {
                converged = true;
                break;
            }
        }
    }

    let batches = batch_means.len();
    let report = summarize_univariate::<Q>(all_values, config.confidence)?;
    let final_u_si = report.std_uncertainty.into_si().to_f64();
    let numerical_tolerance_si = jcgm_numerical_tolerance(final_u_si, config.significant_digits);

    Ok(AdaptiveMonteCarloReport {
        report,
        batches,
        converged,
        numerical_tolerance_si,
        max_twice_std_err_si: last_max_twice_se,
    })
}

// --- Statistical reductions ---

struct BatchSummary {
    mean: f64,
    std_dev: f64,
    sum_sq_dev: f64,
    median: f64,
    sym_low: f64,
    sym_high: f64,
    short_low: f64,
    short_high: f64,
    trials: usize,
}

fn mean_and_sum_sq_dev(values: &[f64]) -> Result<(f64, f64, f64), UncertaintyError> {
    let n = values.len();

    if n < 2 {
        return Err(UncertaintyError::DimensionMismatch);
    }

    let nf = n as f64;
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;

    for &x in values {
        let t = sum + x;
        if sum.abs() >= x.abs() {
            comp += (sum - t) + x;
        } else {
            comp += (x - t) + sum;
        }
        sum = t;
    }

    let mean = (sum + comp) / nf;

    let mut sq_sum = 0.0_f64;
    let mut sq_comp = 0.0_f64;
    let mut dev_sum = 0.0_f64;

    for &x in values {
        let d = x - mean;
        dev_sum += d;

        let d2 = d * d;
        let t = sq_sum + d2;
        if sq_sum.abs() >= d2.abs() {
            sq_comp += (sq_sum - t) + d2;
        } else {
            sq_comp += (d2 - t) + sq_sum;
        }
        sq_sum = t;
    }

    let sum_sq_dev = ((sq_sum + sq_comp) - (dev_sum * dev_sum) / nf).max(0.0);
    let std_dev = (sum_sq_dev / ((n - 1) as f64)).sqrt();

    if !mean.is_finite() || !std_dev.is_finite() || !sum_sq_dev.is_finite() {
        return Err(UncertaintyError::NonFinite);
    }

    Ok((mean, std_dev, sum_sq_dev))
}

fn batch_summary_si(
    mut values: Vec<f64>,
    confidence: f64,
) -> Result<BatchSummary, UncertaintyError> {
    let trials = values.len();
    let (mean, std_dev, sum_sq_dev) = mean_and_sum_sq_dev(&values)?;

    values.sort_unstable_by(f64::total_cmp);

    let median = if trials.is_multiple_of(2) {
        values[trials / 2 - 1].midpoint(values[trials / 2])
    } else {
        values[trials / 2]
    };

    // JCGM 101 §7.7.2 symmetric and §7.7.4 shortest coverage intervals.
    let q = ((confidence * (trials as f64)).round() as usize).clamp(1, trials - 1);
    let r_max = trials - 1 - q;
    let r_sym = r_max / 2;
    let sym_low = values[r_sym];
    let sym_high = values[r_sym + q];

    let mut best_r = 0_usize;
    let mut best_width = values[q] - values[0];

    for r in 1..=r_max {
        let width = values[r + q] - values[r];

        if width < best_width {
            best_width = width;
            best_r = r;
        }
    }

    let short_low = values[best_r];
    let short_high = values[best_r + q];

    Ok(BatchSummary {
        mean,
        std_dev,
        sum_sq_dev,
        median,
        sym_low,
        sym_high,
        short_low,
        short_high,
        trials,
    })
}

fn summarize_univariate<Q: UncertainValue>(
    values: Vec<f64>,
    confidence: f64,
) -> Result<MonteCarloReport<Q>, UncertaintyError> {
    let s = batch_summary_si(values, confidence)?;

    let mean = Q::from_nominal_si_f64(s.mean);
    let std_uncertainty = Q::Difference::from_si(<Q::Scalar as RealScalar>::from_f64(s.std_dev));
    let median = Q::from_nominal_si_f64(s.median);
    let sym_low = Q::from_nominal_si_f64(s.sym_low);
    let sym_high = Q::from_nominal_si_f64(s.sym_high);
    let short_low = Q::from_nominal_si_f64(s.short_low);
    let short_high = Q::from_nominal_si_f64(s.short_high);

    if !mean.nominal_si_f64().is_finite()
        || !std_uncertainty.into_si().to_f64().is_finite()
        || !median.nominal_si_f64().is_finite()
        || !sym_low.nominal_si_f64().is_finite()
        || !sym_high.nominal_si_f64().is_finite()
        || !short_low.nominal_si_f64().is_finite()
        || !short_high.nominal_si_f64().is_finite()
    {
        return Err(UncertaintyError::NonFinite);
    }

    Ok(MonteCarloReport {
        mean,
        std_uncertainty,
        median,
        symmetric_interval: (sym_low, sym_high),
        shortest_interval: (short_low, short_high),
        confidence,
        trials: s.trials,
    })
}

/// JCGM 101 §7.9.2 numerical tolerance `delta = 0.5 * 10^l` for `u_si` rounded to `n_dig`
/// significant decimal digits.
fn jcgm_numerical_tolerance(u_si: f64, n_dig: u32) -> f64 {
    if u_si <= 0.0 || !u_si.is_finite() {
        return 0.0;
    }

    let mut l = u_si.log10().floor() as i32 - (n_dig as i32 - 1);
    let limit = 10.0_f64.powi(n_dig as i32);
    let c = (u_si / 10.0_f64.powi(l)).round();

    if c >= limit {
        l += 1;
    }

    0.5 * 10.0_f64.powi(l)
}

/// Standard error of the mean `s / sqrt(h)` across `h >= 2` batch summaries (JCGM 101 §7.9.4).
fn standard_error_of_mean(values: &[f64]) -> f64 {
    let h = values.len();

    if h < 2 {
        return f64::INFINITY;
    }

    let hf = h as f64;
    let mean = values.iter().sum::<f64>() / hf;
    let ss: f64 = values.iter().map(|&v| (v - mean) * (v - mean)).sum();

    (ss / (hf * ((h - 1) as f64))).sqrt()
}

// --- Configuration validation helpers ---

fn validate_univariate_config(
    inputs: &McInputSet,
    config: &MonteCarloConfig,
) -> Result<(), UncertaintyError> {
    if inputs.is_empty() || config.trials < 2 {
        return Err(UncertaintyError::DimensionMismatch);
    }

    validate_confidence(config.confidence)
}

fn validate_adaptive_config(
    inputs: &McInputSet,
    config: &AdaptiveConfig,
) -> Result<(), UncertaintyError> {
    if inputs.is_empty()
        || !(1..=6).contains(&config.significant_digits)
        || config.batch_size < 100
        || config.max_batches < 2
    {
        return Err(UncertaintyError::DimensionMismatch);
    }

    validate_confidence(config.confidence)
}
