use broomstick_stats::qmc::{Halton, MAX_HALTON_DIM, MAX_SOBOL_DIM, Sobol, lhs_into};
use cauldrun::WorkScheduler;

use crate::UncertaintyError;

use super::distributions::McInputSet;

/// Default deterministic Owen scrambling seed for [`MonteCarloConfig::new`] and
/// [`AdaptiveConfig::new`].
const DEFAULT_SCRAMBLE_SEED: u64 = 0x5EED_CAFE;

/// Sampling strategy for Monte Carlo trial generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SamplingStrategy {
    /// Sobol low-discrepancy sequence (up to 1,024 dimensions), with optional Owen scrambling.
    Sobol {
        /// Optional Owen scrambling seed (`None` uses the unscrambled Sobol sequence).
        scramble_seed: Option<u64>,
    },
    /// Halton prime-base low-discrepancy sequence (up to 256 dimensions), with optional
    /// Cranley–Patterson random shift.
    Halton {
        /// Optional random shift seed (`None` uses the unshifted Halton sequence).
        shift_seed: Option<u64>,
    },
    /// Stratified Latin Hypercube Sampling.
    LatinHypercube {
        /// Deterministic seed controlling stratum permutations and optional jitter.
        seed: u64,
        /// When `true`, places points at stratum midpoints `(k + 0.5) / M`.
        centered: bool,
    },
    /// Deterministic counter-based SplitMix64 pseudo-random sampling keyed by
    /// `(seed, trial_index, dim_index)`.
    PseudoRandom {
        /// Deterministic PRNG seed.
        seed: u64,
    },
}

/// Execution mode for Monte Carlo model evaluations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ExecutionMode {
    /// Evaluate disjoint trial chunks in parallel via [`cauldrun::WorkScheduler::global`],
    /// producing results bit-for-bit identical to [`Self::Sequential`].
    #[default]
    Parallel,
    /// Evaluate all trials sequentially on the calling thread.
    Sequential,
}

/// Configuration for fixed-trial GUM Supplement 1 & 2 Monte Carlo propagation.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MonteCarloConfig {
    /// Number of Monte Carlo trials `M` (must be at least `2` for univariate, or
    /// `> output_dim` for multivariate propagation).
    pub trials: usize,
    /// Coverage probability `p ∈ (0, 1)` (defaults to `0.95`).
    pub confidence: f64,
    /// Low-discrepancy, stratified, or pseudo-random sampling strategy.
    pub strategy: SamplingStrategy,
    /// Parallel or sequential execution backend.
    pub execution: ExecutionMode,
}

impl MonteCarloConfig {
    /// Create a configuration with `trials` Monte Carlo draws, `0.95` coverage probability,
    /// Owen-scrambled Sobol sampling, and [`ExecutionMode::Parallel`].
    #[inline]
    #[must_use]
    pub const fn new(trials: usize) -> Self {
        Self {
            trials,
            confidence: 0.95,
            strategy: SamplingStrategy::Sobol {
                scramble_seed: Some(DEFAULT_SCRAMBLE_SEED),
            },
            execution: ExecutionMode::Parallel,
        }
    }

    /// Set the coverage probability `confidence ∈ (0, 1)`.
    #[inline]
    #[must_use]
    pub const fn with_confidence(mut self, confidence: f64) -> Self {
        self.confidence = confidence;
        self
    }

    /// Set the sampling strategy.
    #[inline]
    #[must_use]
    pub const fn with_strategy(mut self, strategy: SamplingStrategy) -> Self {
        self.strategy = strategy;
        self
    }

    /// Set the execution mode (`Parallel` or `Sequential`).
    #[inline]
    #[must_use]
    pub const fn with_execution(mut self, execution: ExecutionMode) -> Self {
        self.execution = execution;
        self
    }
}

/// Configuration for adaptive GUM Supplement 1 Monte Carlo propagation (JCGM 101:2008 §7.9).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AdaptiveConfig {
    /// Number of significant decimal digits `n_dig` (`1..=6`) to stabilize `u(y)` to.
    pub significant_digits: u32,
    /// Number of trials `M` per adaptive batch (must be `>= 100`, defaults to `10_000`).
    pub batch_size: usize,
    /// Maximum number of adaptive batches `h_max` (must be `>= 2`, defaults to `50`).
    pub max_batches: usize,
    /// Coverage probability `p ∈ (0, 1)` (defaults to `0.95`).
    pub confidence: f64,
    /// Sampling strategy used across disjoint adaptive batches.
    pub strategy: SamplingStrategy,
    /// Parallel or sequential execution backend.
    pub execution: ExecutionMode,
}

impl AdaptiveConfig {
    /// Create an adaptive configuration targeting `significant_digits` (`1..=6`) decimal
    /// digits with `batch_size = 10_000`, `max_batches = 50`, `confidence = 0.95`,
    /// Owen-scrambled Sobol sampling, and [`ExecutionMode::Parallel`].
    #[inline]
    #[must_use]
    pub const fn new(significant_digits: u32) -> Self {
        Self {
            significant_digits,
            batch_size: 10_000,
            max_batches: 50,
            confidence: 0.95,
            strategy: SamplingStrategy::Sobol {
                scramble_seed: Some(DEFAULT_SCRAMBLE_SEED),
            },
            execution: ExecutionMode::Parallel,
        }
    }

    /// Set the number of trials per adaptive batch (`>= 100`).
    #[inline]
    #[must_use]
    pub const fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size;
        self
    }

    /// Set the maximum number of adaptive batches (`>= 2`).
    #[inline]
    #[must_use]
    pub const fn with_max_batches(mut self, max_batches: usize) -> Self {
        self.max_batches = max_batches;
        self
    }

    /// Set the coverage probability `confidence ∈ (0, 1)`.
    #[inline]
    #[must_use]
    pub const fn with_confidence(mut self, confidence: f64) -> Self {
        self.confidence = confidence;
        self
    }

    /// Set the sampling strategy.
    #[inline]
    #[must_use]
    pub const fn with_strategy(mut self, strategy: SamplingStrategy) -> Self {
        self.strategy = strategy;
        self
    }

    /// Set the execution mode (`Parallel` or `Sequential`).
    #[inline]
    #[must_use]
    pub const fn with_execution(mut self, execution: ExecutionMode) -> Self {
        self.execution = execution;
        self
    }
}

// --- Sampling infrastructure ---

pub(super) enum SamplingPlan {
    Sobol { base: Sobol, start_index: u32 },
    Halton { base: Halton, offset: u64 },
    LatinHypercube { matrix: Vec<f64>, dim: usize },
    PseudoRandom { seed: u64, offset: u64 },
}

impl SamplingPlan {
    pub(super) fn new(
        strategy: SamplingStrategy,
        dim: usize,
        trials: usize,
        batch_offset: usize,
        batch_index: usize,
    ) -> Result<Self, UncertaintyError> {
        match strategy {
            SamplingStrategy::Sobol { scramble_seed } => {
                if dim == 0 || dim > MAX_SOBOL_DIM {
                    return Err(UncertaintyError::DimensionMismatch);
                }

                // Skip Sobol index 0 (the origin) so unscrambled Sobol starts cleanly at index 1.
                let start_usize = batch_offset
                    .checked_add(1)
                    .ok_or(UncertaintyError::DimensionMismatch)?;
                let end_usize = batch_offset
                    .checked_add(trials)
                    .ok_or(UncertaintyError::DimensionMismatch)?;
                let start_index =
                    u32::try_from(start_usize).map_err(|_| UncertaintyError::DimensionMismatch)?;
                let _ =
                    u32::try_from(end_usize).map_err(|_| UncertaintyError::DimensionMismatch)?;

                let base = match scramble_seed {
                    Some(seed) => Sobol::with_scramble(dim, seed),
                    None => Sobol::new(dim),
                }
                .map_err(|_| UncertaintyError::DimensionMismatch)?;

                Ok(Self::Sobol { base, start_index })
            }
            SamplingStrategy::Halton { shift_seed } => {
                if dim == 0 || dim > MAX_HALTON_DIM {
                    return Err(UncertaintyError::DimensionMismatch);
                }

                let offset =
                    u64::try_from(batch_offset).map_err(|_| UncertaintyError::DimensionMismatch)?;
                let _ = batch_offset
                    .checked_add(trials)
                    .and_then(|end| u64::try_from(end).ok())
                    .ok_or(UncertaintyError::DimensionMismatch)?;

                let base = match shift_seed {
                    Some(seed) => Halton::with_shift(dim, seed),
                    None => Halton::new(dim),
                }
                .map_err(|_| UncertaintyError::DimensionMismatch)?;

                Ok(Self::Halton { base, offset })
            }
            SamplingStrategy::LatinHypercube { seed, centered } => {
                let total = trials
                    .checked_mul(dim)
                    .ok_or(UncertaintyError::CovarianceAllocation { dimension: trials })?;
                let mut perm = Vec::new();
                perm.try_reserve_exact(trials)
                    .map_err(|_| UncertaintyError::CovarianceAllocation { dimension: trials })?;
                perm.resize(trials, 0_usize);

                let mut matrix = Vec::new();
                matrix
                    .try_reserve_exact(total)
                    .map_err(|_| UncertaintyError::CovarianceAllocation { dimension: trials })?;
                matrix.resize(total, 0.0_f64);

                let batch_seed = if batch_index == 0 {
                    seed
                } else {
                    splitmix64_mix(seed ^ (batch_index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                };

                lhs_into(trials, dim, batch_seed, centered, &mut perm, &mut matrix)
                    .map_err(|_| UncertaintyError::DimensionMismatch)?;

                Ok(Self::LatinHypercube { matrix, dim })
            }
            SamplingStrategy::PseudoRandom { seed } => {
                let offset =
                    u64::try_from(batch_offset).map_err(|_| UncertaintyError::DimensionMismatch)?;
                let _ = batch_offset
                    .checked_add(trials)
                    .and_then(|end| u64::try_from(end).ok())
                    .ok_or(UncertaintyError::DimensionMismatch)?;

                Ok(Self::PseudoRandom { seed, offset })
            }
        }
    }

    fn chunk_sampler(&self, chunk_start: usize) -> ChunkSampler<'_> {
        match self {
            Self::Sobol { base, start_index } => {
                let mut sobol = base.clone();
                sobol.seek(start_index + (chunk_start as u32));

                ChunkSampler::Sobol(sobol)
            }
            Self::Halton { base, offset } => {
                let mut halton = *base;
                halton.skip(offset + (chunk_start as u64));

                ChunkSampler::Halton(halton)
            }
            Self::LatinHypercube { matrix, dim } => ChunkSampler::LatinHypercube {
                matrix,
                dim: *dim,
                next_row: chunk_start,
            },
            Self::PseudoRandom { seed, offset } => ChunkSampler::PseudoRandom {
                seed: *seed,
                next_trial: offset + (chunk_start as u64),
            },
        }
    }
}

enum ChunkSampler<'a> {
    Sobol(Sobol),
    Halton(Halton),
    LatinHypercube {
        matrix: &'a [f64],
        dim: usize,
        next_row: usize,
    },
    PseudoRandom {
        seed: u64,
        next_trial: u64,
    },
}

impl ChunkSampler<'_> {
    fn next_unit_into(&mut self, u: &mut [f64]) -> Result<(), UncertaintyError> {
        match self {
            Self::Sobol(sobol) => sobol
                .next_into(u)
                .map_err(|_| UncertaintyError::DimensionMismatch),
            Self::Halton(halton) => halton
                .next_into(u)
                .map_err(|_| UncertaintyError::DimensionMismatch),
            Self::LatinHypercube {
                matrix,
                dim,
                next_row,
            } => {
                let start = *next_row * *dim;
                u.copy_from_slice(&matrix[start..start + *dim]);
                *next_row += 1;

                Ok(())
            }
            Self::PseudoRandom { seed, next_trial } => {
                let trial = *next_trial;

                for (d, slot) in u.iter_mut().enumerate() {
                    *slot = prng_unit_coord(*seed, trial, d as u64);
                }

                *next_trial += 1;

                Ok(())
            }
        }
    }
}

#[inline]
fn splitmix64_mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);

    z ^ (z >> 31)
}

#[inline]
fn prng_unit_coord(seed: u64, trial_idx: u64, dim_idx: u64) -> f64 {
    const INV_2_53: f64 = 1.0 / ((1_u64 << 53) as f64);

    let h1 = splitmix64_mix(seed ^ trial_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let bits = splitmix64_mix(h1 ^ dim_idx.wrapping_mul(0xD1B5_4A32_D192_ED03));

    (((bits >> 11) as f64) + 0.5) * INV_2_53
}

// --- Batch evaluation ---

fn evaluate_univariate_chunk(
    inputs: &McInputSet,
    plan: &SamplingPlan,
    chunk_start: usize,
    out_chunk: &mut [f64],
    model: &(impl Fn(&[f64]) -> f64 + Sync),
) -> Result<(), UncertaintyError> {
    let dim = inputs.dim();
    let mut sampler = plan.chunk_sampler(chunk_start);
    let mut u_buf = vec![0.0_f64; dim];
    let mut x_buf = vec![0.0_f64; dim];

    for slot in out_chunk.iter_mut() {
        sampler.next_unit_into(&mut u_buf)?;
        inputs.transform_unit_point(&u_buf, &mut x_buf)?;

        let y = model(&x_buf);

        if !y.is_finite() {
            return Err(UncertaintyError::NonFinite);
        }

        *slot = y;
    }

    Ok(())
}

pub(super) fn evaluate_univariate_batch(
    inputs: &McInputSet,
    plan: &SamplingPlan,
    trials: usize,
    execution: ExecutionMode,
    model: &(impl Fn(&[f64]) -> f64 + Sync),
) -> Result<Vec<f64>, UncertaintyError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(trials)
        .map_err(|_| UncertaintyError::CovarianceAllocation { dimension: trials })?;
    values.resize(trials, 0.0_f64);

    match execution {
        ExecutionMode::Sequential => {
            evaluate_univariate_chunk(inputs, plan, 0, &mut values, model)?;
        }
        ExecutionMode::Parallel => {
            let chunk_trials = (trials / 32).clamp(128, 4096);

            WorkScheduler::global().auto().try_for_each_chunk_mut(
                &mut values,
                chunk_trials,
                |chunk_idx, chunk, _| {
                    let chunk_start = chunk_idx * chunk_trials;

                    evaluate_univariate_chunk(inputs, plan, chunk_start, chunk, model)
                },
            )?;
        }
    }

    Ok(values)
}

fn evaluate_multivariate_chunk(
    inputs: &McInputSet,
    plan: &SamplingPlan,
    chunk_start_trial: usize,
    output_dim: usize,
    out_chunk: &mut [f64],
    model: &(impl Fn(&[f64], &mut [f64]) + Sync),
) -> Result<(), UncertaintyError> {
    let dim = inputs.dim();
    let mut sampler = plan.chunk_sampler(chunk_start_trial);
    let mut u_buf = vec![0.0_f64; dim];
    let mut x_buf = vec![0.0_f64; dim];

    for out_row in out_chunk.chunks_exact_mut(output_dim) {
        sampler.next_unit_into(&mut u_buf)?;
        inputs.transform_unit_point(&u_buf, &mut x_buf)?;

        model(&x_buf, out_row);

        if out_row.iter().any(|v| !v.is_finite()) {
            return Err(UncertaintyError::NonFinite);
        }
    }

    Ok(())
}

pub(super) fn evaluate_multivariate_batch(
    inputs: &McInputSet,
    plan: &SamplingPlan,
    trials: usize,
    output_dim: usize,
    execution: ExecutionMode,
    model: &(impl Fn(&[f64], &mut [f64]) + Sync),
) -> Result<Vec<f64>, UncertaintyError> {
    let total = trials
        .checked_mul(output_dim)
        .ok_or(UncertaintyError::CovarianceAllocation { dimension: trials })?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(total)
        .map_err(|_| UncertaintyError::CovarianceAllocation { dimension: trials })?;
    values.resize(total, 0.0_f64);

    match execution {
        ExecutionMode::Sequential => {
            evaluate_multivariate_chunk(inputs, plan, 0, output_dim, &mut values, model)?;
        }
        ExecutionMode::Parallel => {
            let chunk_trials = (trials / 32).clamp(128, 4096);
            let chunk_len = chunk_trials
                .checked_mul(output_dim)
                .ok_or(UncertaintyError::DimensionMismatch)?;

            WorkScheduler::global().auto().try_for_each_chunk_mut(
                &mut values,
                chunk_len,
                |chunk_idx, chunk, _| {
                    let chunk_start_trial = chunk_idx * chunk_trials;

                    evaluate_multivariate_chunk(
                        inputs,
                        plan,
                        chunk_start_trial,
                        output_dim,
                        chunk,
                        model,
                    )
                },
            )?;
        }
    }

    Ok(values)
}

pub(super) fn validate_confidence(confidence: f64) -> Result<(), UncertaintyError> {
    if !confidence.is_finite() || confidence <= 0.0 || confidence >= 1.0 {
        return Err(UncertaintyError::InvalidConfidence);
    }

    Ok(())
}
