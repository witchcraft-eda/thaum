//! GUM Supplement 1 (JCGM 101:2008) & Supplement 2 (JCGM 102:2011) Monte Carlo
//! uncertainty propagation.
//!
//! Propagates arbitrary univariate and correlated multivariate input probability
//! distributions through nonlinear measurement models using deterministic
//! Quasi-Monte Carlo (`Sobol`, `Halton`), stratified (`LatinHypercube`), or
//! counter-based pseudo-random (`PseudoRandom`) sampling.
//!
//! Parallel execution via [`cauldrun::WorkScheduler`] partitions trials into
//! deterministic index ranges so [`ExecutionMode::Parallel`] and
//! [`ExecutionMode::Sequential`] produce bit-for-bit identical results.

use std::fmt;

use broomstick_core::special::normal_inv_cdf as core_normal_inv_cdf;
use broomstick_stats::qmc::{Halton, MAX_HALTON_DIM, MAX_SOBOL_DIM, Sobol, lhs_into};
use broomstick_stats::{ContinuousDistribution, LogNormal, Normal, StudentT, Uniform};
use cauldrun::WorkScheduler;
use thaum::{Coordinate, RealScalar};

use crate::input::CovarianceInput;
use crate::psd::ValidatedCovariance;
use crate::quantiles::student_t_inv_cdf;
use crate::{UncertainValue, UncertaintyError};

/// Clamping margin keeping unit-cube coordinates strictly inside `(0, 1)` so
/// inverse-CDF transformations never return `±∞`.
const UNIT_EPS: f64 = 1.0e-15;

/// Default deterministic Owen scrambling seed for [`MonteCarloConfig::new`] and
/// [`AdaptiveConfig::new`].
const DEFAULT_SCRAMBLE_SEED: u64 = 0x5EED_CAFE;

/// Threshold above which Student-*t* quantiles delegate to the Cornish–Fisher path
/// in [`crate::quantiles::student_t_inv_cdf`].
const LARGE_DOF_THRESHOLD: f64 = 1.0e6;

/// Relative diagonal pivot threshold for inverting correlation-equilibrated output
/// covariance matrices in [`multivariate_monte_carlo`].
const CHOLESKY_REL_TOL: f64 = 1.0e-14;

/// Supported univariate input probability distributions in canonical SI units
/// (JCGM 101:2008 §6.4).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum McDistribution {
    /// Gaussian distribution `N(mean_si, std_dev_si²)` (`std_dev_si >= 0`).
    Normal {
        /// Distribution mean in canonical SI units.
        mean_si: f64,
        /// Non-negative standard deviation in canonical SI units (`0.0` is degenerate).
        std_dev_si: f64,
    },
    /// Rectangular (continuous uniform) distribution `R(lower_si, upper_si)` (`lower_si <= upper_si`).
    Rectangular {
        /// Lower bound in canonical SI units.
        lower_si: f64,
        /// Upper bound in canonical SI units.
        upper_si: f64,
    },
    /// Triangular distribution `Tri(lower_si, mode_si, upper_si)` (`lower_si <= mode_si <= upper_si`).
    Triangular {
        /// Lower bound in canonical SI units.
        lower_si: f64,
        /// Mode (peak) in canonical SI units.
        mode_si: f64,
        /// Upper bound in canonical SI units.
        upper_si: f64,
    },
    /// Symmetric trapezoidal distribution `Trap(lower_si, upper_si, beta)` (JCGM 101 §6.4.3).
    ///
    /// `beta ∈ [0, 1]` is the ratio of top plateau width to base width:
    /// `beta == 0` reduces to a symmetric triangular distribution and `beta == 1`
    /// reduces to a rectangular distribution.
    Trapezoidal {
        /// Lower support bound in canonical SI units.
        lower_si: f64,
        /// Upper support bound in canonical SI units.
        upper_si: f64,
        /// Ratio of top plateau width to base width (`0.0 <= beta <= 1.0`).
        beta: f64,
    },
    /// Location-scale Student-*t* distribution `t_dof(location_si, scale_si)` (JCGM 101 §6.4.9).
    StudentT {
        /// Location parameter in canonical SI units.
        location_si: f64,
        /// Non-negative scale parameter in canonical SI units (`0.0` is degenerate).
        scale_si: f64,
        /// Strictly positive degrees of freedom (`+∞` reduces to normal).
        dof: f64,
    },
    /// Log-normal distribution where `ln(X_si) ~ N(mu, sigma²)` (`sigma >= 0`).
    LogNormal {
        /// Log-scale location parameter `μ`.
        mu: f64,
        /// Non-negative log-scale standard deviation `σ` (`0.0` is degenerate at `exp(mu)`).
        sigma: f64,
    },
}

impl McDistribution {
    /// Validate distribution parameters.
    ///
    /// # Errors
    ///
    /// Returns [`UncertaintyError::NonFinite`] if any parameter is non-finite (except
    /// `dof = +∞` for [`McDistribution::StudentT`]),
    /// [`UncertaintyError::NegativeUncertainty`] if a spread/width parameter is negative,
    /// bounds are inverted, `mode_si` lies outside `[lower_si, upper_si]`, or `beta` lies
    /// outside `[0, 1]`, or [`UncertaintyError::InvalidDegreesOfFreedom`] if Student-*t*
    /// `dof` is `NaN` or `<= 0.0`.
    pub fn validate(&self) -> Result<(), UncertaintyError> {
        match *self {
            Self::Normal {
                mean_si,
                std_dev_si,
            } => {
                if !mean_si.is_finite() || !std_dev_si.is_finite() {
                    return Err(UncertaintyError::NonFinite);
                }

                if std_dev_si < 0.0 {
                    return Err(UncertaintyError::NegativeUncertainty);
                }
            }
            Self::Rectangular { lower_si, upper_si } => {
                if !lower_si.is_finite() || !upper_si.is_finite() {
                    return Err(UncertaintyError::NonFinite);
                }

                if lower_si > upper_si {
                    return Err(UncertaintyError::NegativeUncertainty);
                }
            }
            Self::Triangular {
                lower_si,
                mode_si,
                upper_si,
            } => {
                if !lower_si.is_finite() || !mode_si.is_finite() || !upper_si.is_finite() {
                    return Err(UncertaintyError::NonFinite);
                }

                if lower_si > mode_si || mode_si > upper_si {
                    return Err(UncertaintyError::NegativeUncertainty);
                }
            }
            Self::Trapezoidal {
                lower_si,
                upper_si,
                beta,
            } => {
                if !lower_si.is_finite() || !upper_si.is_finite() || !beta.is_finite() {
                    return Err(UncertaintyError::NonFinite);
                }

                if lower_si > upper_si || !(0.0..=1.0).contains(&beta) {
                    return Err(UncertaintyError::NegativeUncertainty);
                }
            }
            Self::StudentT {
                location_si,
                scale_si,
                dof,
            } => {
                if !location_si.is_finite() || !scale_si.is_finite() {
                    return Err(UncertaintyError::NonFinite);
                }

                if scale_si < 0.0 {
                    return Err(UncertaintyError::NegativeUncertainty);
                }

                if dof.is_nan() || dof <= 0.0 {
                    return Err(UncertaintyError::InvalidDegreesOfFreedom);
                }
            }
            Self::LogNormal { mu, sigma } => {
                if !mu.is_finite() || !sigma.is_finite() {
                    return Err(UncertaintyError::NonFinite);
                }

                if sigma < 0.0 {
                    return Err(UncertaintyError::NegativeUncertainty);
                }

                if !mu.exp().is_finite() {
                    return Err(UncertaintyError::NonFinite);
                }
            }
        }

        Ok(())
    }

    /// Evaluate the inverse cumulative distribution function `F⁻¹(p)` in canonical SI
    /// units for `p ∈ (0, 1)`.
    ///
    /// # Errors
    ///
    /// Returns [`UncertaintyError::InvalidConfidence`] if `p` is non-finite or outside
    /// `(0, 1)`, any parameter validation error from [`Self::validate`], or
    /// [`UncertaintyError::NonFinite`] if the evaluated quantile overflows `f64`.
    pub fn quantile_si(&self, p: f64) -> Result<f64, UncertaintyError> {
        if !p.is_finite() || p <= 0.0 || p >= 1.0 {
            return Err(UncertaintyError::InvalidConfidence);
        }

        self.validate()?;
        self.inverse_cdf_clamped(p)
    }

    /// Evaluate `F⁻¹(p)` assuming `self` is already validated and `p` is strictly inside `(0, 1)`.
    fn inverse_cdf_clamped(&self, p: f64) -> Result<f64, UncertaintyError> {
        let value = match *self {
            Self::Normal {
                mean_si,
                std_dev_si,
            } => {
                if std_dev_si == 0.0 {
                    mean_si
                } else {
                    Normal::new(mean_si, std_dev_si)
                        .map_err(|_| UncertaintyError::NonFinite)?
                        .quantile(p)
                        .map_err(|_| UncertaintyError::InvalidConfidence)?
                }
            }
            Self::Rectangular { lower_si, upper_si } => {
                if lower_si == upper_si {
                    lower_si
                } else {
                    Uniform::new(lower_si, upper_si)
                        .map_err(|_| UncertaintyError::NonFinite)?
                        .quantile(p)
                        .map_err(|_| UncertaintyError::InvalidConfidence)?
                }
            }
            Self::Triangular {
                lower_si,
                mode_si,
                upper_si,
            } => {
                let span = upper_si - lower_si;

                if span == 0.0 {
                    lower_si
                } else {
                    let fc = (mode_si - lower_si) / span;

                    if p < fc {
                        lower_si + (p * span * (mode_si - lower_si)).sqrt()
                    } else {
                        upper_si - ((1.0 - p) * span * (upper_si - mode_si)).sqrt()
                    }
                }
            }
            Self::Trapezoidal {
                lower_si,
                upper_si,
                beta,
            } => {
                let width = upper_si - lower_si;

                if width == 0.0 {
                    lower_si
                } else if beta == 1.0 {
                    lower_si + p * width
                } else {
                    let p1 = (1.0 - beta) / (2.0 * (1.0 + beta));
                    let one_minus_b2 = (1.0 - beta) * (1.0 + beta);

                    if p < p1 {
                        lower_si + width * (0.5 * p * one_minus_b2).sqrt()
                    } else if p <= 1.0 - p1 {
                        let center = lower_si.midpoint(upper_si);

                        center + 1.0_f64.midpoint(beta) * width * (p - 0.5)
                    } else {
                        upper_si - width * (0.5 * (1.0 - p) * one_minus_b2).sqrt()
                    }
                }
            }
            Self::StudentT {
                location_si,
                scale_si,
                dof,
            } => {
                if scale_si == 0.0 {
                    location_si
                } else if dof.is_infinite() || dof >= LARGE_DOF_THRESHOLD {
                    let t = student_t_inv_cdf(p, dof)?;

                    location_si + scale_si * t
                } else {
                    StudentT::new_location_scale(dof, location_si, scale_si)
                        .map_err(|_| UncertaintyError::InvalidDegreesOfFreedom)?
                        .quantile(p)
                        .map_err(|_| UncertaintyError::InvalidConfidence)?
                }
            }
            Self::LogNormal { mu, sigma } => {
                if sigma == 0.0 {
                    mu.exp()
                } else {
                    LogNormal::new(mu, sigma)
                        .map_err(|_| UncertaintyError::NonFinite)?
                        .quantile(p)
                        .map_err(|_| UncertaintyError::InvalidConfidence)?
                }
            }
        };

        value
            .is_finite()
            .then_some(value)
            .ok_or(UncertaintyError::NonFinite)
    }
}

#[derive(Clone, Debug)]
enum InputBlock {
    Independent {
        index: usize,
        dist: McDistribution,
    },
    CorrelatedNormal {
        start: usize,
        dim: usize,
        means_si: Vec<f64>,
        cholesky_l: Vec<f64>,
    },
}

/// Ordered collection of independent and correlated Monte Carlo input distributions
/// stored in canonical SI units.
#[derive(Clone, Debug, Default)]
pub struct McInputSet {
    labels: Vec<String>,
    blocks: Vec<InputBlock>,
}

impl McInputSet {
    /// Create an empty Monte Carlo input set.
    #[must_use]
    pub fn new() -> Self {
        Self {
            labels: Vec::new(),
            blocks: Vec::new(),
        }
    }

    /// Number of scalar input coordinates registered in this set.
    #[inline]
    #[must_use]
    pub fn dim(&self) -> usize {
        self.labels.len()
    }

    /// Returns `true` when no input distributions have been registered.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.labels.is_empty()
    }

    /// Human-readable input labels in registration order.
    #[inline]
    #[must_use]
    pub fn labels(&self) -> &[String] {
        &self.labels
    }

    /// Register an independent input directly from a pre-built [`McDistribution`].
    ///
    /// Returns the zero-based coordinate index of the registered input.
    ///
    /// # Errors
    ///
    /// Returns any parameter validation error reported by [`McDistribution::validate`].
    pub fn add_distribution(
        &mut self,
        label: impl Into<String>,
        distribution: McDistribution,
    ) -> Result<usize, UncertaintyError> {
        distribution.validate()?;

        let index = self.labels.len();
        self.labels.push(label.into());
        self.blocks.push(InputBlock::Independent {
            index,
            dist: distribution,
        });

        Ok(index)
    }

    /// Register an independent Gaussian input `N(mean, std_dev²)`.
    ///
    /// # Errors
    ///
    /// Returns [`UncertaintyError::NonFinite`] if `mean` or `std_dev` is non-finite, or
    /// [`UncertaintyError::NegativeUncertainty`] if `std_dev` is negative.
    pub fn add_normal<Q: UncertainValue>(
        &mut self,
        label: impl Into<String>,
        mean: Q,
        std_dev: Q::Difference,
    ) -> Result<usize, UncertaintyError> {
        let mean_si = mean.nominal_si_f64();
        let std_dev_si = std_dev.into_si().to_f64();

        self.add_distribution(
            label,
            McDistribution::Normal {
                mean_si,
                std_dev_si,
            },
        )
    }

    /// Register an independent symmetric rectangular input `[nominal - half_width, nominal + half_width]`.
    ///
    /// # Errors
    ///
    /// Returns [`UncertaintyError::NonFinite`] if `nominal`, `half_width`, or either bound
    /// is non-finite, or [`UncertaintyError::NegativeUncertainty`] if `half_width` is negative.
    pub fn add_rectangular<Q: UncertainValue>(
        &mut self,
        label: impl Into<String>,
        nominal: Q,
        half_width: Q::Difference,
    ) -> Result<usize, UncertaintyError> {
        let nom_si = nominal.nominal_si_f64();
        let hw_si = half_width.into_si().to_f64();

        if !nom_si.is_finite() || !hw_si.is_finite() {
            return Err(UncertaintyError::NonFinite);
        }

        if hw_si < 0.0 {
            return Err(UncertaintyError::NegativeUncertainty);
        }

        self.add_distribution(
            label,
            McDistribution::Rectangular {
                lower_si: nom_si - hw_si,
                upper_si: nom_si + hw_si,
            },
        )
    }

    /// Register an independent rectangular input with explicit `[lower, upper]` bounds.
    ///
    /// # Errors
    ///
    /// Returns [`UncertaintyError::NonFinite`] if either bound is non-finite, or
    /// [`UncertaintyError::NegativeUncertainty`] if `lower > upper`.
    pub fn add_rectangular_bounds<Q: UncertainValue>(
        &mut self,
        label: impl Into<String>,
        lower: Q,
        upper: Q,
    ) -> Result<usize, UncertaintyError> {
        self.add_distribution(
            label,
            McDistribution::Rectangular {
                lower_si: lower.nominal_si_f64(),
                upper_si: upper.nominal_si_f64(),
            },
        )
    }

    /// Register an independent symmetric triangular input centered at `nominal` with `half_width`.
    ///
    /// # Errors
    ///
    /// Returns [`UncertaintyError::NonFinite`] if `nominal`, `half_width`, or either bound
    /// is non-finite, or [`UncertaintyError::NegativeUncertainty`] if `half_width` is negative.
    pub fn add_triangular<Q: UncertainValue>(
        &mut self,
        label: impl Into<String>,
        nominal: Q,
        half_width: Q::Difference,
    ) -> Result<usize, UncertaintyError> {
        let mode_si = nominal.nominal_si_f64();
        let hw_si = half_width.into_si().to_f64();

        if !mode_si.is_finite() || !hw_si.is_finite() {
            return Err(UncertaintyError::NonFinite);
        }

        if hw_si < 0.0 {
            return Err(UncertaintyError::NegativeUncertainty);
        }

        self.add_distribution(
            label,
            McDistribution::Triangular {
                lower_si: mode_si - hw_si,
                mode_si,
                upper_si: mode_si + hw_si,
            },
        )
    }

    /// Register an independent asymmetric triangular input `Tri(lower, mode, upper)`.
    ///
    /// # Errors
    ///
    /// Returns [`UncertaintyError::NonFinite`] if any parameter is non-finite, or
    /// [`UncertaintyError::NegativeUncertainty`] unless `lower <= mode <= upper`.
    pub fn add_triangular_asymmetric<Q: UncertainValue>(
        &mut self,
        label: impl Into<String>,
        lower: Q,
        mode: Q,
        upper: Q,
    ) -> Result<usize, UncertaintyError> {
        self.add_distribution(
            label,
            McDistribution::Triangular {
                lower_si: lower.nominal_si_f64(),
                mode_si: mode.nominal_si_f64(),
                upper_si: upper.nominal_si_f64(),
            },
        )
    }

    /// Register an independent symmetric trapezoidal input centered at `nominal` with
    /// base half-width `half_width` and top-to-base width ratio `beta ∈ [0, 1]`
    /// (JCGM 101:2008 §6.4.3).
    ///
    /// # Errors
    ///
    /// Returns [`UncertaintyError::NonFinite`] if `nominal`, `half_width`, `beta`, or
    /// either endpoint is non-finite, or [`UncertaintyError::NegativeUncertainty`] if
    /// `half_width < 0` or `beta` lies outside `[0, 1]`.
    pub fn add_trapezoidal<Q: UncertainValue>(
        &mut self,
        label: impl Into<String>,
        nominal: Q,
        half_width: Q::Difference,
        beta: f64,
    ) -> Result<usize, UncertaintyError> {
        let nom_si = nominal.nominal_si_f64();
        let hw_si = half_width.into_si().to_f64();

        if !nom_si.is_finite() || !hw_si.is_finite() || !beta.is_finite() {
            return Err(UncertaintyError::NonFinite);
        }

        if hw_si < 0.0 || !(0.0..=1.0).contains(&beta) {
            return Err(UncertaintyError::NegativeUncertainty);
        }

        self.add_distribution(
            label,
            McDistribution::Trapezoidal {
                lower_si: nom_si - hw_si,
                upper_si: nom_si + hw_si,
                beta,
            },
        )
    }

    /// Register an independent location-scale Student-*t* input `t_dof(location, scale)`
    /// (JCGM 101:2008 §6.4.9).
    ///
    /// # Errors
    ///
    /// Returns [`UncertaintyError::NonFinite`] if `location` or `scale` is non-finite,
    /// [`UncertaintyError::NegativeUncertainty`] if `scale` is negative, or
    /// [`UncertaintyError::InvalidDegreesOfFreedom`] if `dof` is `NaN` or `<= 0.0`.
    pub fn add_student_t<Q: UncertainValue>(
        &mut self,
        label: impl Into<String>,
        location: Q,
        scale: Q::Difference,
        dof: f64,
    ) -> Result<usize, UncertaintyError> {
        self.add_distribution(
            label,
            McDistribution::StudentT {
                location_si: location.nominal_si_f64(),
                scale_si: scale.into_si().to_f64(),
                dof,
            },
        )
    }

    /// Register an independent log-normal input where `ln(X_si) ~ N(mu, sigma²)`.
    ///
    /// The type parameter `Q` documents the target physical quantity kind and verifies
    /// that the distribution median `exp(mu)` is finite in `Q`'s scalar precision.
    ///
    /// # Errors
    ///
    /// Returns [`UncertaintyError::NonFinite`] if `mu`, `sigma`, or the median `exp(mu)`
    /// (as `Q`) is non-finite, or [`UncertaintyError::NegativeUncertainty`] if `sigma < 0`.
    pub fn add_log_normal<Q: UncertainValue>(
        &mut self,
        label: impl Into<String>,
        mu: f64,
        sigma: f64,
    ) -> Result<usize, UncertaintyError> {
        if !mu.is_finite() || !sigma.is_finite() {
            return Err(UncertaintyError::NonFinite);
        }

        if sigma < 0.0 {
            return Err(UncertaintyError::NegativeUncertainty);
        }

        let median_si = mu.exp();

        if !median_si.is_finite()
            || !Q::from_nominal_si_f64(median_si)
                .nominal_si_f64()
                .is_finite()
        {
            return Err(UncertaintyError::NonFinite);
        }

        self.add_distribution(label, McDistribution::LogNormal { mu, sigma })
    }

    /// Register a correlated multivariate normal group `N(means_si, covariance_si)` in
    /// canonical SI units (JCGM 101 §6.4.8 / JCGM 102 §5.3).
    ///
    /// Validates `covariance_si` for symmetry and positive semidefiniteness (supporting
    /// rank-deficient / perfectly correlated PSD matrices) and stores its lower-triangular
    /// Cholesky factor `L` (`L Lᵀ = C`) so `d` independent standard normal draws map to
    /// `means_si + L z`.
    ///
    /// # Errors
    ///
    /// Returns [`UncertaintyError::DimensionMismatch`] if `labels`, `means_si`, and
    /// `covariance_si` dimensions do not match; [`UncertaintyError::NonFinite`] if any mean
    /// or covariance entry is non-finite; [`UncertaintyError::NegativeUncertainty`] if any
    /// diagonal variance is negative; [`UncertaintyError::AsymmetricCovariance`] if
    /// `covariance_si` is asymmetric; [`UncertaintyError::NotPositiveSemidefinite`] if
    /// `covariance_si` is not positive semidefinite; or
    /// [`UncertaintyError::CovarianceAllocation`] if factor storage cannot be allocated.
    pub fn add_correlated_normal<L, Labels, Cov>(
        &mut self,
        labels: Labels,
        means_si: &[f64],
        covariance_si: Cov,
    ) -> Result<Vec<usize>, UncertaintyError>
    where
        L: AsRef<str>,
        Labels: AsRef<[L]>,
        Cov: CovarianceInput,
    {
        let labels = labels.as_ref();
        let dim = labels.len();

        if means_si.len() != dim {
            return Err(UncertaintyError::DimensionMismatch);
        }

        if means_si.iter().any(|m| !m.is_finite()) {
            return Err(UncertaintyError::NonFinite);
        }

        let flat = covariance_si.extract_flat_si(dim)?;
        let validated = ValidatedCovariance::validate(dim, flat)?;

        if dim == 0 {
            return Ok(Vec::new());
        }

        let cholesky_l = cholesky_psd_lower(dim, &validated.matrix)?;
        let start = self.labels.len();
        let mut indices = Vec::with_capacity(dim);

        for (offset, label) in labels.iter().enumerate() {
            self.labels.push(label.as_ref().to_owned());
            indices.push(start + offset);
        }

        self.blocks.push(InputBlock::CorrelatedNormal {
            start,
            dim,
            means_si: means_si.to_vec(),
            cholesky_l,
        });

        Ok(indices)
    }

    /// Transform a point `u ∈ [0, 1]^dim` into physical canonical SI input coordinates `out_si`.
    ///
    /// Each coordinate of `u` is clamped strictly inside `[1e-15, 1 - 1e-15]` before
    /// applying inverse-CDF transformations so boundary draws never produce `±∞`.
    ///
    /// # Errors
    ///
    /// Returns [`UncertaintyError::DimensionMismatch`] if `u.len() != self.dim()` or
    /// `out_si.len() != self.dim()`, [`UncertaintyError::NonFinite`] if any coordinate of
    /// `u` or any transformed SI output is non-finite, or
    /// [`UncertaintyError::InvalidConfidence`] if any coordinate of `u` lies outside `[0, 1]`.
    pub fn transform_unit_point(
        &self,
        u: &[f64],
        out_si: &mut [f64],
    ) -> Result<(), UncertaintyError> {
        let total_dim = self.dim();

        if u.len() != total_dim || out_si.len() != total_dim {
            return Err(UncertaintyError::DimensionMismatch);
        }

        for block in &self.blocks {
            match block {
                InputBlock::Independent { index, dist } => {
                    let p = clamp_unit_coord(u[*index])?;
                    out_si[*index] = dist.inverse_cdf_clamped(p)?;
                }
                InputBlock::CorrelatedNormal {
                    start,
                    dim,
                    means_si,
                    cholesky_l,
                } => {
                    let start = *start;
                    let dim = *dim;

                    // Write independent standard normal draws z into out_si[start..start + dim],
                    // then apply lower-triangular L in reverse row order in-place (zero allocation).
                    for k in 0..dim {
                        let p = clamp_unit_coord(u[start + k])?;
                        let z = core_normal_inv_cdf(p);

                        if !z.is_finite() {
                            return Err(UncertaintyError::NonFinite);
                        }

                        out_si[start + k] = z;
                    }

                    for i in (0..dim).rev() {
                        let row_offset = i * dim;
                        let mut acc = means_si[i];

                        for j in 0..=i {
                            acc += cholesky_l[row_offset + j] * out_si[start + j];
                        }

                        if !acc.is_finite() {
                            return Err(UncertaintyError::NonFinite);
                        }

                        out_si[start + i] = acc;
                    }
                }
            }
        }

        Ok(())
    }
}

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

// --- Sampling infrastructure ---

enum SamplingPlan {
    Sobol { base: Sobol, start_index: u32 },
    Halton { base: Halton, offset: u64 },
    LatinHypercube { matrix: Vec<f64>, dim: usize },
    PseudoRandom { seed: u64, offset: u64 },
}

impl SamplingPlan {
    fn new(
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

#[inline]
fn clamp_unit_coord(u: f64) -> Result<f64, UncertaintyError> {
    if !u.is_finite() {
        return Err(UncertaintyError::NonFinite);
    }

    if !(0.0..=1.0).contains(&u) {
        return Err(UncertaintyError::InvalidConfidence);
    }

    Ok(u.clamp(UNIT_EPS, 1.0 - UNIT_EPS))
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

fn evaluate_univariate_batch(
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

fn evaluate_multivariate_batch(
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

// --- Statistical reductions & linear algebra helpers ---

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

/// Lower-triangular Cholesky factor `L` (`L Lᵀ = C`) for a pre-validated symmetric PSD matrix.
///
/// Zeroes vanishing or tiny negative pivots arising from rank-deficient PSD matrices.
fn cholesky_psd_lower(dim: usize, cov: &[f64]) -> Result<Vec<f64>, UncertaintyError> {
    let count = dim
        .checked_mul(dim)
        .ok_or(UncertaintyError::CovarianceAllocation { dimension: dim })?;
    let mut l = Vec::new();
    l.try_reserve_exact(count)
        .map_err(|_| UncertaintyError::CovarianceAllocation { dimension: dim })?;
    l.resize(count, 0.0_f64);

    for i in 0..dim {
        for j in 0..=i {
            let mut sum = cov[i * dim + j];

            for k in 0..j {
                sum -= l[i * dim + k] * l[j * dim + k];
            }

            if i == j {
                l[i * dim + j] = if sum > 0.0 { sum.sqrt() } else { 0.0 };
            } else {
                let diag = l[j * dim + j];
                l[i * dim + j] = if diag > 0.0 { sum / diag } else { 0.0 };
            }
        }
    }

    if l.iter().any(|v| !v.is_finite()) {
        return Err(UncertaintyError::NonFinite);
    }

    Ok(l)
}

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

fn validate_confidence(confidence: f64) -> Result<(), UncertaintyError> {
    if !confidence.is_finite() || confidence <= 0.0 || confidence >= 1.0 {
        return Err(UncertaintyError::InvalidConfidence);
    }

    Ok(())
}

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
