use broomstick_core::special::normal_inv_cdf as core_normal_inv_cdf;
use broomstick_stats::{ContinuousDistribution, LogNormal, Normal, StudentT, Uniform};
use thaum::{Coordinate, RealScalar};

use crate::input::CovarianceInput;
use crate::psd::ValidatedCovariance;
use crate::quantiles::student_t_inv_cdf;
use crate::{UncertainValue, UncertaintyError};

/// Clamping margin keeping unit-cube coordinates strictly inside `(0, 1)` so
/// inverse-CDF transformations never return `±∞`.
const UNIT_EPS: f64 = 1.0e-15;

/// Threshold above which Student-*t* quantiles delegate to the Cornish–Fisher path
/// in [`crate::quantiles::student_t_inv_cdf`].
const LARGE_DOF_THRESHOLD: f64 = 1.0e6;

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
