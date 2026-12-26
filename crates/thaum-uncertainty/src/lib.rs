#![deny(missing_docs)]
//! First-order correlated measurement and parameter uncertainty propagation.
//!
//! The first-order law in the *Guide to the Expression of Uncertainty in
//! Measurement* (GUM) gives the output covariance matrix as `C_out = J C_in Jᵀ`.
//! [`UncertaintyModel`] stores the symmetric positive-semidefinite input
//! covariance matrix `C_in` in canonical SI units. Each [`Uncertain<Q>`] tracks
//! its derivatives with respect to the sources, forming one row of the sparse
//! Jacobian `J`. The superscript `ᵀ` denotes the transpose.
//!
//! Statistical measurement uncertainty is deliberately distinct from certified
//! outward-rounded interval enclosures (`Enclosure<Q>`), ODE truncation-error
//! tolerances ([`thaum::Tolerance`], [`thaum::SpaceTolerance`]), and compensated
//! floating-point summation ([`thaum::Accumulator`]):
//! - Repeated references to the same uncertain source retain exact first-order
//!   correlation: `(x.clone() - x).standard_uncertainty(&model)` is identically
//!   zero, and `(x.clone() + x).standard_uncertainty(&model)` is `2 * sigma_x`.
//! - Affine thermodynamic temperature points ([`thaum::f64::Temperature`],
//!   [`thaum::f32::Temperature`]) carry linear [`TemperatureDifference`](thaum::f64::TemperatureDifference)
//!   uncertainties and reject invalid point-plus-point addition at compile time.
//! - Nominal quantity kinds remain distinct (`Energy` vs. `Torque`, `Frequency`
//!   vs. `Activity`).
//!
//! ```
//! use thaum_arrays::f64::*;
//! use thaum_uncertainty::{Uncertain, UncertaintyModel};
//!
//! let mut model = UncertaintyModel::new();
//! let r1 = model.independent("R1", 100.0 * ohm, 1.0 * ohm)?;
//! let r2 = model.independent("R2", 100.0 * ohm, 1.0 * ohm)?;
//! let v_in = model.independent("Vin", 10.0 * volt, 0.05 * volt)?;
//!
//! // R2 appears in both numerator and denominator; shared SourceId keeps exact sensitivity.
//! let v_out: Uncertain<Voltage> = &v_in * (&r2 / (&r1 + &r2));
//! assert!((v_out.nominal().in_unit(volt) - 5.0).abs() < 1e-12);
//!
//! // Identity cancellations preserve correlation identically.
//! assert_eq!((r1.clone() - &r1).standard_uncertainty(&model), 0.0 * ohm);
//! assert!(((r1.clone() + &r1).standard_uncertainty(&model) - 2.0 * ohm).in_unit(ohm).abs() < 1e-12);
//!
//! let budget = v_out.variance_budget(&model);
//! let sum_fractions: f64 = budget.entries().iter().map(|e| e.fraction).sum();
//! assert!((sum_fractions - 1.0).abs() < 1e-12);
//! # Ok::<(), thaum_uncertainty::UncertaintyError>(())
//! ```
//!
//! Affine temperature points cannot be added even when wrapped in [`Uncertain`]:
//! ```compile_fail
//! use thaum_arrays::f64::*;
//! use thaum_uncertainty::UncertaintyModel;
//! let mut model = UncertaintyModel::new();
//! let t1 = model.independent("T1", celsius.at(20.0), 0.1 * delta_kelvin).unwrap();
//! let t2 = model.independent("T2", celsius.at(30.0), 0.1 * delta_kelvin).unwrap();
//! let _ = t1 + t2;
//! ```
//!
//! Distinct physical quantity kinds cannot be added:
//! ```compile_fail
//! use thaum_arrays::f64::*;
//! use thaum_uncertainty::UncertaintyModel;
//! let mut model = UncertaintyModel::new();
//! let x = model.independent("x", 1.0 * meter, 0.01 * meter).unwrap();
//! let t = model.independent("t", 1.0 * second, 0.01 * second).unwrap();
//! let _ = x + t;
//! ```
#![forbid(unsafe_code)]

pub use self::monte_carlo::{
    AdaptiveConfig, AdaptiveMonteCarloReport, EllipsoidalRegion, ExecutionMode,
    HyperRectangularRegion, McDistribution, McInputSet, MonteCarloConfig, MonteCarloReport,
    MultivariateMcReport, SamplingStrategy, adaptive_monte_carlo, monte_carlo,
    multivariate_monte_carlo,
};
pub use ops::UncertainArg;
pub use quantiles::{coverage_factor, normal_inv_cdf, student_t_inv_cdf};
pub use second_order::SecondOrderResult;

#[cfg(feature = "d-si")]
pub mod dsi;
mod input;
pub mod monte_carlo;
mod ops;
mod propagation;
mod psd;
pub mod quantiles;
mod second_order;
mod sensitivities;
mod signals;

use std::any::TypeId;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

use psd::ValidatedCovariance;
use sensitivities::Sensitivities;
use thaum::{ConstantMetadata, Coordinate, Matrix, RealScalar};
use thaum_arrays::{DynamicMatrix, MatrixView};

// A normal power of two whose reciprocal is also normal. This permits
// division by tiny or huge values without forming a rounded 1/x or x².
fn binary_scale(x: f64) -> f64 {
    let exponent = (x.abs().to_bits() >> 52).clamp(1, 2045);
    f64::from_bits(exponent << 52)
}

fn reciprocal_factors(x: f64) -> [f64; 2] {
    let scale = binary_scale(x);
    [scale.recip(), scale / x]
}

/// Compute `(a * b) / scale` where `scale` is a power of two, dividing whichever
/// operand avoids intermediate overflow (for `scale >= 1`) or underflow (`scale < 1`).
#[inline]
pub(crate) fn scaled_product(a: f64, b: f64, scale: f64) -> f64 {
    if (scale >= 1.0) == (a.abs() >= b.abs()) {
        (a / scale) * b
    } else {
        a * (b / scale)
    }
}

// Registrations, rather than models, have identities. Clones keep their
// existing sources and can append new ones independently at the same index.
fn next_registration() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.try_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_add(1))
        .expect("uncertainty registration ID space exhausted")
}

/// Opaque identifier of a registered uncertainty source inside an [`UncertaintyModel`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SourceId {
    pub(crate) index: usize,
    pub(crate) registration: u64,
}

impl SourceId {
    /// Zero-based index of this source within its owning [`UncertaintyModel`].
    #[inline]
    pub const fn index(self) -> usize {
        self.index
    }
}

/// Validation or registration errors when constructing uncertainty sources.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum UncertaintyError {
    /// A nominal value, sensitivity, standard uncertainty, or covariance entry was NaN or infinite.
    #[error("nominal values, sensitivities, uncertainties and covariances must be finite")]
    NonFinite,
    /// A standard uncertainty, variance, half-width, or coverage factor was negative.
    #[error("standard uncertainties and variances must be non-negative")]
    NegativeUncertainty,
    /// Labels, nominals, samples, or covariance matrix dimensions were mismatched or insufficient.
    #[error("labels, nominals and square covariance matrix dimensions must match")]
    DimensionMismatch,
    /// Storage for the square covariance matrix could not be allocated.
    #[error("unable to allocate storage for a {dimension} × {dimension} covariance matrix")]
    CovarianceAllocation {
        /// Row and column count of the covariance matrix that failed to allocate.
        dimension: usize,
    },
    /// A covariance matrix was not symmetric within tolerance.
    #[error("covariance matrix must be symmetric")]
    AsymmetricCovariance,
    /// A covariance matrix failed positive-semidefiniteness validation or a correlation was outside `[-1, 1]`.
    #[error("covariance matrix must be symmetric positive semidefinite")]
    NotPositiveSemidefinite,
    /// A referenced [`SourceId`] does not belong to the queried [`UncertaintyModel`].
    #[error("uncertainty source does not belong to this model")]
    UnknownSource,
    /// A source or [`ConstantMetadata`] does not match the requested quantity kind or precision.
    #[error("uncertainty source or constant metadata has a different quantity kind or precision")]
    KindMismatch,
    /// An untyped source registered via [`UncertaintyModel::correlated_sources`] requires [`UncertaintyModel::bind_source_si`].
    #[error("untyped covariance data requires an explicit SI binding")]
    UntypedSource,
    /// Degrees of freedom must be strictly positive (finite or `+∞`).
    #[error("degrees of freedom must be strictly positive (finite or infinite)")]
    InvalidDegreesOfFreedom,
    /// A confidence level or probability was outside the open interval `(0, 1)`.
    #[error("confidence level and probability must lie strictly in (0, 1)")]
    InvalidConfidence,
    /// Second-order curvature propagation produced a non-finite value, gradient, Hessian, or variance.
    #[error(
        "second-order curvature evaluation produced a non-finite value, gradient, Hessian, or variance"
    )]
    NonFiniteCurvature,
}

pub use thaum::{LocalValue, UncertainValue};

/// Quantities supporting typed reciprocal propagation [`Uncertain::recip`].
pub trait UncertainRecip: UncertainValue {
    /// Registered reciprocal quantity kind (`1 / Self`).
    type Output: UncertainValue<Scalar = Self::Scalar>;

    #[doc(hidden)]
    fn recip_nominal(self) -> Self::Output;
}

/// Quantities supporting typed square-root propagation [`Uncertain::sqrt`].
pub trait UncertainSqrt: UncertainValue {
    /// Registered square-root quantity kind (`sqrt(Self)`).
    type Output: UncertainValue<Scalar = Self::Scalar>;

    #[doc(hidden)]
    fn sqrt_nominal(self) -> Self::Output;
}

/// Bridge pairing a versioned physical constant from [`thaum::f64::constants`] or
/// [`thaum::f32::constants`] with its [`ConstantMetadata`] provenance and standard uncertainty.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhysicalConstant<Q> {
    /// Human-readable label registered for this physical constant.
    pub label: &'static str,
    /// Typed nominal value of the physical constant.
    pub value: Q,
    /// Provenance and canonical SI standard uncertainty metadata.
    pub metadata: ConstantMetadata,
}

impl<Q> PhysicalConstant<Q> {
    /// Pair a typed constant value with its matching `info::*` [`ConstantMetadata`].
    #[inline]
    pub const fn new(label: &'static str, value: Q, metadata: ConstantMetadata) -> Self {
        Self {
            label,
            value,
            metadata,
        }
    }
}

impl<Q: UncertainValue + 'static> PhysicalConstant<Q> {
    /// Extract the constant's standard uncertainty as a typed `Q::Difference`.
    #[inline]
    pub fn standard_uncertainty(&self) -> Option<Q::Difference> {
        self.metadata.standard_uncertainty::<Q>()
    }
}

pub use input::CovarianceInput;

#[derive(Clone, Copy, Debug)]
enum SourceBlockRef {
    Independent,
    Group { group_index: usize, offset: usize },
}

fn validate_dof(dof: Option<f64>) -> Result<f64, UncertaintyError> {
    match dof {
        None => Ok(f64::INFINITY),
        Some(v) if v > 0.0 => Ok(v),
        Some(_) => Err(UncertaintyError::InvalidDegreesOfFreedom),
    }
}

#[derive(Clone, Debug)]
struct SourceRecord {
    quantity: Option<TypeId>,
    registration: u64,
    label: String,
    std_uncertainty_si: f64,
    dof: f64,
    block: SourceBlockRef,
}

#[derive(Clone, Debug)]
struct CorrelatedGroupRecord {
    start_source: usize,
    cov: ValidatedCovariance,
}

/// Registry of independent and correlated measurement or parameter uncertainty sources.
///
/// Allocates unique [`SourceId`] handles and stores the input covariance matrix
/// `C_in` in canonical SI units for first-order GUM propagation.
#[derive(Clone, Debug)]
pub struct UncertaintyModel {
    sources: Vec<SourceRecord>,
    groups: Vec<CorrelatedGroupRecord>,
}

impl Default for UncertaintyModel {
    fn default() -> Self {
        Self::new()
    }
}

/// Read-only view of one output's SI sensitivities, forming a row of `J` in
/// [`UncertaintyModel::propagate_covariance_si`].
pub trait UncertainOutput {
    /// Sorted `(SourceId, ∂output_si / ∂source_si)` entries.
    fn sensitivities_si(&self) -> &[(SourceId, f64)];
}

impl<Q: UncertainValue> UncertainOutput for Uncertain<Q> {
    #[inline]
    fn sensitivities_si(&self) -> &[(SourceId, f64)] {
        self.sensitivities.as_slice()
    }
}

impl UncertaintyModel {
    /// Create an empty uncertainty model. Clones share only previously registered source IDs.
    pub fn new() -> Self {
        Self {
            sources: Vec::new(),
            groups: Vec::new(),
        }
    }

    /// Number of registered scalar uncertainty sources in this model.
    #[inline]
    pub fn num_sources(&self) -> usize {
        self.sources.len()
    }

    fn source(&self, id: SourceId) -> Option<&SourceRecord> {
        self.sources
            .get(id.index)
            .filter(|s| s.registration == id.registration)
    }

    fn source_mut(&mut self, id: SourceId) -> Option<&mut SourceRecord> {
        self.sources
            .get_mut(id.index)
            .filter(|s| s.registration == id.registration)
    }

    /// Human-readable label of `source`, if it belongs to this model.
    pub fn source_label(&self, source: SourceId) -> Option<&str> {
        self.source(source).map(|s| s.label.as_str())
    }

    /// Marginal standard uncertainty of `source` in canonical SI units, if it belongs to this model.
    pub fn source_standard_uncertainty_si(&self, source: SourceId) -> Option<f64> {
        self.source(source).map(|s| s.std_uncertainty_si)
    }

    /// Registered degrees of freedom `ν` of `source` (`f64::INFINITY` for infinite
    /// degrees of freedom), or `None` if `source` does not belong to this model.
    pub fn source_dof(&self, source: SourceId) -> Option<f64> {
        self.source(source).map(|s| s.dof)
    }

    /// Update the degrees of freedom `ν` stored for `source` (`None` sets `+∞`).
    ///
    /// # Errors
    ///
    /// Returns [`UncertaintyError::InvalidDegreesOfFreedom`] if `dof` is `Some(v)` with
    /// `v <= 0.0` or `v.is_nan()`, or [`UncertaintyError::UnknownSource`] if `source` does
    /// not belong to this model.
    pub fn set_source_dof(
        &mut self,
        source: SourceId,
        dof: Option<f64>,
    ) -> Result<(), UncertaintyError> {
        let validated_dof = validate_dof(dof)?;
        let record = self
            .source_mut(source)
            .ok_or(UncertaintyError::UnknownSource)?;

        record.dof = validated_dof;

        Ok(())
    }

    /// Covariance `C_in[a, b]` between two registered sources in canonical SI units.
    /// Returns `None` if either source does not belong to this model.
    pub fn source_covariance_si(&self, a: SourceId, b: SourceId) -> Option<f64> {
        let rec_a = self.source(a)?;
        let rec_b = self.source(b)?;
        Some(match (rec_a.block, rec_b.block) {
            (SourceBlockRef::Independent, SourceBlockRef::Independent) => {
                if a.index == b.index {
                    rec_a.std_uncertainty_si * rec_a.std_uncertainty_si
                } else {
                    0.0
                }
            }
            (
                SourceBlockRef::Group {
                    group_index: ga,
                    offset: oa,
                },
                SourceBlockRef::Group {
                    group_index: gb,
                    offset: ob,
                },
            ) if ga == gb => {
                let cov = &self.groups[ga].cov;
                cov.matrix[oa * cov.dim + ob]
            }
            _ => 0.0,
        })
    }

    /// Register an independent uncertain quantity with nominal value `nominal`,
    /// non-negative standard uncertainty `std_uncertainty`, and infinite degrees of freedom.
    ///
    /// # Errors
    ///
    /// Returns [`UncertaintyError::NonFinite`] if `nominal` or `std_uncertainty` is not
    /// finite, or [`UncertaintyError::NegativeUncertainty`] if `std_uncertainty` is negative.
    pub fn independent<Q: UncertainValue + 'static>(
        &mut self,
        label: impl Into<String>,
        nominal: Q,
        std_uncertainty: Q::Difference,
    ) -> Result<Uncertain<Q>, UncertaintyError> {
        self.independent_with_dof(label, nominal, std_uncertainty, None)
    }

    /// Register an independent uncertain quantity with nominal value `nominal`,
    /// non-negative standard uncertainty `std_uncertainty`, and explicit degrees of freedom
    /// `dof` (`None` or `Some(f64::INFINITY)` for infinite degrees of freedom).
    ///
    /// # Errors
    ///
    /// Returns [`UncertaintyError::NonFinite`] if `nominal` or `std_uncertainty` is not
    /// finite, [`UncertaintyError::NegativeUncertainty`] if `std_uncertainty` is negative,
    /// or [`UncertaintyError::InvalidDegreesOfFreedom`] if `dof` is `Some(v)` with
    /// `v <= 0.0` or `v.is_nan()`.
    pub fn independent_with_dof<Q: UncertainValue + 'static>(
        &mut self,
        label: impl Into<String>,
        nominal: Q,
        std_uncertainty: Q::Difference,
        dof: Option<f64>,
    ) -> Result<Uncertain<Q>, UncertaintyError> {
        let nom_si = nominal.nominal_si_f64();
        let std_si = std_uncertainty.into_si().to_f64();

        if !nom_si.is_finite() || !std_si.is_finite() {
            return Err(UncertaintyError::NonFinite);
        }

        if std_si < 0.0 {
            return Err(UncertaintyError::NegativeUncertainty);
        }

        let validated_dof = validate_dof(dof)?;

        let id = SourceId {
            registration: next_registration(),
            index: self.sources.len(),
        };

        self.sources.push(SourceRecord {
            quantity: Some(TypeId::of::<Q>()),
            registration: id.registration,
            label: label.into(),
            std_uncertainty_si: std_si,
            dof: validated_dof,
            block: SourceBlockRef::Independent,
        });

        Ok(Uncertain {
            nominal,
            sensitivities: Sensitivities::single(id, 1.0),
        })
    }

    /// Register a correlated group of homogeneous physical quantities with `n × n`
    /// canonical SI covariance matrix `covariance_si`.
    ///
    /// Validates finite nominals and covariances, symmetry, non-negative diagonal
    /// variances, and positive semidefiniteness after power-of-two equilibration.
    ///
    /// # Errors
    ///
    /// Returns [`UncertaintyError::DimensionMismatch`] if `labels`, `nominals`, and
    /// `covariance_si` dimensions do not match; [`UncertaintyError::NonFinite`] if any
    /// nominal or covariance entry is not finite; [`UncertaintyError::NegativeUncertainty`]
    /// if any diagonal variance is negative; [`UncertaintyError::AsymmetricCovariance`] if
    /// `covariance_si` is not symmetric within tolerance;
    /// [`UncertaintyError::NotPositiveSemidefinite`] if `covariance_si` is not positive
    /// semidefinite; or [`UncertaintyError::CovarianceAllocation`] if covariance storage
    /// cannot be allocated.
    pub fn correlated_group<Q, L, Labels, Nominals, Cov>(
        &mut self,
        labels: Labels,
        nominals: Nominals,
        covariance_si: Cov,
    ) -> Result<Vec<Uncertain<Q>>, UncertaintyError>
    where
        Q: UncertainValue + 'static,
        L: AsRef<str>,
        Labels: AsRef<[L]>,
        Nominals: AsRef<[Q]>,
        Cov: CovarianceInput,
    {
        let labels = labels.as_ref();
        let nominals = nominals.as_ref();
        if labels.len() != nominals.len() {
            return Err(UncertaintyError::DimensionMismatch);
        }
        if nominals.iter().any(|q| !q.nominal_si_f64().is_finite()) {
            return Err(UncertaintyError::NonFinite);
        }
        let ids = self.correlated_sources(labels, covariance_si)?;
        for id in &ids {
            self.sources[id.index].quantity = Some(TypeId::of::<Q>());
        }
        Ok(nominals
            .iter()
            .copied()
            .zip(ids)
            .map(|(nominal, id)| Uncertain {
                nominal,
                sensitivities: Sensitivities::single(id, 1.0),
            })
            .collect())
    }

    /// Register a correlated group of `n` canonical SI sources (allowing heterogeneous
    /// quantity kinds to be bound via [`Self::bind_source_si`]).
    ///
    /// # Errors
    ///
    /// Returns [`UncertaintyError::DimensionMismatch`] if `covariance_si` is not `n × n` for
    /// `n = labels.len()`, [`UncertaintyError::NonFinite`] if any entry is not finite,
    /// [`UncertaintyError::NegativeUncertainty`] if any diagonal variance is negative,
    /// [`UncertaintyError::AsymmetricCovariance`] if `covariance_si` is not symmetric within
    /// tolerance, [`UncertaintyError::NotPositiveSemidefinite`] if `covariance_si` is not
    /// positive semidefinite, or [`UncertaintyError::CovarianceAllocation`] if storage cannot
    /// be allocated.
    pub fn correlated_sources<L, Labels, Cov>(
        &mut self,
        labels: Labels,
        covariance_si: Cov,
    ) -> Result<Vec<SourceId>, UncertaintyError>
    where
        L: AsRef<str>,
        Labels: AsRef<[L]>,
        Cov: CovarianceInput,
    {
        let labels = labels.as_ref();
        let dim = labels.len();
        let flat = covariance_si.extract_flat_si(dim)?;
        let validated = ValidatedCovariance::validate(dim, flat)?;
        Ok(self.register_group(labels, validated))
    }

    fn register_group<L: AsRef<str>>(
        &mut self,
        labels: &[L],
        validated: ValidatedCovariance,
    ) -> Vec<SourceId> {
        let dim = labels.len();
        if dim == 0 {
            return Vec::new();
        }

        let registration = next_registration();
        let start_source = self.sources.len();
        let group_index = self.groups.len();
        let mut ids = Vec::with_capacity(dim);
        for (offset, label) in labels.iter().enumerate() {
            let id = SourceId {
                registration,
                index: start_source + offset,
            };
            self.sources.push(SourceRecord {
                quantity: None,
                registration,
                label: label.as_ref().to_owned(),
                std_uncertainty_si: validated.std_devs[offset],
                dof: f64::INFINITY,
                block: SourceBlockRef::Group {
                    group_index,
                    offset,
                },
            });
            ids.push(id);
        }
        self.groups.push(CorrelatedGroupRecord {
            start_source,
            cov: validated,
        });
        ids
    }

    /// Bind a typed nominal value `nominal` to a previously registered [`SourceId`],
    /// enabling correlated groups across heterogeneous physical quantity kinds.
    ///
    /// # Errors
    ///
    /// Returns [`UncertaintyError::UnknownSource`] if `source` does not belong to this model,
    /// [`UncertaintyError::UntypedSource`] if `source` was registered without a quantity type
    /// (use [`Self::bind_source_si`]), [`UncertaintyError::KindMismatch`] if `source` has a
    /// different quantity type than `Q`, or [`UncertaintyError::NonFinite`] if `nominal` is
    /// not finite.
    pub fn bind_source<Q: UncertainValue + 'static>(
        &self,
        nominal: Q,
        source: SourceId,
    ) -> Result<Uncertain<Q>, UncertaintyError> {
        let record = self.source(source).ok_or(UncertaintyError::UnknownSource)?;
        let quantity = record.quantity.ok_or(UncertaintyError::UntypedSource)?;
        if quantity != TypeId::of::<Q>() {
            return Err(UncertaintyError::KindMismatch);
        }
        self.bind_source_si(nominal, source)
    }

    /// Interpret a source as an SI coordinate with unit sensitivity.
    /// The caller supplies the physical meaning and any subsequent conversion.
    ///
    /// # Errors
    ///
    /// Returns [`UncertaintyError::NonFinite`] if `nominal` is not finite, or
    /// [`UncertaintyError::UnknownSource`] if `source` does not belong to this model.
    pub fn bind_source_si<Q: UncertainValue>(
        &self,
        nominal: Q,
        source: SourceId,
    ) -> Result<Uncertain<Q>, UncertaintyError> {
        if !nominal.nominal_si_f64().is_finite() {
            return Err(UncertaintyError::NonFinite);
        }
        if self.source(source).is_none() {
            return Err(UncertaintyError::UnknownSource);
        }
        Ok(Uncertain {
            nominal,
            sensitivities: Sensitivities::single(source, 1.0),
        })
    }

    /// Register two correlated physical quantities (which may have distinct quantity kinds)
    /// from their standard uncertainties and dimensionless Pearson correlation `rho` in `[-1, 1]`.
    ///
    /// # Errors
    ///
    /// Returns [`UncertaintyError::NonFinite`] if either nominal, standard uncertainty,
    /// `correlation`, or the resulting covariance matrix is not finite;
    /// [`UncertaintyError::NegativeUncertainty`] if `std_a` or `std_b` is negative;
    /// [`UncertaintyError::NotPositiveSemidefinite`] if `correlation` is outside `[-1, 1]`
    /// or factorization fails; or [`UncertaintyError::CovarianceAllocation`] if internal
    /// factor storage cannot be allocated.
    #[allow(clippy::too_many_arguments)]
    pub fn correlated_pair<A: UncertainValue + 'static, B: UncertainValue + 'static>(
        &mut self,
        label_a: impl AsRef<str>,
        nominal_a: A,
        std_a: A::Difference,
        label_b: impl AsRef<str>,
        nominal_b: B,
        std_b: B::Difference,
        correlation: f64,
    ) -> Result<(Uncertain<A>, Uncertain<B>), UncertaintyError> {
        if !nominal_a.nominal_si_f64().is_finite()
            || !nominal_b.nominal_si_f64().is_finite()
            || !correlation.is_finite()
        {
            return Err(UncertaintyError::NonFinite);
        }
        let sa = std_a.into_si().to_f64();
        let sb = std_b.into_si().to_f64();
        if !sa.is_finite() || !sb.is_finite() {
            return Err(UncertaintyError::NonFinite);
        }
        if sa < 0.0 || sb < 0.0 {
            return Err(UncertaintyError::NegativeUncertainty);
        }
        if !(-1.0..=1.0).contains(&correlation) {
            return Err(UncertaintyError::NotPositiveSemidefinite);
        }
        let validated = ValidatedCovariance::from_pair(sa, sb, correlation)?;
        let ids = self.register_group(&[label_a.as_ref(), label_b.as_ref()], validated);
        self.sources[ids[0].index].quantity = Some(TypeId::of::<A>());
        self.sources[ids[1].index].quantity = Some(TypeId::of::<B>());
        Ok((
            Uncertain {
                nominal: nominal_a,
                sensitivities: Sensitivities::single(ids[0], 1.0),
            },
            Uncertain {
                nominal: nominal_b,
                sensitivities: Sensitivities::single(ids[1], 1.0),
            },
        ))
    }

    /// Register a [`PhysicalConstant`] using its canonical SI standard uncertainty from
    /// [`ConstantMetadata`].
    ///
    /// # Errors
    ///
    /// Returns [`UncertaintyError::KindMismatch`] if `constant.metadata` does not describe `Q`,
    /// [`UncertaintyError::NonFinite`] if the value or standard uncertainty is not finite, or
    /// [`UncertaintyError::NegativeUncertainty`] if the standard uncertainty is negative.
    pub fn physical_constant<Q: UncertainValue + 'static>(
        &mut self,
        constant: PhysicalConstant<Q>,
    ) -> Result<Uncertain<Q>, UncertaintyError> {
        self.constant_from_metadata(constant.label, constant.value, constant.metadata)
    }

    /// Register a physical constant directly from its value and [`ConstantMetadata`].
    ///
    /// # Errors
    ///
    /// Returns [`UncertaintyError::KindMismatch`] if `metadata` does not describe `Q`,
    /// [`UncertaintyError::NonFinite`] if `value` or `metadata.standard_uncertainty_si` is
    /// not finite, or [`UncertaintyError::NegativeUncertainty`] if the standard uncertainty
    /// is negative.
    pub fn constant_from_metadata<Q: UncertainValue + 'static>(
        &mut self,
        label: impl Into<String>,
        value: Q,
        metadata: ConstantMetadata,
    ) -> Result<Uncertain<Q>, UncertaintyError> {
        let nom_si = value.nominal_si_f64();
        if !metadata.describes::<Q>() {
            return Err(UncertaintyError::KindMismatch);
        }
        let std_si = metadata.standard_uncertainty_si;
        if !nom_si.is_finite() || !std_si.is_finite() {
            return Err(UncertaintyError::NonFinite);
        }
        if std_si < 0.0 {
            return Err(UncertaintyError::NegativeUncertainty);
        }
        let id = SourceId {
            registration: next_registration(),
            index: self.sources.len(),
        };
        self.sources.push(SourceRecord {
            quantity: Some(TypeId::of::<Q>()),
            registration: id.registration,
            label: label.into(),
            std_uncertainty_si: std_si,
            dof: f64::INFINITY,
            block: SourceBlockRef::Independent,
        });
        Ok(Uncertain {
            nominal: value,
            sensitivities: Sensitivities::single(id, 1.0),
        })
    }

    /// Register a GUM Type A uncertain quantity from repeated observations `samples`.
    ///
    /// Uses Welford's algorithm to compute the sample mean and standard uncertainty of
    /// the mean `s / sqrt(n)`, returning `(uncertain_mean, degrees_of_freedom)` where
    /// `degrees_of_freedom = (n - 1) as f64`. Requires at least 2 finite samples.
    ///
    /// # Errors
    ///
    /// Returns [`UncertaintyError::DimensionMismatch`] if `samples` has fewer than 2 entries,
    /// or [`UncertaintyError::NonFinite`] if any sample, the computed mean, or the standard
    /// uncertainty of the mean is not finite.
    pub fn type_a_mean<Q: UncertainValue + 'static>(
        &mut self,
        label: impl Into<String>,
        samples: &[Q],
    ) -> Result<(Uncertain<Q>, f64), UncertaintyError> {
        let n = samples.len();
        if n < 2 {
            return Err(UncertaintyError::DimensionMismatch);
        }
        let mut mean = 0.0_f64;
        let mut m2 = 0.0_f64;
        for (i, sample) in samples.iter().enumerate() {
            let x = sample.nominal_si_f64();
            if !x.is_finite() {
                return Err(UncertaintyError::NonFinite);
            }
            let delta = x - mean;
            mean += delta / ((i + 1) as f64);
            let delta2 = x - mean;
            m2 += delta * delta2;
        }
        let dof = (n - 1) as f64;
        let u_mean_si = (m2 / (dof * (n as f64))).sqrt();
        if !mean.is_finite() || !u_mean_si.is_finite() {
            return Err(UncertaintyError::NonFinite);
        }
        let nominal = Q::from_nominal_si_f64(mean);
        let std_unc = Q::Difference::from_si(<Q::Scalar as RealScalar>::from_f64(u_mean_si));
        let uncertain = self.independent_with_dof(label, nominal, std_unc, Some(dof))?;
        Ok((uncertain, dof))
    }

    /// Register a GUM Type B independent source with symmetric rectangular (uniform)
    /// half-width `half_width` (`u = half_width / sqrt(3)`).
    ///
    /// # Errors
    ///
    /// Returns [`UncertaintyError::NonFinite`] if `nominal` or `half_width` is not finite, or
    /// [`UncertaintyError::NegativeUncertainty`] if `half_width` is negative.
    pub fn type_b_rectangular<Q: UncertainValue + 'static>(
        &mut self,
        label: impl Into<String>,
        nominal: Q,
        half_width: Q::Difference,
    ) -> Result<Uncertain<Q>, UncertaintyError> {
        let hw_si = half_width.into_si().to_f64();
        if !hw_si.is_finite() {
            return Err(UncertaintyError::NonFinite);
        }
        if hw_si < 0.0 {
            return Err(UncertaintyError::NegativeUncertainty);
        }
        let std_unc =
            Q::Difference::from_si(<Q::Scalar as RealScalar>::from_f64(hw_si / 3.0_f64.sqrt()));
        self.independent(label, nominal, std_unc)
    }

    /// Register a GUM Type B independent source with symmetric triangular half-width
    /// `half_width` (`u = half_width / sqrt(6)`).
    ///
    /// # Errors
    ///
    /// Returns [`UncertaintyError::NonFinite`] if `nominal` or `half_width` is not finite, or
    /// [`UncertaintyError::NegativeUncertainty`] if `half_width` is negative.
    pub fn type_b_triangular<Q: UncertainValue + 'static>(
        &mut self,
        label: impl Into<String>,
        nominal: Q,
        half_width: Q::Difference,
    ) -> Result<Uncertain<Q>, UncertaintyError> {
        let hw_si = half_width.into_si().to_f64();
        if !hw_si.is_finite() {
            return Err(UncertaintyError::NonFinite);
        }
        if hw_si < 0.0 {
            return Err(UncertaintyError::NegativeUncertainty);
        }
        let std_unc =
            Q::Difference::from_si(<Q::Scalar as RealScalar>::from_f64(hw_si / 6.0_f64.sqrt()));
        self.independent(label, nominal, std_unc)
    }

    /// Compute the `m × m` covariance matrix `C_out = J C_in Jᵀ` in canonical
    /// SI units for `m` outputs of the same quantity type.
    pub fn covariance_matrix_si<Q: UncertainValue>(
        &self,
        outputs: &[Uncertain<Q>],
    ) -> DynamicMatrix<f64> {
        let m = outputs.len();
        let mut flat = vec![0.0_f64; m * m];
        for r in 0..m {
            flat[r * m + r] = outputs[r].variance_si(self);
            for c in (r + 1)..m {
                let cov = outputs[r].covariance_si(self, &outputs[c]);
                flat[r * m + c] = cov;
                flat[c * m + r] = cov;
            }
        }
        DynamicMatrix::from_row_major_vec(m, m, flat).expect("square output covariance shape")
    }

    /// Compute the `m × m` covariance matrix `C_out = J C_in Jᵀ` in canonical
    /// SI units for `m` outputs that may have different quantity types.
    pub fn propagate_covariance_si(&self, outputs: &[&dyn UncertainOutput]) -> DynamicMatrix<f64> {
        let m = outputs.len();
        let mut flat = vec![0.0_f64; m * m];
        for r in 0..m {
            let s = self.eval_std_si(outputs[r].sensitivities_si());
            flat[r * m + r] = s * s;
            for c in (r + 1)..m {
                let cov =
                    self.eval_cov_si(outputs[r].sensitivities_si(), outputs[c].sensitivities_si());
                flat[r * m + c] = cov;
                flat[c * m + r] = cov;
            }
        }
        DynamicMatrix::from_row_major_vec(m, m, flat).expect("square output covariance shape")
    }
}

/// Per-source fractional variance attribution of an [`Uncertain<Q>`] quantity.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VarianceContribution {
    /// Identifier of the contributing input source.
    pub source: SourceId,
    /// Human-readable label registered for `source`.
    pub label: String,
    /// Sensitivity `cᵢ = ∂y/∂xᵢ` to this source in canonical SI units.
    pub sensitivity_si: f64,
    /// Diagonal variance contribution `cᵢ² σᵢ²` in SI units, where `σᵢ` is
    /// the standard uncertainty of this source.
    pub self_variance_si: f64,
    /// Variance contribution `cᵢ Σₖ C_in[i, k] cₖ` in SI units, including
    /// covariance with every other source.
    pub variance_contribution_si: f64,
    /// Share of total output variance. The fractions sum to one up to rounding.
    pub fraction: f64,
}

/// Variance attribution breakdown returned by [`Uncertain::variance_budget`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VarianceBudget {
    total_variance_si: f64,
    standard_uncertainty_si: f64,
    entries: Vec<VarianceContribution>,
}

impl VarianceBudget {
    /// Combined output variance `u_c(y)²` in squared canonical SI units.
    #[inline]
    pub fn total_variance_si(&self) -> f64 {
        self.total_variance_si
    }

    /// Combined standard uncertainty `u_c(y)` in canonical SI units.
    #[inline]
    pub fn standard_uncertainty_si(&self) -> f64 {
        self.standard_uncertainty_si
    }

    /// Per-source variance contributions, ordered by [`SourceId`].
    /// Empty when combined output uncertainty is zero.
    #[inline]
    pub fn entries(&self) -> &[VarianceContribution] {
        &self.entries
    }

    /// Number of active contributing sources.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True when the combined variance is zero (no active uncertainty contributions).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Fractional variance contribution of `source` (`0.0` if absent).
    pub fn fraction_for(&self, source: SourceId) -> f64 {
        self.entries
            .binary_search_by_key(&source, |e| e.source)
            .map(|idx| self.entries[idx].fraction)
            .unwrap_or(0.0)
    }
}

/// Symmetric GUM confidence interval returned by [`Uncertain::confidence_interval`].
#[must_use]
pub struct ConfidenceInterval<Q: UncertainValue> {
    /// Lower confidence bound `nominal - expanded_uncertainty`.
    pub lower: Q,
    /// Upper confidence bound `nominal + expanded_uncertainty`.
    pub upper: Q,
    /// Nominal value at the center of the interval.
    pub nominal: Q,
    /// Expanded uncertainty `U = k_p * u_c(y)`.
    pub expanded_uncertainty: Q::Difference,
    /// Two-sided Student-*t* coverage factor `k_p = t_{(1 + confidence) / 2, ν_eff}`.
    pub coverage_factor: f64,
    /// Welch–Satterthwaite effective degrees of freedom `ν_eff` (`f64::INFINITY` for normal).
    pub effective_dof: f64,
    /// Two-sided coverage probability `confidence ∈ (0, 1)`.
    pub confidence: f64,
}

impl<Q: UncertainValue> Clone for ConfidenceInterval<Q> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<Q: UncertainValue> Copy for ConfidenceInterval<Q> {}

impl<Q: UncertainValue + fmt::Debug> fmt::Debug for ConfidenceInterval<Q>
where
    Q::Difference: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ConfidenceInterval")
            .field("lower", &self.lower)
            .field("upper", &self.upper)
            .field("nominal", &self.nominal)
            .field("expanded_uncertainty", &self.expanded_uncertainty)
            .field("coverage_factor", &self.coverage_factor)
            .field("effective_dof", &self.effective_dof)
            .field("confidence", &self.confidence)
            .finish()
    }
}

impl<Q: UncertainValue + PartialEq> PartialEq for ConfidenceInterval<Q>
where
    Q::Difference: PartialEq,
{
    fn eq(&self, other: &Self) -> bool {
        self.lower == other.lower
            && self.upper == other.upper
            && self.nominal == other.nominal
            && self.expanded_uncertainty == other.expanded_uncertainty
            && self.coverage_factor == other.coverage_factor
            && self.effective_dof == other.effective_dof
            && self.confidence == other.confidence
    }
}

impl<Q: UncertainValue> ConfidenceInterval<Q> {
    /// Return `true` if `value` lies within the closed confidence interval `[lower, upper]`.
    #[inline]
    #[must_use]
    pub fn contains(&self, value: Q) -> bool
    where
        Q: PartialOrd,
    {
        value >= self.lower && value <= self.upper
    }
}

/// Typed physical or dimensionless value carrying its nominal value and compact sorted
/// first-order SI sensitivities `(SourceId, f64)`.
#[derive(Clone, Debug)]
pub struct Uncertain<Q: UncertainValue> {
    pub(crate) nominal: Q,
    pub(crate) sensitivities: Sensitivities,
}

impl<Q: UncertainValue> Uncertain<Q> {
    /// Lift a deterministic value with identically zero sensitivities.
    #[inline]
    pub const fn exact(nominal: Q) -> Self {
        Self {
            nominal,
            sensitivities: Sensitivities::empty(),
        }
    }

    /// Alias for [`Self::exact`].
    #[inline]
    pub const fn constant(nominal: Q) -> Self {
        Self::exact(nominal)
    }

    /// Construct an uncertain value directly from a nominal value and explicit SI
    /// sensitivities `(SourceId, ∂y_si / ∂x_si)`, e.g. from external adjoint/implicit
    /// differentiation or `thaum-autodiff` Jacobians.
    ///
    /// Duplicate `SourceId`s are summed and exact zeros are pruned.
    ///
    /// # Errors
    ///
    /// Returns [`UncertaintyError::NonFinite`] if `nominal` or any sensitivity derivative is
    /// not finite.
    pub fn from_sensitivities(
        nominal: Q,
        sensitivities: impl IntoIterator<Item = (SourceId, f64)>,
    ) -> Result<Self, UncertaintyError> {
        if !nominal.nominal_si_f64().is_finite() {
            return Err(UncertaintyError::NonFinite);
        }
        let mut pairs = Vec::new();
        for (id, deriv) in sensitivities {
            if !deriv.is_finite() {
                return Err(UncertaintyError::NonFinite);
            }
            if deriv != 0.0 {
                pairs.push((id, deriv));
            }
        }
        Ok(Self {
            nominal,
            sensitivities: Sensitivities::from_unsorted_pairs(pairs),
        })
    }

    /// Nominal physical value.
    #[inline]
    pub const fn nominal(&self) -> Q {
        self.nominal
    }

    /// Compact sorted `(SourceId, ∂y_si / ∂x_si)` sensitivities in canonical SI units.
    #[inline]
    pub fn sensitivities_si(&self) -> &[(SourceId, f64)] {
        self.sensitivities.as_slice()
    }

    /// First-order sensitivity `∂y/∂xᵢ` in canonical SI units, where `xᵢ`
    /// is the input identified by `source`. Returns `0.0` for an independent output.
    pub fn sensitivity_si(&self, source: SourceId) -> f64 {
        let slice = self.sensitivities.as_slice();
        slice
            .binary_search_by_key(&source, |&(id, _)| id)
            .map(|idx| slice[idx].1)
            .unwrap_or(0.0)
    }

    fn check_sources(&self, model: &UncertaintyModel) -> Result<(), UncertaintyError> {
        for &(id, derivative) in self.sensitivities_si() {
            if model.source(id).is_none() {
                return Err(UncertaintyError::UnknownSource);
            }
            if !derivative.is_finite() {
                return Err(UncertaintyError::NonFinite);
            }
        }
        Ok(())
    }

    /// Evaluate a standard uncertainty, preserving missing-source and range errors.
    ///
    /// # Errors
    ///
    /// Returns [`UncertaintyError::UnknownSource`] if any active sensitivity references a
    /// source not belonging to `model`, or [`UncertaintyError::NonFinite`] if any sensitivity
    /// or the evaluated standard uncertainty is not finite.
    pub fn try_standard_uncertainty(
        &self,
        model: &UncertaintyModel,
    ) -> Result<Q::Difference, UncertaintyError> {
        self.check_sources(model)?;
        let value = self.standard_uncertainty(model);
        value
            .into_si()
            .to_f64()
            .is_finite()
            .then_some(value)
            .ok_or(UncertaintyError::NonFinite)
    }

    /// Evaluate the Pearson correlation between `self` and `other`.
    ///
    /// Returns `Ok(None)` when either quantity has zero variance.
    ///
    /// # Errors
    ///
    /// Returns [`UncertaintyError::UnknownSource`] if either quantity references a source not
    /// belonging to `model`, or [`UncertaintyError::NonFinite`] if any sensitivity, standard
    /// uncertainty, or evaluated correlation is not finite.
    pub fn try_correlation<R: UncertainValue>(
        &self,
        model: &UncertaintyModel,
        other: &Uncertain<R>,
    ) -> Result<Option<f64>, UncertaintyError> {
        self.check_sources(model)?;
        other.check_sources(model)?;
        let a = self.standard_uncertainty_si(model);
        let b = other.standard_uncertainty_si(model);
        if !a.is_finite() || !b.is_finite() {
            return Err(UncertaintyError::NonFinite);
        }
        if a == 0.0 || b == 0.0 {
            return Ok(None);
        }
        self.correlation(model, other)
            .map(Some)
            .ok_or(UncertaintyError::NonFinite)
    }

    /// Combined standard uncertainty `u_c(y) = √(J C_in Jᵀ)` as a typed
    /// difference (`Q` for linear quantities, `TemperatureDifference` for `Temperature`).
    /// Returns a NaN quantity if a source is missing or its weighted sensitivity is non-finite.
    #[inline]
    pub fn standard_uncertainty(&self, model: &UncertaintyModel) -> Q::Difference {
        let std_si = self.standard_uncertainty_si(model);
        Q::Difference::from_si(<Q::Scalar as RealScalar>::from_f64(std_si))
    }

    /// Combined standard uncertainty in canonical SI units.
    /// Returns NaN if a source is absent from `model` or its weighted sensitivity is non-finite.
    #[inline]
    pub fn standard_uncertainty_si(&self, model: &UncertaintyModel) -> f64 {
        model.eval_std_si(self.sensitivities.as_slice())
    }

    /// Combined variance `u_c(y)² = J C_in Jᵀ` in squared canonical SI units.
    /// Returns NaN under the same conditions as [`Self::standard_uncertainty_si`].
    #[inline]
    pub fn variance_si(&self, model: &UncertaintyModel) -> f64 {
        let s = self.standard_uncertainty_si(model);
        s * s
    }

    /// First-order covariance `Cov(y₁, y₂) = J₁ C_in J₂ᵀ`, where `J₁` and `J₂`
    /// are the sensitivity rows of the two outputs. The unit is the product
    /// of their canonical SI units.
    /// Returns NaN if either input has a missing source or non-finite weighted sensitivity.
    #[inline]
    pub fn covariance_si<R: UncertainValue>(
        &self,
        model: &UncertaintyModel,
        other: &Uncertain<R>,
    ) -> f64 {
        model.eval_cov_si(
            self.sensitivities.as_slice(),
            other.sensitivities.as_slice(),
        )
    }

    /// Dimensionless Pearson correlation coefficient `ρ(y₁, y₂)` in `[−1, 1]`.
    /// Returns `None` for zero uncertainty, missing sources or non-finite weighted sensitivities.
    #[inline]
    pub fn correlation<R: UncertainValue>(
        &self,
        model: &UncertaintyModel,
        other: &Uncertain<R>,
    ) -> Option<f64> {
        model.eval_correlation(
            self.sensitivities.as_slice(),
            other.sensitivities.as_slice(),
        )
    }

    /// Per-source fractional variance attribution summing to `1.0` whenever the
    /// combined output variance is positive.
    #[inline]
    pub fn variance_budget(&self, model: &UncertaintyModel) -> VarianceBudget {
        model.eval_variance_budget(self.sensitivities.as_slice())
    }

    /// Checked covariance `Cov(self, other)` in canonical SI units.
    ///
    /// # Errors
    ///
    /// Returns [`UncertaintyError::UnknownSource`] if either quantity references a source not
    /// belonging to `model`, or [`UncertaintyError::NonFinite`] if any sensitivity or the
    /// evaluated covariance is not finite.
    pub fn try_covariance_si<R: UncertainValue>(
        &self,
        model: &UncertaintyModel,
        other: &Uncertain<R>,
    ) -> Result<f64, UncertaintyError> {
        self.check_sources(model)?;
        other.check_sources(model)?;
        let cov = self.covariance_si(model, other);
        cov.is_finite()
            .then_some(cov)
            .ok_or(UncertaintyError::NonFinite)
    }

    /// Checked variance attribution breakdown for `self`.
    ///
    /// # Errors
    ///
    /// Returns [`UncertaintyError::UnknownSource`] if any active sensitivity references a
    /// source not belonging to `model`, or [`UncertaintyError::NonFinite`] if any sensitivity
    /// or the combined standard uncertainty is not finite.
    pub fn try_variance_budget(
        &self,
        model: &UncertaintyModel,
    ) -> Result<VarianceBudget, UncertaintyError> {
        self.check_sources(model)?;
        let budget = self.variance_budget(model);
        budget
            .standard_uncertainty_si
            .is_finite()
            .then_some(budget)
            .ok_or(UncertaintyError::NonFinite)
    }

    /// Expanded uncertainty `U = k * u_c(y)` for a non-negative finite coverage
    /// factor `k` (for example `k = 2.0` for ~95% coverage under a normal model).
    ///
    /// # Errors
    ///
    /// Returns [`UncertaintyError::NonFinite`] if `coverage_factor`, any active sensitivity,
    /// or the resulting expanded uncertainty is not finite;
    /// [`UncertaintyError::NegativeUncertainty`] if `coverage_factor` is negative; or
    /// [`UncertaintyError::UnknownSource`] if any active sensitivity references a source not
    /// belonging to `model`.
    pub fn expanded_uncertainty(
        &self,
        model: &UncertaintyModel,
        coverage_factor: f64,
    ) -> Result<Q::Difference, UncertaintyError> {
        if !coverage_factor.is_finite() {
            return Err(UncertaintyError::NonFinite);
        }
        if coverage_factor < 0.0 {
            return Err(UncertaintyError::NegativeUncertainty);
        }
        self.check_sources(model)?;
        let std_si = self.standard_uncertainty_si(model);
        let expanded_si = coverage_factor * std_si;
        if !expanded_si.is_finite() {
            return Err(UncertaintyError::NonFinite);
        }
        let value = Q::Difference::from_si(<Q::Scalar as RealScalar>::from_f64(expanded_si));
        value
            .into_si()
            .to_f64()
            .is_finite()
            .then_some(value)
            .ok_or(UncertaintyError::NonFinite)
    }

    /// NIST GUM Welch–Satterthwaite effective degrees of freedom (JCGM 100:2008 Eq. G.2b):
    /// `ν_eff = u_c⁴ / Σᵢ (uᵢ(y)⁴ / νᵢ)` where `uᵢ(y) = cᵢ u(xᵢ)` and `νᵢ` is the degrees
    /// of freedom registered on each source in `model` (`+∞` contributes `0`).
    ///
    /// Returns `Ok(f64::INFINITY)` when the combined uncertainty `u_c` is zero or when
    /// every active contributing source has infinite degrees of freedom.
    ///
    /// # Errors
    ///
    /// Returns [`UncertaintyError::UnknownSource`] if any active sensitivity references a
    /// source not belonging to `model`, [`UncertaintyError::NonFinite`] if any sensitivity,
    /// combined standard uncertainty, or Welch–Satterthwaite denominator term is not finite,
    /// or [`UncertaintyError::InvalidDegreesOfFreedom`] if a source carries invalid degrees
    /// of freedom.
    pub fn effective_dof(&self, model: &UncertaintyModel) -> Result<f64, UncertaintyError> {
        self.check_sources(model)?;

        let u_c = self.standard_uncertainty_si(model);

        if !u_c.is_finite() {
            return Err(UncertaintyError::NonFinite);
        }

        if u_c == 0.0 {
            return Ok(f64::INFINITY);
        }

        let [inv, adjust] = reciprocal_factors(u_c);
        let mut denom = 0.0_f64;

        for &(id, coeff) in self.sensitivities.as_slice() {
            let rec = model.source(id).ok_or(UncertaintyError::UnknownSource)?;

            if coeff == 0.0 || rec.std_uncertainty_si == 0.0 {
                continue;
            }

            let nu = rec.dof;

            if nu.is_nan() || nu <= 0.0 {
                return Err(UncertaintyError::InvalidDegreesOfFreedom);
            }

            if nu.is_infinite() {
                continue;
            }

            let ratio = thaum::sum_products([[coeff.abs(), rec.std_uncertainty_si, inv, adjust]]);
            let r2 = ratio * ratio;
            let term = (r2 * r2) / nu;

            if !term.is_finite() {
                return Err(UncertaintyError::NonFinite);
            }

            denom += term;
        }

        if !denom.is_finite() {
            return Err(UncertaintyError::NonFinite);
        }

        if denom == 0.0 {
            return Ok(f64::INFINITY);
        }

        let eff = 1.0 / denom;

        if eff.is_nan() {
            return Err(UncertaintyError::NonFinite);
        }

        Ok(eff)
    }

    /// Symmetric GUM confidence interval `[nominal - U, nominal + U]` at two-sided coverage
    /// probability `confidence ∈ (0, 1)`, using the Welch–Satterthwaite effective degrees
    /// of freedom [`Self::effective_dof`] and exact Student-*t* coverage factor
    /// [`coverage_factor`].
    ///
    /// Supports both linear quantities and affine points such as
    /// [`thaum::f64::Temperature`] and [`thaum_signals::Dbm`].
    ///
    /// # Errors
    ///
    /// Returns [`UncertaintyError::InvalidConfidence`] if `confidence` is not finite or
    /// outside `(0, 1)`, [`UncertaintyError::UnknownSource`] if any active sensitivity
    /// references a source not belonging to `model`, [`UncertaintyError::NonFinite`] if the
    /// nominal value, any sensitivity, the combined uncertainty, the coverage factor, or
    /// either interval endpoint is not finite, or
    /// [`UncertaintyError::InvalidDegreesOfFreedom`] if a source carries invalid degrees of
    /// freedom.
    pub fn confidence_interval(
        &self,
        model: &UncertaintyModel,
        confidence: f64,
    ) -> Result<ConfidenceInterval<Q>, UncertaintyError> {
        if !confidence.is_finite() || confidence <= 0.0 || confidence >= 1.0 {
            return Err(UncertaintyError::InvalidConfidence);
        }

        let nom_si = self.nominal.nominal_si_f64();

        if !nom_si.is_finite() {
            return Err(UncertaintyError::NonFinite);
        }

        let effective_dof = self.effective_dof(model)?;
        let k = quantiles::coverage_factor(confidence, effective_dof)?;
        let std_si = self.standard_uncertainty_si(model);
        let expanded_si = k * std_si;

        if !expanded_si.is_finite() {
            return Err(UncertaintyError::NonFinite);
        }

        let lower_si = nom_si - expanded_si;
        let upper_si = nom_si + expanded_si;

        if !lower_si.is_finite() || !upper_si.is_finite() {
            return Err(UncertaintyError::NonFinite);
        }

        let lower = Q::from_nominal_si_f64(lower_si);
        let upper = Q::from_nominal_si_f64(upper_si);
        let expanded_uncertainty =
            Q::Difference::from_si(<Q::Scalar as RealScalar>::from_f64(expanded_si));

        if !lower.nominal_si_f64().is_finite()
            || !upper.nominal_si_f64().is_finite()
            || !expanded_uncertainty.into_si().to_f64().is_finite()
        {
            return Err(UncertaintyError::NonFinite);
        }

        Ok(ConfidenceInterval {
            lower,
            upper,
            nominal: self.nominal,
            expanded_uncertainty,
            coverage_factor: k,
            effective_dof,
            confidence,
        })
    }

    /// GUM Welch-Satterthwaite effective degrees of freedom:
    /// `ν_eff = u_c⁴ / Σᵢ (uᵢ⁴ / νᵢ)` where `uᵢ = |cᵢ| σᵢ` and `νᵢ` is returned
    /// by `source_dof(id)` (`f64::INFINITY` for Type B sources).
    ///
    /// Returns `None` if any source is missing from `model`, `u_c` is zero or
    /// non-finite, or any contributing source reports `νᵢ <= 0` or `NaN`.
    pub fn welch_satterthwaite_dof(
        &self,
        model: &UncertaintyModel,
        source_dof: impl Fn(SourceId) -> f64,
    ) -> Option<f64> {
        self.check_sources(model).ok()?;
        let u_c = self.standard_uncertainty_si(model);
        if !(u_c > 0.0 && u_c.is_finite()) {
            return None;
        }
        let [inv, adjust] = reciprocal_factors(u_c);
        let mut denom = 0.0_f64;
        for &(id, coeff) in self.sensitivities.as_slice() {
            let sigma = model.source_standard_uncertainty_si(id)?;
            if coeff == 0.0 || sigma == 0.0 {
                continue;
            }
            let nu = source_dof(id);
            if nu.is_nan() || nu <= 0.0 {
                return None;
            }
            if nu.is_infinite() {
                continue;
            }
            let ratio = thaum::sum_products([[coeff.abs(), sigma, inv, adjust]]);
            let r2 = ratio * ratio;
            let term = (r2 * r2) / nu;
            if !term.is_finite() {
                return None;
            }
            denom += term;
        }
        if denom == 0.0 {
            Some(f64::INFINITY)
        } else {
            let eff = 1.0 / denom;
            eff.is_finite().then_some(eff)
        }
    }
}

impl<Q: UncertainValue + fmt::Display> fmt::Display for Uncertain<Q> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} ({} active sources)",
            self.nominal,
            self.sensitivities.as_slice().len()
        )
    }
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
mod readme {}
