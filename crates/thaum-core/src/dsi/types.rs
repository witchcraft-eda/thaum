use alloc::borrow::ToOwned;
use alloc::format;
use alloc::string::String;
use core::fmt;

use crate::ParseQuantityError;

/// Official PTB/BIPM Digital SI XML namespace URI (`D-SI` v2.2.0).
pub const DSI_XML_NAMESPACE: &str = "https://ptb.de/si";

/// Supported PTB/BIPM Digital SI schema version implemented by this module.
pub const DSI_VERSION: &str = "2.2.0";

/// Errors arising from Digital SI (`D-SI`) parsing, validation, unit translation, or formatting.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum DsiError {
    /// Failed to parse or serialize a D-SI JSON document.
    #[error("invalid D-SI JSON: {0}")]
    InvalidJson(String),
    /// Failed to parse or validate a D-SI XML document.
    #[error("invalid D-SI XML: {0}")]
    InvalidXml(String),
    /// The declared D-SI or UCUM unit string could not be parsed or is unsupported.
    #[error("invalid D-SI unit: {0}")]
    InvalidUnit(String),
    /// The record's physical dimension or nominal quantity kind does not match the target type.
    #[error("D-SI dimension mismatch: expected {expected}, found {actual}")]
    DimensionMismatch {
        /// Expected quantity type, dimension, or unit label.
        expected: String,
        /// Actual unit, dimension, or quantity kind encountered in the record.
        actual: String,
    },
    /// Expanded uncertainty, standard uncertainty, coverage factor, or coverage interval bounds were invalid.
    #[error("invalid D-SI uncertainty: {0}")]
    InvalidUncertainty(String),
    /// Coverage probability did not lie strictly in the open interval `(0, 1)`.
    #[error("invalid D-SI coverage probability: {0}")]
    InvalidCoverageProbability(String),
    /// A numeric quantity, uncertainty, or bound was NaN or infinite.
    #[error("D-SI values, uncertainties, and bounds must be finite")]
    NonFinite,
    /// Underlying quantity or unit parsing error.
    #[error(transparent)]
    Parse(#[from] ParseQuantityError),
}

/// Output unit formatting style for Digital SI `si:unit` fields.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DsiUnitFormat {
    /// Official PTB/BIPM D-SI backslash notation (e.g. `\volt`, `\metre\second\tothe{-1}`).
    #[default]
    DsiBackslash,
    /// Case-sensitive UCUM notation (e.g. `"V"`, `"m/s"`).
    Ucum,
}

/// Probability distribution assigned to an expanded uncertainty or coverage interval in D-SI.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum DsiDistribution {
    /// Normal (Gaussian) distribution (`"normal"`).
    Normal,
    /// Rectangular distribution (`"rectangular"`).
    Rectangular,
    /// Triangular distribution (`"triangular"`).
    Triangular,
    /// Student-*t* distribution (`"t"`).
    StudentT,
    /// Log-normal distribution (`"log-normal"`).
    LogNormal,
    /// Uniform distribution (`"uniform"`).
    Uniform,
    /// Custom or application-specific distribution identifier.
    Other(String),
}

impl DsiDistribution {
    /// Return the D-SI wire string representation for this distribution.
    #[inline]
    pub fn as_str(&self) -> &str {
        match self {
            Self::Normal => "normal",
            Self::Rectangular => "rectangular",
            Self::Triangular => "triangular",
            Self::StudentT => "t",
            Self::LogNormal => "log-normal",
            Self::Uniform => "uniform",
            Self::Other(custom) => custom.as_str(),
        }
    }

    /// Parse a D-SI wire string into a [`DsiDistribution`].
    #[inline]
    pub fn parse(text: &str) -> Self {
        let trimmed = text.trim();

        match trimmed {
            "normal" => Self::Normal,
            "rectangular" => Self::Rectangular,
            "triangular" => Self::Triangular,
            "t" => Self::StudentT,
            "log-normal" => Self::LogNormal,
            "uniform" => Self::Uniform,
            other => Self::Other(other.to_owned()),
        }
    }
}

impl fmt::Display for DsiDistribution {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Expanded measurement uncertainty (`si:expandedUnc`) expressed in the owning record's unit.
#[derive(Clone, Debug, PartialEq)]
pub struct DsiExpandedUncertainty {
    /// Expanded uncertainty `U = k * u_c` expressed in the owning record's unit (`>= 0.0`, finite).
    pub uncertainty: f64,
    /// Coverage factor `k` (`> 0.0`, finite).
    pub coverage_factor: f64,
    /// Coverage probability `p` strictly inside `(0.0, 1.0)`.
    pub coverage_probability: f64,
    /// Optional probability distribution associated with this expanded uncertainty.
    pub distribution: Option<DsiDistribution>,
}

impl DsiExpandedUncertainty {
    /// Construct and validate a [`DsiExpandedUncertainty`].
    ///
    /// # Errors
    ///
    /// Returns [`DsiError::NonFinite`] if any numeric parameter is NaN or infinite,
    /// [`DsiError::InvalidUncertainty`] if `uncertainty < 0.0` or `coverage_factor <= 0.0`,
    /// or [`DsiError::InvalidCoverageProbability`] if `coverage_probability` is not strictly
    /// inside `(0.0, 1.0)`.
    pub fn new(
        uncertainty: f64,
        coverage_factor: f64,
        coverage_probability: f64,
        distribution: Option<DsiDistribution>,
    ) -> Result<Self, DsiError> {
        if !uncertainty.is_finite()
            || !coverage_factor.is_finite()
            || !coverage_probability.is_finite()
        {
            return Err(DsiError::NonFinite);
        }

        if uncertainty < 0.0 {
            return Err(DsiError::InvalidUncertainty(
                "expanded uncertainty must be non-negative".to_owned(),
            ));
        }

        if coverage_factor <= 0.0 {
            return Err(DsiError::InvalidUncertainty(
                "coverage factor must be strictly positive".to_owned(),
            ));
        }

        if coverage_probability <= 0.0 || coverage_probability >= 1.0 {
            return Err(DsiError::InvalidCoverageProbability(format!(
                "coverage probability {coverage_probability} must lie strictly in (0, 1)"
            )));
        }

        Ok(Self {
            uncertainty: crate::format::normalize_zero(uncertainty),
            coverage_factor,
            coverage_probability,
            distribution,
        })
    }

    /// Re-validate all invariants on this expanded uncertainty record.
    ///
    /// # Errors
    ///
    /// Returns the same validation errors as [`Self::new`].
    pub fn validate(&self) -> Result<(), DsiError> {
        Self::new(
            self.uncertainty,
            self.coverage_factor,
            self.coverage_probability,
            None,
        )
        .map(|_| ())
    }
}

/// JCGM 101 coverage interval (`si:coverageInterval`) expressed in the owning record's unit.
#[derive(Clone, Debug, PartialEq)]
pub struct DsiCoverageInterval {
    /// Standard uncertainty `u(y)` expressed in the owning record's unit (`>= 0.0`, finite).
    pub standard_uncertainty: f64,
    /// Lower coverage interval endpoint expressed in the owning record's unit (`<= interval_max`).
    pub interval_min: f64,
    /// Upper coverage interval endpoint expressed in the owning record's unit.
    pub interval_max: f64,
    /// Coverage probability `p` strictly inside `(0.0, 1.0)`.
    pub coverage_probability: f64,
    /// Optional probability distribution associated with this coverage interval.
    pub distribution: Option<DsiDistribution>,
}

impl DsiCoverageInterval {
    /// Construct and validate a [`DsiCoverageInterval`].
    ///
    /// # Errors
    ///
    /// Returns [`DsiError::NonFinite`] if any numeric parameter is NaN or infinite,
    /// [`DsiError::InvalidUncertainty`] if `standard_uncertainty < 0.0` or
    /// `interval_min > interval_max`, or [`DsiError::InvalidCoverageProbability`] if
    /// `coverage_probability` is not strictly inside `(0.0, 1.0)`.
    pub fn new(
        standard_uncertainty: f64,
        interval_min: f64,
        interval_max: f64,
        coverage_probability: f64,
        distribution: Option<DsiDistribution>,
    ) -> Result<Self, DsiError> {
        if !standard_uncertainty.is_finite()
            || !interval_min.is_finite()
            || !interval_max.is_finite()
            || !coverage_probability.is_finite()
        {
            return Err(DsiError::NonFinite);
        }

        if standard_uncertainty < 0.0 {
            return Err(DsiError::InvalidUncertainty(
                "standard uncertainty must be non-negative".to_owned(),
            ));
        }

        if interval_min > interval_max {
            return Err(DsiError::InvalidUncertainty(format!(
                "coverage interval minimum ({interval_min}) exceeds maximum ({interval_max})"
            )));
        }

        if coverage_probability <= 0.0 || coverage_probability >= 1.0 {
            return Err(DsiError::InvalidCoverageProbability(format!(
                "coverage probability {coverage_probability} must lie strictly in (0, 1)"
            )));
        }

        Ok(Self {
            standard_uncertainty: crate::format::normalize_zero(standard_uncertainty),
            interval_min: crate::format::normalize_zero(interval_min),
            interval_max: crate::format::normalize_zero(interval_max),
            coverage_probability,
            distribution,
        })
    }

    /// Re-validate all invariants on this coverage interval record.
    ///
    /// # Errors
    ///
    /// Returns the same validation errors as [`Self::new`].
    pub fn validate(&self) -> Result<(), DsiError> {
        Self::new(
            self.standard_uncertainty,
            self.interval_min,
            self.interval_max,
            self.coverage_probability,
            None,
        )
        .map(|_| ())
    }
}

// --- Shared wire representation ---

#[derive(Clone, Debug)]
pub(super) struct RawDsiReal {
    pub(super) label: Option<String>,
    pub(super) value: f64,
    pub(super) unit: String,
    pub(super) date_time: Option<String>,
    pub(super) expanded_uncertainty: Option<DsiExpandedUncertainty>,
    pub(super) coverage_interval: Option<DsiCoverageInterval>,
}
