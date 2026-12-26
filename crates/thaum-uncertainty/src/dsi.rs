//! PTB/BIPM Digital SI (`D-SI` v2.2.0) bridge for GUM and Monte Carlo uncertainty reports.
//!
//! Converts first-order GUM [`ConfidenceInterval`] and GUM Supplement 1 [`MonteCarloReport`]
//! results into typed [`DsiReal`] records ready for JSON or XML interchange under the official
//! PTB Digital SI namespace (`https://ptb.de/si`).

#![cfg(feature = "d-si")]

use thaum::{Coordinate, PrefixedUnit, UncertainValue};

pub use thaum::dsi::{
    DSI_VERSION, DSI_XML_NAMESPACE, DsiCoverageInterval, DsiDistribution, DsiError,
    DsiExpandedUncertainty, DsiReal, DsiRealDyn, DsiRealList, DsiUnitFormat, dsi_unit_to_ucum,
    format_dsi_unit, parse_dsi_unit,
};

use crate::{ConfidenceInterval, MonteCarloReport};

impl<Q> ConfidenceInterval<Q>
where
    Q: UncertainValue + PrefixedUnit + Coordinate<Scalar = f64>,
    Q::Difference: Coordinate<Scalar = f64>,
{
    /// Convert this GUM confidence interval into a typed [`DsiReal<Q>`] with an attached
    /// `si:expandedUnc` block.
    ///
    /// Assigns [`DsiDistribution::StudentT`] (`"t"`) when [`Self::effective_dof`] is finite
    /// (Welch–Satterthwaite Student-*t* coverage factor) and [`DsiDistribution::Normal`]
    /// (`"normal"`) when [`Self::effective_dof`] is infinite.
    ///
    /// # Errors
    ///
    /// Returns [`DsiError::NonFinite`] if the nominal value, expanded uncertainty, coverage
    /// factor, confidence level, or degrees of freedom is NaN (or infinite where finite is
    /// required), [`DsiError::InvalidUncertainty`] if expanded uncertainty is negative,
    /// coverage factor is non-positive, or `effective_dof <= 0.0`, or
    /// [`DsiError::InvalidCoverageProbability`] if `confidence` lies outside `(0, 1)`.
    pub fn to_dsi_real(&self, label: Option<&str>) -> Result<DsiReal<Q>, DsiError> {
        if self.effective_dof.is_nan() {
            return Err(DsiError::NonFinite);
        }

        if self.effective_dof <= 0.0 {
            return Err(DsiError::InvalidUncertainty(
                "effective degrees of freedom must be strictly positive".to_owned(),
            ));
        }

        let distribution = if self.effective_dof.is_finite() {
            DsiDistribution::StudentT
        } else {
            DsiDistribution::Normal
        };

        let expanded = Q::from_si(self.expanded_uncertainty.into_si());

        let mut record = DsiReal::new(self.nominal)?.with_expanded_uncertainty(
            expanded,
            self.coverage_factor,
            self.confidence,
            Some(distribution),
        )?;

        if let Some(label) = label {
            record = record.with_label(label);
        }

        Ok(record)
    }

    /// Serialize this GUM confidence interval directly as canonical PTB/BIPM D-SI JSON.
    ///
    /// # Errors
    ///
    /// Returns [`DsiError`] if D-SI conversion or JSON serialization fails.
    pub fn to_dsi_json(&self, label: Option<&str>) -> Result<String, DsiError> {
        self.to_dsi_real(label)?.to_dsi_json()
    }

    /// Serialize this GUM confidence interval directly as official PTB/BIPM D-SI XML.
    ///
    /// # Errors
    ///
    /// Returns [`DsiError`] if D-SI conversion or XML serialization fails.
    pub fn to_dsi_xml(&self, label: Option<&str>) -> Result<String, DsiError> {
        self.to_dsi_real(label)?.to_dsi_xml()
    }
}

impl<Q> MonteCarloReport<Q>
where
    Q: UncertainValue + PrefixedUnit + Coordinate<Scalar = f64>,
    Q::Difference: Coordinate<Scalar = f64>,
{
    /// Convert this GUM Supplement 1 Monte Carlo report into a typed [`DsiReal<Q>`] carrying
    /// its shortest coverage interval ([`Self::shortest_interval`]) as `si:coverageInterval`.
    ///
    /// # Errors
    ///
    /// Returns [`DsiError`] if the sample mean, standard uncertainty, shortest coverage
    /// interval endpoints, or confidence level fail D-SI validation.
    pub fn to_dsi_real_shortest(&self, label: Option<&str>) -> Result<DsiReal<Q>, DsiError> {
        let std_unc = Q::from_si(self.std_uncertainty.into_si());

        let mut record = DsiReal::new(self.mean)?.with_coverage_interval(
            std_unc,
            self.shortest_interval.0,
            self.shortest_interval.1,
            self.confidence,
            None,
        )?;

        if let Some(label) = label {
            record = record.with_label(label);
        }

        Ok(record)
    }

    /// Convert this GUM Supplement 1 Monte Carlo report into a typed [`DsiReal<Q>`] carrying
    /// its probabilistically symmetric coverage interval ([`Self::symmetric_interval`]) as
    /// `si:coverageInterval`.
    ///
    /// # Errors
    ///
    /// Returns [`DsiError`] if the sample mean, standard uncertainty, symmetric coverage
    /// interval endpoints, or confidence level fail D-SI validation.
    pub fn to_dsi_real_symmetric(&self, label: Option<&str>) -> Result<DsiReal<Q>, DsiError> {
        let std_unc = Q::from_si(self.std_uncertainty.into_si());

        let mut record = DsiReal::new(self.mean)?.with_coverage_interval(
            std_unc,
            self.symmetric_interval.0,
            self.symmetric_interval.1,
            self.confidence,
            None,
        )?;

        if let Some(label) = label {
            record = record.with_label(label);
        }

        Ok(record)
    }

    /// Serialize this Monte Carlo report's shortest coverage interval directly as D-SI JSON.
    ///
    /// # Errors
    ///
    /// Returns [`DsiError`] if D-SI conversion or JSON serialization fails.
    pub fn to_dsi_json_shortest(&self, label: Option<&str>) -> Result<String, DsiError> {
        self.to_dsi_real_shortest(label)?.to_dsi_json()
    }

    /// Serialize this Monte Carlo report's shortest coverage interval directly as D-SI XML.
    ///
    /// # Errors
    ///
    /// Returns [`DsiError`] if D-SI conversion or XML serialization fails.
    pub fn to_dsi_xml_shortest(&self, label: Option<&str>) -> Result<String, DsiError> {
        self.to_dsi_real_shortest(label)?.to_dsi_xml()
    }

    /// Serialize this Monte Carlo report's symmetric coverage interval directly as D-SI JSON.
    ///
    /// # Errors
    ///
    /// Returns [`DsiError`] if D-SI conversion or JSON serialization fails.
    pub fn to_dsi_json_symmetric(&self, label: Option<&str>) -> Result<String, DsiError> {
        self.to_dsi_real_symmetric(label)?.to_dsi_json()
    }

    /// Serialize this Monte Carlo report's symmetric coverage interval directly as D-SI XML.
    ///
    /// # Errors
    ///
    /// Returns [`DsiError`] if D-SI conversion or XML serialization fails.
    pub fn to_dsi_xml_symmetric(&self, label: Option<&str>) -> Result<String, DsiError> {
        self.to_dsi_real_symmetric(label)?.to_dsi_xml()
    }
}
