use alloc::borrow::ToOwned;
use alloc::string::String;
use alloc::vec::Vec;

use crate::dimension::Dimension;
use crate::ucum::ParsedUcumUnit;
use crate::{Coordinate, DynQuantity, PrefixedUnit, QuantityKind};

use super::json::{
    parse_raw_real_from_json, parse_real_list_from_json, raw_real_to_json_string,
    real_list_to_json_string,
};
use super::types::{
    DsiCoverageInterval, DsiDistribution, DsiError, DsiExpandedUncertainty, DsiUnitFormat,
    RawDsiReal,
};
use super::units::{
    format_dsi_unit, format_dsi_unit_for_quantity, from_si_linear_clean, from_si_value_clean,
    linear_scale_of, parse_dsi_unit_for_quantity, parse_dsi_unit_impl, rescale_coverage_interval,
    rescale_expanded_uncertainty,
};
use super::xml::{
    parse_raw_real_from_xml, parse_real_list_from_xml, write_raw_real_xml, write_real_list_xml,
};

// --- Typed & Dynamic D-SI records ---

/// Typed PTB/BIPM Digital SI real measurement record (`si:real`).
///
/// Stores a compile-time linear physical quantity `Q` together with its declared D-SI or UCUM
/// unit string, optional metadata (`si:label`, `si:dateTime`), and optional GUM expanded
/// uncertainty (`si:expandedUnc`) or JCGM 101 coverage interval (`si:coverageInterval`).
///
/// Per the PTB D-SI specification, numeric values inside [`DsiExpandedUncertainty`] and
/// [`DsiCoverageInterval`] are expressed in the record's declared [`Self::unit`]. The typed
/// builder and accessor methods convert automatically between canonical SI `Q` and the
/// declared unit.
#[derive(Clone, Debug, PartialEq)]
pub struct DsiReal<Q: PrefixedUnit + Coordinate> {
    value: Q,
    unit: String,
    parsed_unit: ParsedUcumUnit,
    label: Option<String>,
    date_time: Option<String>,
    expanded_uncertainty: Option<DsiExpandedUncertainty>,
    coverage_interval: Option<DsiCoverageInterval>,
}

impl<Q: PrefixedUnit + Coordinate> DsiReal<Q> {
    /// Construct a new [`DsiReal<Q>`] in the canonical PTB D-SI backslash unit of `Q`.
    ///
    /// # Errors
    ///
    /// Returns [`DsiError::NonFinite`] if `value` is NaN or infinite.
    pub fn new(value: Q) -> Result<Self, DsiError> {
        let si = value.to_si_f64();

        if !si.is_finite() {
            return Err(DsiError::NonFinite);
        }

        let unit = format_dsi_unit_for_quantity::<Q>(DsiUnitFormat::DsiBackslash);
        let parsed_unit = parse_dsi_unit_impl::<false>(&unit)?;

        Ok(Self {
            value,
            unit,
            parsed_unit,
            label: None,
            date_time: None,
            expanded_uncertainty: None,
            coverage_interval: None,
        })
    }

    /// Attach an optional human-readable `si:label` to this record.
    #[inline]
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }

    /// Attach an ISO-8601 `si:dateTime` timestamp string to this record.
    #[inline]
    pub fn with_date_time(mut self, date_time: impl Into<String>) -> Self {
        self.date_time = Some(date_time.into());
        self
    }

    /// Change the declared `si:unit` of this record, verifying dimensional and nominal kind
    /// compatibility with `Q` and rescaling any attached uncertainty or coverage interval into
    /// the new unit.
    ///
    /// # Errors
    ///
    /// Returns [`DsiError::InvalidUnit`] if `unit` is not a valid D-SI or UCUM unit expression,
    /// [`DsiError::DimensionMismatch`] if `unit` does not match `Q`'s dimension or nominal
    /// quantity kind, or [`DsiError::NonFinite`] if converting the value or uncertainties into
    /// `unit` overflows `f64`.
    pub fn with_unit(mut self, unit: impl Into<String>) -> Result<Self, DsiError> {
        let new_unit = unit.into();
        let new_parsed = parse_dsi_unit_for_quantity::<Q>(&new_unit)?;

        let _ = from_si_linear_clean(&new_parsed, self.value.to_si_f64())?;

        if let Some(ref eu) = self.expanded_uncertainty {
            self.expanded_uncertainty = Some(rescale_expanded_uncertainty(
                eu,
                &self.parsed_unit,
                &new_parsed,
            )?);
        }

        if let Some(ref ci) = self.coverage_interval {
            self.coverage_interval = Some(rescale_coverage_interval(
                ci,
                &self.parsed_unit,
                &new_parsed,
                false,
            )?);
        }

        self.unit = new_unit;
        self.parsed_unit = new_parsed;

        Ok(self)
    }

    /// Format the record's canonical SI unit in either PTB D-SI backslash or UCUM style,
    /// rescaling any attached uncertainties accordingly.
    ///
    /// # Errors
    ///
    /// Returns [`DsiError`] if rescaling attached uncertainties fails.
    pub fn with_unit_format(self, format: DsiUnitFormat) -> Result<Self, DsiError> {
        let unit = format_dsi_unit_for_quantity::<Q>(format);
        self.with_unit(unit)
    }

    /// Attach a typed GUM expanded uncertainty `expanded` (`U = k * u_c`), converting it into
    /// the record's declared unit.
    ///
    /// # Errors
    ///
    /// Returns [`DsiError::NonFinite`] if any numeric parameter is non-finite or overflows in
    /// the declared unit, [`DsiError::InvalidUncertainty`] if `expanded < 0` or
    /// `coverage_factor <= 0`, or [`DsiError::InvalidCoverageProbability`] if
    /// `coverage_probability` is outside `(0, 1)`.
    pub fn with_expanded_uncertainty(
        mut self,
        expanded: Q,
        coverage_factor: f64,
        coverage_probability: f64,
        distribution: Option<DsiDistribution>,
    ) -> Result<Self, DsiError> {
        let unc_in_unit = from_si_linear_clean(&self.parsed_unit, expanded.to_si_f64())?;
        let eu = DsiExpandedUncertainty::new(
            unc_in_unit,
            coverage_factor,
            coverage_probability,
            distribution,
        )?;

        self.expanded_uncertainty = Some(eu);

        Ok(self)
    }

    /// Attach a typed JCGM 101 coverage interval `(std_uncertainty, min, max)`, converting all
    /// three quantities into the record's declared unit.
    ///
    /// # Errors
    ///
    /// Returns [`DsiError::NonFinite`] if any numeric parameter is non-finite or overflows in
    /// the declared unit, [`DsiError::InvalidUncertainty`] if `std_uncertainty < 0` or
    /// `min > max`, or [`DsiError::InvalidCoverageProbability`] if `coverage_probability` is
    /// outside `(0, 1)`.
    pub fn with_coverage_interval(
        mut self,
        std_uncertainty: Q,
        min: Q,
        max: Q,
        coverage_probability: f64,
        distribution: Option<DsiDistribution>,
    ) -> Result<Self, DsiError> {
        let std_u = from_si_linear_clean(&self.parsed_unit, std_uncertainty.to_si_f64())?;
        let min_u = from_si_linear_clean(&self.parsed_unit, min.to_si_f64())?;
        let max_u = from_si_linear_clean(&self.parsed_unit, max.to_si_f64())?;

        let ci = DsiCoverageInterval::new(std_u, min_u, max_u, coverage_probability, distribution)?;

        self.coverage_interval = Some(ci);

        Ok(self)
    }

    /// Typed physical quantity stored in this record.
    #[inline]
    pub const fn value(&self) -> Q {
        self.value
    }

    /// Declared D-SI or UCUM unit string (`si:unit`).
    #[inline]
    pub fn unit(&self) -> &str {
        &self.unit
    }

    /// Optional human-readable label (`si:label`).
    #[inline]
    pub fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    /// Optional ISO-8601 timestamp (`si:dateTime`).
    #[inline]
    pub fn date_time(&self) -> Option<&str> {
        self.date_time.as_deref()
    }

    /// Optional GUM expanded uncertainty (`si:expandedUnc`) expressed in [`Self::unit`].
    #[inline]
    pub const fn expanded_uncertainty(&self) -> Option<&DsiExpandedUncertainty> {
        self.expanded_uncertainty.as_ref()
    }

    /// Optional JCGM 101 coverage interval (`si:coverageInterval`) expressed in [`Self::unit`].
    #[inline]
    pub const fn coverage_interval(&self) -> Option<&DsiCoverageInterval> {
        self.coverage_interval.as_ref()
    }

    /// Return the attached expanded uncertainty converted back into typed canonical SI `Q`.
    #[inline]
    pub fn expanded_uncertainty_quantity(&self) -> Option<Q> {
        self.expanded_uncertainty.as_ref().map(|eu| {
            let linear = linear_scale_of(&self.parsed_unit);
            Q::from_si_f64(linear.apply(eu.uncertainty))
        })
    }

    /// Return the attached coverage interval `(std_uncertainty, interval_min, interval_max)`
    /// converted back into typed canonical SI `Q`.
    #[inline]
    pub fn coverage_interval_quantities(&self) -> Option<(Q, Q, Q)> {
        self.coverage_interval.as_ref().map(|ci| {
            let linear = linear_scale_of(&self.parsed_unit);
            (
                Q::from_si_f64(linear.apply(ci.standard_uncertainty)),
                Q::from_si_f64(linear.apply(ci.interval_min)),
                Q::from_si_f64(linear.apply(ci.interval_max)),
            )
        })
    }

    /// Convert this typed record into a runtime-dimensioned [`DsiRealDyn`] losslessly.
    pub fn to_dynamic(&self) -> DsiRealDyn {
        DsiRealDyn {
            value: DynQuantity::from_quantity(self.value),
            unit: self.unit.clone(),
            parsed_unit: self.parsed_unit.clone(),
            label: self.label.clone(),
            date_time: self.date_time.clone(),
            expanded_uncertainty: self.expanded_uncertainty.clone(),
            coverage_interval: self.coverage_interval.clone(),
        }
    }

    /// Convert a runtime-dimensioned [`DsiRealDyn`] into a typed [`DsiReal<Q>`], verifying
    /// both physical dimension and nominal quantity kind.
    ///
    /// # Errors
    ///
    /// Returns [`DsiError::DimensionMismatch`] if `dyn_real` has an incompatible physical
    /// dimension, nominal quantity kind, or non-linear point kind (such as `\degreeCelsius`),
    /// [`DsiError::NonFinite`] if the value is non-finite or out of range for `Q`, or any
    /// uncertainty validation error.
    pub fn try_from_dynamic(dyn_real: &DsiRealDyn) -> Result<Self, DsiError> {
        if dyn_real
            .parsed_unit
            .offset()
            .is_some_and(|offset| offset != 0.0)
        {
            return Err(DsiError::DimensionMismatch {
                expected: Q::LABEL.to_owned(),
                actual: dyn_real.unit.clone(),
            });
        }

        let expected = Dimension::from_exponents(Q::dimension_exponents());

        if !expected.accepts_input(dyn_real.value.dimension())
            || !expected.accepts_input(dyn_real.parsed_unit.dimension())
        {
            return Err(DsiError::DimensionMismatch {
                expected: Q::LABEL.to_owned(),
                actual: dyn_real.unit.clone(),
            });
        }

        let dyn_kind = dyn_real.value.kind();
        let linear_kind = match dyn_kind {
            Some(QuantityKind::Temperature) if dyn_real.parsed_unit.offset() == Some(0.0) => {
                Some(QuantityKind::TemperatureDifference.type_id())
            }
            Some(
                QuantityKind::Temperature
                | QuantityKind::AbsolutePressure
                | QuantityKind::GaugePressure,
            ) => {
                return Err(DsiError::DimensionMismatch {
                    expected: Q::LABEL.to_owned(),
                    actual: dyn_real.unit.clone(),
                });
            }
            other => other.map(QuantityKind::type_id),
        };

        if expected == dyn_real.value.dimension()
            && !crate::parsing::accepts_kind(Q::wire_kind(), linear_kind)
        {
            return Err(DsiError::DimensionMismatch {
                expected: Q::LABEL.to_owned(),
                actual: dyn_real.unit.clone(),
            });
        }

        let si = dyn_real.value.si();

        if !si.is_finite() {
            return Err(DsiError::NonFinite);
        }

        let value = Q::from_si_f64(si);
        let stored = value.to_si_f64();

        if !stored.is_finite() || (si != 0.0 && stored == 0.0) {
            return Err(DsiError::NonFinite);
        }

        if let Some(ref eu) = dyn_real.expanded_uncertainty {
            eu.validate()?;
        }

        if let Some(ref ci) = dyn_real.coverage_interval {
            ci.validate()?;
        }

        Ok(Self {
            value,
            unit: dyn_real.unit.clone(),
            parsed_unit: dyn_real.parsed_unit.clone(),
            label: dyn_real.label.clone(),
            date_time: dyn_real.date_time.clone(),
            expanded_uncertainty: dyn_real.expanded_uncertainty.clone(),
            coverage_interval: dyn_real.coverage_interval.clone(),
        })
    }

    fn to_raw(&self) -> Result<RawDsiReal, DsiError> {
        let value = from_si_linear_clean(&self.parsed_unit, self.value.to_si_f64())?;

        if let Some(ref eu) = self.expanded_uncertainty {
            eu.validate()?;
        }

        if let Some(ref ci) = self.coverage_interval {
            ci.validate()?;
        }

        Ok(RawDsiReal {
            label: self.label.clone(),
            value,
            unit: self.unit.clone(),
            date_time: self.date_time.clone(),
            expanded_uncertainty: self.expanded_uncertainty.clone(),
            coverage_interval: self.coverage_interval.clone(),
        })
    }

    fn from_raw(raw: RawDsiReal) -> Result<Self, DsiError> {
        if !raw.value.is_finite() {
            return Err(DsiError::NonFinite);
        }

        let parsed_unit = parse_dsi_unit_for_quantity::<Q>(&raw.unit)?;
        let linear = linear_scale_of(&parsed_unit);
        let si = linear.apply(raw.value);

        if !si.is_finite() || (raw.value != 0.0 && si == 0.0) {
            return Err(DsiError::NonFinite);
        }

        let value = Q::from_si_f64(si);
        let stored = value.to_si_f64();

        if !stored.is_finite() || (si != 0.0 && stored == 0.0) {
            return Err(DsiError::NonFinite);
        }

        if let Some(ref eu) = raw.expanded_uncertainty {
            eu.validate()?;
        }

        if let Some(ref ci) = raw.coverage_interval {
            ci.validate()?;
        }

        Ok(Self {
            value,
            unit: raw.unit,
            parsed_unit,
            label: raw.label,
            date_time: raw.date_time,
            expanded_uncertainty: raw.expanded_uncertainty,
            coverage_interval: raw.coverage_interval,
        })
    }

    /// Serialize this record as canonical PTB/BIPM D-SI JSON wrapped in `{ "si:real": { ... } }`.
    ///
    /// # Errors
    ///
    /// Returns [`DsiError`] if the value or any attached uncertainty fails validation or JSON
    /// encoding fails.
    pub fn to_dsi_json(&self) -> Result<String, DsiError> {
        let raw = self.to_raw()?;
        raw_real_to_json_string(&raw)
    }

    /// Parse a PTB/BIPM D-SI JSON document (either wrapped `{ "si:real": { ... } }` or
    /// unwrapped `{ "si:value": ..., "si:unit": ... }`) into a typed [`DsiReal<Q>`].
    ///
    /// # Errors
    ///
    /// Returns [`DsiError::InvalidJson`] on malformed JSON or missing fields,
    /// [`DsiError::InvalidUnit`] on an invalid unit string, [`DsiError::DimensionMismatch`]
    /// when the declared unit does not match `Q`, or validation errors for non-finite values
    /// or invalid uncertainties.
    pub fn from_dsi_json(json: &str) -> Result<Self, DsiError> {
        let raw = parse_raw_real_from_json(json)?;
        Self::from_raw(raw)
    }

    /// Serialize this record as official PTB/BIPM D-SI XML
    /// (`<si:real xmlns:si="https://ptb.de/si">...</si:real>`).
    ///
    /// # Errors
    ///
    /// Returns [`DsiError`] if the value or any attached uncertainty fails validation.
    pub fn to_dsi_xml(&self) -> Result<String, DsiError> {
        let raw = self.to_raw()?;
        let mut out = String::new();
        write_raw_real_xml(&raw, true, &mut out)?;
        Ok(out)
    }

    /// Parse an official PTB/BIPM D-SI XML `<si:real>` document into a typed [`DsiReal<Q>`].
    ///
    /// # Errors
    ///
    /// Returns [`DsiError::InvalidXml`] on malformed XML, mismatched closing tags, or missing
    /// elements, [`DsiError::InvalidUnit`] on an unknown unit, [`DsiError::DimensionMismatch`]
    /// when the declared unit does not match `Q`, or validation errors for non-finite values
    /// or invalid uncertainties.
    pub fn from_dsi_xml(xml: &str) -> Result<Self, DsiError> {
        let raw = parse_raw_real_from_xml(xml)?;
        Self::from_raw(raw)
    }
}

/// Runtime-dimensioned PTB/BIPM Digital SI real measurement record (`si:real`) backed by
/// [`DynQuantity`].
///
/// Supports arbitrary linear SI/UCUM quantities as well as affine temperature points such as
/// `\degreeCelsius` and `"Cel"`, and converts losslessly to typed [`DsiReal<Q>`] records via
/// [`DsiReal::try_from_dynamic`] or [`Self::try_into_typed`].
#[derive(Clone, Debug, PartialEq)]
pub struct DsiRealDyn {
    value: DynQuantity,
    unit: String,
    parsed_unit: ParsedUcumUnit,
    label: Option<String>,
    date_time: Option<String>,
    expanded_uncertainty: Option<DsiExpandedUncertainty>,
    coverage_interval: Option<DsiCoverageInterval>,
}

impl DsiRealDyn {
    /// Construct a new [`DsiRealDyn`] in the canonical PTB D-SI backslash unit matching
    /// `value`'s dimension and optional nominal kind.
    ///
    /// # Errors
    ///
    /// Returns [`DsiError::NonFinite`] if `value` is not finite.
    pub fn new(value: DynQuantity) -> Result<Self, DsiError> {
        if !value.is_finite() {
            return Err(DsiError::NonFinite);
        }

        let unit = format_dsi_unit(value.dimension(), value.kind(), DsiUnitFormat::DsiBackslash);
        let parsed_unit = parse_dsi_unit_impl::<false>(&unit)?;

        Ok(Self {
            value,
            unit,
            parsed_unit,
            label: None,
            date_time: None,
            expanded_uncertainty: None,
            coverage_interval: None,
        })
    }

    /// Attach an optional human-readable `si:label` to this dynamic record.
    #[inline]
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }

    /// Attach an ISO-8601 `si:dateTime` timestamp string to this dynamic record.
    #[inline]
    pub fn with_date_time(mut self, date_time: impl Into<String>) -> Self {
        self.date_time = Some(date_time.into());
        self
    }

    /// Change the declared `si:unit` of this dynamic record, checking dimension and kind
    /// compatibility and rescaling any attached uncertainties into the new unit.
    ///
    /// # Errors
    ///
    /// Returns [`DsiError::InvalidUnit`] if `unit` is invalid, [`DsiError::DimensionMismatch`]
    /// if `unit` is incompatible with `self.value()`, or [`DsiError::NonFinite`] if converting
    /// values or uncertainties overflows `f64`.
    pub fn with_unit(mut self, unit: impl Into<String>) -> Result<Self, DsiError> {
        let new_unit = unit.into();
        let new_parsed = parse_dsi_unit_impl::<false>(&new_unit)?;

        if !self.value.dimension().accepts_input(new_parsed.dimension())
            && !new_parsed.dimension().accepts_input(self.value.dimension())
        {
            return Err(DsiError::DimensionMismatch {
                expected: self.unit.clone(),
                actual: new_unit,
            });
        }

        let is_temp_point = self.value.kind() == Some(QuantityKind::Temperature);

        if new_parsed.offset().is_some_and(|offset| offset != 0.0) && !is_temp_point {
            return Err(DsiError::DimensionMismatch {
                expected: self.unit.clone(),
                actual: new_unit,
            });
        }

        if let (Some(sk), Some(tk)) = (self.value.kind(), new_parsed.kind())
            && !(is_temp_point && tk == QuantityKind::Temperature)
            && !crate::parsing::accepts_kind(sk.type_id(), Some(tk.type_id()))
            && !crate::parsing::accepts_kind(tk.type_id(), Some(sk.type_id()))
        {
            return Err(DsiError::DimensionMismatch {
                expected: self.unit.clone(),
                actual: new_unit,
            });
        }

        let _ = from_si_value_clean(&new_parsed, self.value.si())?;

        if let Some(ref eu) = self.expanded_uncertainty {
            self.expanded_uncertainty = Some(rescale_expanded_uncertainty(
                eu,
                &self.parsed_unit,
                &new_parsed,
            )?);
        }

        if let Some(ref ci) = self.coverage_interval {
            self.coverage_interval = Some(rescale_coverage_interval(
                ci,
                &self.parsed_unit,
                &new_parsed,
                is_temp_point,
            )?);
        }

        self.unit = new_unit;
        self.parsed_unit = new_parsed;

        Ok(self)
    }

    /// Attach a validated [`DsiExpandedUncertainty`] expressed in [`Self::unit`].
    ///
    /// # Errors
    ///
    /// Returns any validation error reported by [`DsiExpandedUncertainty::validate`].
    pub fn with_expanded_uncertainty(
        mut self,
        expanded: DsiExpandedUncertainty,
    ) -> Result<Self, DsiError> {
        expanded.validate()?;
        self.expanded_uncertainty = Some(expanded);
        Ok(self)
    }

    /// Attach a validated [`DsiCoverageInterval`] expressed in [`Self::unit`].
    ///
    /// # Errors
    ///
    /// Returns any validation error reported by [`DsiCoverageInterval::validate`].
    pub fn with_coverage_interval(
        mut self,
        interval: DsiCoverageInterval,
    ) -> Result<Self, DsiError> {
        interval.validate()?;
        self.coverage_interval = Some(interval);
        Ok(self)
    }

    /// Underlying dynamic quantity stored in canonical SI units.
    #[inline]
    pub const fn value(&self) -> &DynQuantity {
        &self.value
    }

    /// Declared D-SI or UCUM unit string (`si:unit`).
    #[inline]
    pub fn unit(&self) -> &str {
        &self.unit
    }

    /// Optional human-readable label (`si:label`).
    #[inline]
    pub fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    /// Optional ISO-8601 timestamp (`si:dateTime`).
    #[inline]
    pub fn date_time(&self) -> Option<&str> {
        self.date_time.as_deref()
    }

    /// Optional GUM expanded uncertainty (`si:expandedUnc`) expressed in [`Self::unit`].
    #[inline]
    pub const fn expanded_uncertainty(&self) -> Option<&DsiExpandedUncertainty> {
        self.expanded_uncertainty.as_ref()
    }

    /// Optional JCGM 101 coverage interval (`si:coverageInterval`) expressed in [`Self::unit`].
    #[inline]
    pub const fn coverage_interval(&self) -> Option<&DsiCoverageInterval> {
        self.coverage_interval.as_ref()
    }

    /// Convert this dynamic record into a compile-time typed [`DsiReal<Q>`].
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`DsiReal::try_from_dynamic`].
    #[inline]
    pub fn try_into_typed<Q: PrefixedUnit + Coordinate>(&self) -> Result<DsiReal<Q>, DsiError> {
        DsiReal::try_from_dynamic(self)
    }

    fn to_raw(&self) -> Result<RawDsiReal, DsiError> {
        let value = from_si_value_clean(&self.parsed_unit, self.value.si())?;

        if let Some(ref eu) = self.expanded_uncertainty {
            eu.validate()?;
        }

        if let Some(ref ci) = self.coverage_interval {
            ci.validate()?;
        }

        Ok(RawDsiReal {
            label: self.label.clone(),
            value,
            unit: self.unit.clone(),
            date_time: self.date_time.clone(),
            expanded_uncertainty: self.expanded_uncertainty.clone(),
            coverage_interval: self.coverage_interval.clone(),
        })
    }

    fn from_raw(raw: RawDsiReal) -> Result<Self, DsiError> {
        if !raw.value.is_finite() {
            return Err(DsiError::NonFinite);
        }

        let parsed_unit = parse_dsi_unit_impl::<false>(&raw.unit)?;
        let linear = linear_scale_of(&parsed_unit);
        let scaled = linear.apply(raw.value);
        let si = match parsed_unit.offset() {
            Some(offset) if offset != 0.0 => scaled + offset,
            _ => scaled,
        };

        if !si.is_finite() || (raw.value != 0.0 && scaled == 0.0) {
            return Err(DsiError::NonFinite);
        }

        let value = if let Some(kind) = parsed_unit.kind() {
            DynQuantity::from_kind(si, kind)
        } else {
            DynQuantity::from_si(si, parsed_unit.dimension())
        };

        if let Some(ref eu) = raw.expanded_uncertainty {
            eu.validate()?;
        }

        if let Some(ref ci) = raw.coverage_interval {
            ci.validate()?;
        }

        Ok(Self {
            value,
            unit: raw.unit,
            parsed_unit,
            label: raw.label,
            date_time: raw.date_time,
            expanded_uncertainty: raw.expanded_uncertainty,
            coverage_interval: raw.coverage_interval,
        })
    }

    /// Serialize this dynamic record as canonical PTB/BIPM D-SI JSON.
    ///
    /// # Errors
    ///
    /// Returns [`DsiError`] if the value or uncertainties fail validation or JSON encoding fails.
    pub fn to_dsi_json(&self) -> Result<String, DsiError> {
        let raw = self.to_raw()?;
        raw_real_to_json_string(&raw)
    }

    /// Parse a PTB/BIPM D-SI JSON document (wrapped or unwrapped) into a [`DsiRealDyn`].
    ///
    /// # Errors
    ///
    /// Returns [`DsiError::InvalidJson`] on malformed JSON or missing fields,
    /// [`DsiError::InvalidUnit`] on an invalid unit string, or validation errors for
    /// non-finite values or invalid uncertainties.
    pub fn from_dsi_json(json: &str) -> Result<Self, DsiError> {
        let raw = parse_raw_real_from_json(json)?;
        Self::from_raw(raw)
    }

    /// Serialize this dynamic record as official PTB/BIPM D-SI XML.
    ///
    /// # Errors
    ///
    /// Returns [`DsiError`] if the value or uncertainties fail validation.
    pub fn to_dsi_xml(&self) -> Result<String, DsiError> {
        let raw = self.to_raw()?;
        let mut out = String::new();
        write_raw_real_xml(&raw, true, &mut out)?;
        Ok(out)
    }

    /// Parse an official PTB/BIPM D-SI XML `<si:real>` document into a [`DsiRealDyn`].
    ///
    /// # Errors
    ///
    /// Returns [`DsiError::InvalidXml`] on malformed XML or missing elements,
    /// [`DsiError::InvalidUnit`] on an invalid unit string, or validation errors for
    /// non-finite values or invalid uncertainties.
    pub fn from_dsi_xml(xml: &str) -> Result<Self, DsiError> {
        let raw = parse_raw_real_from_xml(xml)?;
        Self::from_raw(raw)
    }
}

/// Ordered list of typed PTB/BIPM Digital SI real measurement records (`si:realList`).
#[derive(Clone, Debug, PartialEq)]
pub struct DsiRealList<Q: PrefixedUnit + Coordinate> {
    /// Optional list-level label (`si:label`).
    pub label: Option<String>,
    /// Member typed measurement records (`si:real`).
    pub items: Vec<DsiReal<Q>>,
}

impl<Q: PrefixedUnit + Coordinate> DsiRealList<Q> {
    /// Construct a new [`DsiRealList<Q>`] from a vector of typed [`DsiReal<Q>`] records.
    #[inline]
    pub const fn new(items: Vec<DsiReal<Q>>) -> Self {
        Self { label: None, items }
    }

    /// Attach an optional list-level `si:label`.
    #[inline]
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }

    /// Optional list-level label (`si:label`).
    #[inline]
    pub fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    /// Slice of member [`DsiReal<Q>`] records.
    #[inline]
    pub fn items(&self) -> &[DsiReal<Q>] {
        &self.items
    }

    /// Number of member records in this list.
    #[inline]
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// Returns `true` when this list contains no records.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Serialize this list as canonical PTB/BIPM D-SI JSON
    /// (`{ "si:realList": { "si:real": [...] } }`).
    ///
    /// # Errors
    ///
    /// Returns [`DsiError`] if any member record fails validation or JSON serialization fails.
    pub fn to_dsi_json(&self) -> Result<String, DsiError> {
        real_list_to_json_string(self.label.as_deref(), &self.items, DsiReal::to_raw)
    }

    /// Parse a PTB/BIPM D-SI JSON list (`{ "si:realList": { "si:real": [...] } }` or unwrapped)
    /// into a [`DsiRealList<Q>`].
    ///
    /// # Errors
    ///
    /// Returns [`DsiError`] if the JSON structure is invalid or any member record fails unit,
    /// dimension, kind, or uncertainty validation.
    pub fn from_dsi_json(json: &str) -> Result<Self, DsiError> {
        let (label, items) = parse_real_list_from_json(json, DsiReal::<Q>::from_raw)?;
        Ok(Self { label, items })
    }

    /// Serialize this list as official PTB/BIPM D-SI XML
    /// (`<si:realList xmlns:si="https://ptb.de/si">...</si:realList>`).
    ///
    /// # Errors
    ///
    /// Returns [`DsiError`] if any member record fails validation.
    pub fn to_dsi_xml(&self) -> Result<String, DsiError> {
        write_real_list_xml(self.label.as_deref(), &self.items, DsiReal::to_raw)
    }

    /// Parse an official PTB/BIPM D-SI XML `<si:realList>` document into a [`DsiRealList<Q>`].
    ///
    /// # Errors
    ///
    /// Returns [`DsiError`] if the XML is malformed, the root element is not `si:realList`, or
    /// any member `<si:real>` element fails validation.
    pub fn from_dsi_xml(xml: &str) -> Result<Self, DsiError> {
        let (label, items) = parse_real_list_from_xml(xml, DsiReal::<Q>::from_raw)?;
        Ok(Self { label, items })
    }
}
