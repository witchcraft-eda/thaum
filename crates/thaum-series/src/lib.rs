#![cfg_attr(not(feature = "std"), no_std)]
#![doc = include_str!("../README.md")]
#![deny(missing_docs)]
#![forbid(unsafe_code)]

extern crate alloc;

#[cfg(all(test, not(feature = "std")))]
extern crate std;

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::marker::PhantomData;

use broomstick_sum::sum_mapped;
use thaum::conversion::{LinearScale, scale_from_prefix_exact, scale_to_prefix_exact};
use thaum::format::{normalize_ascii_unit_symbol, normalize_zero, try_roundtrip_value};
use thaum::parsing::{Dimension, ParsedUnit};
use thaum::{
    Coordinate, DisplayUnit, PrefixedUnit, Reading, RealScalar, StaticUnit, Unit,
    select_ascii_prefix_exact, select_ascii_prefix_exact_f32,
};
use thaum::{ParseQuantityError, SiPrefix};

mod corners;
mod dataset;
mod digital;
mod eye;
mod pyramid;
mod runtime;
mod trace;
pub use corners::{CornerSeries, CornerTag, EnvelopeBand, EnvelopePyramids, TaggedTrace};
pub use dataset::{Dataset, SharedTrace};
pub use digital::{
    DigitalFormat, DigitalSegment, DigitalTrack, DigitalTransition, LogicBit, LogicValue,
};
pub use eye::{
    EyeGrid, EyeGridOptions, EyeOpening, Pam4EyeGrid, Pam4EyeMetrics, Pam4EyeOptions, Pam4SubEye,
};
pub use pyramid::{EnvelopeColumn, PyramidBucket, WaveformPyramid};
pub use runtime::{SeriesUnit, UnitSeries};
pub use thaum::Slope;
pub use trace::{EdgeDirection, Trace, TraceError, TraceRef, align_traces, check_axis};

/// A failed conversion or integration, with sample indices in storage order.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SeriesError {
    /// Underlying trace validation or interpolation failure.
    #[error(transparent)]
    InvalidTrace(#[from] TraceError),
    /// Two traces have different axis coordinates at the same sample index.
    #[error("axis coordinates differ at sample {index}")]
    AxisMismatch {
        /// Zero-based index of the first mismatching sample.
        index: usize,
    },
    /// A computed or converted sample falls outside the representable range.
    #[error("result at sample {index} is outside the representable range")]
    SampleRange {
        /// Zero-based index of the out-of-range sample.
        index: usize,
    },
    /// Sample count does not match the number of axis coordinates.
    #[error("expected {samples} coordinates, got {coordinates}")]
    LengthMismatch {
        /// Number of samples.
        samples: usize,
        /// Number of axis coordinates.
        coordinates: usize,
    },
    /// Allocating a temporary buffer for time coordinates failed.
    #[error("unable to allocate {samples} time coordinates")]
    Allocation {
        /// Number of time coordinates requested.
        samples: usize,
    },
    /// Converting a sample to the requested unit failed.
    #[error("sample {index}: {source}")]
    Conversion {
        /// Zero-based index of the failing sample.
        index: usize,
        /// Underlying unit conversion error.
        #[source]
        source: thaum::ReadingError,
    },
    /// Caller-supplied output buffer length does not match the series length.
    #[error("expected an output buffer of length {expected}, got {actual}")]
    OutputLength {
        /// Required output buffer length.
        expected: usize,
        /// Provided output buffer length.
        actual: usize,
    },
    /// Numerical quadrature failed.
    #[error("integration failed: {0}")]
    Integration(#[from] broomstick_quadrature::Error),
}

#[inline]
fn normalize_zero_slice(values: &mut [f64]) {
    for v in values {
        if *v == 0.0 {
            *v = 0.0;
        }
    }
}

#[inline]
fn max_finite_abs(values: &[f64]) -> f64 {
    if broomstick_simd::all_finite(values) {
        broomstick_simd::min_max(values).map_or(0.0, |(lo, hi)| lo.abs().max(hi.abs()))
    } else {
        values
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .map(f64::abs)
            .fold(0.0_f64, f64::max)
    }
}

fn canonicalize_prefix(prefix: &str) -> Result<(String, i8), ParseQuantityError> {
    if prefix.is_empty() {
        return Ok((String::new(), 0));
    }
    let parsed = SiPrefix::from_symbol(prefix).ok_or_else(|| {
        ParseQuantityError::new(format!("unknown SI prefix '{prefix}' in series header"))
    })?;
    Ok((parsed.ascii_symbol().to_string(), parsed.exponent()))
}

fn validate_all_finite(values: &[f64]) -> Result<(), ParseQuantityError> {
    if broomstick_simd::all_finite(values) {
        return Ok(());
    }
    let idx = values
        .iter()
        .position(|v| !v.is_finite())
        .expect("all_finite returned false so at least one element is non-finite");
    Err(ParseQuantityError::new(format!(
        "series contains non-finite value at index {idx}"
    )))
}

/// Use a shared prefix only if every finite reading converts back exactly in `f64`.
fn auto_scaled_values(si_values: &[f64], prefixable: bool) -> (&'static str, Vec<f64>) {
    let unscaled = || ("", si_values.iter().copied().map(normalize_zero).collect());
    if !prefixable {
        return unscaled();
    }
    let (_, sym, exp) = select_ascii_prefix_exact(max_finite_abs(si_values));
    if exp == 0 {
        return unscaled();
    }
    let mut values = Vec::with_capacity(si_values.len());
    for &si in si_values {
        if si == 0.0 || !si.is_finite() {
            values.push(normalize_zero(si));
            continue;
        }
        let approx = scale_to_prefix_exact(si, exp);
        let Some(value) = try_roundtrip_value(si, approx, |candidate| {
            scale_from_prefix_exact(candidate, exp)
        }) else {
            return unscaled();
        };
        values.push(value);
    }
    (sym, values)
}

/// Precision-aware auto-scaling: for `f32` quantities, select prefix and roundtrip at `f32`
/// precision so values like `1.0_f32 * millimeter` store cleanly as `1.0 mm` instead of
/// `1.0000000474974513 mm`, while still keeping unrepresentable `f64` inputs intact for
/// downstream `validate_readings` error reporting.
fn auto_scaled_values_for<Q: PrefixedUnit>(si_values: &[f64]) -> (&'static str, Vec<f64>) {
    let is_f32 = core::mem::size_of::<Q>() == core::mem::size_of::<f32>();
    if !is_f32 {
        return auto_scaled_values(si_values, Q::WIRE_PREFIXABLE);
    }
    let unscaled = || ("", si_values.iter().copied().map(normalize_zero).collect());
    if !Q::WIRE_PREFIXABLE {
        return unscaled();
    }
    let max_abs = max_finite_abs(si_values);
    let max_f32 = max_abs as f32;
    if !max_f32.is_finite() || (max_abs != 0.0 && max_f32 == 0.0) {
        return unscaled();
    }
    let (_, sym, exp) = select_ascii_prefix_exact_f32(max_f32);
    if exp == 0 {
        return unscaled();
    }
    let mut values = Vec::with_capacity(si_values.len());
    for &si in si_values {
        if si == 0.0 || !si.is_finite() {
            values.push(normalize_zero(si));
            continue;
        }
        let si_f32 = si as f32;
        if !si_f32.is_finite() || si_f32 == 0.0 {
            return unscaled();
        }
        let approx = scale_to_prefix_exact(f64::from(si_f32), exp);
        let snapped = f64::from(approx as f32);
        let chosen = if snapped.is_finite()
            && (scale_from_prefix_exact(snapped, exp) as f32).to_bits() == si_f32.to_bits()
        {
            snapped
        } else if approx.is_finite()
            && (scale_from_prefix_exact(approx, exp) as f32).to_bits() == si_f32.to_bits()
        {
            approx
        } else {
            return unscaled();
        };
        values.push(normalize_zero(chosen));
    }
    (sym, values)
}

fn validate_conversion(
    values: &[f64],
    convert: impl Fn(f64) -> f64,
) -> Result<(), ParseQuantityError> {
    for (idx, &value) in values.iter().enumerate() {
        let converted = convert(value);
        if !converted.is_finite() || (value != 0.0 && converted == 0.0) {
            return Err(ParseQuantityError::new(format!(
                "series value at index {idx} is outside the representable range"
            )));
        }
    }
    Ok(())
}

fn resolve_si_header(
    prefix: &str,
    unit: &str,
) -> Result<(String, String, ParsedUnit), ParseQuantityError> {
    let unit_trimmed = unit.trim();
    if unit_trimmed.is_empty() {
        return Err(ParseQuantityError::new(
            "series header must declare a non-empty unit",
        ));
    }
    let (canon_prefix, _exp10) = canonicalize_prefix(prefix.trim())?;
    let parsed = if canon_prefix.is_empty() {
        ParsedUnit::parse(unit_trimmed)?
    } else {
        if !thaum::conversion::is_prefixable_symbol(unit_trimmed) {
            return Err(ParseQuantityError::new(format!(
                "unit '{unit_trimmed}' does not accept a separate SI prefix"
            )));
        }
        let combined = format!("{canon_prefix}{unit_trimmed}");
        ParsedUnit::parse(&combined).map_err(|_| {
            ParseQuantityError::new(format!(
                "invalid prefix '{prefix}' for unit '{unit_trimmed}' in series header"
            ))
        })?
    };
    let canon_unit = normalize_ascii_unit_symbol(unit_trimmed);
    Ok((canon_prefix, canon_unit, parsed))
}

fn converted(values: &[f64], scale: LinearScale) -> Vec<f64> {
    let mut out = vec![0.0; values.len()];
    thaum_simd::convert_slice(values, scale, &mut out).expect("same-length output");
    out
}

fn is_explicit_temperature_delta(unit: &str) -> bool {
    let trimmed = unit.trim();
    trimmed.contains("delta_") || trimmed.contains('Δ') || trimmed.contains('δ')
}

/// Bulk physical quantity array serialized with an explicit `{ prefix, unit, values }` header.
///
/// Values stay in the declared scale. For example, a reading of 2 mV is stored as
/// `2.0` with prefix `"m"` and unit `"V"`. Reading it as a quantity converts it
/// to SI using the precision of `Q`.
#[derive(Clone, Debug, PartialEq)]
pub struct PrefixedSeries<Q> {
    prefix: String,
    unit: String,
    values: Vec<f64>,
    conversion: LinearScale,
    _marker: PhantomData<fn() -> Q>,
}

impl<Q: PrefixedUnit + Coordinate> PrefixedSeries<Q> {
    /// Store the raw readings under one shared unit header, without first
    /// rounding the samples through the canonical representation of `Q`.
    /// Application-defined symbols require a local catalog. For those units
    /// the series uses a portable SI header and converts the samples once.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any reading is non-finite, underflows to zero
    /// or overflows when converted to SI or narrowed to `Q`, or if the derived unit
    /// header fails validation.
    ///
    /// ```
    /// use thaum::f32::*;
    /// use thaum_series::PrefixedSeries;
    /// let values = [millimeter.reading(127.0), millimeter.reading(251.0)];
    /// let series = PrefixedSeries::from_readings(&values)?;
    /// assert_eq!(series.unit_label(), "mm");
    /// assert!(series.iter_readings(millimeter).eq(values));
    /// # Ok::<(), thaum::ParseQuantityError>(())
    /// ```
    pub fn from_readings<S: StaticUnit + DisplayUnit>(
        readings: &[Reading<Q, S>],
    ) -> Result<Self, ParseQuantityError> {
        if S::LOCAL {
            let si: Vec<_> = readings
                .iter()
                .enumerate()
                .map(|(i, r)| {
                    let raw = r.raw().to_f64();
                    let value = r.unit().conversion().apply(raw);
                    if raw != 0.0 && value == 0.0 {
                        return Err(ParseQuantityError::new(format!(
                            "series value at index {i} underflows in SI"
                        )));
                    }
                    Ok(value)
                })
                .collect::<Result<_, _>>()?;
            return Self::try_from_si_slice(&si);
        }

        let symbol = normalize_ascii_unit_symbol(&S::SPEC.to_string());
        let (prefix, unit) = symbol
            .strip_suffix(Q::WIRE_BASE_UNIT)
            .filter(|prefix| Q::WIRE_PREFIXABLE && SiPrefix::from_symbol(prefix).is_some())
            .map_or(("", symbol.as_str()), |prefix| (prefix, Q::WIRE_BASE_UNIT));
        let values = readings.iter().map(|r| r.raw().to_f64()).collect();
        Self::from_parts(prefix, unit, values)
    }

    /// Convert lazily. Each error includes the original zero-based sample index,
    /// even when the iterator is consumed from the back.
    pub fn try_iter_readings<S: StaticUnit>(
        &self,
        unit: Unit<Q, S>,
    ) -> impl ExactSizeIterator<Item = Result<Reading<Q, S>, SeriesError>> + DoubleEndedIterator + '_
    {
        let source = self.conversion;
        let target = unit.conversion();

        self.values.iter().enumerate().map(move |(index, &raw)| {
            source
                .try_convert_to(raw, target)
                .map(|value| unit.reading(value))
                .map_err(|source| SeriesError::Conversion { index, source })
        })
    }

    /// Collect checked readings without an intermediate SI buffer.
    ///
    /// # Errors
    ///
    /// Returns [`SeriesError::Conversion`] if any sample cannot be converted to `unit`
    /// within `Q`'s representable range.
    pub fn try_readings<S: StaticUnit>(
        &self,
        unit: Unit<Q, S>,
    ) -> Result<Vec<Reading<Q, S>>, SeriesError> {
        self.try_iter_readings(unit).collect()
    }

    /// Write numbers in the requested scale into an existing buffer.
    /// Validation runs before any writes. On error the output is unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`SeriesError::OutputLength`] if `output.len() != self.len()`, or
    /// [`SeriesError::Conversion`] if any sample cannot be converted to `unit` within
    /// `Q`'s representable range.
    pub fn try_convert_into<S: StaticUnit>(
        &self,
        unit: Unit<Q, S>,
        output: &mut [Q::Scalar],
    ) -> Result<(), SeriesError> {
        if output.len() != self.len() {
            return Err(SeriesError::OutputLength {
                expected: self.len(),
                actual: output.len(),
            });
        }

        self.try_iter_readings(unit)
            .try_for_each(|r| r.map(|_| ()))?;
        for (out, reading) in output.iter_mut().zip(self.iter_readings(unit)) {
            *out = reading.raw();
        }
        Ok(())
    }

    /// Unchecked conversion can overflow or underflow. Use [`Self::try_iter_readings`]
    /// to reject unrepresentable numbers.
    ///
    /// Visit samples in a chosen static scale. Matching scales preserve raw
    /// readings. Other conversions round only when narrowed to `Q`'s precision.
    pub fn iter_readings<S: StaticUnit>(
        &self,
        unit: Unit<Q, S>,
    ) -> impl ExactSizeIterator<Item = Reading<Q, S>> + DoubleEndedIterator + '_ {
        let source = self.conversion;
        let target = unit.conversion();

        self.values
            .iter()
            .map(move |&raw| unit.reading(Q::Scalar::from_f64(source.convert_to(raw, target))))
    }
}

impl<Q: PrefixedUnit> Default for PrefixedSeries<Q> {
    fn default() -> Self {
        Self {
            prefix: String::new(),
            unit: Q::WIRE_BASE_UNIT.to_string(),
            values: Vec::new(),
            conversion: LinearScale::Multiply(1.0),
            _marker: PhantomData,
        }
    }
}

impl<Q: PrefixedUnit> PrefixedSeries<Q> {
    /// Import a project-specific unit expression under a portable SI header.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if `label` cannot be resolved for `Q` in `catalog`,
    /// or if any value is non-finite or overflows/underflows `Q`'s representable range.
    pub fn from_catalog(
        catalog: &thaum::Catalog,
        label: &str,
        values: &[f64],
    ) -> Result<Self, ParseQuantityError> {
        let scale = catalog.linear_scale::<Q>(label)?;
        validate_conversion(values, |v| scale.apply(v))?;
        Self::try_from_si_slice(&converted(values, scale))
    }

    /// Create an empty series using `Q`'s canonical base wire unit.
    pub fn empty() -> Self {
        Self::default()
    }

    /// Build a serializable series, rejecting non-finite readings at their original indices.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any quantity is non-finite or outside `Q`'s
    /// representable range after scaling.
    pub fn try_from_quantities(qs: &[Q]) -> Result<Self, ParseQuantityError> {
        let si: Vec<_> = qs.iter().map(|q| q.to_si_f64()).collect();
        Self::try_from_si_slice(&si)
    }

    /// Build a serializable SI series. Reject non-finite readings and values
    /// that overflow or underflow the precision of `Q`.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any sample is non-finite or overflows/underflows
    /// `Q`'s representable range.
    pub fn try_from_si_slice(si_values: &[f64]) -> Result<Self, ParseQuantityError> {
        let series = Self::from_si_slice(si_values);
        series.validate_readings()?;
        Ok(series)
    }

    /// Build a series from typed quantities. The largest magnitude determines
    /// the candidate prefix. If any finite sample would change when converted
    /// back to SI, the whole series stays in SI.
    ///
    /// Non-finite readings are retained in memory. Use [`Self::try_from_quantities`]
    /// to reject them before serialization.
    pub fn from_quantities(qs: &[Q]) -> Self {
        let si: Vec<f64> = qs.iter().map(|q| q.to_si_f64()).collect();
        Self::from_si_slice(&si)
    }

    /// Build a series from canonical SI `f64` values using the same lossless
    /// prefix selection as [`Self::from_quantities`].
    /// Non-finite samples are retained but cannot be serialized. Use
    /// [`Self::try_from_si_slice`] to check them on input.
    pub fn from_si_slice(si_values: &[f64]) -> Self {
        let (prefix, values) = auto_scaled_values_for::<Q>(si_values);
        Self {
            conversion: LinearScale::decimal(
                SiPrefix::from_symbol(prefix).map_or(0, SiPrefix::exponent),
            ),
            prefix: prefix.to_string(),
            unit: Q::WIRE_BASE_UNIT.to_string(),
            values,
            _marker: PhantomData,
        }
    }

    /// Build a compact engineering-prefixed series chosen from the peak magnitude,
    /// allowing ≤1 ULP decimal scaling on computed waveforms (unlike [`Self::try_from_quantities`]
    /// which falls back to unprefixed SI whenever any sample differs by 1 ULP).
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any quantity is non-finite or outside `Q`'s
    /// representable range.
    pub fn from_quantities_engineering(qs: &[Q]) -> Result<Self, ParseQuantityError> {
        let si: Vec<f64> = qs.iter().map(|q| q.to_si_f64()).collect();
        Self::from_si_engineering(&si)
    }

    /// Build an engineering-prefixed series from canonical SI values, selecting a
    /// shared SI prefix from the peak magnitude when `Q::WIRE_PREFIXABLE` and no sample
    /// overflows or underflows under that prefix.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any sample is non-finite or outside `Q`'s
    /// representable range.
    pub fn from_si_engineering(si_values: &[f64]) -> Result<Self, ParseQuantityError> {
        validate_all_finite(si_values)?;
        if !Q::WIRE_PREFIXABLE || si_values.is_empty() {
            return Self::try_from_si_slice(si_values);
        }
        let (_, sym, exp) = select_ascii_prefix_exact(max_finite_abs(si_values));
        if exp == 0 {
            return Self::try_from_si_slice(si_values);
        }
        let prefix = SiPrefix::from_symbol(sym);
        let mut scaled = converted(si_values, LinearScale::decimal(exp).inverse());
        normalize_zero_slice(&mut scaled);
        let ok = si_values
            .iter()
            .zip(&scaled)
            .all(|(&si, &v)| v.is_finite() && (si == 0.0 || v != 0.0));
        if !ok {
            return Self::try_from_si_slice(si_values);
        }
        let prefix_str = prefix.map(SiPrefix::ascii_symbol).unwrap_or("");
        Self::from_parts(prefix_str, Q::WIRE_BASE_UNIT, scaled)
    }

    /// Build a series from typed quantities using an explicit SI prefix (e.g. `Some(SiPrefix::Nano)`).
    /// Applying a requested prefix can round individual samples. Use
    /// [`Self::try_from_quantities`] to preserve all finite SI readings.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if a prefix is supplied for a non-prefixable unit,
    /// if any sample is non-finite, or if any sample overflows or underflows under the
    /// requested prefix or `Q`'s representable range.
    pub fn from_quantities_with_prefix(
        qs: &[Q],
        prefix: Option<SiPrefix>,
    ) -> Result<Self, ParseQuantityError> {
        let prefix_str = prefix.map(SiPrefix::ascii_symbol).unwrap_or("");
        let exp10 = prefix.map(SiPrefix::exponent).unwrap_or(0);
        if prefix.is_some() && !Q::WIRE_PREFIXABLE {
            return Err(ParseQuantityError::new(format!(
                "{} does not accept a separate prefix",
                Q::WIRE_BASE_UNIT
            )));
        }
        let si_values: Vec<f64> = qs.iter().map(|q| q.to_si_f64()).collect();
        validate_all_finite(&si_values)?;
        let mut values = converted(&si_values, LinearScale::decimal(exp10).inverse());
        normalize_zero_slice(&mut values);
        if let Some(idx) = si_values
            .iter()
            .zip(&values)
            .position(|(&si, &v)| !v.is_finite() || (si != 0.0 && v == 0.0))
        {
            return Err(ParseQuantityError::new(format!(
                "series value at index {idx} is outside the representable range in {prefix_str}{}",
                Q::WIRE_BASE_UNIT
            )));
        }
        Self::from_parts(prefix_str, Q::WIRE_BASE_UNIT, values)
    }

    // On the wire, a bare temperature header (including parenthesized or exponent-1
    // spellings such as "(K)" or "K^1") always denotes points. Only an explicit
    // delta header (`delta_K`, `delta_mK`, `ΔK`, etc.) can be read as a difference.
    fn from_wire(prefix: &str, unit: &str, values: Vec<f64>) -> Result<Self, ParseQuantityError> {
        let expected = Dimension::from_exponents(Q::dimension_exponents());
        if thaum::parsing::temperature_conversion(&format!("{}{}", prefix.trim(), unit.trim()))
            .is_ok()
            || (expected == Dimension::TEMPERATURE && !is_explicit_temperature_delta(unit))
        {
            return Err(ParseQuantityError::new(
                "a temperature point cannot be used as a difference, use an explicit delta unit",
            ));
        }
        Self::from_parts(prefix, unit, values)
    }

    /// Construct and strictly validate a series from explicit `(prefix, unit, values)`.
    /// For temperature differences a kelvin header is made explicit, e.g.
    /// `("m", "K")` becomes `("", "delta_mK")` to preserve its meaning on the wire.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if `unit` is empty, `prefix` is unknown or disallowed
    /// for `unit`, the parsed dimension does not match `Q`, the unit scale is unrepresentable,
    /// or any sample is non-finite or outside `Q`'s representable range.
    pub fn from_parts(
        prefix: impl AsRef<str>,
        unit: impl AsRef<str>,
        values: Vec<f64>,
    ) -> Result<Self, ParseQuantityError> {
        let (mut canon_prefix, mut canon_unit, parsed) =
            resolve_si_header(prefix.as_ref(), unit.as_ref())?;
        let expected = Dimension::from_exponents(Q::dimension_exponents());
        parsed.check_quantity::<Q>(&format!("{canon_prefix}{canon_unit}"))?;
        if !parsed.scale.is_finite() || parsed.scale <= 0.0 {
            return Err(ParseQuantityError::new(
                "series unit scale is outside the representable range",
            ));
        }
        // A bare kelvin symbol is a point in UnitSeries. A typed linear
        // temperature is always a difference, even with an explicit K header.
        if expected == Dimension::TEMPERATURE
            && thaum::parsing::temperature_scale(&canon_unit).is_ok_and(|(_, offset)| offset == 0.0)
        {
            canon_unit = format!("delta_{canon_prefix}{canon_unit}");
            canon_prefix.clear();
        }
        let series = Self {
            conversion: parsed.conversion(),
            prefix: canon_prefix,
            unit: canon_unit,
            values,
            _marker: PhantomData,
        };
        series.validate_readings()?;
        Ok(series)
    }

    // A finite f64 reading can overflow or disappear when narrowed to f32.
    // Apply the same range check on input and on serialization of unchecked data.
    fn validate_readings(&self) -> Result<(), ParseQuantityError> {
        validate_all_finite(&self.values)?;
        validate_conversion(&self.values, |v| {
            Q::from_si_f64(self.conversion.apply(v)).to_si_f64()
        })
    }

    /// Prefix token (e.g. `"n"`, `"u"`, `"M"`, or `""`).
    #[inline]
    pub fn prefix(&self) -> &str {
        &self.prefix
    }

    /// Base unit token (e.g. `"s"`, `"V"`, `"Hz"`, `"m"`, `"deg"`).
    #[inline]
    pub fn unit(&self) -> &str {
        &self.unit
    }

    /// Combined wire unit string (`format!("{}{}", self.prefix, self.unit)`).
    pub fn unit_label(&self) -> String {
        format!("{}{}", self.prefix, self.unit)
    }

    /// Decimal exponent `10^exp10` of the prefix (`0` for empty prefix, `-9` for `"n"`, etc.).
    pub fn exp10(&self) -> i8 {
        SiPrefix::from_symbol(&self.prefix).map_or(0, SiPrefix::exponent)
    }

    /// Borrow the scaled values as stored in `(self.prefix, self.unit)`.
    #[inline]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Consume the series and return its backing raw scaled `Vec<f64>` without copying.
    #[inline]
    pub fn into_values(self) -> Vec<f64> {
        self.values
    }

    /// Number of samples stored in the series.
    #[inline]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Returns `true` if the series contains no samples.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Write SI readings into caller storage. Reject a length mismatch before writing.
    ///
    /// # Errors
    ///
    /// Returns [`thaum::ShapeError`] if `out.len() != self.len()`.
    pub fn copy_si_into(&self, out: &mut [f64]) -> Result<(), thaum::ShapeError> {
        thaum_simd::convert_slice(&self.values, self.conversion, out)
    }

    /// Convert all elements into canonical SI values.
    pub fn to_si_vec(&self) -> Vec<f64> {
        converted(&self.values, self.conversion)
    }

    /// Visit SI readings in storage order without allocating.
    pub fn iter_si(&self) -> impl ExactSizeIterator<Item = f64> + DoubleEndedIterator + '_ {
        self.values.iter().map(|&v| self.conversion.apply(v))
    }

    /// Visit typed readings without allocating.
    pub fn iter_quantities(&self) -> impl ExactSizeIterator<Item = Q> + DoubleEndedIterator + '_ {
        self.iter_si().map(Q::from_si_f64)
    }

    /// Convert all elements into typed quantities.
    pub fn to_quantities(&self) -> Vec<Q> {
        self.iter_quantities().collect()
    }

    /// Get the `index`-th value in canonical SI.
    pub fn get_si(&self, index: usize) -> Option<f64> {
        self.values.get(index).map(|&v| self.conversion.apply(v))
    }

    /// Get the `index`-th value as a typed quantity.
    pub fn get_quantity(&self, index: usize) -> Option<Q> {
        self.get_si(index).map(Q::from_si_f64)
    }

    /// Mean in the sample quantity kind, or none for an empty trace.
    pub fn mean(&self) -> Option<Q> {
        self.mean_si().map(Q::from_si_f64)
    }

    /// Root mean square for linear samples, or none for an empty trace.
    pub fn rms(&self) -> Option<Q>
    where
        Q: thaum::Coordinate,
    {
        self.rms_si().map(Q::from_si_f64)
    }

    /// Integrate in sample order with the trapezoidal rule. The product
    /// of sample kind and time determines the result, e.g. power yields energy.
    ///
    /// # Errors
    ///
    /// Returns [`SeriesError::LengthMismatch`] if `time.len() != self.len()`,
    /// [`SeriesError::Allocation`] if allocating the SI time buffer fails, or
    /// [`SeriesError::Integration`] if trapezoidal quadrature fails.
    pub fn integrate(
        &self,
        time: &PrefixedSeries<thaum::f64::Time>,
    ) -> Result<Q::Output, SeriesError>
    where
        Q: thaum::Coordinate<Scalar = f64> + core::ops::Mul<thaum::f64::Time>,
        Q::Output: thaum::Coordinate<Scalar = f64>,
    {
        self.check_axis(time.len())?;
        let mut converted = Vec::new();
        let axis = if time.conversion == LinearScale::Multiply(1.0) {
            time.values()
        } else {
            converted
                .try_reserve_exact(time.len())
                .map_err(|_| SeriesError::Allocation {
                    samples: time.len(),
                })?;
            converted.extend(time.iter_si());
            &converted
        };

        self.trapezoidal_integral_si(axis)
            .map(thaum::Coordinate::from_si)
    }

    fn check_axis(&self, coordinates: usize) -> Result<(), SeriesError> {
        if coordinates != self.len() {
            return Err(SeriesError::LengthMismatch {
                samples: self.len(),
                coordinates,
            });
        }
        Ok(())
    }

    /// Arithmetic mean of the series in canonical SI units, accumulated via 4-lane
    /// [`broomstick_sum::BlockedNeumaier`] compensated summation.
    ///
    /// Returns `None` if the series is empty.
    pub fn mean_si(&self) -> Option<f64> {
        if self.values.is_empty() {
            return None;
        }
        let sum = match self.conversion {
            LinearScale::Multiply(1.0) => broomstick_simd::sum_blocked_neumaier(&self.values),
            LinearScale::Multiply(mul) => sum_mapped(&self.values, |v| v * mul),
            LinearScale::Divide(div) => sum_mapped(&self.values, |v| v / div),
        };
        let n = self.len() as f64;
        if sum.is_finite() || !broomstick_simd::all_finite(&self.values) {
            return Some(sum / n);
        }
        // The sum may overflow even though the mean is bounded by the data.
        Some(broomstick_sum::scaled_mean(self.iter_si()))
    }

    /// Root mean square `√(Σ yᵢ² / N)` of the `N` samples in canonical SI units.
    ///
    /// Uses power-of-two scaling and four-lane [`broomstick_sum::BlockedNeumaier`]
    /// compensated summation.
    ///
    /// Returns `None` if the series is empty.
    pub fn rms_si(&self) -> Option<f64> {
        broomstick_sum::rms(self.values.iter().map(|&v| self.conversion.apply(v)))
    }

    /// Integrate the series against `x_si` in canonical SI units using the trapezoidal rule.
    ///
    /// Each adjacent pair contributes `(yᵢ + yᵢ₊₁) (xᵢ₊₁ − xᵢ) / 2`.
    /// The areas are accumulated with extended-range compensation.
    ///
    /// # Errors
    ///
    /// Returns [`SeriesError::LengthMismatch`] if `x_si.len() != self.len()`, or
    /// [`SeriesError::Integration`] if trapezoidal quadrature fails.
    pub fn trapezoidal_integral_si(&self, x_si: &[f64]) -> Result<f64, SeriesError> {
        self.check_axis(x_si.len())?;
        Ok(broomstick_quadrature::trapezoid_iter(x_si, self.iter_si())?)
    }
}

impl PrefixedSeries<thaum::f64::Angle> {
    /// Construct an angle series stored in degrees (`{ "prefix": "", "unit": "deg", "values": [...] }`).
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any sample is non-finite or outside the
    /// representable range when converted to radians.
    pub fn from_degree_values(values: Vec<f64>) -> Result<Self, ParseQuantityError> {
        Self::from_parts("", "deg", values)
    }

    /// Convert typed `Angle` values into a degree-headered `PrefixedSeries<Angle>`.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any converted angle is non-finite or outside
    /// the representable range.
    pub fn from_angles_deg(angles: &[thaum::f64::Angle]) -> Result<Self, ParseQuantityError> {
        let mut degs = vec![0.0_f64; angles.len()];
        thaum_simd::to_unit_slice(angles, thaum::f64::degree, &mut degs)
            .expect("matching slice length");
        normalize_zero_slice(&mut degs);
        Self::from_parts("", "deg", degs)
    }

    /// Return all values in degrees (`deg`).
    pub fn to_deg_vec(&self) -> Vec<f64> {
        if self.prefix.is_empty() && self.unit == "deg" {
            self.values.clone()
        } else {
            let angles = self.to_quantities();
            let mut out = vec![0.0_f64; angles.len()];
            thaum_simd::to_unit_slice(&angles, thaum::f64::degree, &mut out)
                .expect("matching slice length");
            out
        }
    }

    /// Convert all elements into typed `Angle` quantities using SIMD degree conversion when
    /// stored directly in `"deg"`.
    pub fn to_angles(&self) -> Vec<thaum::f64::Angle> {
        if self.prefix.is_empty() && self.unit == "deg" {
            let mut out = vec![thaum::f64::Angle::ZERO; self.values.len()];
            thaum_simd::from_unit_slice(&self.values, thaum::f64::degree, &mut out)
                .expect("matching slice length");
            out
        } else {
            self.to_quantities()
        }
    }
}

#[cfg(feature = "serde")]
impl<Q: PrefixedUnit> serde::Serialize for PrefixedSeries<Q> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::{Error as _, SerializeStruct};
        self.validate_readings().map_err(S::Error::custom)?;
        let kind = thaum::QuantityKind::of_linear::<Q>();
        let mut st =
            serializer.serialize_struct("PrefixedSeries", 3 + usize::from(kind.is_some()))?;
        if let Some(kind) = kind {
            st.serialize_field("kind", kind.as_str())?;
        }
        st.serialize_field("prefix", &self.prefix)?;
        st.serialize_field("unit", &self.unit)?;
        st.serialize_field("values", &self.values)?;
        st.end()
    }
}

#[cfg(feature = "serde")]
impl<'de, Q: PrefixedUnit> serde::Deserialize<'de> for PrefixedSeries<Q> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct RawPrefixedSeries {
            kind: Option<String>,
            prefix: String,
            unit: String,
            values: Vec<f64>,
        }

        let raw = RawPrefixedSeries::deserialize(deserializer)?;
        if let Some(kind) = raw.kind
            && thaum::QuantityKind::of_linear::<Q>().map(|k| k.as_str()) != Some(kind.as_str())
        {
            return Err(serde::de::Error::custom(format!(
                "expected {}, got {kind}",
                Q::LABEL
            )));
        }
        Self::from_wire(&raw.prefix, &raw.unit, raw.values).map_err(serde::de::Error::custom)
    }
}

#[cfg(feature = "arrow")]
pub mod arrow_io;

#[cfg(feature = "spectral")]
pub mod spectral;

/// Serde adapters (`#[serde(with = "thaum_series::serde_series")]` and submodules) that serialize
/// Rust `Vec<Q>`, `Vec<f64>`, `Vec<Decibel>`, etc. strictly as headered `{ prefix, unit, values }`
/// objects (`PrefixedSeries<Q>` / `UnitSeries`) and strictly reject bare JSON arrays.
#[cfg(feature = "serde")]
pub mod serde_series;

#[cfg(test)]
mod tests;
