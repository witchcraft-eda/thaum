use alloc::borrow::ToOwned;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use super::{
    LinearScale, PrefixedSeries, auto_scaled_values, canonicalize_prefix, converted,
    max_finite_abs, normalize_zero_slice, resolve_si_header, validate_all_finite,
    validate_conversion,
};
use thaum::conversion::AffineScale;
use thaum::format::normalize_zero;
use thaum::{ParseQuantityError, Percent, Ppb, Ppm, PrefixedUnit, SiPrefix};
use thaum::{QuantityKind, RuntimeUnit, UnitConversion};
use thaum_signals::{
    CurrentNoiseDensity, CurrentPsd, DbOhm, DbPerDecade, Dbc, DbcPerHz, Dbfs, Dbm, DbmPerHz, Dbu,
    Dbuv, Dbv, Dbw, Decade, Decibel, Neper, NoiseFigure, Octave, TempCoPpm, VoltageNoiseDensity,
    VoltagePsd,
};

/// Validated non-SI or runtime-typed bulk numeric series (`{ "prefix", "unit", "values" }`).
///
/// Supports logarithmic (`dB`, `dBm`, `dBW`, `dBV`, `dBuV`, `dBu`, `dBohm`, `dBc`, `dBc/Hz`,
/// `dBm/Hz`, `dB/dec`, `dBFS`, `Np`, `oct`, `dec`), spectral noise (`V/rtHz`, `A/rtHz`,
/// `V^2/Hz`, `A^2/Hz` with SI prefix), angular (`deg`), thermal (`degC`), ratio (`%`, `ppm`,
/// `ppb`, `ppm/degC`, `UI`, `LSB`, `bits`, `1`), as well as any valid SI unit expression.
#[derive(Clone, Debug, PartialEq)]
pub struct UnitSeries {
    prefix: String,
    unit: String,
    values: Vec<f64>,
    quantity: Option<QuantityKind>,
    kind: UnitConversion,
}

fn classify_unit_series_header(
    prefix: &str,
    unit: &str,
) -> Result<(String, String, UnitConversion), ParseQuantityError> {
    let p_trimmed = prefix.trim();
    let u_trimmed = unit.trim();
    if u_trimmed.is_empty() {
        return Err(ParseQuantityError::new(
            "UnitSeries header must declare a non-empty unit",
        ));
    }

    let u_compact: String = u_trimmed
        .chars()
        .filter(|c| !c.is_whitespace())
        .map(|c| match c {
            'µ' | 'μ' => 'u',
            other => other,
        })
        .collect();
    let u_lo = u_compact.to_ascii_lowercase().replace(['Ω', 'Ω'], "ohm");

    // Non-prefixable domain units
    let domain_unit = match u_lo.as_str() {
        "db" => Some("dB"),
        "dbm" => Some("dBm"),
        "dbw" => Some("dBW"),
        "dbc" => Some("dBc"),
        "dbc/hz" => Some("dBc/Hz"),
        "dbm/hz" => Some("dBm/Hz"),
        "db/dec" | "db/decade" => Some("dB/dec"),
        "dbfs" => Some("dBFS"),
        "dbv" => Some("dBV"),
        "dbuv" => Some("dBuV"),
        "dbu" => Some("dBu"),
        "dbohm" => Some("dBohm"),
        "np" | "neper" => Some("Np"),
        "oct" | "octave" | "octaves" => Some("oct"),
        "dec" | "decade" | "decades" => Some("dec"),
        "v/v" => Some("V/V"),
        "%" | "pct" => Some("%"),
        "ppm" => Some("ppm"),
        "ppb" => Some("ppb"),
        "ppm/degc" | "ppm/c" | "ppm/°c" | "ppm/k" => Some("ppm/degC"),
        "%/v" | "pct/v" => Some("%/V"),
        "ui" => Some("UI"),
        "lsb" => Some("LSB"),
        "bits" | "bit" => Some("bits"),
        "1" => Some("1"),
        _ => None,
    };
    if let Some(canon_u) = domain_unit {
        if !p_trimmed.is_empty() {
            return Err(ParseQuantityError::new(format!(
                "unit '{canon_u}' does not accept SI prefix '{p_trimmed}'"
            )));
        }
        let kind = match canon_u {
            "%" | "%/V" => UnitConversion::Linear(LinearScale::Divide(100.0)),
            "ppm" | "ppm/degC" => UnitConversion::Linear(LinearScale::Divide(1e6)),
            "ppb" => UnitConversion::Linear(LinearScale::Divide(1e9)),
            "dBm" | "dBW" | "dBV" | "dBuV" | "dBu" | "dBohm" => {
                RuntimeUnit::parse(canon_u)?.conversion()
            }
            "1" | "V/V" => UnitConversion::Linear(LinearScale::Multiply(1.0)),
            _ => UnitConversion::ReferenceRequired,
        };
        return Ok((String::new(), canon_u.to_string(), kind));
    }

    // Domain-specific aliases are canonicalized here. The runtime resolver
    // owns point references, affine arithmetic and linear scale selection.
    let point_symbol = match u_lo.as_str() {
        "degc" | "°c" | "℃" | "celsius" | "degree_celsius" => "degC",
        _ => u_trimmed,
    };
    let (prefix, _) = canonicalize_prefix(p_trimmed)?;
    if let Ok(header) = RuntimeUnit::parse(&format!("{prefix}{point_symbol}"))
        && header.is_point()
    {
        if !prefix.is_empty()
            && header.pressure_reference().is_none()
            && !thaum::conversion::is_prefixable_symbol(point_symbol)
        {
            return Err(ParseQuantityError::new(
                "invalid separate prefix on temperature unit",
            ));
        }
        return Ok((
            prefix,
            thaum::format::normalize_ascii_unit_symbol(point_symbol),
            header.conversion(),
        ));
    }

    if let Some((symbol, embedded)) = thaum_signals::spectral_unit(u_trimmed) {
        let (prefix, exp10) = if let Some(prefix) = embedded {
            if !p_trimmed.is_empty() {
                return Err(ParseQuantityError::new(format!(
                    "duplicate SI prefix '{p_trimmed}' in noise unit '{u_trimmed}'"
                )));
            }
            (prefix.ascii_symbol().to_owned(), prefix.exponent())
        } else {
            canonicalize_prefix(p_trimmed)?
        };
        return Ok((
            prefix,
            symbol.to_owned(),
            UnitConversion::Linear(LinearScale::decimal(exp10)),
        ));
    }

    if let Some((symbol, embedded)) = thaum_signals::psd_unit(u_trimmed) {
        let (prefix, exp10) = if let Some(prefix) = embedded {
            if !p_trimmed.is_empty() {
                return Err(ParseQuantityError::new(format!(
                    "duplicate SI prefix '{p_trimmed}' in PSD unit '{u_trimmed}'"
                )));
            }
            (prefix.ascii_symbol().to_owned(), prefix.exponent())
        } else {
            canonicalize_prefix(p_trimmed)?
        };
        let scale = LinearScale::decimal(exp10.saturating_mul(2));
        return Ok((prefix, symbol.to_owned(), UnitConversion::Linear(scale)));
    }

    // Any valid SI unit expression (including "deg", "V", "A", "Hz", "s", "ohm", "F/m^2", etc.)
    let (canon_prefix, canon_unit, parsed) = resolve_si_header(p_trimmed, u_trimmed)?;
    if !parsed.scale.is_finite() || parsed.scale <= 0.0 {
        return Err(ParseQuantityError::new("unrepresentable series unit scale"));
    }
    let conversion = RuntimeUnit::parse(&format!("{canon_prefix}{canon_unit}"))?.conversion();
    Ok((canon_prefix, canon_unit, conversion))
}

/// L1-cache-resident stack tile size (8 KiB) for chunked SIMD conversion in `UnitSeries::to_samples`.
const TO_SAMPLES_SIMD_CHUNK: usize = 1024;

fn is_exact_pow10_f64(value: f64) -> bool {
    matches!(
        value,
        1e1 | 1e2
            | 1e3
            | 1e4
            | 1e5
            | 1e6
            | 1e7
            | 1e8
            | 1e9
            | 1e10
            | 1e11
            | 1e12
            | 1e13
            | 1e14
            | 1e15
            | 1e16
            | 1e17
            | 1e18
            | 1e19
            | 1e20
            | 1e21
            | 1e22
    )
}

#[inline]
fn combined_linear_scale(source: LinearScale, target: LinearScale) -> Option<LinearScale> {
    if source == target {
        return Some(LinearScale::Multiply(1.0));
    }

    match (source, target) {
        (LinearScale::Multiply(1.0), _) => Some(target.inverse()),
        (_, LinearScale::Multiply(1.0)) => Some(source),
        (LinearScale::Multiply(a), LinearScale::Multiply(b))
        | (LinearScale::Divide(b), LinearScale::Divide(a))
            if is_exact_pow10_f64(a) && is_exact_pow10_f64(b) =>
        {
            if a > b {
                Some(LinearScale::Multiply(a / b))
            } else {
                Some(LinearScale::Divide(b / a))
            }
        }
        _ => None,
    }
}

fn is_coherent(conversion: UnitConversion) -> bool {
    matches!(
        conversion,
        UnitConversion::Linear(LinearScale::Multiply(1.0))
            | UnitConversion::Temperature(AffineScale {
                linear: LinearScale::Multiply(1.0),
                offset: 0.0
            })
            | UnitConversion::Pressure(_, LinearScale::Multiply(1.0))
    )
}

/// A reusable, validated series header. This also understands signal units
/// such as `dBm` and `nV/rtHz` which do not have ordinary SI dimensions.
#[derive(Clone, Debug, PartialEq)]
pub struct SeriesUnit {
    portable: Option<&'static str>,
    prefix: String,
    unit: String,
    kind: UnitConversion,
}

impl SeriesUnit {
    /// Validate and construct a reusable series header from separate `prefix` and `unit` tokens.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if `unit` is empty or unrecognized, if `prefix` is
    /// unknown, duplicate, or disallowed for `unit`, or if the unit scale is unrepresentable.
    pub fn new(prefix: &str, unit: &str) -> Result<Self, ParseQuantityError> {
        let (prefix, unit, kind) = classify_unit_series_header(prefix, unit)?;
        Ok(Self {
            prefix,
            unit,
            kind,
            portable: None,
        })
    }

    /// Resolve a local column once. The stored series uses its portable SI
    /// header so readers do not need a copy of the importing catalog.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if `label` is neither defined in `catalog` nor
    /// a valid built-in series unit expression.
    pub fn parse_with_catalog(
        label: &str,
        catalog: &thaum::Catalog,
    ) -> Result<Self, ParseQuantityError> {
        let Some((base, scale)) = catalog.custom_scale(label) else {
            return Self::parse(label);
        };
        Ok(Self {
            portable: Some(base),
            prefix: String::new(),
            unit: label.trim().to_owned(),
            kind: UnitConversion::Linear(scale),
        })
    }

    /// Parse a single label, preserving case-sensitive SI prefixes.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if `label` is empty or not a valid series unit expression.
    pub fn parse(label: &str) -> Result<Self, ParseQuantityError> {
        let label = label.trim();
        if let Ok(unit) = thaum::RuntimeUnit::parse(label)
            && let (Some(prefix), base) = unit.parts()
        {
            return Self::new(prefix.ascii_symbol(), base);
        }
        Self::new("", label)
    }

    /// Conversion rule from stored values to canonical SI units.
    pub fn conversion(&self) -> UnitConversion {
        self.kind
    }

    /// Canonical ASCII SI prefix token (e.g. `"m"`, `"u"`, or `""`).
    pub fn prefix(&self) -> &str {
        &self.prefix
    }

    /// Canonical base unit token (e.g. `"V"`, `"dBm"`, `"V/rtHz"`, `"degC"`).
    pub fn unit(&self) -> &str {
        &self.unit
    }

    /// Attach samples in the declared scale without reparsing the header.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any sample is non-finite, negative for an
    /// absolute pressure unit, or overflows/underflows when converted to SI.
    pub fn series(&self, values: Vec<f64>) -> Result<UnitSeries, ParseQuantityError> {
        self.clone().into_series(values)
    }

    /// Consume this header and attach `values` in the declared scale without cloning the header.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any sample is non-finite, negative for an
    /// absolute pressure unit, or overflows/underflows when converted to SI.
    pub fn into_series(self, values: Vec<f64>) -> Result<UnitSeries, ParseQuantityError> {
        validate_all_finite(&values)?;

        if let UnitConversion::Pressure(thaum::PressureReference::Absolute, _) = self.kind
            && broomstick_simd::min_max(&values).is_some_and(|(lo, _)| lo < 0.0)
            && let Some(index) = values.iter().position(|v| *v < 0.0)
        {
            return Err(ParseQuantityError::new(format!(
                "negative absolute pressure at index {index}"
            )));
        }

        if let UnitConversion::Linear(scale)
        | UnitConversion::Temperature(AffineScale { linear: scale, .. })
        | UnitConversion::Pressure(_, scale) = self.kind
        {
            if scale != LinearScale::Multiply(1.0) {
                validate_conversion(&values, |v| scale.apply(v))?;
            }

            if let Some(base) = self.portable {
                return UnitSeries::new("", base, converted(&values, scale));
            }
        }

        Ok(UnitSeries {
            prefix: self.prefix,
            unit: self.unit,
            values,
            quantity: None,
            kind: self.kind,
        })
    }
}

impl core::str::FromStr for SeriesUnit {
    type Err = ParseQuantityError;

    fn from_str(label: &str) -> Result<Self, Self::Err> {
        Self::parse(label)
    }
}

impl UnitSeries {
    /// Explicit semantic kind, if the producer supplied one.
    pub fn quantity_kind(&self) -> Option<QuantityKind> {
        self.quantity
    }

    /// Annotate a column imported from a file with a known schema.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if the series already carries a different
    /// [`QuantityKind`], if its unit header cannot be parsed as a [`RuntimeUnit`],
    /// or if `kind` does not accept the series unit.
    pub fn with_kind(mut self, kind: QuantityKind) -> Result<Self, ParseQuantityError> {
        self.check_kind(Some(kind))?;
        let label = self.unit_label();
        if !kind.accepts(&thaum::RuntimeUnit::parse(&label)?) {
            return Err(ParseQuantityError::KindMismatch {
                expected: kind.as_str(),
                unit: label,
            });
        }
        self.quantity = Some(kind);
        Ok(self)
    }

    fn check_kind(&self, expected: Option<QuantityKind>) -> Result<(), ParseQuantityError> {
        if let Some(actual) = self.quantity
            && Some(actual) != expected
        {
            return Err(ParseQuantityError::KindMismatch {
                expected: expected.map_or("custom quantity", QuantityKind::as_str),
                unit: actual.as_str().to_owned(),
            });
        }
        Ok(())
    }

    /// Construct and validate a series from explicit `(prefix, unit, values)`.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if the header is invalid or if any sample is
    /// non-finite, negative for absolute pressure, or outside the representable SI range.
    pub fn new(
        prefix: impl AsRef<str>,
        unit: impl AsRef<str>,
        values: Vec<f64>,
    ) -> Result<Self, ParseQuantityError> {
        SeriesUnit::new(prefix.as_ref(), unit.as_ref())?.into_series(values)
    }

    /// Store typed samples, preserving point references and native reading scales.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any sample cannot produce a valid stored value,
    /// or if the resulting header or values fail validation.
    pub fn from_samples<T: thaum::SeriesSample>(samples: &[T]) -> Result<Self, ParseQuantityError> {
        let label = T::sample_unit();
        let step_scale = T::step_scale();

        let values = if !T::NATIVE && step_scale != LinearScale::Multiply(1.0) {
            let mut raw = Vec::with_capacity(samples.len());

            for &sample in samples {
                raw.push(sample.sample_value());
            }

            let mut scaled = vec![0.0_f64; samples.len()];
            thaum_simd::convert_slice(&raw, step_scale, &mut scaled).expect("same-length output");

            let all_valid = broomstick_simd::all_finite(&raw)
                && broomstick_simd::all_finite(&scaled)
                && raw.iter().zip(&scaled).all(|(&r, &s)| r == 0.0 || s != 0.0);

            if all_valid {
                scaled
            } else {
                samples
                    .iter()
                    .enumerate()
                    .map(|(index, &v)| {
                        v.stored_value()
                            .map_err(|e| ParseQuantityError::new(format!("sample {index}: {e}")))
                    })
                    .collect::<Result<Vec<_>, _>>()?
            }
        } else {
            let mut buf = Vec::with_capacity(samples.len());

            for (index, &v) in samples.iter().enumerate() {
                buf.push(
                    v.stored_value()
                        .map_err(|e| ParseQuantityError::new(format!("sample {index}: {e}")))?,
                );
            }

            buf
        };

        let mut series = if T::NATIVE {
            SeriesUnit::parse(&label)?.into_series(values)?
        } else {
            Self::from_label_auto_owned(&label, values)?
        };

        series.quantity = QuantityKind::of::<T::Quantity>();

        Ok(series)
    }

    /// Convert a column using a single checked header, including for empty columns.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if the header cannot be parsed, if the series kind
    /// or unit is incompatible with `T::Quantity`, or if any sample fails conversion into `T`.
    pub fn to_samples<T: thaum::SeriesSample>(&self) -> Result<Vec<T>, ParseQuantityError> {
        let label = self.unit_label();
        let header = thaum::RuntimeUnit::parse(&label)?;
        self.check_kind(QuantityKind::of::<T::Quantity>())?;

        if !header.accepts::<T::Quantity>() {
            return Err(ParseQuantityError::KindMismatch {
                expected: core::any::type_name::<T::Quantity>(),
                unit: label,
            });
        }

        if self.values.is_empty() {
            return Ok(Vec::new());
        }

        let linear_scale = match header.conversion() {
            UnitConversion::Linear(source) | UnitConversion::Pressure(_, source) => {
                combined_linear_scale(source, T::step_scale())
            }
            UnitConversion::Temperature(AffineScale { linear, offset })
                if !T::NATIVE && offset == 0.0 =>
            {
                combined_linear_scale(linear, T::step_scale())
            }
            _ => None,
        };

        if let Some(scale) = linear_scale {
            if scale == LinearScale::Multiply(1.0) {
                let mut out = Vec::with_capacity(self.values.len());
                let mut ok = true;

                for &val in &self.values {
                    let Some(sample) = T::try_from_sample(val) else {
                        ok = false;
                        break;
                    };

                    if sample.sample_value() == 0.0 && val != 0.0 {
                        ok = false;
                        break;
                    }

                    out.push(sample);
                }

                if ok {
                    return Ok(out);
                }
            } else {
                let mut out = Vec::with_capacity(self.values.len());
                let mut chunk_buf = [0.0_f64; TO_SAMPLES_SIMD_CHUNK];
                let mut ok = true;

                for raw_chunk in self.values.chunks(TO_SAMPLES_SIMD_CHUNK) {
                    let scaled = &mut chunk_buf[..raw_chunk.len()];
                    thaum_simd::convert_slice(raw_chunk, scale, scaled)
                        .expect("same-length output");

                    for (idx, &val) in scaled.iter().enumerate() {
                        let Some(sample) = T::try_from_sample(val) else {
                            ok = false;
                            break;
                        };

                        if sample.sample_value() == 0.0 && raw_chunk[idx] != 0.0 {
                            ok = false;
                            break;
                        }

                        out.push(sample);
                    }

                    if !ok {
                        break;
                    }
                }

                if ok {
                    return Ok(out);
                }
            }
        }

        self.values
            .iter()
            .enumerate()
            .map(|(index, &v)| {
                header
                    .read(v)
                    .and_then(T::from_reading)
                    .map_err(|e| ParseQuantityError::new(format!("sample {index}: {e}")))
            })
            .collect()
    }

    fn from_label_auto_owned(
        label: &str,
        mut values: Vec<f64>,
    ) -> Result<Self, ParseQuantityError> {
        let header = SeriesUnit::parse(label)?;

        if header.prefix.is_empty()
            && (matches!(header.unit.as_str(), "A/rtHz" | "V/rtHz")
                || (is_coherent(header.kind)
                    && thaum::conversion::is_prefixable_symbol(&header.unit)))
        {
            let (_, _, exp) = thaum::select_ascii_prefix_exact(max_finite_abs(&values));

            if exp == 0 {
                normalize_zero_slice(&mut values);

                return header.into_series(values);
            }

            let (prefix, scaled) = auto_scaled_values(&values, true);

            return Self::new(prefix, header.unit, scaled);
        }

        header.into_series(values)
    }

    /// Read native values under a single label, choosing a compact prefix
    /// for unprefixed SI base units and spectral densities.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if `label` is invalid or if any sample is
    /// non-finite, negative for absolute pressure, or outside the representable SI range.
    pub fn from_label_auto(label: &str, values: &[f64]) -> Result<Self, ParseQuantityError> {
        let header = SeriesUnit::parse(label)?;
        if header.prefix.is_empty()
            && (matches!(header.unit.as_str(), "A/rtHz" | "V/rtHz")
                || (is_coherent(header.kind)
                    && thaum::conversion::is_prefixable_symbol(&header.unit)))
        {
            let (prefix, scaled) = auto_scaled_values(values, true);
            return Self::new(prefix, header.unit, scaled);
        }
        header.into_series(values.to_vec())
    }

    /// Convert just the SI prefix, leaving the declared base unit intact.
    /// For example, `mV` becomes volts while `deg` stays in degrees.
    pub fn unprefixed_values(&self) -> Vec<f64> {
        converted(&self.values, LinearScale::decimal(self.exp10()))
    }

    /// Store canonical SI values in a coherent unit, choosing an engineering prefix
    /// for prefixable symbols (including coherent `"Pa(a)"`, `"Pa(g)"`, `"V/rtHz"`, and
    /// `"A/rtHz"`). Use [`Self::new`] for readings already in a display unit such as
    /// mV, grams, degrees or inches.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if `base_unit` is not a coherent unprefixed SI
    /// or spectral unit, or if any sample is non-finite, negative for absolute pressure,
    /// or outside the representable range.
    pub fn from_si_auto(base_unit: &str, si_values: &[f64]) -> Result<Self, ParseQuantityError> {
        let base_unit = base_unit.trim();
        let (canon_prefix, canon_unit, kind) = classify_unit_series_header("", base_unit)?;
        if !canon_prefix.is_empty() || !is_coherent(kind) {
            return Err(ParseQuantityError::new(format!(
                "expected a coherent SI unit, found '{base_unit}'"
            )));
        }
        let prefixable = matches!(canon_unit.as_str(), "V/rtHz" | "A/rtHz")
            || thaum::conversion::is_prefixable_symbol(&canon_unit);
        let (prefix, values) = auto_scaled_values(si_values, prefixable);
        Self::new(prefix, canon_unit, values)
    }

    /// Construct a decibel (`dB`) series from raw values.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any value is non-finite.
    pub fn from_db(values: Vec<f64>) -> Result<Self, ParseQuantityError> {
        Self::new("", "dB", values)
    }

    /// Construct a full-scale decibel (`dBFS`) series from raw values.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any value is non-finite.
    pub fn from_dbfs(values: Vec<f64>) -> Result<Self, ParseQuantityError> {
        Self::new("", "dBFS", values)
    }

    /// Construct a voltage-level (`dBV`) series from raw values.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any value is non-finite.
    pub fn from_dbv(values: Vec<f64>) -> Result<Self, ParseQuantityError> {
        Self::new("", "dBV", values)
    }

    /// Construct a voltage-ratio (`V/V`) series from raw values.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any value is non-finite.
    pub fn from_v_per_v(values: Vec<f64>) -> Result<Self, ParseQuantityError> {
        Self::new("", "V/V", values)
    }

    /// Construct a decibel (`dB`) series from typed [`Decibel`] values.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any value is non-finite.
    pub fn from_decibels(values: &[Decibel]) -> Result<Self, ParseQuantityError> {
        Self::new(
            "",
            "dB",
            values.iter().map(|v| normalize_zero(v.value())).collect(),
        )
    }

    /// Construct a power-level (`dBm`) series from typed [`Dbm`] values.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any value is non-finite.
    pub fn from_dbm(values: &[Dbm]) -> Result<Self, ParseQuantityError> {
        Self::new(
            "",
            "dBm",
            values.iter().map(|v| normalize_zero(v.value())).collect(),
        )
    }

    /// Construct a power-level (`dBW`) series from typed [`Dbw`] values.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any value is non-finite.
    pub fn from_dbw(values: &[Dbw]) -> Result<Self, ParseQuantityError> {
        Self::new(
            "",
            "dBW",
            values.iter().map(|v| normalize_zero(v.value())).collect(),
        )
    }

    /// Construct a voltage-level (`dBV`) series from typed [`Dbv`] values.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any value is non-finite.
    pub fn from_dbv_typed(values: &[Dbv]) -> Result<Self, ParseQuantityError> {
        Self::new(
            "",
            "dBV",
            values.iter().map(|v| normalize_zero(v.value())).collect(),
        )
    }

    /// Construct a microvolt-level (`dBuV`) series from typed [`Dbuv`] values.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any value is non-finite.
    pub fn from_dbuv(values: &[Dbuv]) -> Result<Self, ParseQuantityError> {
        Self::new(
            "",
            "dBuV",
            values.iter().map(|v| normalize_zero(v.value())).collect(),
        )
    }

    /// Construct an unloaded voltage-level (`dBu`) series from typed [`Dbu`] values.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any value is non-finite.
    pub fn from_dbu(values: &[Dbu]) -> Result<Self, ParseQuantityError> {
        Self::new(
            "",
            "dBu",
            values.iter().map(|v| normalize_zero(v.value())).collect(),
        )
    }

    /// Construct a full-scale decibel (`dBFS`) series from typed [`Dbfs`] values.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any value is non-finite.
    pub fn from_dbfs_typed(values: &[Dbfs]) -> Result<Self, ParseQuantityError> {
        Self::new(
            "",
            "dBFS",
            values.iter().map(|v| normalize_zero(v.value())).collect(),
        )
    }

    /// Construct an impedance-level (`dBohm`) series from typed [`DbOhm`] values.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any value is non-finite.
    pub fn from_db_ohm(values: &[DbOhm]) -> Result<Self, ParseQuantityError> {
        Self::new(
            "",
            "dBohm",
            values.iter().map(|v| normalize_zero(v.value())).collect(),
        )
    }

    /// Construct a carrier-relative (`dBc`) series from typed [`Dbc`] values.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any value is non-finite.
    pub fn from_dbc(values: &[Dbc]) -> Result<Self, ParseQuantityError> {
        Self::new(
            "",
            "dBc",
            values.iter().map(|v| normalize_zero(v.value())).collect(),
        )
    }

    /// Construct a phase-noise (`dBc/Hz`) series from typed [`DbcPerHz`] values.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any value is non-finite.
    pub fn from_dbc_per_hz(values: &[DbcPerHz]) -> Result<Self, ParseQuantityError> {
        Self::new(
            "",
            "dBc/Hz",
            values.iter().map(|v| normalize_zero(v.value())).collect(),
        )
    }

    /// Construct a power spectral density (`dBm/Hz`) series from typed [`DbmPerHz`] values.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any value is non-finite.
    pub fn from_dbm_per_hz(values: &[DbmPerHz]) -> Result<Self, ParseQuantityError> {
        Self::new(
            "",
            "dBm/Hz",
            values.iter().map(|v| normalize_zero(v.value())).collect(),
        )
    }

    /// Construct a roll-off slope (`dB/dec`) series from typed [`DbPerDecade`] values.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any value is non-finite.
    pub fn from_db_per_decade(values: &[DbPerDecade]) -> Result<Self, ParseQuantityError> {
        Self::new(
            "",
            "dB/dec",
            values.iter().map(|v| normalize_zero(v.value())).collect(),
        )
    }

    /// Construct a noise-figure (`dB`) series from typed [`NoiseFigure`] values.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any value is non-finite.
    pub fn from_noise_figure(values: &[NoiseFigure]) -> Result<Self, ParseQuantityError> {
        Self::new(
            "",
            "dB",
            values.iter().map(|v| normalize_zero(v.value())).collect(),
        )
    }

    /// Construct a neper (`Np`) series from typed [`Neper`] values.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any value is non-finite.
    pub fn from_nepers(values: &[Neper]) -> Result<Self, ParseQuantityError> {
        Self::new(
            "",
            "Np",
            values.iter().map(|v| normalize_zero(v.value())).collect(),
        )
    }

    /// Construct an octave (`oct`) series from typed [`Octave`] values.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any value is non-finite.
    pub fn from_octaves(values: &[Octave]) -> Result<Self, ParseQuantityError> {
        Self::new(
            "",
            "oct",
            values.iter().map(|v| normalize_zero(v.value())).collect(),
        )
    }

    /// Construct a decade (`dec`) series from typed [`Decade`] values.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any value is non-finite.
    pub fn from_decades(values: &[Decade]) -> Result<Self, ParseQuantityError> {
        Self::new(
            "",
            "dec",
            values.iter().map(|v| normalize_zero(v.value())).collect(),
        )
    }

    /// Construct an angle series in degrees (`deg`) from raw values.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any value is non-finite or outside the
    /// representable range when converted to radians.
    pub fn from_deg(values: Vec<f64>) -> Result<Self, ParseQuantityError> {
        Self::new("", "deg", values)
    }

    /// Construct an angle series in degrees (`deg`) from typed [`Angle`](thaum::f64::Angle) values.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any converted degree value is non-finite or
    /// outside the representable range.
    pub fn from_angles_deg(angles: &[thaum::f64::Angle]) -> Result<Self, ParseQuantityError> {
        let mut degs = vec![0.0_f64; angles.len()];
        thaum_simd::to_unit_slice(angles, thaum::f64::degree, &mut degs)
            .expect("matching slice length");
        normalize_zero_slice(&mut degs);
        Self::new("", "deg", degs)
    }

    /// Construct an affine Celsius temperature series (`{ "prefix": "", "unit": "degC", "values": [...] }`).
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any value is non-finite.
    pub fn from_celsius(values: Vec<f64>) -> Result<Self, ParseQuantityError> {
        Self::new("", "degC", values)
    }

    /// Convert canonical Kelvin SI readings into a Celsius `UnitSeries` (`degC`) via SIMD
    /// [`kelvin_to_celsius_slice`](thaum_simd::kelvin_to_celsius_slice).
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any input or converted Celsius value is non-finite.
    pub fn from_kelvin_as_celsius(kelvin_values: &[f64]) -> Result<Self, ParseQuantityError> {
        validate_all_finite(kelvin_values)?;
        let mut celsius = vec![0.0_f64; kelvin_values.len()];
        thaum_simd::kelvin_to_celsius_slice(kelvin_values, &mut celsius)
            .expect("matching slice length");
        normalize_zero_slice(&mut celsius);
        Self::new("", "degC", celsius)
    }

    /// Convert typed [`Temperature`](thaum::f64::Temperature) points into a Celsius `UnitSeries` (`degC`).
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any converted Celsius value is non-finite.
    pub fn from_temperatures_celsius(
        temps: &[thaum::f64::Temperature],
    ) -> Result<Self, ParseQuantityError> {
        let mut celsius = vec![0.0_f64; temps.len()];
        thaum_simd::temperatures_to_celsius_slice(temps, &mut celsius)
            .expect("matching slice length");
        normalize_zero_slice(&mut celsius);
        Self::new("", "degC", celsius)
    }

    /// Construct a percentage (`%`) series from typed [`Percent`] values.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any value is non-finite or underflows when
    /// scaled to a dimensionless ratio.
    pub fn from_percent(values: &[Percent]) -> Result<Self, ParseQuantityError> {
        Self::new(
            "",
            "%",
            values.iter().map(|v| normalize_zero(v.value())).collect(),
        )
    }

    /// Construct a parts-per-million (`ppm`) series from typed [`Ppm`] values.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any value is non-finite or underflows when
    /// scaled to a dimensionless ratio.
    pub fn from_ppm(values: &[Ppm]) -> Result<Self, ParseQuantityError> {
        Self::new(
            "",
            "ppm",
            values.iter().map(|v| normalize_zero(v.value())).collect(),
        )
    }

    /// Construct a parts-per-billion (`ppb`) series from typed [`Ppb`] values.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any value is non-finite or underflows when
    /// scaled to a dimensionless ratio.
    pub fn from_ppb(values: &[Ppb]) -> Result<Self, ParseQuantityError> {
        Self::new(
            "",
            "ppb",
            values.iter().map(|v| normalize_zero(v.value())).collect(),
        )
    }

    /// Construct a temperature-coefficient (`ppm/degC`) series from typed [`TempCoPpm`] values.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any value is non-finite or underflows when scaled.
    pub fn from_tempco_ppm(values: &[TempCoPpm]) -> Result<Self, ParseQuantityError> {
        Self::new(
            "",
            "ppm/degC",
            values.iter().map(|v| normalize_zero(v.value())).collect(),
        )
    }

    /// Construct a voltage noise density (`V/rtHz`) series from typed [`VoltageNoiseDensity`]
    /// values with automatic SI prefix selection.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any sample is non-finite or outside the
    /// representable range.
    pub fn from_voltage_noise(values: &[VoltageNoiseDensity]) -> Result<Self, ParseQuantityError> {
        let si: Vec<f64> = values.iter().map(|v| v.v_per_rthz()).collect();
        Self::from_voltage_noise_si(&si)
    }

    /// Construct a voltage noise density (`V/rtHz`) series from SI values with automatic
    /// SI prefix selection.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any sample is non-finite or outside the
    /// representable range.
    pub fn from_voltage_noise_si(si: &[f64]) -> Result<Self, ParseQuantityError> {
        let (sym, scaled) = auto_scaled_values(si, true);
        Self::new(sym, "V/rtHz", scaled)
    }

    /// Construct a current noise density (`A/rtHz`) series from typed [`CurrentNoiseDensity`]
    /// values with automatic SI prefix selection.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any sample is non-finite or outside the
    /// representable range.
    pub fn from_current_noise(values: &[CurrentNoiseDensity]) -> Result<Self, ParseQuantityError> {
        let si: Vec<f64> = values.iter().map(|v| v.a_per_rthz()).collect();
        let (sym, scaled) = auto_scaled_values(&si, true);
        Self::new(sym, "A/rtHz", scaled)
    }

    /// Construct a voltage power spectral density (`V^2/Hz`) series from typed [`VoltagePsd`] values.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any sample is non-finite.
    pub fn from_voltage_psd(values: &[VoltagePsd]) -> Result<Self, ParseQuantityError> {
        Self::new(
            "",
            "V^2/Hz",
            values
                .iter()
                .map(|v| normalize_zero(v.v2_per_hz()))
                .collect(),
        )
    }

    /// Construct a current power spectral density (`A^2/Hz`) series from typed [`CurrentPsd`] values.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any sample is non-finite.
    pub fn from_current_psd(values: &[CurrentPsd]) -> Result<Self, ParseQuantityError> {
        Self::new(
            "",
            "A^2/Hz",
            values
                .iter()
                .map(|v| normalize_zero(v.a2_per_hz()))
                .collect(),
        )
    }

    /// Construct a dimensionless (`1`) series from raw values.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any value is non-finite.
    pub fn from_dimensionless(values: Vec<f64>) -> Result<Self, ParseQuantityError> {
        Self::new("", "1", values)
    }

    /// Validate typed readings before copying them into a runtime series.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if any reading in `series` is non-finite or
    /// outside `Q`'s representable range.
    pub fn try_from_prefixed<Q: PrefixedUnit>(
        series: &PrefixedSeries<Q>,
    ) -> Result<Self, ParseQuantityError> {
        series.validate_readings()?;
        Ok(Self::from_prefixed(series))
    }

    /// Preserve all readings including non-finite samples. Use [`Self::try_from_prefixed`]
    /// when the result must be serializable.
    pub fn from_prefixed<Q: PrefixedUnit>(series: &PrefixedSeries<Q>) -> Self {
        Self {
            prefix: series.prefix.clone(),
            unit: series.unit.clone(),
            values: series.values.clone(),
            quantity: QuantityKind::of_linear::<Q>(),
            kind: UnitConversion::Linear(series.conversion),
        }
    }

    /// Narrow this runtime-typed series into a compile-time checked `PrefixedSeries<Q>`.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if the series kind, unit, or values are incompatible
    /// with `Q`, if it carries a temperature point instead of a delta unit, or if any
    /// sample is non-finite or outside `Q`'s representable range.
    pub fn into_prefixed<Q: PrefixedUnit>(self) -> Result<PrefixedSeries<Q>, ParseQuantityError> {
        self.check_kind(QuantityKind::of_linear::<Q>())?;
        PrefixedSeries::from_wire(&self.prefix, &self.unit, self.values)
    }

    /// Conversion rule from stored values to canonical SI units.
    #[inline]
    pub fn conversion(&self) -> UnitConversion {
        self.kind
    }

    /// Canonical ASCII SI prefix token (e.g. `"n"`, `"u"`, `"M"`, or `""`).
    pub fn prefix(&self) -> &str {
        &self.prefix
    }

    /// Canonical base unit token (e.g. `"V"`, `"dBm"`, `"V/rtHz"`, `"degC"`).
    #[inline]
    pub fn unit(&self) -> &str {
        &self.unit
    }

    /// Combined wire unit string (`format!("{}{}", self.prefix(), self.unit())`).
    pub fn unit_label(&self) -> String {
        format!("{}{}", self.prefix, self.unit)
    }

    /// Decimal exponent of the prefix (`0` for an empty prefix, `-9` for `"n"`, etc.).
    pub fn exp10(&self) -> i8 {
        SiPrefix::from_symbol(&self.prefix).map_or(0, SiPrefix::exponent)
    }

    /// Borrow the stored values in the declared `(prefix, unit)` scale.
    #[inline]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Consume the series and return its raw stored `Vec<f64>` without copying.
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

    /// Convert to SI. Absolute logarithmic levels become watts, volts, or ohms.
    /// Relative and device-dependent readings require an explicit reference.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if the unit requires an external reference (such
    /// as `dB` or `dBc`) or if converting a logarithmic sample to SI fails.
    pub fn to_si_vec(&self) -> Result<Vec<f64>, ParseQuantityError> {
        match self.kind {
            UnitConversion::ReferenceRequired => Err(ParseQuantityError::new(format!(
                "{} requires a reference or an explicit ratio convention",
                self.unit
            ))),
            UnitConversion::Logarithmic(log) => self
                .values
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    log.to_si(v)
                        .map_err(|e| ParseQuantityError::new(format!("sample {i}: {e}")))
                })
                .collect(),
            _ => Ok(self.plot_values()),
        }
    }

    /// Convert physical scales to SI while leaving logarithmic levels and
    /// instrument readings in display coordinates for plots.
    pub fn plot_values(&self) -> Vec<f64> {
        match self.kind {
            UnitConversion::ReferenceRequired | UnitConversion::Logarithmic(_) => {
                self.values.clone()
            }
            UnitConversion::Temperature(scale) => {
                self.values.iter().map(|&v| scale.to_si(v)).collect()
            }
            UnitConversion::Linear(scale) | UnitConversion::Pressure(_, scale) => {
                let mut out = converted(&self.values, scale);
                if matches!(
                    self.unit.as_str(),
                    "A/rtHz" | "V/rtHz" | "V^2/Hz" | "A^2/Hz"
                ) {
                    normalize_zero_slice(&mut out);
                }
                out
            }
        }
    }

    /// Convert absolute temperature samples to Celsius without losing
    /// small readings through an unnecessary change of origin.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if this series does not carry a temperature unit.
    pub fn to_celsius_vec(&self) -> Result<Vec<f64>, ParseQuantityError> {
        let UnitConversion::Temperature(scale) = self.kind else {
            return Err(ParseQuantityError::new(format!(
                "expected temperature series ('degC' or 'K'), found '{}'",
                self.unit_label()
            )));
        };
        let mut values = converted(&self.values, scale.linear);
        let offset = scale.offset - thaum::f64::celsius.conversion().offset;
        if offset != 0.0 {
            for value in &mut values {
                *value += offset;
            }
        }
        Ok(values)
    }
}

#[cfg(feature = "serde")]
impl serde::Serialize for UnitSeries {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::{Error as _, SerializeStruct};
        if let Err(err) = validate_all_finite(&self.values) {
            return Err(S::Error::custom(err));
        }
        let mut st =
            serializer.serialize_struct("UnitSeries", 3 + usize::from(self.quantity.is_some()))?;
        if let Some(kind) = self.quantity {
            st.serialize_field("kind", kind.as_str())?;
        }
        st.serialize_field("prefix", &self.prefix)?;
        st.serialize_field("unit", &self.unit)?;
        st.serialize_field("values", &self.values)?;
        st.end()
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for UnitSeries {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct RawUnitSeries {
            kind: Option<String>,
            prefix: String,
            unit: String,
            values: Vec<f64>,
        }

        let raw = RawUnitSeries::deserialize(deserializer)?;
        let series =
            Self::new(&raw.prefix, &raw.unit, raw.values).map_err(serde::de::Error::custom)?;
        if let Some(name) = raw.kind {
            let kind = QuantityKind::from_name(&name)
                .ok_or_else(|| serde::de::Error::custom(format!("unknown quantity kind {name}")))?;
            series.with_kind(kind).map_err(serde::de::Error::custom)
        } else {
            Ok(series)
        }
    }
}
