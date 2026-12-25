use super::{
    LinearScale, PrefixedSeries, auto_scaled_values, canonicalize_prefix, converted,
    normalize_zero_slice, resolve_si_header, validate_all_finite, validate_conversion,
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
    pub fn parse(label: &str) -> Result<Self, ParseQuantityError> {
        let label = label.trim();
        if let Ok(unit) = thaum::RuntimeUnit::parse(label)
            && let (Some(prefix), base) = unit.parts()
        {
            return Self::new(prefix.ascii_symbol(), base);
        }
        Self::new("", label)
    }

    pub fn conversion(&self) -> UnitConversion {
        self.kind
    }

    pub fn prefix(&self) -> &str {
        &self.prefix
    }

    pub fn unit(&self) -> &str {
        &self.unit
    }

    /// Attach samples in the declared scale without reparsing the header.
    pub fn series(&self, values: Vec<f64>) -> Result<UnitSeries, ParseQuantityError> {
        self.clone().into_series(values)
    }

    pub fn into_series(self, values: Vec<f64>) -> Result<UnitSeries, ParseQuantityError> {
        validate_all_finite(&values)?;
        if let UnitConversion::Pressure(thaum::PressureReference::Absolute, _) = self.kind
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
            validate_conversion(&values, |v| scale.apply(v))?;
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

impl std::str::FromStr for SeriesUnit {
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
    pub fn new(
        prefix: impl AsRef<str>,
        unit: impl AsRef<str>,
        values: Vec<f64>,
    ) -> Result<Self, ParseQuantityError> {
        SeriesUnit::new(prefix.as_ref(), unit.as_ref())?.into_series(values)
    }

    /// Store typed samples, preserving point references and native reading scales.
    pub fn from_samples<T: thaum::SeriesSample>(samples: &[T]) -> Result<Self, ParseQuantityError> {
        let label = T::sample_unit();
        let values = samples
            .iter()
            .enumerate()
            .map(|(index, &v)| {
                v.stored_value()
                    .map_err(|e| ParseQuantityError::new(format!("sample {index}: {e}")))
            })
            .collect::<Result<Vec<_>, _>>()?;

        let mut series = if T::NATIVE {
            SeriesUnit::parse(&label)?.into_series(values)?
        } else {
            Self::from_label_auto(&label, &values)?
        };
        series.quantity = QuantityKind::of::<T::Quantity>();
        Ok(series)
    }

    /// Convert a column using a single checked header, including for empty columns.
    pub fn to_samples<T: thaum::SeriesSample>(&self) -> Result<Vec<T>, ParseQuantityError> {
        let label = self.unit_label();
        let header = thaum::RuntimeUnit::parse(&label)?;
        self.check_kind(QuantityKind::of::<T::Quantity>())?;
        if !header.accepts::<T::Quantity>() {
            return Err(ParseQuantityError::KindMismatch {
                expected: std::any::type_name::<T::Quantity>(),
                unit: label,
            });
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

    /// Read native values under a single label, choosing a compact prefix
    /// for unprefixed SI base units and spectral densities.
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

    pub fn from_db(values: Vec<f64>) -> Result<Self, ParseQuantityError> {
        Self::new("", "dB", values)
    }

    pub fn from_dbfs(values: Vec<f64>) -> Result<Self, ParseQuantityError> {
        Self::new("", "dBFS", values)
    }

    pub fn from_dbv(values: Vec<f64>) -> Result<Self, ParseQuantityError> {
        Self::new("", "dBV", values)
    }

    pub fn from_v_per_v(values: Vec<f64>) -> Result<Self, ParseQuantityError> {
        Self::new("", "V/V", values)
    }

    pub fn from_decibels(values: &[Decibel]) -> Result<Self, ParseQuantityError> {
        Self::new(
            "",
            "dB",
            values.iter().map(|v| normalize_zero(v.value())).collect(),
        )
    }

    pub fn from_dbm(values: &[Dbm]) -> Result<Self, ParseQuantityError> {
        Self::new(
            "",
            "dBm",
            values.iter().map(|v| normalize_zero(v.value())).collect(),
        )
    }

    pub fn from_dbw(values: &[Dbw]) -> Result<Self, ParseQuantityError> {
        Self::new(
            "",
            "dBW",
            values.iter().map(|v| normalize_zero(v.value())).collect(),
        )
    }

    pub fn from_dbv_typed(values: &[Dbv]) -> Result<Self, ParseQuantityError> {
        Self::new(
            "",
            "dBV",
            values.iter().map(|v| normalize_zero(v.value())).collect(),
        )
    }

    pub fn from_dbuv(values: &[Dbuv]) -> Result<Self, ParseQuantityError> {
        Self::new(
            "",
            "dBuV",
            values.iter().map(|v| normalize_zero(v.value())).collect(),
        )
    }

    pub fn from_dbu(values: &[Dbu]) -> Result<Self, ParseQuantityError> {
        Self::new(
            "",
            "dBu",
            values.iter().map(|v| normalize_zero(v.value())).collect(),
        )
    }

    pub fn from_dbfs_typed(values: &[Dbfs]) -> Result<Self, ParseQuantityError> {
        Self::new(
            "",
            "dBFS",
            values.iter().map(|v| normalize_zero(v.value())).collect(),
        )
    }

    pub fn from_db_ohm(values: &[DbOhm]) -> Result<Self, ParseQuantityError> {
        Self::new(
            "",
            "dBohm",
            values.iter().map(|v| normalize_zero(v.value())).collect(),
        )
    }

    pub fn from_dbc(values: &[Dbc]) -> Result<Self, ParseQuantityError> {
        Self::new(
            "",
            "dBc",
            values.iter().map(|v| normalize_zero(v.value())).collect(),
        )
    }

    pub fn from_dbc_per_hz(values: &[DbcPerHz]) -> Result<Self, ParseQuantityError> {
        Self::new(
            "",
            "dBc/Hz",
            values.iter().map(|v| normalize_zero(v.value())).collect(),
        )
    }

    pub fn from_dbm_per_hz(values: &[DbmPerHz]) -> Result<Self, ParseQuantityError> {
        Self::new(
            "",
            "dBm/Hz",
            values.iter().map(|v| normalize_zero(v.value())).collect(),
        )
    }

    pub fn from_db_per_decade(values: &[DbPerDecade]) -> Result<Self, ParseQuantityError> {
        Self::new(
            "",
            "dB/dec",
            values.iter().map(|v| normalize_zero(v.value())).collect(),
        )
    }

    pub fn from_noise_figure(values: &[NoiseFigure]) -> Result<Self, ParseQuantityError> {
        Self::new(
            "",
            "dB",
            values.iter().map(|v| normalize_zero(v.value())).collect(),
        )
    }

    pub fn from_nepers(values: &[Neper]) -> Result<Self, ParseQuantityError> {
        Self::new(
            "",
            "Np",
            values.iter().map(|v| normalize_zero(v.value())).collect(),
        )
    }

    pub fn from_octaves(values: &[Octave]) -> Result<Self, ParseQuantityError> {
        Self::new(
            "",
            "oct",
            values.iter().map(|v| normalize_zero(v.value())).collect(),
        )
    }

    pub fn from_decades(values: &[Decade]) -> Result<Self, ParseQuantityError> {
        Self::new(
            "",
            "dec",
            values.iter().map(|v| normalize_zero(v.value())).collect(),
        )
    }

    pub fn from_deg(values: Vec<f64>) -> Result<Self, ParseQuantityError> {
        Self::new("", "deg", values)
    }

    pub fn from_angles_deg(angles: &[thaum::f64::Angle]) -> Result<Self, ParseQuantityError> {
        let mut degs = vec![0.0_f64; angles.len()];
        thaum_simd::to_unit_slice(angles, thaum::f64::degree, &mut degs)
            .expect("matching slice length");
        normalize_zero_slice(&mut degs);
        Self::new("", "deg", degs)
    }

    /// Construct an affine Celsius temperature series (`{ "prefix": "", "unit": "degC", "values": [...] }`).
    pub fn from_celsius(values: Vec<f64>) -> Result<Self, ParseQuantityError> {
        Self::new("", "degC", values)
    }

    /// Convert canonical Kelvin SI readings into a Celsius `UnitSeries` (`degC`) via SIMD
    /// [`kelvin_to_celsius_slice`](thaum_simd::kelvin_to_celsius_slice).
    pub fn from_kelvin_as_celsius(kelvin_values: &[f64]) -> Result<Self, ParseQuantityError> {
        validate_all_finite(kelvin_values)?;
        let mut celsius = vec![0.0_f64; kelvin_values.len()];
        thaum_simd::kelvin_to_celsius_slice(kelvin_values, &mut celsius)
            .expect("matching slice length");
        normalize_zero_slice(&mut celsius);
        Self::new("", "degC", celsius)
    }

    /// Convert typed [`Temperature`](thaum::f64::Temperature) points into a Celsius `UnitSeries` (`degC`).
    pub fn from_temperatures_celsius(
        temps: &[thaum::f64::Temperature],
    ) -> Result<Self, ParseQuantityError> {
        let mut celsius = vec![0.0_f64; temps.len()];
        thaum_simd::temperatures_to_celsius_slice(temps, &mut celsius)
            .expect("matching slice length");
        normalize_zero_slice(&mut celsius);
        Self::new("", "degC", celsius)
    }

    pub fn from_percent(values: &[Percent]) -> Result<Self, ParseQuantityError> {
        Self::new(
            "",
            "%",
            values.iter().map(|v| normalize_zero(v.value())).collect(),
        )
    }

    pub fn from_ppm(values: &[Ppm]) -> Result<Self, ParseQuantityError> {
        Self::new(
            "",
            "ppm",
            values.iter().map(|v| normalize_zero(v.value())).collect(),
        )
    }

    pub fn from_ppb(values: &[Ppb]) -> Result<Self, ParseQuantityError> {
        Self::new(
            "",
            "ppb",
            values.iter().map(|v| normalize_zero(v.value())).collect(),
        )
    }

    pub fn from_tempco_ppm(values: &[TempCoPpm]) -> Result<Self, ParseQuantityError> {
        Self::new(
            "",
            "ppm/degC",
            values.iter().map(|v| normalize_zero(v.value())).collect(),
        )
    }

    pub fn from_voltage_noise(values: &[VoltageNoiseDensity]) -> Result<Self, ParseQuantityError> {
        let si: Vec<f64> = values.iter().map(|v| v.v_per_rthz()).collect();
        Self::from_voltage_noise_si(&si)
    }

    pub fn from_voltage_noise_si(si: &[f64]) -> Result<Self, ParseQuantityError> {
        let (sym, scaled) = auto_scaled_values(si, true);
        Self::new(sym, "V/rtHz", scaled)
    }

    pub fn from_current_noise(values: &[CurrentNoiseDensity]) -> Result<Self, ParseQuantityError> {
        let si: Vec<f64> = values.iter().map(|v| v.a_per_rthz()).collect();
        let (sym, scaled) = auto_scaled_values(&si, true);
        Self::new(sym, "A/rtHz", scaled)
    }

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

    pub fn from_dimensionless(values: Vec<f64>) -> Result<Self, ParseQuantityError> {
        Self::new("", "1", values)
    }

    /// Validate typed readings before copying them into a runtime series.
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
    pub fn into_prefixed<Q: PrefixedUnit>(self) -> Result<PrefixedSeries<Q>, ParseQuantityError> {
        self.check_kind(QuantityKind::of_linear::<Q>())?;
        PrefixedSeries::from_wire(&self.prefix, &self.unit, self.values)
    }

    #[inline]
    pub fn conversion(&self) -> UnitConversion {
        self.kind
    }

    pub fn prefix(&self) -> &str {
        &self.prefix
    }

    #[inline]
    pub fn unit(&self) -> &str {
        &self.unit
    }

    pub fn unit_label(&self) -> String {
        format!("{}{}", self.prefix, self.unit)
    }

    pub fn exp10(&self) -> i8 {
        SiPrefix::from_symbol(&self.prefix).map_or(0, SiPrefix::exponent)
    }

    #[inline]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Consume the series and return its raw stored `Vec<f64>` without copying.
    #[inline]
    pub fn into_values(self) -> Vec<f64> {
        self.values
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Convert to SI. Absolute logarithmic levels become watts, volts, or ohms.
    /// Relative and device-dependent readings require an explicit reference.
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
