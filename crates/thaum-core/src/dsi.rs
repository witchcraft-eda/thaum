//! PTB/BIPM Digital SI (`D-SI` v2.2.0) JSON and XML interchange.
//!
//! Implements the official PTB/BIPM Digital SI data model (`si:real`, `si:realList`,
//! `si:expandedUnc`, and `si:coverageInterval`) under XML namespace [`DSI_XML_NAMESPACE`]
//! (`https://ptb.de/si`) in pure safe Rust with full `#![no_std]` + `alloc` support.
//!
//! Both official PTB backslash unit strings (for example `\volt`, `\milli\volt`, `\kilo\ohm`,
//! `\kilogram`, `\metre\second\tothe{-1}`, `\metre\per\second`) and case-sensitive UCUM unit
//! strings (`"V"`, `"mV"`, `"kOhm"`, `"m/s"`, `"kg.m/s2"`, `"Cel"`) are parsed and verified
//! against physical dimensions and nominal quantity kinds.

#![cfg(feature = "d-si")]

use alloc::borrow::ToOwned;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt::{self, Write as _};

use serde_json::{Map, Number, Value};

use crate::conversion::LinearScale;
use crate::dimension::Dimension;
use crate::ucum::{ParsedUcumUnit, format_ucum_unit, parse_ucum_unit};
use crate::{Coordinate, DynQuantity, ParseQuantityError, PrefixedUnit, QuantityKind};

/// Official PTB/BIPM Digital SI XML namespace URI (`D-SI` v2.2.0).
pub const DSI_XML_NAMESPACE: &str = "https://ptb.de/si";

/// Supported PTB/BIPM Digital SI schema version implemented by this module.
pub const DSI_VERSION: &str = "2.2.0";

/// Maximum XML element nesting depth permitted by the safe recursive parser.
const MAX_XML_DEPTH: usize = 64;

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

// --- D-SI unit translation & formatting ---

fn dsi_prefix_to_ucum(cmd: &str) -> Option<&'static str> {
    match cmd {
        "quetta" => Some("Q"),
        "ronna" => Some("R"),
        "yotta" => Some("Y"),
        "zetta" => Some("Z"),
        "exa" => Some("E"),
        "peta" => Some("P"),
        "tera" => Some("T"),
        "giga" => Some("G"),
        "mega" => Some("M"),
        "kilo" => Some("k"),
        "hecto" => Some("h"),
        "deca" | "deka" => Some("da"),
        "deci" => Some("d"),
        "centi" => Some("c"),
        "milli" => Some("m"),
        "micro" => Some("u"),
        "nano" => Some("n"),
        "pico" => Some("p"),
        "femto" => Some("f"),
        "atto" => Some("a"),
        "zepto" => Some("z"),
        "yocto" => Some("y"),
        "ronto" => Some("r"),
        "quecto" => Some("q"),
        "kibi" => Some("Ki"),
        "mebi" => Some("Mi"),
        "gibi" => Some("Gi"),
        "tebi" => Some("Ti"),
        _ => None,
    }
}

fn dsi_unit_token_to_ucum(cmd: &str) -> Option<&'static str> {
    match cmd {
        "kilogram" => Some("kg"),
        "gram" => Some("g"),
        "metre" | "meter" => Some("m"),
        "second" => Some("s"),
        "ampere" => Some("A"),
        "kelvin" => Some("K"),
        "mole" => Some("mol"),
        "candela" => Some("cd"),
        "hertz" => Some("Hz"),
        "newton" => Some("N"),
        "pascal" => Some("Pa"),
        "joule" => Some("J"),
        "watt" => Some("W"),
        "coulomb" => Some("C"),
        "volt" => Some("V"),
        "farad" => Some("F"),
        "ohm" => Some("Ohm"),
        "siemens" => Some("S"),
        "weber" => Some("Wb"),
        "tesla" => Some("T"),
        "henry" => Some("H"),
        "lumen" => Some("lm"),
        "lux" => Some("lx"),
        "becquerel" => Some("Bq"),
        "gray" => Some("Gy"),
        "sievert" => Some("Sv"),
        "katal" => Some("kat"),
        "radian" => Some("rad"),
        "steradian" => Some("sr"),
        "degreeCelsius" | "degreecelsius" | "celsius" => Some("Cel"),
        "one" => Some("1"),
        "percent" => Some("%"),
        "ppm" => Some("[ppm]"),
        "ppb" => Some("[ppb]"),
        "degree" => Some("deg"),
        "arcminute" => Some("'"),
        "arcsecond" => Some("''"),
        "minute" => Some("min"),
        "hour" => Some("h"),
        "day" => Some("d"),
        "litre" | "liter" => Some("L"),
        "tonne" => Some("t"),
        "electronvolt" => Some("eV"),
        "dalton" | "atomicmassunit" => Some("u"),
        "bar" => Some("bar"),
        "angstrom" => Some("Ao"),
        "bit" => Some("bit"),
        "byte" => Some("By"),
        _ => None,
    }
}

fn parse_braced_exponent(input: &str, pos: &mut usize) -> Result<i16, DsiError> {
    let bytes = input.as_bytes();

    while *pos < bytes.len() && bytes[*pos].is_ascii_whitespace() {
        *pos += 1;
    }

    if *pos >= bytes.len() || bytes[*pos] != b'{' {
        return Err(DsiError::InvalidUnit(format!(
            "expected '{{exponent}}' in D-SI unit '{input}'"
        )));
    }

    *pos += 1;
    let start = *pos;

    while *pos < bytes.len() && bytes[*pos] != b'}' {
        *pos += 1;
    }

    if *pos >= bytes.len() || bytes[*pos] != b'}' {
        return Err(DsiError::InvalidUnit(format!(
            "unclosed '{{' in D-SI unit exponent '{input}'"
        )));
    }

    let inner = input[start..*pos].trim();
    *pos += 1;

    if inner.is_empty() {
        return Err(DsiError::InvalidUnit(format!(
            "empty exponent in D-SI unit '{input}'"
        )));
    }

    inner.parse::<i16>().map_err(|_| {
        DsiError::InvalidUnit(format!(
            "invalid integer exponent '{inner}' in D-SI unit '{input}'"
        ))
    })
}

fn apply_ucum_exponent(token: &mut String, exp: i16) {
    if token == "1" || exp == 0 {
        token.clear();
        token.push('1');
    } else if exp != 1 {
        let _ = write!(token, "{exp}");
    }
}

fn translate_dsi_backslash_to_ucum(input: &str) -> Result<String, DsiError> {
    let bytes = input.as_bytes();
    let mut pos = 0;

    let mut factors: Vec<(bool, String)> = Vec::new();
    let mut pending_div = false;
    let mut pending_prefix: Option<&'static str> = None;
    let mut pending_prefix_exp: Option<i16> = None;
    let mut expect_factor = false;
    let mut last_has_exp = false;

    while pos < bytes.len() {
        let b = bytes[pos];

        if b.is_ascii_whitespace() {
            pos += 1;
            continue;
        }

        if b == b'/' {
            if pending_div || pending_prefix.is_some() || pending_prefix_exp.is_some() {
                return Err(DsiError::InvalidUnit(format!(
                    "unexpected '/' in D-SI unit '{input}'"
                )));
            }

            pending_div = true;
            expect_factor = true;
            pos += 1;
            continue;
        }

        if b == b'.' || b == b'*' {
            if factors.is_empty()
                || pending_div
                || pending_prefix.is_some()
                || pending_prefix_exp.is_some()
                || expect_factor
            {
                return Err(DsiError::InvalidUnit(format!(
                    "unexpected separator '{}' in D-SI unit '{input}'",
                    b as char
                )));
            }

            expect_factor = true;
            pos += 1;
            continue;
        }

        if b != b'\\' {
            let ch = input[pos..].chars().next().unwrap_or('?');
            return Err(DsiError::InvalidUnit(format!(
                "unexpected character '{ch}' in D-SI unit '{input}'"
            )));
        }

        pos += 1;
        let cmd_start = pos;

        while pos < bytes.len() && bytes[pos].is_ascii_alphabetic() {
            pos += 1;
        }

        let cmd = &input[cmd_start..pos];

        if cmd.is_empty() {
            return Err(DsiError::InvalidUnit(format!(
                "empty backslash token in D-SI unit '{input}'"
            )));
        }

        match cmd {
            "per" => {
                if pending_div || pending_prefix.is_some() || pending_prefix_exp.is_some() {
                    return Err(DsiError::InvalidUnit(format!(
                        "unexpected '\\per' in D-SI unit '{input}'"
                    )));
                }

                pending_div = true;
                expect_factor = true;
            }
            "cdot" | "times" => {
                if factors.is_empty()
                    || pending_div
                    || pending_prefix.is_some()
                    || pending_prefix_exp.is_some()
                    || expect_factor
                {
                    return Err(DsiError::InvalidUnit(format!(
                        "unexpected '\\{cmd}' in D-SI unit '{input}'"
                    )));
                }

                expect_factor = true;
            }
            "square" | "cubic" => {
                if pending_prefix.is_some() || pending_prefix_exp.is_some() {
                    return Err(DsiError::InvalidUnit(format!(
                        "unexpected '\\{cmd}' in D-SI unit '{input}'"
                    )));
                }

                pending_prefix_exp = Some(if cmd == "square" { 2 } else { 3 });
                expect_factor = true;
            }
            "raiseto" => {
                if pending_prefix.is_some() || pending_prefix_exp.is_some() {
                    return Err(DsiError::InvalidUnit(format!(
                        "unexpected '\\raiseto' in D-SI unit '{input}'"
                    )));
                }

                let exp = parse_braced_exponent(input, &mut pos)?;
                pending_prefix_exp = Some(exp);
                expect_factor = true;
            }
            "tothe" | "squared" | "cubed" => {
                if factors.is_empty()
                    || pending_div
                    || pending_prefix.is_some()
                    || pending_prefix_exp.is_some()
                    || expect_factor
                    || last_has_exp
                {
                    return Err(DsiError::InvalidUnit(format!(
                        "unexpected '\\{cmd}' in D-SI unit '{input}'"
                    )));
                }

                let exp = match cmd {
                    "tothe" => parse_braced_exponent(input, &mut pos)?,
                    "squared" => 2,
                    _ => 3,
                };

                if let Some(last) = factors.last_mut() {
                    apply_ucum_exponent(&mut last.1, exp);
                }

                last_has_exp = true;
            }
            other => {
                if let Some(ucum_prefix) = dsi_prefix_to_ucum(other) {
                    if pending_prefix.is_some() {
                        return Err(DsiError::InvalidUnit(format!(
                            "consecutive SI prefixes in D-SI unit '{input}'"
                        )));
                    }

                    pending_prefix = Some(ucum_prefix);
                    expect_factor = true;
                } else if let Some(ucum_unit) = dsi_unit_token_to_ucum(other) {
                    let mut token = if let Some(prefix) = pending_prefix.take() {
                        if other == "kilogram" {
                            return Err(DsiError::InvalidUnit(format!(
                                "cannot apply SI prefix to '\\kilogram' in D-SI unit '{input}'"
                            )));
                        }

                        format!("{prefix}{ucum_unit}")
                    } else {
                        ucum_unit.to_owned()
                    };

                    if let Some(exp) = pending_prefix_exp.take() {
                        apply_ucum_exponent(&mut token, exp);
                        last_has_exp = true;
                    } else {
                        last_has_exp = false;
                    }

                    factors.push((pending_div, token));
                    pending_div = false;
                    expect_factor = false;
                } else {
                    return Err(DsiError::InvalidUnit(format!(
                        "unknown D-SI unit token '\\{other}'"
                    )));
                }
            }
        }
    }

    if factors.is_empty()
        || pending_div
        || pending_prefix.is_some()
        || pending_prefix_exp.is_some()
        || expect_factor
    {
        return Err(DsiError::InvalidUnit(format!(
            "incomplete D-SI unit expression '{input}'"
        )));
    }

    let mut ucum = String::new();

    for (idx, (is_div, tok)) in factors.into_iter().enumerate() {
        if idx == 0 {
            if is_div {
                ucum.push('/');
            }

            ucum.push_str(&tok);
        } else {
            ucum.push(if is_div { '/' } else { '.' });
            ucum.push_str(&tok);
        }
    }

    Ok(ucum)
}

/// Translate a PTB/BIPM D-SI backslash unit string (or direct UCUM unit string) into a
/// validated case-sensitive UCUM unit expression.
///
/// Accepts official D-SI tokens (`\volt`, `\milli\volt`, `\kilo\ohm`, `\kilogram`,
/// `\metre\second\tothe{-1}`, `\metre\per\second`, `\degreeCelsius`, `\one`, etc.) as well as
/// direct UCUM codes (`"V"`, `"mV"`, `"kOhm"`, `"m/s"`, `"kg.m/s2"`, `"Cel"`).
///
/// # Errors
///
/// Returns [`DsiError::InvalidUnit`] if `unit` is empty, contains unknown or malformed D-SI
/// tokens, or fails UCUM validation.
pub fn dsi_unit_to_ucum(unit: &str) -> Result<String, DsiError> {
    let trimmed = unit.trim();

    if trimmed.is_empty() {
        return Err(DsiError::InvalidUnit(
            "D-SI unit string is empty".to_owned(),
        ));
    }

    let candidate = if trimmed.contains('\\') {
        translate_dsi_backslash_to_ucum(trimmed)?
    } else {
        trimmed.to_owned()
    };

    let parsed = parse_ucum_unit(&candidate)
        .map_err(|err| DsiError::InvalidUnit(format!("invalid D-SI unit '{unit}': {err}")))?;

    if trimmed.contains('\\') {
        Ok(candidate)
    } else {
        Ok(parsed.canonical_code().to_owned())
    }
}

/// Parse a PTB/BIPM D-SI unit string or UCUM unit string into exact SI conversion metadata
/// ([`ParsedUcumUnit`]), carrying physical [`Dimension`], exact scale/divisor, optional
/// temperature offset, and optional nominal [`QuantityKind`].
///
/// # Errors
///
/// Returns [`DsiError::InvalidUnit`] if `unit` cannot be translated or parsed as a valid D-SI
/// or UCUM unit expression.
pub fn parse_dsi_unit(unit: &str) -> Result<ParsedUcumUnit, DsiError> {
    let ucum = dsi_unit_to_ucum(unit)?;

    parse_ucum_unit(&ucum)
        .map_err(|err| DsiError::InvalidUnit(format!("invalid D-SI unit '{unit}': {err}")))
}

/// Return the canonical PTB/BIPM D-SI backslash unit string for a [`QuantityKind`].
pub const fn dsi_code_for_kind(kind: QuantityKind) -> &'static str {
    match kind {
        QuantityKind::Temperature | QuantityKind::TemperatureDifference => r"\kelvin",
        QuantityKind::AbsolutePressure
        | QuantityKind::GaugePressure
        | QuantityKind::Pressure
        | QuantityKind::PressureDifference => r"\pascal",
        QuantityKind::Action => r"\joule\second",
        QuantityKind::InverseAmountOfSubstance => r"\mole\tothe{-1}",
        QuantityKind::GravitationalConstant => {
            r"\metre\tothe{3}\kilogram\tothe{-1}\second\tothe{-2}"
        }
        QuantityKind::ChargePerAmount => r"\coulomb\mole\tothe{-1}",
        QuantityKind::LuminousEfficacy => r"\lumen\watt\tothe{-1}",
        QuantityKind::Time => r"\second",
        QuantityKind::Volume => r"\metre\tothe{3}",
        QuantityKind::AmountOfSubstance => r"\mole",
        QuantityKind::MolarConcentration => r"\mole\metre\tothe{-3}",
        QuantityKind::InverseMolarConcentration => r"\metre\tothe{3}\mole\tothe{-1}",
        QuantityKind::SecondOrderRateConstant => r"\metre\tothe{3}\mole\tothe{-1}\second\tothe{-1}",
        QuantityKind::InverseTime => r"\hertz",
        QuantityKind::MolarConcentrationRate => r"\mole\metre\tothe{-3}\second\tothe{-1}",
        QuantityKind::Length => r"\metre",
        QuantityKind::Area => r"\metre\tothe{2}",
        QuantityKind::Energy => r"\joule",
        QuantityKind::Power => r"\watt",
        QuantityKind::HeatCapacity => r"\joule\kelvin\tothe{-1}",
        QuantityKind::ThermalConductance => r"\watt\kelvin\tothe{-1}",
        QuantityKind::ThermalDiffusivity | QuantityKind::KinematicViscosity => {
            r"\metre\tothe{2}\second\tothe{-1}"
        }
        QuantityKind::TemperatureRate => r"\kelvin\second\tothe{-1}",
        QuantityKind::Angle => r"\radian",
        QuantityKind::AngularVelocity => r"\radian\second\tothe{-1}",
        QuantityKind::AngularAcceleration => r"\radian\second\tothe{-2}",
        QuantityKind::Velocity => r"\metre\second\tothe{-1}",
        QuantityKind::VelocitySquared => r"\metre\tothe{2}\second\tothe{-2}",
        QuantityKind::SpecificEnthalpy
        | QuantityKind::SpecificInternalEnergy
        | QuantityKind::HeatingValue => r"\joule\kilogram\tothe{-1}",
        QuantityKind::Mass => r"\kilogram",
        QuantityKind::MassDensity => r"\kilogram\metre\tothe{-3}",
        QuantityKind::LinearMassDensity => r"\kilogram\metre\tothe{-1}",
        QuantityKind::GravitationalParameter => r"\metre\tothe{3}\second\tothe{-2}",
        QuantityKind::Force => r"\newton",
        QuantityKind::Stiffness => r"\newton\metre\tothe{-1}",
        QuantityKind::Damping => r"\newton\second\metre\tothe{-1}",
        QuantityKind::Momentum => r"\kilogram\metre\second\tothe{-1}",
        QuantityKind::MassLength => r"\kilogram\metre",
        QuantityKind::MomentOfInertia => r"\kilogram\metre\tothe{2}",
        QuantityKind::ForceLengthProduct | QuantityKind::Torque => r"\newton\metre",
        QuantityKind::AngularMomentum => r"\kilogram\metre\tothe{2}\second\tothe{-1}",
        QuantityKind::Acceleration => r"\metre\second\tothe{-2}",
        QuantityKind::LengthPerAngle => r"\metre\radian\tothe{-1}",
        QuantityKind::Charge => r"\coulomb",
        QuantityKind::Current => r"\ampere",
        QuantityKind::CurrentRate => r"\ampere\second\tothe{-1}",
        QuantityKind::Voltage => r"\volt",
        QuantityKind::Resistance => r"\ohm",
        QuantityKind::Inductance => r"\henry",
        QuantityKind::Capacitance => r"\farad",
        QuantityKind::InverseCapacitance => r"\farad\tothe{-1}",
        QuantityKind::TimeSquared => r"\second\tothe{2}",
        QuantityKind::InverseTimeSquared => r"\second\tothe{-2}",
        QuantityKind::Ratio => r"\one",
        QuantityKind::LuminousIntensity => r"\candela",
        QuantityKind::SolidAngle => r"\steradian",
        QuantityKind::ElectricalConductance => r"\siemens",
        QuantityKind::MagneticFlux => r"\weber",
        QuantityKind::MagneticFluxDensity => r"\tesla",
        QuantityKind::LuminousFlux => r"\lumen",
        QuantityKind::Illuminance => r"\lux",
        QuantityKind::Activity => r"\becquerel",
        QuantityKind::AbsorbedDose => r"\gray",
        QuantityKind::EquivalentDose => r"\sievert",
        QuantityKind::CatalyticActivity => r"\katal",
        QuantityKind::WaveNumber => r"\metre\tothe{-1}",
        QuantityKind::SurfaceMassDensity => r"\kilogram\metre\tothe{-2}",
        QuantityKind::SpecificVolume => r"\metre\tothe{3}\kilogram\tothe{-1}",
        QuantityKind::CurrentDensity => r"\ampere\metre\tothe{-2}",
        QuantityKind::MagneticFieldStrength | QuantityKind::CurrentPerLength => {
            r"\ampere\metre\tothe{-1}"
        }
        QuantityKind::Luminance => r"\candela\metre\tothe{-2}",
        QuantityKind::DynamicViscosity => r"\pascal\second",
        QuantityKind::Irradiance => r"\watt\metre\tothe{-2}",
        QuantityKind::SpecificHeatCapacity
        | QuantityKind::SpecificEntropy
        | QuantityKind::SpecificGasConstant => r"\joule\kilogram\tothe{-1}\kelvin\tothe{-1}",
        QuantityKind::ThermalConductivity => r"\watt\metre\tothe{-1}\kelvin\tothe{-1}",
        QuantityKind::EnergyDensity => r"\joule\metre\tothe{-3}",
        QuantityKind::ElectricFieldStrength => r"\volt\metre\tothe{-1}",
        QuantityKind::ChargeDensity => r"\coulomb\metre\tothe{-3}",
        QuantityKind::SurfaceChargeDensity => r"\coulomb\metre\tothe{-2}",
        QuantityKind::Permittivity | QuantityKind::CapacitancePerLength => {
            r"\farad\metre\tothe{-1}"
        }
        QuantityKind::Permeability | QuantityKind::InductancePerLength => r"\henry\metre\tothe{-1}",
        QuantityKind::MolarEnergy => r"\joule\mole\tothe{-1}",
        QuantityKind::MolarMass => r"\kilogram\mole\tothe{-1}",
        QuantityKind::MolarHeatCapacity => r"\joule\mole\tothe{-1}\kelvin\tothe{-1}",
        QuantityKind::Exposure => r"\coulomb\kilogram\tothe{-1}",
        QuantityKind::AbsorbedDoseRate => r"\gray\second\tothe{-1}",
        QuantityKind::RadiantIntensity => r"\watt\steradian\tothe{-1}",
        QuantityKind::Radiance => r"\watt\metre\tothe{-2}\steradian\tothe{-1}",
        QuantityKind::CatalyticActivityConcentration => r"\katal\metre\tothe{-3}",
        QuantityKind::MagneticMoment => r"\joule\tesla\tothe{-1}",
        QuantityKind::TemperatureSquared => r"\kelvin\tothe{2}",
        QuantityKind::TemperatureFourthPower => r"\kelvin\tothe{4}",
        QuantityKind::ThermalRadiationCoefficient => r"\watt\metre\tothe{-2}\kelvin\tothe{-4}",
        QuantityKind::WavelengthTemperature => r"\metre\kelvin",
        QuantityKind::FrequencyPerTemperature => r"\hertz\kelvin\tothe{-1}",
        QuantityKind::InverseVoltage => r"\volt\tothe{-1}",
        QuantityKind::TransconductanceParameter => r"\ampere\volt\tothe{-2}",
        QuantityKind::CarrierMobility => r"\metre\tothe{2}\volt\tothe{-1}\second\tothe{-1}",
        QuantityKind::LinearChargeDensity => r"\coulomb\metre\tothe{-1}",
        QuantityKind::SurfaceNumberDensity => r"\metre\tothe{-2}",
        QuantityKind::CapacitancePerVoltage => r"\farad\volt\tothe{-1}",
        QuantityKind::VoltagePerTemperature => r"\volt\kelvin\tothe{-1}",
        QuantityKind::VolumetricNumberDensity => r"\metre\tothe{-3}",
        QuantityKind::CapacitancePerArea => r"\farad\metre\tothe{-2}",
        QuantityKind::VoltageRate => r"\volt\second\tothe{-1}",
        QuantityKind::ResistancePerLength => r"\ohm\metre\tothe{-1}",
        QuantityKind::Resistivity => r"\ohm\metre",
        QuantityKind::Conductivity => r"\siemens\metre\tothe{-1}",
        QuantityKind::ThermalResistance => r"\kelvin\watt\tothe{-1}",
        QuantityKind::InverseTemperature => r"\kelvin\tothe{-1}",
        QuantityKind::VoltageLength => r"\volt\metre",
        QuantityKind::MassFlow => r"\kilogram\second\tothe{-1}",
        QuantityKind::VolumeFlow => r"\metre\tothe{3}\second\tothe{-1}",
        QuantityKind::MassFlux => r"\kilogram\metre\tothe{-2}\second\tothe{-1}",
        QuantityKind::PressureRate => r"\pascal\second\tothe{-1}",
        QuantityKind::Compressibility => r"\pascal\tothe{-1}",
        QuantityKind::HeatTransferCoefficient => r"\watt\metre\tothe{-2}\kelvin\tothe{-1}",
        QuantityKind::RotationalStiffness => r"\newton\metre\radian\tothe{-1}",
        QuantityKind::RotationalDamping => r"\newton\metre\second\radian\tothe{-1}",
        QuantityKind::Jerk => r"\metre\second\tothe{-3}",
        QuantityKind::Compliance => r"\metre\newton\tothe{-1}",
        QuantityKind::SpecificFuelConsumption => r"\kilogram\joule\tothe{-1}",
        QuantityKind::FuelConsumption => r"\metre\tothe{3}\metre\tothe{-1}",
        QuantityKind::VoltageSquared => r"\volt\tothe{2}",
        QuantityKind::CurrentSquared => r"\ampere\tothe{2}",
        QuantityKind::ChargeDensityRate => r"\ampere\metre\tothe{-3}",
        QuantityKind::TemperatureGradient => r"\kelvin\metre\tothe{-1}",
        QuantityKind::VolumetricPowerDensity => r"\watt\metre\tothe{-3}",
    }
}

/// Format a [`Dimension`] and optional nominal [`QuantityKind`] in either official PTB D-SI
/// backslash syntax ([`DsiUnitFormat::DsiBackslash`]) or UCUM notation ([`DsiUnitFormat::Ucum`]).
pub fn format_dsi_unit(
    dimension: Dimension,
    kind: Option<QuantityKind>,
    format: DsiUnitFormat,
) -> String {
    match format {
        DsiUnitFormat::Ucum => format_ucum_unit(dimension, kind),
        DsiUnitFormat::DsiBackslash => {
            if let Some(k) = kind {
                return dsi_code_for_kind(k).to_owned();
            }

            let exp = dimension.to_exponents();
            let ordered: [(&str, i16); 8] = [
                (r"\kilogram", exp[3]),
                (r"\metre", exp[0]),
                (r"\second", exp[2]),
                (r"\ampere", exp[5]),
                (r"\kelvin", exp[4]),
                (r"\mole", exp[1]),
                (r"\candela", exp[7]),
                (r"\radian", exp[6]),
            ];

            let mut out = String::new();

            for (tok, power) in ordered {
                if power == 1 {
                    out.push_str(tok);
                } else if power != 0 {
                    out.push_str(tok);
                    let _ = write!(out, "\\tothe{{{power}}}");
                }
            }

            if out.is_empty() {
                r"\one".to_owned()
            } else {
                out
            }
        }
    }
}

fn format_dsi_unit_for_quantity<Q: PrefixedUnit>(format: DsiUnitFormat) -> String {
    let dimension = Dimension::from_exponents(Q::dimension_exponents());
    let kind = QuantityKind::of_linear::<Q>();

    format_dsi_unit(dimension, kind, format)
}

fn linear_scale_of(unit: &ParsedUcumUnit) -> LinearScale {
    LinearScale::from_factors((unit.scale(), unit.inv_scale()))
}

fn from_si_linear_clean(unit: &ParsedUcumUnit, si: f64) -> Result<f64, DsiError> {
    if !si.is_finite() {
        return Err(DsiError::NonFinite);
    }

    let linear = linear_scale_of(unit);
    let approx = linear.inverse().apply(si);

    if !approx.is_finite() {
        return Err(DsiError::NonFinite);
    }

    let clean = crate::format::roundtrip_value(si, approx, |v| linear.apply(v));

    if !clean.is_finite() {
        return Err(DsiError::NonFinite);
    }

    Ok(clean)
}

fn from_si_value_clean(unit: &ParsedUcumUnit, si: f64) -> Result<f64, DsiError> {
    if !si.is_finite() {
        return Err(DsiError::NonFinite);
    }

    let approx = unit.from_si(si);

    if !approx.is_finite() {
        return Err(DsiError::NonFinite);
    }

    let clean = crate::format::roundtrip_value(si, approx, |v| unit.to_si(v));

    if !clean.is_finite() {
        return Err(DsiError::NonFinite);
    }

    Ok(clean)
}

fn rescale_expanded_uncertainty(
    eu: &DsiExpandedUncertainty,
    old_unit: &ParsedUcumUnit,
    new_unit: &ParsedUcumUnit,
) -> Result<DsiExpandedUncertainty, DsiError> {
    eu.validate()?;

    let old_linear = linear_scale_of(old_unit);
    let new_linear = linear_scale_of(new_unit);

    let new_uncertainty = if old_linear == new_linear {
        eu.uncertainty
    } else {
        let unc_si = old_linear.apply(eu.uncertainty);
        from_si_linear_clean(new_unit, unc_si)?
    };

    DsiExpandedUncertainty::new(
        new_uncertainty,
        eu.coverage_factor,
        eu.coverage_probability,
        eu.distribution.clone(),
    )
}

fn rescale_coverage_interval(
    ci: &DsiCoverageInterval,
    old_unit: &ParsedUcumUnit,
    new_unit: &ParsedUcumUnit,
    affine_endpoints: bool,
) -> Result<DsiCoverageInterval, DsiError> {
    ci.validate()?;

    let old_linear = linear_scale_of(old_unit);
    let new_linear = linear_scale_of(new_unit);

    let new_std = if old_linear == new_linear {
        ci.standard_uncertainty
    } else {
        let std_si = old_linear.apply(ci.standard_uncertainty);
        from_si_linear_clean(new_unit, std_si)?
    };

    let (new_min, new_max) = if old_linear == new_linear && old_unit.offset() == new_unit.offset() {
        (ci.interval_min, ci.interval_max)
    } else if affine_endpoints {
        let min_si = old_unit.to_si(ci.interval_min);
        let max_si = old_unit.to_si(ci.interval_max);
        (
            from_si_value_clean(new_unit, min_si)?,
            from_si_value_clean(new_unit, max_si)?,
        )
    } else {
        let min_si = old_linear.apply(ci.interval_min);
        let max_si = old_linear.apply(ci.interval_max);
        (
            from_si_linear_clean(new_unit, min_si)?,
            from_si_linear_clean(new_unit, max_si)?,
        )
    };

    DsiCoverageInterval::new(
        new_std,
        new_min,
        new_max,
        ci.coverage_probability,
        ci.distribution.clone(),
    )
}

fn parse_dsi_unit_for_quantity<Q: PrefixedUnit>(
    unit_str: &str,
) -> Result<ParsedUcumUnit, DsiError> {
    let parsed = parse_dsi_unit(unit_str)?;

    if parsed.offset().is_some_and(|offset| offset != 0.0) {
        return Err(DsiError::DimensionMismatch {
            expected: Q::LABEL.to_owned(),
            actual: unit_str.to_owned(),
        });
    }

    let expected = Dimension::from_exponents(Q::dimension_exponents());

    if !expected.accepts_input(parsed.dimension()) {
        return Err(DsiError::DimensionMismatch {
            expected: Q::LABEL.to_owned(),
            actual: unit_str.to_owned(),
        });
    }

    let linear_kind = if parsed.offset() == Some(0.0) {
        Some(QuantityKind::TemperatureDifference.type_id())
    } else {
        parsed.kind().map(QuantityKind::type_id)
    };

    if expected == parsed.dimension() && !crate::parsing::accepts_kind(Q::wire_kind(), linear_kind)
    {
        return Err(DsiError::DimensionMismatch {
            expected: Q::LABEL.to_owned(),
            actual: unit_str.to_owned(),
        });
    }

    Ok(parsed)
}

// --- Shared wire representation ---

#[derive(Clone, Debug)]
struct RawDsiReal {
    label: Option<String>,
    value: f64,
    unit: String,
    date_time: Option<String>,
    expanded_uncertainty: Option<DsiExpandedUncertainty>,
    coverage_interval: Option<DsiCoverageInterval>,
}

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
        let parsed_unit = parse_dsi_unit(&unit)?;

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
        let parsed_unit = parse_dsi_unit(&unit)?;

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
        let new_parsed = parse_dsi_unit(&new_unit)?;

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

        let parsed_unit = parse_dsi_unit(&raw.unit)?;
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
        let mut inner = Map::new();

        if let Some(ref label) = self.label {
            inner.insert("si:label".to_owned(), Value::String(label.clone()));
        }

        let mut array = Vec::with_capacity(self.items.len());

        for item in &self.items {
            let raw = item.to_raw()?;
            array.push(Value::Object(raw_real_to_json_map(&raw)?));
        }

        inner.insert("si:real".to_owned(), Value::Array(array));

        let mut root = Map::new();
        root.insert("si:realList".to_owned(), Value::Object(inner));

        serde_json::to_string(&Value::Object(root))
            .map_err(|err| DsiError::InvalidJson(err.to_string()))
    }

    /// Parse a PTB/BIPM D-SI JSON list (`{ "si:realList": { "si:real": [...] } }` or unwrapped)
    /// into a [`DsiRealList<Q>`].
    ///
    /// # Errors
    ///
    /// Returns [`DsiError`] if the JSON structure is invalid or any member record fails unit,
    /// dimension, kind, or uncertainty validation.
    pub fn from_dsi_json(json: &str) -> Result<Self, DsiError> {
        let parsed: Value =
            serde_json::from_str(json).map_err(|err| DsiError::InvalidJson(err.to_string()))?;

        let root_obj = parsed
            .as_object()
            .ok_or_else(|| DsiError::InvalidJson("expected a JSON object".to_owned()))?;

        let list_obj = if let Some(wrapped) = get_json_field(root_obj, "si:realList", "realList")? {
            wrapped.as_object().ok_or_else(|| {
                DsiError::InvalidJson("'si:realList' must be a JSON object".to_owned())
            })?
        } else {
            root_obj
        };

        let label = get_optional_json_string(list_obj, "si:label", "label")?;

        let items_val = get_json_field(list_obj, "si:real", "real")?.ok_or_else(|| {
            DsiError::InvalidJson("missing required 'si:real' array in 'si:realList'".to_owned())
        })?;

        let items_arr = items_val.as_array().ok_or_else(|| {
            DsiError::InvalidJson("'si:real' inside 'si:realList' must be a JSON array".to_owned())
        })?;

        let mut items = Vec::with_capacity(items_arr.len());

        for entry in items_arr {
            let entry_obj = entry.as_object().ok_or_else(|| {
                DsiError::InvalidJson("each entry in 'si:real' must be a JSON object".to_owned())
            })?;

            let raw = parse_raw_real_from_json_map(entry_obj)?;
            items.push(DsiReal::from_raw(raw)?);
        }

        Ok(Self { label, items })
    }

    /// Serialize this list as official PTB/BIPM D-SI XML
    /// (`<si:realList xmlns:si="https://ptb.de/si">...</si:realList>`).
    ///
    /// # Errors
    ///
    /// Returns [`DsiError`] if any member record fails validation.
    pub fn to_dsi_xml(&self) -> Result<String, DsiError> {
        let mut out = String::new();
        out.push_str("<si:realList xmlns:si=\"");
        out.push_str(DSI_XML_NAMESPACE);
        out.push_str("\">");

        if let Some(ref label) = self.label {
            out.push_str("<si:label>");
            xml_escape(label, &mut out);
            out.push_str("</si:label>");
        }

        for item in &self.items {
            let raw = item.to_raw()?;
            write_raw_real_xml(&raw, false, &mut out)?;
        }

        out.push_str("</si:realList>");

        Ok(out)
    }

    /// Parse an official PTB/BIPM D-SI XML `<si:realList>` document into a [`DsiRealList<Q>`].
    ///
    /// # Errors
    ///
    /// Returns [`DsiError`] if the XML is malformed, the root element is not `si:realList`, or
    /// any member `<si:real>` element fails validation.
    pub fn from_dsi_xml(xml: &str) -> Result<Self, DsiError> {
        let root = parse_xml_document(xml)?;
        let prefixes = collect_si_prefixes(&root, &[]);

        if si_local_name(&root.raw_name, &prefixes) != Some("realList") {
            return Err(DsiError::InvalidXml(format!(
                "expected root element 'si:realList', found '{}'",
                root.raw_name
            )));
        }

        let mut label: Option<String> = None;
        let mut items = Vec::new();

        for child in &root.children {
            let child_prefixes = collect_si_prefixes(child, &prefixes);

            match si_local_name(&child.raw_name, &child_prefixes) {
                Some("label") => {
                    if label.is_some() {
                        return Err(DsiError::InvalidXml(
                            "duplicate 'si:label' element in 'si:realList'".to_owned(),
                        ));
                    }

                    ensure_leaf_xml(child)?;
                    label = Some(child.text.clone());
                }
                Some("real") => {
                    let raw = parse_raw_real_from_xml_node(child, &child_prefixes)?;
                    items.push(DsiReal::from_raw(raw)?);
                }
                _ => {}
            }
        }

        Ok(Self { label, items })
    }
}

// --- JSON encoding & decoding ---

fn json_number(value: f64) -> Result<Value, DsiError> {
    if !value.is_finite() {
        return Err(DsiError::NonFinite);
    }

    let clean = crate::format::normalize_zero(value);

    Number::from_f64(clean)
        .map(Value::Number)
        .ok_or(DsiError::NonFinite)
}

fn raw_real_to_json_map(raw: &RawDsiReal) -> Result<Map<String, Value>, DsiError> {
    let mut map = Map::new();

    if let Some(ref label) = raw.label {
        map.insert("si:label".to_owned(), Value::String(label.clone()));
    }

    map.insert("si:value".to_owned(), json_number(raw.value)?);
    map.insert("si:unit".to_owned(), Value::String(raw.unit.clone()));

    if let Some(ref dt) = raw.date_time {
        map.insert("si:dateTime".to_owned(), Value::String(dt.clone()));
    }

    if let Some(ref eu) = raw.expanded_uncertainty {
        eu.validate()?;

        let mut eu_map = Map::new();
        eu_map.insert("si:uncertainty".to_owned(), json_number(eu.uncertainty)?);
        eu_map.insert(
            "si:coverageFactor".to_owned(),
            json_number(eu.coverage_factor)?,
        );
        eu_map.insert(
            "si:coverageProbability".to_owned(),
            json_number(eu.coverage_probability)?,
        );

        if let Some(ref dist) = eu.distribution {
            eu_map.insert(
                "si:distribution".to_owned(),
                Value::String(dist.as_str().to_owned()),
            );
        }

        map.insert("si:expandedUnc".to_owned(), Value::Object(eu_map));
    }

    if let Some(ref ci) = raw.coverage_interval {
        ci.validate()?;

        let mut ci_map = Map::new();
        ci_map.insert(
            "si:standardUnc".to_owned(),
            json_number(ci.standard_uncertainty)?,
        );
        ci_map.insert("si:intervalMin".to_owned(), json_number(ci.interval_min)?);
        ci_map.insert("si:intervalMax".to_owned(), json_number(ci.interval_max)?);
        ci_map.insert(
            "si:coverageProbability".to_owned(),
            json_number(ci.coverage_probability)?,
        );

        if let Some(ref dist) = ci.distribution {
            ci_map.insert(
                "si:distribution".to_owned(),
                Value::String(dist.as_str().to_owned()),
            );
        }

        map.insert("si:coverageInterval".to_owned(), Value::Object(ci_map));
    }

    Ok(map)
}

fn raw_real_to_json_string(raw: &RawDsiReal) -> Result<String, DsiError> {
    let inner = raw_real_to_json_map(raw)?;
    let mut root = Map::new();
    root.insert("si:real".to_owned(), Value::Object(inner));

    serde_json::to_string(&Value::Object(root))
        .map_err(|err| DsiError::InvalidJson(err.to_string()))
}

fn get_json_field<'a>(
    map: &'a Map<String, Value>,
    prefixed: &str,
    unprefixed: &str,
) -> Result<Option<&'a Value>, DsiError> {
    match (map.get(prefixed), map.get(unprefixed)) {
        (Some(_), Some(_)) => Err(DsiError::InvalidJson(format!(
            "duplicate JSON keys '{prefixed}' and '{unprefixed}'"
        ))),
        (Some(v), None) | (None, Some(v)) => Ok(Some(v)),
        (None, None) => Ok(None),
    }
}

fn get_required_json_f64(
    map: &Map<String, Value>,
    prefixed: &str,
    unprefixed: &str,
) -> Result<f64, DsiError> {
    let val = get_json_field(map, prefixed, unprefixed)?.ok_or_else(|| {
        DsiError::InvalidJson(format!("missing required JSON field '{prefixed}'"))
    })?;

    let num = val.as_number().ok_or_else(|| {
        DsiError::InvalidJson(format!("JSON field '{prefixed}' must be a finite number"))
    })?;

    let f = num.as_f64().ok_or(DsiError::NonFinite)?;

    if !f.is_finite() {
        return Err(DsiError::NonFinite);
    }

    Ok(f)
}

fn get_optional_json_string(
    map: &Map<String, Value>,
    prefixed: &str,
    unprefixed: &str,
) -> Result<Option<String>, DsiError> {
    let Some(val) = get_json_field(map, prefixed, unprefixed)? else {
        return Ok(None);
    };

    if val.is_null() {
        return Ok(None);
    }

    val.as_str()
        .map(ToOwned::to_owned)
        .ok_or_else(|| DsiError::InvalidJson(format!("JSON field '{prefixed}' must be a string")))
        .map(Some)
}

fn parse_expanded_unc_json(
    obj: &Map<String, Value>,
    v2_names: bool,
) -> Result<DsiExpandedUncertainty, DsiError> {
    let uncertainty = if v2_names {
        get_required_json_f64(obj, "si:valueExpandedMU", "valueExpandedMU")?
    } else {
        get_required_json_f64(obj, "si:uncertainty", "uncertainty")?
    };

    let coverage_factor = get_required_json_f64(obj, "si:coverageFactor", "coverageFactor")?;
    let coverage_probability =
        get_required_json_f64(obj, "si:coverageProbability", "coverageProbability")?;
    let distribution = get_optional_json_string(obj, "si:distribution", "distribution")?
        .map(|s| DsiDistribution::parse(&s));

    DsiExpandedUncertainty::new(
        uncertainty,
        coverage_factor,
        coverage_probability,
        distribution,
    )
}

fn parse_coverage_interval_json(
    obj: &Map<String, Value>,
    v2_names: bool,
) -> Result<DsiCoverageInterval, DsiError> {
    let standard_uncertainty = if v2_names {
        get_required_json_f64(obj, "si:valueStandardMU", "valueStandardMU")?
    } else {
        get_required_json_f64(obj, "si:standardUnc", "standardUnc")?
    };

    let interval_min = get_required_json_f64(obj, "si:intervalMin", "intervalMin")?;
    let interval_max = get_required_json_f64(obj, "si:intervalMax", "intervalMax")?;
    let coverage_probability =
        get_required_json_f64(obj, "si:coverageProbability", "coverageProbability")?;
    let distribution = get_optional_json_string(obj, "si:distribution", "distribution")?
        .map(|s| DsiDistribution::parse(&s));

    DsiCoverageInterval::new(
        standard_uncertainty,
        interval_min,
        interval_max,
        coverage_probability,
        distribution,
    )
}

fn parse_raw_real_from_json_map(root_map: &Map<String, Value>) -> Result<RawDsiReal, DsiError> {
    let obj = if let Some(wrapped) = get_json_field(root_map, "si:real", "real")? {
        wrapped
            .as_object()
            .ok_or_else(|| DsiError::InvalidJson("'si:real' must be a JSON object".to_owned()))?
    } else {
        root_map
    };

    let label = get_optional_json_string(obj, "si:label", "label")?;
    let value = get_required_json_f64(obj, "si:value", "value")?;
    let unit = get_optional_json_string(obj, "si:unit", "unit")?
        .ok_or_else(|| DsiError::InvalidJson("missing required JSON field 'si:unit'".to_owned()))?;
    let date_time = get_optional_json_string(obj, "si:dateTime", "dateTime")?;

    let mut expanded_uncertainty = if let Some(val) =
        get_json_field(obj, "si:expandedUnc", "expandedUnc")?
        && !val.is_null()
    {
        let eu_obj = val.as_object().ok_or_else(|| {
            DsiError::InvalidJson("'si:expandedUnc' must be a JSON object".to_owned())
        })?;
        Some(parse_expanded_unc_json(eu_obj, false)?)
    } else {
        None
    };

    let mut coverage_interval = if let Some(val) =
        get_json_field(obj, "si:coverageInterval", "coverageInterval")?
        && !val.is_null()
    {
        let ci_obj = val.as_object().ok_or_else(|| {
            DsiError::InvalidJson("'si:coverageInterval' must be a JSON object".to_owned())
        })?;
        Some(parse_coverage_interval_json(ci_obj, false)?)
    } else {
        None
    };

    // Accept D-SI v2.2 univariate measurement uncertainty wrapper if present.
    if let Some(mu_val) = get_json_field(
        obj,
        "si:measurementUncertaintyUnivariate",
        "measurementUncertaintyUnivariate",
    )? && !mu_val.is_null()
    {
        let mu_obj = mu_val.as_object().ok_or_else(|| {
            DsiError::InvalidJson(
                "'si:measurementUncertaintyUnivariate' must be a JSON object".to_owned(),
            )
        })?;

        if let Some(exp_mu) = get_json_field(mu_obj, "si:expandedMU", "expandedMU")?
            && !exp_mu.is_null()
        {
            if expanded_uncertainty.is_some() {
                return Err(DsiError::InvalidJson(
                    "duplicate expanded uncertainty specification".to_owned(),
                ));
            }

            let exp_obj = exp_mu.as_object().ok_or_else(|| {
                DsiError::InvalidJson("'si:expandedMU' must be a JSON object".to_owned())
            })?;
            expanded_uncertainty = Some(parse_expanded_unc_json(exp_obj, true)?);
        }

        if let Some(ci_mu) = get_json_field(mu_obj, "si:coverageIntervalMU", "coverageIntervalMU")?
            && !ci_mu.is_null()
        {
            if coverage_interval.is_some() {
                return Err(DsiError::InvalidJson(
                    "duplicate coverage interval specification".to_owned(),
                ));
            }

            let ci_obj = ci_mu.as_object().ok_or_else(|| {
                DsiError::InvalidJson("'si:coverageIntervalMU' must be a JSON object".to_owned())
            })?;
            coverage_interval = Some(parse_coverage_interval_json(ci_obj, true)?);
        }
    }

    Ok(RawDsiReal {
        label,
        value,
        unit,
        date_time,
        expanded_uncertainty,
        coverage_interval,
    })
}

fn parse_raw_real_from_json(json: &str) -> Result<RawDsiReal, DsiError> {
    let parsed: Value =
        serde_json::from_str(json).map_err(|err| DsiError::InvalidJson(err.to_string()))?;

    let root_obj = parsed
        .as_object()
        .ok_or_else(|| DsiError::InvalidJson("expected a JSON object".to_owned()))?;

    parse_raw_real_from_json_map(root_obj)
}

// --- XML encoding & pure-Rust safe XML parser ---

fn xml_escape(text: &str, out: &mut String) {
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            other => out.push(other),
        }
    }
}

fn xml_unescape(raw: &str) -> Result<String, DsiError> {
    if !raw.contains('&') {
        return Ok(raw.to_owned());
    }

    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;

    while let Some(amp_idx) = rest.find('&') {
        out.push_str(&rest[..amp_idx]);
        let after_amp = &rest[amp_idx + 1..];

        let Some(semi_idx) = after_amp.find(';') else {
            return Err(DsiError::InvalidXml(
                "unterminated XML entity reference".to_owned(),
            ));
        };

        let entity = &after_amp[..semi_idx];

        match entity {
            "amp" => out.push('&'),
            "lt" => out.push('<'),
            "gt" => out.push('>'),
            "quot" => out.push('"'),
            "apos" => out.push('\''),
            num if num.starts_with("#x") || num.starts_with("#X") => {
                let hex = &num[2..];
                let code = u32::from_str_radix(hex, 16).map_err(|_| {
                    DsiError::InvalidXml(format!("invalid hex XML character reference '&{num};'"))
                })?;

                if code == 0 {
                    return Err(DsiError::InvalidXml(
                        "XML character reference cannot be NUL".to_owned(),
                    ));
                }

                let ch = char::from_u32(code).ok_or_else(|| {
                    DsiError::InvalidXml(format!(
                        "invalid Unicode scalar in XML character reference '&{num};'"
                    ))
                })?;

                out.push(ch);
            }
            num if num.starts_with('#') => {
                let dec = &num[1..];
                let code = dec.parse::<u32>().map_err(|_| {
                    DsiError::InvalidXml(format!(
                        "invalid decimal XML character reference '&{num};'"
                    ))
                })?;

                if code == 0 {
                    return Err(DsiError::InvalidXml(
                        "XML character reference cannot be NUL".to_owned(),
                    ));
                }

                let ch = char::from_u32(code).ok_or_else(|| {
                    DsiError::InvalidXml(format!(
                        "invalid Unicode scalar in XML character reference '&{num};'"
                    ))
                })?;

                out.push(ch);
            }
            unknown => {
                return Err(DsiError::InvalidXml(format!(
                    "unknown XML entity reference '&{unknown};'"
                )));
            }
        }

        rest = &after_amp[semi_idx + 1..];
    }

    out.push_str(rest);

    Ok(out)
}

fn write_xml_f64(value: f64, out: &mut String) -> Result<(), DsiError> {
    if !value.is_finite() {
        return Err(DsiError::NonFinite);
    }

    let clean = crate::format::normalize_zero(value);
    let _ = write!(out, "{clean}");

    Ok(())
}

fn write_raw_real_xml(
    raw: &RawDsiReal,
    include_xmlns: bool,
    out: &mut String,
) -> Result<(), DsiError> {
    if !raw.value.is_finite() {
        return Err(DsiError::NonFinite);
    }

    if include_xmlns {
        out.push_str("<si:real xmlns:si=\"");
        out.push_str(DSI_XML_NAMESPACE);
        out.push_str("\">");
    } else {
        out.push_str("<si:real>");
    }

    if let Some(ref label) = raw.label {
        out.push_str("<si:label>");
        xml_escape(label, out);
        out.push_str("</si:label>");
    }

    out.push_str("<si:value>");
    write_xml_f64(raw.value, out)?;
    out.push_str("</si:value>");

    out.push_str("<si:unit>");
    xml_escape(&raw.unit, out);
    out.push_str("</si:unit>");

    if let Some(ref dt) = raw.date_time {
        out.push_str("<si:dateTime>");
        xml_escape(dt, out);
        out.push_str("</si:dateTime>");
    }

    if let Some(ref eu) = raw.expanded_uncertainty {
        eu.validate()?;

        out.push_str("<si:expandedUnc><si:uncertainty>");
        write_xml_f64(eu.uncertainty, out)?;
        out.push_str("</si:uncertainty><si:coverageFactor>");
        write_xml_f64(eu.coverage_factor, out)?;
        out.push_str("</si:coverageFactor><si:coverageProbability>");
        write_xml_f64(eu.coverage_probability, out)?;
        out.push_str("</si:coverageProbability>");

        if let Some(ref dist) = eu.distribution {
            out.push_str("<si:distribution>");
            xml_escape(dist.as_str(), out);
            out.push_str("</si:distribution>");
        }

        out.push_str("</si:expandedUnc>");
    }

    if let Some(ref ci) = raw.coverage_interval {
        ci.validate()?;

        out.push_str("<si:coverageInterval><si:standardUnc>");
        write_xml_f64(ci.standard_uncertainty, out)?;
        out.push_str("</si:standardUnc><si:intervalMin>");
        write_xml_f64(ci.interval_min, out)?;
        out.push_str("</si:intervalMin><si:intervalMax>");
        write_xml_f64(ci.interval_max, out)?;
        out.push_str("</si:intervalMax><si:coverageProbability>");
        write_xml_f64(ci.coverage_probability, out)?;
        out.push_str("</si:coverageProbability>");

        if let Some(ref dist) = ci.distribution {
            out.push_str("<si:distribution>");
            xml_escape(dist.as_str(), out);
            out.push_str("</si:distribution>");
        }

        out.push_str("</si:coverageInterval>");
    }

    out.push_str("</si:real>");

    Ok(())
}

#[derive(Debug)]
struct XmlNode {
    raw_name: String,
    attributes: Vec<(String, String)>,
    children: Vec<XmlNode>,
    text: String,
}

struct XmlParser<'a> {
    input: &'a str,
    pos: usize,
}

impl<'a> XmlParser<'a> {
    fn new(input: &'a str) -> Self {
        Self { input, pos: 0 }
    }

    fn rest(&self) -> &'a str {
        &self.input[self.pos..]
    }

    fn peek_byte(&self) -> Option<u8> {
        self.input.as_bytes().get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek_byte(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.pos += 1;
        }
    }

    fn skip_comment(&mut self) -> Result<(), DsiError> {
        let after_open = &self.rest()[4..];

        let Some(end_idx) = after_open.find("-->") else {
            return Err(DsiError::InvalidXml("unterminated XML comment".to_owned()));
        };

        if after_open[..end_idx].contains("--") {
            return Err(DsiError::InvalidXml(
                "XML comment must not contain '--'".to_owned(),
            ));
        }

        self.pos += 4 + end_idx + 3;

        Ok(())
    }

    fn skip_processing_instruction(&mut self) -> Result<(), DsiError> {
        let after_open = &self.rest()[2..];

        let Some(end_idx) = after_open.find("?>") else {
            return Err(DsiError::InvalidXml(
                "unterminated XML processing instruction".to_owned(),
            ));
        };

        self.pos += 2 + end_idx + 2;

        Ok(())
    }

    fn skip_prolog_misc(&mut self) -> Result<(), DsiError> {
        loop {
            self.skip_ws();

            if self.rest().starts_with("<?") {
                self.skip_processing_instruction()?;
            } else if self.rest().starts_with("<!--") {
                self.skip_comment()?;
            } else {
                break;
            }
        }

        Ok(())
    }

    fn parse_name(&mut self) -> Result<&'a str, DsiError> {
        let bytes = self.input.as_bytes();
        let start = self.pos;

        let Some(&first) = bytes.get(self.pos) else {
            return Err(DsiError::InvalidXml(
                "unexpected end of input while expecting XML name".to_owned(),
            ));
        };

        if !(first.is_ascii_alphabetic() || first == b'_') {
            return Err(DsiError::InvalidXml(format!(
                "invalid start of XML name at byte {}",
                self.pos
            )));
        }

        self.pos += 1;
        let mut colon_count = 0_usize;

        while let Some(&b) = bytes.get(self.pos) {
            if b == b':' {
                colon_count += 1;
                self.pos += 1;
            } else if b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.') {
                self.pos += 1;
            } else {
                break;
            }
        }

        let name = &self.input[start..self.pos];

        if colon_count > 1 || name.ends_with(':') {
            return Err(DsiError::InvalidXml(format!("invalid XML QName '{name}'")));
        }

        Ok(name)
    }

    fn parse_attribute(&mut self) -> Result<(String, String), DsiError> {
        let name = self.parse_name()?.to_owned();
        self.skip_ws();

        if self.peek_byte() != Some(b'=') {
            return Err(DsiError::InvalidXml(format!(
                "expected '=' after XML attribute '{name}'"
            )));
        }

        self.pos += 1;
        self.skip_ws();

        let quote = match self.peek_byte() {
            Some(b'"') => b'"',
            Some(b'\'') => b'\'',
            _ => {
                return Err(DsiError::InvalidXml(format!(
                    "expected quoted value for XML attribute '{name}'"
                )));
            }
        };

        self.pos += 1;
        let val_start = self.pos;

        while let Some(b) = self.peek_byte() {
            if b == quote {
                let raw_val = &self.input[val_start..self.pos];
                self.pos += 1;
                let value = xml_unescape(raw_val)?;
                return Ok((name, value));
            }

            if b == b'<' {
                return Err(DsiError::InvalidXml(format!(
                    "unescaped '<' inside XML attribute '{name}'"
                )));
            }

            self.pos += 1;
        }

        Err(DsiError::InvalidXml(format!(
            "unterminated quote in XML attribute '{name}'"
        )))
    }

    fn parse_element(&mut self, depth: usize) -> Result<XmlNode, DsiError> {
        if depth >= MAX_XML_DEPTH {
            return Err(DsiError::InvalidXml(
                "XML element nesting depth limit exceeded".to_owned(),
            ));
        }

        if self.peek_byte() != Some(b'<') {
            return Err(DsiError::InvalidXml(format!(
                "expected '<' at byte {}",
                self.pos
            )));
        }

        self.pos += 1;

        if matches!(self.peek_byte(), Some(b'/' | b'!' | b'?')) {
            return Err(DsiError::InvalidXml(format!(
                "unexpected markup token at byte {}",
                self.pos
            )));
        }

        let raw_name = self.parse_name()?.to_owned();
        let mut attributes: Vec<(String, String)> = Vec::new();

        loop {
            let before_ws = self.pos;
            self.skip_ws();
            let had_ws = self.pos > before_ws;

            if self.rest().starts_with("/>") {
                self.pos += 2;
                return Ok(XmlNode {
                    raw_name,
                    attributes,
                    children: Vec::new(),
                    text: String::new(),
                });
            }

            if self.peek_byte() == Some(b'>') {
                self.pos += 1;
                break;
            }

            if !had_ws {
                return Err(DsiError::InvalidXml(format!(
                    "expected whitespace or '>' inside opening tag '<{raw_name}>'"
                )));
            }

            let (attr_name, attr_val) = self.parse_attribute()?;

            if attributes
                .iter()
                .any(|(existing, _)| existing == &attr_name)
            {
                return Err(DsiError::InvalidXml(format!(
                    "duplicate XML attribute '{attr_name}' on '<{raw_name}>'"
                )));
            }

            attributes.push((attr_name, attr_val));
        }

        let mut children = Vec::new();
        let mut text = String::new();

        loop {
            if self.pos >= self.input.len() {
                return Err(DsiError::InvalidXml(format!(
                    "unclosed XML element '<{raw_name}>'"
                )));
            }

            if self.rest().starts_with("</") {
                self.pos += 2;
                let close_name = self.parse_name()?;
                self.skip_ws();

                if self.peek_byte() != Some(b'>') {
                    return Err(DsiError::InvalidXml(format!(
                        "expected '>' after closing tag name '</{close_name}'"
                    )));
                }

                self.pos += 1;

                if close_name != raw_name {
                    return Err(DsiError::InvalidXml(format!(
                        "mismatched XML closing tag: expected '</{raw_name}>', found '</{close_name}>'"
                    )));
                }

                break;
            }

            if self.rest().starts_with("<!--") {
                self.skip_comment()?;
                continue;
            }

            if self.rest().starts_with("<![CDATA[") {
                let after_open = &self.rest()[9..];
                let Some(end_idx) = after_open.find("]]>") else {
                    return Err(DsiError::InvalidXml(
                        "unterminated XML CDATA section".to_owned(),
                    ));
                };

                text.push_str(&after_open[..end_idx]);
                self.pos += 9 + end_idx + 3;
                continue;
            }

            if self.rest().starts_with("<?") {
                self.skip_processing_instruction()?;
                continue;
            }

            if self.peek_byte() == Some(b'<') {
                let child = self.parse_element(depth + 1)?;
                children.push(child);
                continue;
            }

            let chunk_start = self.pos;

            while let Some(b) = self.peek_byte() {
                if b == b'<' {
                    break;
                }

                self.pos += 1;
            }

            let raw_chunk = &self.input[chunk_start..self.pos];

            if raw_chunk.contains("]]>") {
                return Err(DsiError::InvalidXml(
                    "illegal ']]>' sequence in XML character data".to_owned(),
                ));
            }

            let unescaped = xml_unescape(raw_chunk)?;
            text.push_str(&unescaped);
        }

        if !children.is_empty() && !text.trim().is_empty() {
            return Err(DsiError::InvalidXml(format!(
                "unexpected mixed character data inside '<{raw_name}>'"
            )));
        }

        Ok(XmlNode {
            raw_name,
            attributes,
            children,
            text,
        })
    }
}

fn parse_xml_document(xml: &str) -> Result<XmlNode, DsiError> {
    let stripped = xml.strip_prefix('\u{feff}').unwrap_or(xml);
    let mut parser = XmlParser::new(stripped);

    parser.skip_prolog_misc()?;

    if parser.pos >= parser.input.len() {
        return Err(DsiError::InvalidXml("empty XML document".to_owned()));
    }

    let root = parser.parse_element(0)?;
    parser.skip_prolog_misc()?;

    if parser.pos != parser.input.len() {
        return Err(DsiError::InvalidXml(
            "unexpected trailing content after root XML element".to_owned(),
        ));
    }

    Ok(root)
}

fn collect_si_prefixes<'a>(node: &'a XmlNode, inherited: &[&'a str]) -> Vec<&'a str> {
    let mut prefixes: Vec<&'a str> = inherited.to_vec();

    for (attr_name, attr_val) in &node.attributes {
        if let Some(prefix) = attr_name.strip_prefix("xmlns:")
            && (attr_val == DSI_XML_NAMESPACE || attr_val.contains("ptb.de/si"))
            && !prefixes.contains(&prefix)
        {
            prefixes.push(prefix);
        }
    }

    prefixes
}

fn si_local_name<'a>(raw_name: &'a str, si_prefixes: &[&str]) -> Option<&'a str> {
    match raw_name.split_once(':') {
        None => Some(raw_name),
        Some(("si", local)) => Some(local),
        Some((prefix, local)) if si_prefixes.contains(&prefix) => Some(local),
        Some(_) => None,
    }
}

fn ensure_leaf_xml(node: &XmlNode) -> Result<(), DsiError> {
    if !node.children.is_empty() {
        return Err(DsiError::InvalidXml(format!(
            "expected text leaf element '{}', found nested child elements",
            node.raw_name
        )));
    }

    Ok(())
}

fn parse_xml_f64(node: &XmlNode) -> Result<f64, DsiError> {
    ensure_leaf_xml(node)?;

    let trimmed = node.text.trim();

    if trimmed.is_empty() {
        return Err(DsiError::InvalidXml(format!(
            "empty numeric value in XML element '{}'",
            node.raw_name
        )));
    }

    let val = trimmed.parse::<f64>().map_err(|_| {
        DsiError::InvalidXml(format!(
            "invalid numeric value '{trimmed}' in XML element '{}'",
            node.raw_name
        ))
    })?;

    if !val.is_finite() {
        return Err(DsiError::NonFinite);
    }

    Ok(val)
}

fn parse_expanded_unc_xml(
    node: &XmlNode,
    parent_prefixes: &[&str],
    v2_names: bool,
) -> Result<DsiExpandedUncertainty, DsiError> {
    let prefixes = collect_si_prefixes(node, parent_prefixes);
    let mut uncertainty: Option<f64> = None;
    let mut coverage_factor: Option<f64> = None;
    let mut coverage_probability: Option<f64> = None;
    let mut distribution: Option<DsiDistribution> = None;

    for child in &node.children {
        let child_prefixes = collect_si_prefixes(child, &prefixes);

        match si_local_name(&child.raw_name, &child_prefixes) {
            Some("uncertainty") if !v2_names => {
                if uncertainty.is_some() {
                    return Err(DsiError::InvalidXml(
                        "duplicate 'si:uncertainty' element".to_owned(),
                    ));
                }

                uncertainty = Some(parse_xml_f64(child)?);
            }
            Some("valueExpandedMU") if v2_names => {
                if uncertainty.is_some() {
                    return Err(DsiError::InvalidXml(
                        "duplicate 'si:valueExpandedMU' element".to_owned(),
                    ));
                }

                uncertainty = Some(parse_xml_f64(child)?);
            }
            Some("coverageFactor") => {
                if coverage_factor.is_some() {
                    return Err(DsiError::InvalidXml(
                        "duplicate 'si:coverageFactor' element".to_owned(),
                    ));
                }

                coverage_factor = Some(parse_xml_f64(child)?);
            }
            Some("coverageProbability") => {
                if coverage_probability.is_some() {
                    return Err(DsiError::InvalidXml(
                        "duplicate 'si:coverageProbability' element".to_owned(),
                    ));
                }

                coverage_probability = Some(parse_xml_f64(child)?);
            }
            Some("distribution") => {
                if distribution.is_some() {
                    return Err(DsiError::InvalidXml(
                        "duplicate 'si:distribution' element".to_owned(),
                    ));
                }

                ensure_leaf_xml(child)?;
                distribution = Some(DsiDistribution::parse(&child.text));
            }
            _ => {}
        }
    }

    let unc_field = if v2_names {
        "si:valueExpandedMU"
    } else {
        "si:uncertainty"
    };

    let uncertainty = uncertainty
        .ok_or_else(|| DsiError::InvalidXml(format!("missing required element '{unc_field}'")))?;
    let coverage_factor = coverage_factor.ok_or_else(|| {
        DsiError::InvalidXml("missing required element 'si:coverageFactor'".to_owned())
    })?;
    let coverage_probability = coverage_probability.ok_or_else(|| {
        DsiError::InvalidXml("missing required element 'si:coverageProbability'".to_owned())
    })?;

    DsiExpandedUncertainty::new(
        uncertainty,
        coverage_factor,
        coverage_probability,
        distribution,
    )
}

fn parse_coverage_interval_xml(
    node: &XmlNode,
    parent_prefixes: &[&str],
    v2_names: bool,
) -> Result<DsiCoverageInterval, DsiError> {
    let prefixes = collect_si_prefixes(node, parent_prefixes);
    let mut standard_uncertainty: Option<f64> = None;
    let mut interval_min: Option<f64> = None;
    let mut interval_max: Option<f64> = None;
    let mut coverage_probability: Option<f64> = None;
    let mut distribution: Option<DsiDistribution> = None;

    for child in &node.children {
        let child_prefixes = collect_si_prefixes(child, &prefixes);

        match si_local_name(&child.raw_name, &child_prefixes) {
            Some("standardUnc") if !v2_names => {
                if standard_uncertainty.is_some() {
                    return Err(DsiError::InvalidXml(
                        "duplicate 'si:standardUnc' element".to_owned(),
                    ));
                }

                standard_uncertainty = Some(parse_xml_f64(child)?);
            }
            Some("valueStandardMU") if v2_names => {
                if standard_uncertainty.is_some() {
                    return Err(DsiError::InvalidXml(
                        "duplicate 'si:valueStandardMU' element".to_owned(),
                    ));
                }

                standard_uncertainty = Some(parse_xml_f64(child)?);
            }
            Some("intervalMin") => {
                if interval_min.is_some() {
                    return Err(DsiError::InvalidXml(
                        "duplicate 'si:intervalMin' element".to_owned(),
                    ));
                }

                interval_min = Some(parse_xml_f64(child)?);
            }
            Some("intervalMax") => {
                if interval_max.is_some() {
                    return Err(DsiError::InvalidXml(
                        "duplicate 'si:intervalMax' element".to_owned(),
                    ));
                }

                interval_max = Some(parse_xml_f64(child)?);
            }
            Some("coverageProbability") => {
                if coverage_probability.is_some() {
                    return Err(DsiError::InvalidXml(
                        "duplicate 'si:coverageProbability' element".to_owned(),
                    ));
                }

                coverage_probability = Some(parse_xml_f64(child)?);
            }
            Some("distribution") => {
                if distribution.is_some() {
                    return Err(DsiError::InvalidXml(
                        "duplicate 'si:distribution' element".to_owned(),
                    ));
                }

                ensure_leaf_xml(child)?;
                distribution = Some(DsiDistribution::parse(&child.text));
            }
            _ => {}
        }
    }

    let std_field = if v2_names {
        "si:valueStandardMU"
    } else {
        "si:standardUnc"
    };

    let standard_uncertainty = standard_uncertainty
        .ok_or_else(|| DsiError::InvalidXml(format!("missing required element '{std_field}'")))?;
    let interval_min = interval_min.ok_or_else(|| {
        DsiError::InvalidXml("missing required element 'si:intervalMin'".to_owned())
    })?;
    let interval_max = interval_max.ok_or_else(|| {
        DsiError::InvalidXml("missing required element 'si:intervalMax'".to_owned())
    })?;
    let coverage_probability = coverage_probability.ok_or_else(|| {
        DsiError::InvalidXml("missing required element 'si:coverageProbability'".to_owned())
    })?;

    DsiCoverageInterval::new(
        standard_uncertainty,
        interval_min,
        interval_max,
        coverage_probability,
        distribution,
    )
}

fn parse_raw_real_from_xml_node(
    node: &XmlNode,
    parent_prefixes: &[&str],
) -> Result<RawDsiReal, DsiError> {
    let prefixes = collect_si_prefixes(node, parent_prefixes);
    let mut label: Option<String> = None;
    let mut value: Option<f64> = None;
    let mut unit: Option<String> = None;
    let mut date_time: Option<String> = None;
    let mut expanded_uncertainty: Option<DsiExpandedUncertainty> = None;
    let mut coverage_interval: Option<DsiCoverageInterval> = None;

    for child in &node.children {
        let child_prefixes = collect_si_prefixes(child, &prefixes);

        match si_local_name(&child.raw_name, &child_prefixes) {
            Some("label") => {
                if label.is_some() {
                    return Err(DsiError::InvalidXml(
                        "duplicate 'si:label' element".to_owned(),
                    ));
                }

                ensure_leaf_xml(child)?;
                label = Some(child.text.clone());
            }
            Some("value") => {
                if value.is_some() {
                    return Err(DsiError::InvalidXml(
                        "duplicate 'si:value' element".to_owned(),
                    ));
                }

                value = Some(parse_xml_f64(child)?);
            }
            Some("unit") => {
                if unit.is_some() {
                    return Err(DsiError::InvalidXml(
                        "duplicate 'si:unit' element".to_owned(),
                    ));
                }

                ensure_leaf_xml(child)?;
                unit = Some(child.text.trim().to_owned());
            }
            Some("dateTime") => {
                if date_time.is_some() {
                    return Err(DsiError::InvalidXml(
                        "duplicate 'si:dateTime' element".to_owned(),
                    ));
                }

                ensure_leaf_xml(child)?;
                date_time = Some(child.text.trim().to_owned());
            }
            Some("expandedUnc") => {
                if expanded_uncertainty.is_some() {
                    return Err(DsiError::InvalidXml(
                        "duplicate 'si:expandedUnc' element".to_owned(),
                    ));
                }

                expanded_uncertainty = Some(parse_expanded_unc_xml(child, &child_prefixes, false)?);
            }
            Some("coverageInterval") => {
                if coverage_interval.is_some() {
                    return Err(DsiError::InvalidXml(
                        "duplicate 'si:coverageInterval' element".to_owned(),
                    ));
                }

                coverage_interval =
                    Some(parse_coverage_interval_xml(child, &child_prefixes, false)?);
            }
            Some("measurementUncertaintyUnivariate") => {
                for grand in &child.children {
                    let grand_prefixes = collect_si_prefixes(grand, &child_prefixes);

                    match si_local_name(&grand.raw_name, &grand_prefixes) {
                        Some("expandedMU") => {
                            if expanded_uncertainty.is_some() {
                                return Err(DsiError::InvalidXml(
                                    "duplicate expanded uncertainty element".to_owned(),
                                ));
                            }

                            expanded_uncertainty =
                                Some(parse_expanded_unc_xml(grand, &grand_prefixes, true)?);
                        }
                        Some("coverageIntervalMU") => {
                            if coverage_interval.is_some() {
                                return Err(DsiError::InvalidXml(
                                    "duplicate coverage interval element".to_owned(),
                                ));
                            }

                            coverage_interval =
                                Some(parse_coverage_interval_xml(grand, &grand_prefixes, true)?);
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }

    let value = value
        .ok_or_else(|| DsiError::InvalidXml("missing required element 'si:value'".to_owned()))?;
    let unit =
        unit.ok_or_else(|| DsiError::InvalidXml("missing required element 'si:unit'".to_owned()))?;

    Ok(RawDsiReal {
        label,
        value,
        unit,
        date_time,
        expanded_uncertainty,
        coverage_interval,
    })
}

fn parse_raw_real_from_xml(xml: &str) -> Result<RawDsiReal, DsiError> {
    let root = parse_xml_document(xml)?;
    let prefixes = collect_si_prefixes(&root, &[]);

    if si_local_name(&root.raw_name, &prefixes) != Some("real") {
        return Err(DsiError::InvalidXml(format!(
            "expected root element 'si:real', found '{}'",
            root.raw_name
        )));
    }

    parse_raw_real_from_xml_node(&root, &prefixes)
}
