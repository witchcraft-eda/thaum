//! SPICE / EDA engineering-suffix parser dialect (`meg`, `m`/`M`, `u`/`µ`, `mil`, optional unit tails).
//!
//! Conventions combine standard SPICE (`m`/`M` bare = milli, `meg` = mega, `mil` = 25.4 µm)
//! with SI display round-tripping:
//! - Bare `'m'`/`'M'` and lowercase `'m'` + unit tail (`"mv"`, `"ms"`, `"mm"`, `"mΩ"`, `"mHz"`)
//!   are milli (`1e-3`).
//! - Uppercase `'M'` immediately followed by an explicit SI display unit tail
//!   (`"MHz"`, `"MΩ"`/`"Mohm"`, `"MW"`) is Mega (`1e6`), so formatted SI values such as
//!   `"15.50 MHz"` and `"24.00 MΩ"` round-trip accurately, while SPICE uppercase suffixes
//!   (`"500MV"`, `"10MA"`, `"10MS"`, `"10MHZ"`) follow SPICE milli (`1e-3`).
//! - Bare `'a'`/`'A'` is Ampere (`1.0`); `'a'` + explicit unit tail (`"aF"`, `"aΩ"`, `"as"`)
//!   is atto (`1e-18`).
//! - Sub-unit SI prefixes (`1e-3`..`1e-18`) apply exact IEEE-754 division (`value / 1eN`).

use alloc::{borrow::Cow, format, string::String};

use crate::dimension::Dimension;
use crate::{ParseQuantityError, PrefixedUnit, QuantityKind};

/// Recognized physical unit tail parsed after a SPICE/SI numeric scalar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpiceUnitTail {
    /// Length unit tail (`m`, `mil`).
    Length,
    /// Capacitance unit tail (`F`).
    Capacitance,
    /// Voltage unit tail (`V`).
    Voltage,
    /// Electric current unit tail (`A`).
    Current,
    /// Unambiguous time unit tail (`sec`).
    Time,
    /// Unambiguous electrical conductance unit tail (`S`).
    Conductance,
    /// Lowercase `"s"` in SPICE may denote seconds or lowercased Siemens.
    TimeOrConductance,
    /// Frequency unit tail (`Hz`).
    Frequency,
    /// Electrical resistance unit tail (`ohm`, `ohms`, `Ω`).
    Resistance,
    /// Inductance unit tail (`H`).
    Inductance,
    /// Power unit tail (`W`).
    Power,
    /// Temperature unit tail (`degC`, `°C`, `℃`).
    Temperature,
}

impl SpiceUnitTail {
    /// Physical dimension for an unambiguous tail (`TimeOrConductance` defaults to `TIME`).
    pub const fn dimension(self) -> Dimension {
        match self {
            Self::Length => Dimension::LENGTH,
            Self::Capacitance => Dimension::CAPACITANCE,
            Self::Voltage => Dimension::VOLTAGE,
            Self::Current => Dimension::CURRENT,
            Self::Time | Self::TimeOrConductance => Dimension::TIME,
            Self::Conductance => Dimension::ELECTRICAL_CONDUCTANCE,
            Self::Frequency => Dimension::INVERSE_TIME,
            Self::Resistance => Dimension::RESISTANCE,
            Self::Inductance => Dimension::INDUCTANCE,
            Self::Power => Dimension::POWER,
            Self::Temperature => Dimension::TEMPERATURE,
        }
    }

    /// Corresponding nominal [`QuantityKind`] when unambiguous.
    pub const fn quantity_kind(self) -> Option<QuantityKind> {
        match self {
            Self::Length => Some(QuantityKind::Length),
            Self::Capacitance => Some(QuantityKind::Capacitance),
            Self::Voltage => Some(QuantityKind::Voltage),
            Self::Current => Some(QuantityKind::Current),
            Self::Time => Some(QuantityKind::Time),
            Self::Conductance => Some(QuantityKind::ElectricalConductance),
            Self::TimeOrConductance => None,
            Self::Frequency => Some(QuantityKind::InverseTime),
            Self::Resistance => Some(QuantityKind::Resistance),
            Self::Inductance => Some(QuantityKind::Inductance),
            Self::Power => Some(QuantityKind::Power),
            Self::Temperature => Some(QuantityKind::Temperature),
        }
    }

    /// Whether this unit tail is dimensionally compatible with `expected`.
    pub fn matches_dimension(self, expected: Dimension) -> bool {
        match self {
            Self::TimeOrConductance => {
                expected == Dimension::TIME || expected == Dimension::ELECTRICAL_CONDUCTANCE
            }
            other => other.dimension() == expected,
        }
    }
}

/// Normalize Unicode micro (`µ`/`μ`), minus (`−`), ohm (`Ω`/`Ω`/`ω`), and Celsius symbols
/// into canonical ASCII spellings while preserving ASCII letter casing (so `"MHz"` and
/// `"MΩ"` -> `"Mohm"` stay distinguishable from `"mHz"` and `"mΩ"` -> `"mohm"`).
pub fn normalize_spice_chars(raw: &str) -> String {
    raw.replace(['µ', 'μ'], "u")
        .replace('−', "-")
        .replace(['Ω', 'Ω', 'ω'], "ohm")
        .replace("°C", "degC")
        .replace("°c", "degc")
        .replace('℃', "degC")
}

#[derive(Clone, Copy, Debug)]
enum ScaleFactor {
    Mul(f64),
    DivExact(f64),
}

impl ScaleFactor {
    #[inline]
    fn apply(self, base: f64) -> f64 {
        match self {
            Self::Mul(m) => base * m,
            Self::DivExact(d) => base / d,
        }
    }

    #[inline]
    fn as_multiplier(self) -> f64 {
        match self {
            Self::Mul(m) => m,
            Self::DivExact(d) => 1.0 / d,
        }
    }
}

fn parse_unit_tail(raw_tail: &str) -> Option<Option<SpiceUnitTail>> {
    if raw_tail.is_empty() {
        return Some(None);
    }
    if raw_tail == "S" {
        return Some(Some(SpiceUnitTail::Conductance));
    }
    if raw_tail == "s" {
        return Some(Some(SpiceUnitTail::TimeOrConductance));
    }
    if raw_tail.eq_ignore_ascii_case("m") {
        Some(Some(SpiceUnitTail::Length))
    } else if raw_tail.eq_ignore_ascii_case("f") {
        Some(Some(SpiceUnitTail::Capacitance))
    } else if raw_tail.eq_ignore_ascii_case("v") {
        Some(Some(SpiceUnitTail::Voltage))
    } else if raw_tail.eq_ignore_ascii_case("a") {
        Some(Some(SpiceUnitTail::Current))
    } else if raw_tail.eq_ignore_ascii_case("hz") {
        Some(Some(SpiceUnitTail::Frequency))
    } else if raw_tail.eq_ignore_ascii_case("ohm") || raw_tail.eq_ignore_ascii_case("ohms") {
        Some(Some(SpiceUnitTail::Resistance))
    } else if raw_tail.eq_ignore_ascii_case("h") {
        Some(Some(SpiceUnitTail::Inductance))
    } else if raw_tail.eq_ignore_ascii_case("w") {
        Some(Some(SpiceUnitTail::Power))
    } else if raw_tail.eq_ignore_ascii_case("sec") {
        Some(Some(SpiceUnitTail::Time))
    } else {
        None
    }
}

fn resolve_suffix_normalized(suf: &str) -> Option<(ScaleFactor, Option<SpiceUnitTail>)> {
    let suf = suf.trim();
    if suf.is_empty() {
        return Some((ScaleFactor::Mul(1.0), None));
    }
    if suf.len() == 1 {
        return match suf.as_bytes()[0] {
            b'f' | b'F' => Some((ScaleFactor::DivExact(1e15), None)),
            b'p' | b'P' => Some((ScaleFactor::DivExact(1e12), None)),
            b'n' | b'N' => Some((ScaleFactor::DivExact(1e9), None)),
            b'u' | b'U' => Some((ScaleFactor::DivExact(1e6), None)),
            b'm' | b'M' => Some((ScaleFactor::DivExact(1e3), None)),
            b'k' | b'K' => Some((ScaleFactor::Mul(1e3), None)),
            b'g' | b'G' => Some((ScaleFactor::Mul(1e9), None)),
            b't' | b'T' => Some((ScaleFactor::Mul(1e12), None)),
            b'v' | b'V' => Some((ScaleFactor::Mul(1.0), Some(SpiceUnitTail::Voltage))),
            b'a' | b'A' => Some((ScaleFactor::Mul(1.0), Some(SpiceUnitTail::Current))),
            b'S' => Some((ScaleFactor::Mul(1.0), Some(SpiceUnitTail::Conductance))),
            b's' => Some((
                ScaleFactor::Mul(1.0),
                Some(SpiceUnitTail::TimeOrConductance),
            )),
            b'h' | b'H' => Some((ScaleFactor::Mul(1.0), Some(SpiceUnitTail::Inductance))),
            b'w' | b'W' => Some((ScaleFactor::Mul(1.0), Some(SpiceUnitTail::Power))),
            _ => None,
        };
    }

    if suf.eq_ignore_ascii_case("mil") {
        return Some((ScaleFactor::Mul(25.4e-6), Some(SpiceUnitTail::Length)));
    }
    if suf.eq_ignore_ascii_case("hz") {
        return Some((ScaleFactor::Mul(1.0), Some(SpiceUnitTail::Frequency)));
    }
    if suf.eq_ignore_ascii_case("ohm") || suf.eq_ignore_ascii_case("ohms") {
        return Some((ScaleFactor::Mul(1.0), Some(SpiceUnitTail::Resistance)));
    }
    if suf.eq_ignore_ascii_case("sec") {
        return Some((ScaleFactor::Mul(1.0), Some(SpiceUnitTail::Time)));
    }
    if suf.eq_ignore_ascii_case("degc") {
        return Some((ScaleFactor::Mul(1.0), Some(SpiceUnitTail::Temperature)));
    }

    if suf.len() >= 3 && suf.as_bytes()[..3].eq_ignore_ascii_case(b"meg") {
        let tail = parse_unit_tail(&suf[3..])?;
        return Some((ScaleFactor::Mul(1e6), tail));
    }

    let mut chars = suf.chars();
    let first = chars.next()?;
    let rest = chars.as_str();
    let tail = parse_unit_tail(rest)?;

    let factor = match first {
        'a' | 'A' if !rest.is_empty() => ScaleFactor::DivExact(1e18),
        'f' | 'F' => ScaleFactor::DivExact(1e15),
        'p' | 'P' => ScaleFactor::DivExact(1e12),
        'n' | 'N' => ScaleFactor::DivExact(1e9),
        'u' | 'U' => ScaleFactor::DivExact(1e6),
        'M' if matches!(rest, "Hz" | "ohm" | "ohms" | "W") => ScaleFactor::Mul(1e6),
        'm' | 'M' => ScaleFactor::DivExact(1e3),
        'k' | 'K' => ScaleFactor::Mul(1e3),
        'g' | 'G' => ScaleFactor::Mul(1e9),
        't' | 'T' => ScaleFactor::Mul(1e12),
        _ => return None,
    };
    Some((factor, tail))
}

fn resolve_suffix_internal(raw_suffix: &str) -> Option<(ScaleFactor, Option<SpiceUnitTail>)> {
    if raw_suffix.is_ascii() {
        resolve_suffix_normalized(raw_suffix)
    } else {
        let cleaned = normalize_spice_chars(raw_suffix);
        resolve_suffix_normalized(&cleaned)
    }
}

/// Resolve an already-normalized or raw SPICE/SI suffix + optional unit tail
/// into `(decimal_multiplier, optional_unit_tail)`.
pub fn parse_spice_suffix(raw_suffix: &str) -> Option<(f64, Option<SpiceUnitTail>)> {
    resolve_suffix_internal(raw_suffix).map(|(f, tail)| (f.as_multiplier(), tail))
}

/// Resolve a SPICE/SI suffix + optional unit tail into its decimal multiplier.
pub fn spice_suffix_multiplier(raw_suffix: &str) -> Option<f64> {
    parse_spice_suffix(raw_suffix).map(|(m, _)| m)
}

/// Split a trimmed SPICE numeric literal into `(numeric_mantissa_and_exp, suffix)`.
pub fn split_number_and_suffix(s: &str) -> Option<(&str, &str)> {
    let bytes = s.as_bytes();
    let n = bytes.len();
    if n == 0 {
        return None;
    }
    let mut i = 0;
    if matches!(bytes[i], b'+' | b'-') {
        i += 1;
    }
    let mut saw_digit = false;
    while i < n && bytes[i].is_ascii_digit() {
        saw_digit = true;
        i += 1;
    }
    if i < n && bytes[i] == b'.' {
        i += 1;
        while i < n && bytes[i].is_ascii_digit() {
            saw_digit = true;
            i += 1;
        }
    }
    if !saw_digit {
        return None;
    }
    if i < n && matches!(bytes[i], b'e' | b'E') {
        let save = i;
        i += 1;
        if i < n && matches!(bytes[i], b'+' | b'-') {
            i += 1;
        }
        let exp_start = i;
        while i < n && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == exp_start {
            i = save;
        }
    }
    Some((&s[..i], &s[i..]))
}

/// Parse a full SPICE/SI scalar literal into `(finite_f64, optional_unit_tail)`.
///
/// Supports optional quotes, internal space between number and unit (`"10 pF"`, `"15.50 MHz"`),
/// Unicode symbols (`µ`, `μ`, `−`, `Ω`, `Ω`), scientific notation, and SI/SPICE suffixes.
pub fn parse_spice_scalar_with_tail(raw: &str) -> Option<(f64, Option<SpiceUnitTail>)> {
    let trimmed = raw.trim().trim_matches(|c| c == '\'' || c == '"').trim();
    if trimmed.is_empty() {
        return None;
    }
    let normalized: Cow<'_, str> = if trimmed.is_ascii() {
        Cow::Borrowed(trimmed)
    } else {
        Cow::Owned(normalize_spice_chars(trimmed))
    };
    let (num_str, suf_str) = split_number_and_suffix(&normalized)?;
    let base: f64 = num_str.parse().ok()?;
    if !base.is_finite() {
        return None;
    }
    let (factor, tail) = resolve_suffix_normalized(suf_str)?;
    let val = factor.apply(base);
    val.is_finite().then_some((val, tail))
}

/// Parse a single SPICE/SI scalar literal into a finite `f64`.
pub fn parse_spice_scalar(raw: &str) -> Option<f64> {
    parse_spice_scalar_with_tail(raw).map(|(v, _)| v)
}

/// Extract and parse the leading SPICE numeric value + optional unit tail from an attribute
/// string that may start with a `dc`/`ac` directive and contain trailing directives or spaced
/// units (e.g. `"dc 2.5 ac 1"` -> `2.5`, `"dc 10 mV ac 1"` -> `0.01`, `"10 pF"` -> `10e-12`).
pub fn parse_spice_leading_with_tail(raw: &str) -> Option<(f64, Option<SpiceUnitTail>)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(res) = parse_spice_scalar_with_tail(trimmed) {
        return Some(res);
    }

    let mut rest = trimmed;
    if let Some((_, after)) = trimmed
        .split_once(char::is_whitespace)
        .filter(|(kw, _)| kw.eq_ignore_ascii_case("dc") || kw.eq_ignore_ascii_case("ac"))
    {
        rest = after.trim_start();
    }
    if rest.is_empty() {
        return None;
    }

    if let Some(res) = parse_spice_scalar_with_tail(rest) {
        return Some(res);
    }

    let normalized = normalize_spice_chars(rest);
    let (num_str, after_num) = split_number_and_suffix(&normalized)?;
    let base: f64 = num_str.parse().ok()?;
    if !base.is_finite() {
        return None;
    }

    if !after_num.is_empty() && !after_num.starts_with(char::is_whitespace) {
        let suf_tok = after_num.split_whitespace().next().unwrap_or("");
        let (factor, tail) = resolve_suffix_internal(suf_tok)?;
        let val = factor.apply(base);
        return val.is_finite().then_some((val, tail));
    }

    let next_tok = after_num.split_whitespace().next();
    if let Some(tok) = next_tok
        && let Some((factor, tail)) = resolve_suffix_internal(tok)
    {
        let val = factor.apply(base);
        return val.is_finite().then_some((val, tail));
    }
    Some((base, None))
}

/// Extract and parse the leading SPICE numeric value from an attribute string.
pub fn parse_spice_leading(raw: &str) -> Option<f64> {
    parse_spice_leading_with_tail(raw).map(|(v, _)| v)
}

fn check_spice_quantity<Q: PrefixedUnit>(
    raw: &str,
    value: f64,
    tail: Option<SpiceUnitTail>,
) -> Result<Q, ParseQuantityError> {
    let expected = Dimension::from_exponents(Q::dimension_exponents());
    if let Some(tail) = tail
        && !tail.matches_dimension(expected)
    {
        return Err(ParseQuantityError::DimensionMismatch {
            quantity: Q::LABEL,
            si_unit: Q::WIRE_BASE_UNIT,
            units: alloc::string::ToString::to_string(raw.trim()),
        });
    }
    let q = Q::from_si_f64(value);
    let stored = q.to_si_f64();
    if !stored.is_finite() || (value != 0.0 && stored == 0.0) {
        return Err(ParseQuantityError::new(
            "quantity is outside the representable range",
        ));
    }
    Ok(q)
}

/// Parse a SPICE literal (such as `"10k"`, `"4.7pF"`, `"15.5 MHz"`, `"24 MΩ"`, `"10mil"`) into
/// a typed linear quantity `Q`, accepting omitted unit tails and rejecting mismatched unit tails.
///
/// # Errors
///
/// Returns [`ParseQuantityError::Invalid`] if `raw` is not a valid finite SPICE literal
/// or falls outside the representable range of `Q`, or
/// [`ParseQuantityError::DimensionMismatch`] if an explicit unit tail does not match
/// the dimension of `Q`.
pub fn parse_spice<Q: PrefixedUnit>(raw: &str) -> Result<Q, ParseQuantityError> {
    let (value, tail) = parse_spice_scalar_with_tail(raw).ok_or_else(|| {
        ParseQuantityError::new(format!("invalid SPICE {} literal '{raw}'", Q::LABEL))
    })?;
    check_spice_quantity::<Q>(raw, value, tail)
}

/// Parse a leading SPICE literal (including optional `dc`/`ac` prefix and trailing directives)
/// into a typed linear quantity `Q`, rejecting mismatched unit tails.
///
/// # Errors
///
/// Returns [`ParseQuantityError::Invalid`] if `raw` does not start with a valid finite
/// SPICE value or falls outside the representable range of `Q`, or
/// [`ParseQuantityError::DimensionMismatch`] if an explicit unit tail does not match
/// the dimension of `Q`.
pub fn parse_spice_leading_quantity<Q: PrefixedUnit>(raw: &str) -> Result<Q, ParseQuantityError> {
    let (value, tail) = parse_spice_leading_with_tail(raw).ok_or_else(|| {
        ParseQuantityError::new(format!("invalid SPICE {} value '{raw}'", Q::LABEL))
    })?;
    check_spice_quantity::<Q>(raw, value, tail)
}
