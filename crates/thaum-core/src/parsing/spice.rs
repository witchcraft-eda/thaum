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

use alloc::{format, string::String};

use broomstick_core::Magnitude;

use crate::dimension::Dimension;
use crate::parsing::{MAX_EXACT_F64_INT, MAX_MUL10_SAFE, POW10_EXACT};
use crate::prefixed::shortest_exact_scaled;
use crate::unit::{prefix_threshold, scale_from_prefix_exact, scale_to_prefix_exact};
use crate::{ParseQuantityError, PrefixedUnit, QuantityKind};

/// Case-sensitivity policy for the `M` engineering suffix in [`SpiceDialect`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpiceCaseMode {
    /// Strict SPICE/Spectre/HSPICE case-insensitive suffix rules: both `m` and `M`
    /// (including `Mohm`, `MΩ`, `MHz`, `MW`) denote milli (`1e-3`), while `meg`
    /// (in any case) denotes mega (`1e6`).
    StrictSpice,
    /// Hybrid SPICE + SI-display round-trip rules: bare `m`/`M` and uppercase SPICE
    /// suffixes (`500MV`, `10MA`, `10MS`, `10MHZ`) denote milli (`1e-3`), while
    /// SI-display mega spellings (`MHz`, `Mohm`/`MΩ`, `MW`) denote mega (`1e6`).
    SiRoundTrip,
}

/// Configurable SPICE / EDA engineering-suffix parser and formatter.
///
/// Use [`SpiceDialect::strict`] when ingesting strict SPICE/Spectre/HSPICE netlists
/// where `1m`, `1M`, `1Mohm`, and `1MHz` are all milli (`1e-3`) and `1meg` is mega (`1e6`).
/// Use [`SpiceDialect::hybrid`] (also [`Default::default`]) when SI-formatted strings such
/// as `"15.50 MHz"` and `"24 MΩ"` must round-trip as mega (`1e6`).
///
/// Formatting via [`Self::format_scalar`] and [`Self::format_quantity`] always uses
/// unambiguous `"meg"` for `1e6` (never `"M"`), so formatted values round-trip cleanly
/// under both [`Self::strict`] and [`Self::hybrid`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpiceDialect {
    mode: SpiceCaseMode,
}

impl Default for SpiceDialect {
    #[inline]
    fn default() -> Self {
        Self::hybrid()
    }
}

impl SpiceDialect {
    /// Construct a SPICE dialect with the given [`SpiceCaseMode`].
    #[must_use]
    #[inline]
    pub const fn new(mode: SpiceCaseMode) -> Self {
        Self { mode }
    }

    /// Strict case-insensitive SPICE/Spectre/HSPICE dialect (`1m`/`1M`/`1Mohm`/`1MHz` = `1e-3`, `1meg` = `1e6`).
    #[must_use]
    #[inline]
    pub const fn strict() -> Self {
        Self {
            mode: SpiceCaseMode::StrictSpice,
        }
    }

    /// Hybrid SPICE + SI-display round-trip dialect (`"15.50 MHz"` and `"24 MΩ"` = `1e6`, bare `"1M"` and `"500MV"` = `1e-3`).
    #[must_use]
    #[inline]
    pub const fn hybrid() -> Self {
        Self {
            mode: SpiceCaseMode::SiRoundTrip,
        }
    }

    /// Return the active [`SpiceCaseMode`] of this dialect.
    #[must_use]
    #[inline]
    pub const fn mode(self) -> SpiceCaseMode {
        self.mode
    }

    /// Resolve an already-normalized or raw SPICE suffix + optional unit tail
    /// into `(decimal_multiplier, optional_unit_tail)` under this dialect.
    #[must_use]
    pub fn parse_suffix(self, raw_suffix: &str) -> Option<(f64, Option<SpiceUnitTail>)> {
        resolve_suffix_internal(raw_suffix, self.mode).map(|(f, tail)| (f.as_multiplier(), tail))
    }

    /// Parse a full SPICE scalar literal into `(finite_f64, optional_unit_tail)` under this dialect.
    ///
    /// Supports optional quotes, internal space between number and unit, Unicode symbols
    /// (`µ`, `μ`, `−`, `Ω`, `Ω`, `°C`, `℃`), scientific notation, and SPICE engineering suffixes.
    #[must_use]
    pub fn parse_scalar_with_tail(self, raw: &str) -> Option<(f64, Option<SpiceUnitTail>)> {
        let trimmed = trim_spice_outer(raw);
        if trimmed.is_empty() {
            return None;
        }

        if trimmed.is_ascii() {
            return parse_normalized_scalar(trimmed, self.mode);
        }

        let mut stack_buf = [0u8; 96];
        if let Some(len) = normalize_spice_into_buf(trimmed, &mut stack_buf) {
            // SAFETY-free UTF-8 validation: `normalize_spice_into_buf` preserves valid UTF-8.
            if let Ok(norm) = core::str::from_utf8(&stack_buf[..len]) {
                return parse_normalized_scalar(norm, self.mode);
            }
        }

        let owned = normalize_spice_chars(trimmed);
        parse_normalized_scalar(&owned, self.mode)
    }

    /// Parse a single SPICE scalar literal into a finite `f64` under this dialect.
    #[must_use]
    pub fn parse_scalar(self, raw: &str) -> Option<f64> {
        self.parse_scalar_with_tail(raw).map(|(v, _)| v)
    }

    /// Extract and parse the leading SPICE numeric value + optional unit tail from an attribute
    /// string that may start with a `dc`/`ac` directive and contain trailing directives or spaced
    /// units under this dialect.
    #[must_use]
    pub fn parse_leading_with_tail(self, raw: &str) -> Option<(f64, Option<SpiceUnitTail>)> {
        let trimmed = trim_ascii_ws(raw);
        if trimmed.is_empty() {
            return None;
        }

        let bytes = trimmed.as_bytes();
        // Fast strip of leading `dc` / `ac` directive token (case-insensitive).
        let rest = if bytes.len() >= 3
            && matches!(bytes[0] | 0x20, b'd' | b'a')
            && (bytes[1] | 0x20) == b'c'
            && is_ws_boundary(trimmed, 2)
        {
            trim_ascii_ws_start(&trimmed[2..])
        } else {
            trimmed
        };

        if rest.is_empty() {
            return None;
        }

        // Quoted scalars (`'10 pF'`, `"4.7k"`, or trailing-quoted `10k'`) go straight through
        // `parse_scalar_with_tail`.
        let rest_bytes = rest.as_bytes();
        if (matches!(rest_bytes[0], b'\'' | b'"')
            || matches!(rest_bytes[rest_bytes.len() - 1], b'\'' | b'"'))
            && let Some(res) = self.parse_scalar_with_tail(rest)
        {
            return Some(res);
        }

        if rest.is_ascii() {
            return parse_leading_normalized(rest, self.mode);
        }

        let mut stack_buf = [0u8; 96];
        if let Some(len) = normalize_spice_into_buf(rest, &mut stack_buf)
            && let Ok(norm) = core::str::from_utf8(&stack_buf[..len])
        {
            return parse_leading_normalized(norm, self.mode);
        }

        let owned = normalize_spice_chars(rest);
        parse_leading_normalized(&owned, self.mode)
    }

    /// Extract and parse the leading SPICE numeric value from an attribute string under this dialect.
    #[must_use]
    pub fn parse_leading(self, raw: &str) -> Option<f64> {
        self.parse_leading_with_tail(raw).map(|(v, _)| v)
    }

    /// Parse a SPICE literal into a typed linear quantity `Q` under this dialect, accepting
    /// omitted unit tails and rejecting dimensionally incompatible unit tails.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError::Invalid`] if `raw` is not a valid finite SPICE literal
    /// or falls outside the representable range of `Q`, or
    /// [`ParseQuantityError::DimensionMismatch`] if an explicit unit tail does not match
    /// the dimension of `Q`.
    pub fn parse_quantity<Q: PrefixedUnit>(self, raw: &str) -> Result<Q, ParseQuantityError> {
        let (value, tail) = self.parse_scalar_with_tail(raw).ok_or_else(|| {
            ParseQuantityError::new(format!("invalid SPICE {} literal '{raw}'", Q::LABEL))
        })?;

        check_spice_quantity::<Q>(raw, value, tail)
    }

    /// Parse a leading SPICE literal (including optional `dc`/`ac` prefix and trailing directives)
    /// into a typed linear quantity `Q` under this dialect, rejecting mismatched unit tails.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError::Invalid`] if `raw` does not start with a valid finite
    /// SPICE value or falls outside the representable range of `Q`, or
    /// [`ParseQuantityError::DimensionMismatch`] if an explicit unit tail does not match
    /// the dimension of `Q`.
    pub fn parse_leading_quantity<Q: PrefixedUnit>(
        self,
        raw: &str,
    ) -> Result<Q, ParseQuantityError> {
        let (value, tail) = self.parse_leading_with_tail(raw).ok_or_else(|| {
            ParseQuantityError::new(format!("invalid SPICE {} value '{raw}'", Q::LABEL))
        })?;

        check_spice_quantity::<Q>(raw, value, tail)
    }

    /// Format a scalar using unambiguous SPICE engineering suffixes
    /// (`f`, `p`, `n`, `u`, `m`, `""`, `k`, `meg`, `g`, `t`).
    ///
    /// Never emits `"M"` for `1e6` (always `"meg"`) or bare `"a"` for `1e-18` (which means
    /// amperes in SPICE), so every finite result round-trips losslessly under both
    /// [`Self::strict`] and [`Self::hybrid`].
    #[must_use]
    pub fn format_scalar(self, value: f64) -> String {
        let _ = self;

        if !value.is_finite() {
            return format!("{value}");
        }

        match select_spice_prefix_exact(value, false) {
            Some((scaled, prefix, _)) => format!("{scaled}{prefix}"),
            None => format!("{value:e}"),
        }
    }

    /// Format a typed linear quantity `Q` using SPICE-safe engineering suffixes and, where
    /// unambiguous, its SPICE unit tail (e.g. `"10kohm"`, `"4.7pF"`, `"1.5megHz"`, `"1megohm"`).
    ///
    /// Never emits `"M"` for `1e6` (always `"meg"`) and omits bare unit tails that collide
    /// with SPICE scale letters (`"m"` and `"F"` when unprefixed), so every finite result
    /// round-trips cleanly through [`Self::parse_quantity`] under both [`Self::strict`] and
    /// [`Self::hybrid`].
    #[must_use]
    pub fn format_quantity<Q: PrefixedUnit>(self, value: Q) -> String {
        let si = value.to_si_f64();

        if !si.is_finite() {
            return format!("{si}");
        }

        let Some((tail, safe_bare)) = spice_unit_tail_for_base(Q::WIRE_BASE_UNIT) else {
            return self.format_scalar(si);
        };

        match select_spice_prefix_exact(si, true) {
            Some((scaled, prefix, _)) => {
                if prefix.is_empty() && !safe_bare {
                    format!("{scaled}")
                } else {
                    format!("{scaled}{prefix}{tail}")
                }
            }
            None => {
                if safe_bare {
                    format!("{si:e}{tail}")
                } else {
                    format!("{si:e}")
                }
            }
        }
    }
}

/// SPICE engineering suffixes in descending magnitude order.
const SPICE_PREFIXES: &[(&str, i8)] = &[
    ("t", 12),
    ("g", 9),
    ("meg", 6),
    ("k", 3),
    ("", 0),
    ("m", -3),
    ("u", -6),
    ("n", -9),
    ("p", -12),
    ("f", -15),
    ("a", -18),
];

fn select_spice_prefix_exact(si_value: f64, allow_atto: bool) -> Option<(f64, &'static str, i8)> {
    if !si_value.is_finite() {
        return None;
    }

    if si_value == 0.0 {
        return Some((0.0, "", 0));
    }

    let prefixes = if allow_atto {
        SPICE_PREFIXES
    } else {
        &SPICE_PREFIXES[..SPICE_PREFIXES.len() - 1]
    };
    let min_threshold = if allow_atto { 1e-18 } else { 1e-15 };
    let abs = Magnitude::abs(si_value);

    if abs < min_threshold || abs >= 1e15 {
        return None;
    }

    let target_bits = si_value.to_bits();

    for (idx, &(sym, exp10)) in prefixes.iter().enumerate() {
        let threshold = prefix_threshold(exp10);

        if abs >= threshold {
            let approx = scale_to_prefix_exact(si_value, exp10);

            if let Some(exact) =
                shortest_exact_scaled(target_bits, approx, |c| scale_from_prefix_exact(c, exp10))
            {
                if Magnitude::abs(exact) >= 1000.0 && idx > 0 {
                    let (next_sym, next_exp) = prefixes[idx - 1];
                    let next_approx = scale_to_prefix_exact(si_value, next_exp);

                    if let Some(next_exact) = shortest_exact_scaled(target_bits, next_approx, |c| {
                        scale_from_prefix_exact(c, next_exp)
                    }) {
                        return Some((next_exact, next_sym, next_exp));
                    }
                }

                return Some((exact, sym, exp10));
            }

            return None;
        }
    }

    None
}

fn spice_unit_tail_for_base(base_unit: &str) -> Option<(&'static str, bool)> {
    match base_unit {
        "V" => Some(("V", true)),
        "A" => Some(("A", true)),
        "ohm" => Some(("ohm", true)),
        "Hz" => Some(("Hz", true)),
        "H" => Some(("H", true)),
        "W" => Some(("W", true)),
        "s" => Some(("s", true)),
        "S" => Some(("S", true)),
        // Bare `m` (milli) and `F` (femto) collide with SPICE scale letters, so
        // only emit these tails when paired with an explicit non-empty prefix.
        "F" => Some(("F", false)),
        "m" => Some(("m", false)),
        _ => None,
    }
}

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
    if raw.is_ascii() {
        return alloc::borrow::ToOwned::to_owned(raw);
    }
    let bytes = raw.as_bytes();
    let mut out = String::with_capacity(bytes.len() + 8);
    let mut i = 0usize;
    let mut copy_from = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if b < 0x80 {
            i += 1;
            continue;
        }
        let replacement: Option<(&str, usize)> = match b {
            0xC2 if i + 1 < bytes.len() => match bytes[i + 1] {
                0xB5 => Some(("u", 2)), // µ
                0xB0 if i + 2 < bytes.len() && bytes[i + 2] == b'C' => Some(("degC", 3)),
                0xB0 if i + 2 < bytes.len() && bytes[i + 2] == b'c' => Some(("degc", 3)),
                _ => None,
            },
            0xCE if i + 1 < bytes.len() => match bytes[i + 1] {
                0xBC => Some(("u", 2)),   // μ
                0xA9 => Some(("ohm", 2)), // Ω
                _ => None,
            },
            0xCF if i + 1 < bytes.len() && bytes[i + 1] == 0x89 => Some(("ohm", 2)), // ω
            0xE2 if i + 2 < bytes.len() => match (bytes[i + 1], bytes[i + 2]) {
                (0x88, 0x92) => Some(("-", 3)),    // −
                (0x84, 0xA6) => Some(("ohm", 3)),  // Ω
                (0x84, 0x83) => Some(("degC", 3)), // ℃
                _ => None,
            },
            _ => None,
        };
        if let Some((rep, step)) = replacement {
            out.push_str(&raw[copy_from..i]);
            out.push_str(rep);
            i += step;
            copy_from = i;
        } else {
            i += 1;
        }
    }
    out.push_str(&raw[copy_from..]);
    out
}

#[inline]
fn normalize_spice_into_buf(raw: &str, buf: &mut [u8; 96]) -> Option<usize> {
    let bytes = raw.as_bytes();
    let mut i = 0usize;
    let mut o = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if b < 0x80 {
            if o >= buf.len() {
                return None;
            }
            buf[o] = b;
            o += 1;
            i += 1;
            continue;
        }
        let replacement: Option<(&[u8], usize)> = match b {
            0xC2 if i + 1 < bytes.len() => match bytes[i + 1] {
                0xB5 => Some((b"u", 2)),
                0xB0 if i + 2 < bytes.len() && bytes[i + 2] == b'C' => Some((b"degC", 3)),
                0xB0 if i + 2 < bytes.len() && bytes[i + 2] == b'c' => Some((b"degc", 3)),
                _ => None,
            },
            0xCE if i + 1 < bytes.len() => match bytes[i + 1] {
                0xBC => Some((b"u", 2)),
                0xA9 => Some((b"ohm", 2)),
                _ => None,
            },
            0xCF if i + 1 < bytes.len() && bytes[i + 1] == 0x89 => Some((b"ohm", 2)),
            0xE2 if i + 2 < bytes.len() => match (bytes[i + 1], bytes[i + 2]) {
                (0x88, 0x92) => Some((b"-", 3)),
                (0x84, 0xA6) => Some((b"ohm", 3)),
                (0x84, 0x83) => Some((b"degC", 3)),
                _ => None,
            },
            _ => None,
        };
        if let Some((rep, step)) = replacement {
            if o + rep.len() > buf.len() {
                return None;
            }
            buf[o..o + rep.len()].copy_from_slice(rep);
            o += rep.len();
            i += step;
        } else {
            if o >= buf.len() {
                return None;
            }
            buf[o] = b;
            o += 1;
            i += 1;
        }
    }
    Some(o)
}

/// Exact match for `char::is_whitespace` across all ASCII bytes (`0x00..=0x7F`),
/// including vertical tab `0x0B` (which `u8::is_ascii_whitespace` omits).
#[inline(always)]
fn is_ascii_unicode_ws(b: u8) -> bool {
    b == b' ' || (0x09..=0x0D).contains(&b)
}

#[inline]
fn trim_ascii_ws(s: &str) -> &str {
    let bytes = s.as_bytes();
    let n = bytes.len();
    if n == 0 {
        return "";
    }
    if bytes[0] < 0x80 && bytes[n - 1] < 0x80 {
        let mut a = 0usize;
        let mut b = n;
        while a < b && is_ascii_unicode_ws(bytes[a]) {
            a += 1;
        }
        while b > a && is_ascii_unicode_ws(bytes[b - 1]) {
            b -= 1;
        }
        if a < b && (bytes[a] >= 0x80 || bytes[b - 1] >= 0x80) {
            return s[a..b].trim();
        }
        return &s[a..b];
    }
    s.trim()
}

#[inline]
fn trim_ascii_ws_start(s: &str) -> &str {
    let bytes = s.as_bytes();
    let mut a = 0usize;
    while a < bytes.len() && is_ascii_unicode_ws(bytes[a]) {
        a += 1;
    }
    if a < bytes.len() && bytes[a] >= 0x80 {
        return s[a..].trim_start();
    }
    &s[a..]
}

#[inline]
fn trim_spice_outer(raw: &str) -> &str {
    let bytes = raw.as_bytes();
    let n = bytes.len();
    if n == 0 {
        return "";
    }
    if bytes[0] < 0x80 && bytes[n - 1] < 0x80 {
        let mut a = 0usize;
        let mut b = n;
        while a < b && is_ascii_unicode_ws(bytes[a]) {
            a += 1;
        }
        while b > a && is_ascii_unicode_ws(bytes[b - 1]) {
            b -= 1;
        }
        if a < b && (bytes[a] >= 0x80 || bytes[b - 1] >= 0x80) {
            return raw[a..b]
                .trim()
                .trim_matches(|c| c == '\'' || c == '"')
                .trim();
        }
        let qa = a;
        let qb = b;
        while a < b && matches!(bytes[a], b'\'' | b'"') {
            a += 1;
        }
        while b > a && matches!(bytes[b - 1], b'\'' | b'"') {
            b -= 1;
        }
        if a != qa || b != qb {
            while a < b && is_ascii_unicode_ws(bytes[a]) {
                a += 1;
            }
            while b > a && is_ascii_unicode_ws(bytes[b - 1]) {
                b -= 1;
            }
        }
        if a < b && (bytes[a] >= 0x80 || bytes[b - 1] >= 0x80) {
            return raw[a..b].trim();
        }
        return &raw[a..b];
    }
    raw.trim().trim_matches(|c| c == '\'' || c == '"').trim()
}

#[inline]
fn is_ws_boundary(s: &str, idx: usize) -> bool {
    let bytes = s.as_bytes();
    if idx >= bytes.len() {
        return false;
    }
    let b = bytes[idx];
    if b < 0x80 {
        is_ascii_unicode_ws(b)
    } else {
        s[idx..].chars().next().is_some_and(char::is_whitespace)
    }
}

/// Fused single-pass SPICE numeric prefix scanner + exact single-rounding `f64` parser.
#[inline]
fn scan_and_parse_spice_prefix(s: &str) -> Option<(f64, &str)> {
    let bytes = s.as_bytes();
    let n = bytes.len();
    if n == 0 {
        return None;
    }

    let mut i = 0usize;
    let neg = match bytes[0] {
        b'-' => {
            i = 1;
            true
        }
        b'+' => {
            i = 1;
            false
        }
        _ => false,
    };

    let mut mantissa: u64 = 0;
    let mut saw_digit = false;
    let mut overflow = false;

    while i < n {
        let d = bytes[i].wrapping_sub(b'0');
        if d <= 9 {
            saw_digit = true;
            if mantissa <= MAX_MUL10_SAFE {
                mantissa = mantissa * 10 + u64::from(d);
            } else {
                overflow = true;
            }
            i += 1;
        } else {
            break;
        }
    }

    let mut frac_digits: i32 = 0;
    if i < n && bytes[i] == b'.' {
        i += 1;
        while i < n {
            let d = bytes[i].wrapping_sub(b'0');
            if d <= 9 {
                saw_digit = true;
                if mantissa <= MAX_MUL10_SAFE {
                    mantissa = mantissa * 10 + u64::from(d);
                    frac_digits += 1;
                } else if d != 0 {
                    overflow = true;
                }
                i += 1;
            } else {
                break;
            }
        }
    }

    if !saw_digit {
        return None;
    }

    let mut exp: i32 = 0;
    let mut exp_overflow = false;
    if i < n && matches!(bytes[i], b'e' | b'E') {
        let save = i;
        i += 1;
        let exp_neg = if i < n && bytes[i] == b'-' {
            i += 1;
            true
        } else if i < n && bytes[i] == b'+' {
            i += 1;
            false
        } else {
            false
        };
        let exp_start = i;
        while i < n {
            let d = bytes[i].wrapping_sub(b'0');
            if d <= 9 {
                if exp < 1000 {
                    exp = exp * 10 + i32::from(d);
                } else {
                    exp_overflow = true;
                }
                i += 1;
            } else {
                break;
            }
        }
        if i == exp_start {
            i = save;
            exp = 0;
            exp_overflow = false;
        } else if exp_neg {
            exp = -exp;
        }
    }

    let suffix = &s[i..];
    if !overflow && !exp_overflow && mantissa <= MAX_EXACT_F64_INT {
        if mantissa == 0 {
            return Some((if neg { -0.0 } else { 0.0 }, suffix));
        }
        let eff_exp = exp - frac_digits;
        if (-22..=22).contains(&eff_exp) {
            let m = mantissa as f64;
            let val = if eff_exp == 0 {
                m
            } else if eff_exp > 0 {
                m * POW10_EXACT[eff_exp as usize]
            } else {
                m / POW10_EXACT[(-eff_exp) as usize]
            };
            return Some((if neg { -val } else { val }, suffix));
        }
    }

    let base: f64 = s[..i].parse().ok()?;
    base.is_finite().then_some((base, suffix))
}

#[inline]
fn parse_normalized_scalar(
    norm: &str,
    mode: SpiceCaseMode,
) -> Option<(f64, Option<SpiceUnitTail>)> {
    let (base, suf_str) = scan_and_parse_spice_prefix(norm)?;
    let (factor, tail) = resolve_suffix_normalized(suf_str, mode)?;
    let val = factor.apply(base);
    val.is_finite().then_some((val, tail))
}

#[inline]
fn first_ws_token(s: &str) -> &str {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b < 0x80 {
            if is_ascii_unicode_ws(b) {
                return &s[..i];
            }
            i += 1;
        } else {
            return s.split_whitespace().next().unwrap_or("");
        }
    }
    s
}

#[inline]
fn parse_leading_normalized(
    norm: &str,
    mode: SpiceCaseMode,
) -> Option<(f64, Option<SpiceUnitTail>)> {
    let (base, after_num) = scan_and_parse_spice_prefix(norm)?;
    if after_num.is_empty() {
        return Some((base, None));
    }

    if !is_ws_boundary(after_num, 0) {
        let suf_tok = first_ws_token(after_num);
        let (factor, tail) = resolve_suffix_normalized(suf_tok, mode)?;
        let val = factor.apply(base);
        return val.is_finite().then_some((val, tail));
    }

    let after_ws = trim_ascii_ws_start(after_num);
    if !after_ws.is_empty() {
        let next_tok = first_ws_token(after_ws);
        if let Some((factor, tail)) = resolve_suffix_normalized(next_tok, mode) {
            let val = factor.apply(base);
            return val.is_finite().then_some((val, tail));
        }
    }

    Some((base, None))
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

#[inline]
fn parse_unit_tail(raw_tail: &str) -> Option<Option<SpiceUnitTail>> {
    let b = raw_tail.as_bytes();
    match b.len() {
        0 => Some(None),
        1 => match b[0] {
            b'S' => Some(Some(SpiceUnitTail::Conductance)),
            b's' => Some(Some(SpiceUnitTail::TimeOrConductance)),
            b'm' | b'M' => Some(Some(SpiceUnitTail::Length)),
            b'f' | b'F' => Some(Some(SpiceUnitTail::Capacitance)),
            b'v' | b'V' => Some(Some(SpiceUnitTail::Voltage)),
            b'a' | b'A' => Some(Some(SpiceUnitTail::Current)),
            b'h' | b'H' => Some(Some(SpiceUnitTail::Inductance)),
            b'w' | b'W' => Some(Some(SpiceUnitTail::Power)),
            _ => None,
        },
        2 if (b[0] | 0x20) == b'h' && (b[1] | 0x20) == b'z' => Some(Some(SpiceUnitTail::Frequency)),
        3 if (b[0] | 0x20) == b'o' && (b[1] | 0x20) == b'h' && (b[2] | 0x20) == b'm' => {
            Some(Some(SpiceUnitTail::Resistance))
        }
        3 if (b[0] | 0x20) == b's' && (b[1] | 0x20) == b'e' && (b[2] | 0x20) == b'c' => {
            Some(Some(SpiceUnitTail::Time))
        }
        4 if (b[0] | 0x20) == b'o'
            && (b[1] | 0x20) == b'h'
            && (b[2] | 0x20) == b'm'
            && (b[3] | 0x20) == b's' =>
        {
            Some(Some(SpiceUnitTail::Resistance))
        }
        _ => None,
    }
}

#[inline]
fn resolve_suffix_normalized(
    suf: &str,
    mode: SpiceCaseMode,
) -> Option<(ScaleFactor, Option<SpiceUnitTail>)> {
    let suf = trim_ascii_ws(suf);
    let b = suf.as_bytes();
    match b.len() {
        0 => return Some((ScaleFactor::Mul(1.0), None)),
        1 => {
            return match b[0] {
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
        2 if (b[0] | 0x20) == b'h' && (b[1] | 0x20) == b'z' => {
            return Some((ScaleFactor::Mul(1.0), Some(SpiceUnitTail::Frequency)));
        }
        3 => {
            let l0 = b[0] | 0x20;
            let l1 = b[1] | 0x20;
            let l2 = b[2] | 0x20;
            if l0 == b'm' && l1 == b'i' && l2 == b'l' {
                return Some((ScaleFactor::Mul(25.4e-6), Some(SpiceUnitTail::Length)));
            }
            if l0 == b'o' && l1 == b'h' && l2 == b'm' {
                return Some((ScaleFactor::Mul(1.0), Some(SpiceUnitTail::Resistance)));
            }
            if l0 == b's' && l1 == b'e' && l2 == b'c' {
                return Some((ScaleFactor::Mul(1.0), Some(SpiceUnitTail::Time)));
            }
            if l0 == b'm' && l1 == b'e' && l2 == b'g' {
                return Some((ScaleFactor::Mul(1e6), None));
            }
        }
        4 => {
            let l0 = b[0] | 0x20;
            let l1 = b[1] | 0x20;
            let l2 = b[2] | 0x20;
            let l3 = b[3] | 0x20;
            if l0 == b'o' && l1 == b'h' && l2 == b'm' && l3 == b's' {
                return Some((ScaleFactor::Mul(1.0), Some(SpiceUnitTail::Resistance)));
            }
            if l0 == b'd' && l1 == b'e' && l2 == b'g' && l3 == b'c' {
                return Some((ScaleFactor::Mul(1.0), Some(SpiceUnitTail::Temperature)));
            }
        }
        _ => {}
    }

    if b.len() > 3 && (b[0] | 0x20) == b'm' && (b[1] | 0x20) == b'e' && (b[2] | 0x20) == b'g' {
        let tail = parse_unit_tail(&suf[3..])?;
        return Some((ScaleFactor::Mul(1e6), tail));
    }

    let first = b[0];
    if first >= 0x80 {
        return None;
    }
    let rest = &suf[1..];
    let tail = parse_unit_tail(rest)?;

    let factor = match first {
        b'a' | b'A' if !rest.is_empty() => ScaleFactor::DivExact(1e18),
        b'f' | b'F' => ScaleFactor::DivExact(1e15),
        b'p' | b'P' => ScaleFactor::DivExact(1e12),
        b'n' | b'N' => ScaleFactor::DivExact(1e9),
        b'u' | b'U' => ScaleFactor::DivExact(1e6),
        b'M' if mode == SpiceCaseMode::SiRoundTrip
            && matches!(rest, "Hz" | "ohm" | "ohms" | "W") =>
        {
            ScaleFactor::Mul(1e6)
        }
        b'm' | b'M' => ScaleFactor::DivExact(1e3),
        b'k' | b'K' => ScaleFactor::Mul(1e3),
        b'g' | b'G' => ScaleFactor::Mul(1e9),
        b't' | b'T' => ScaleFactor::Mul(1e12),
        _ => return None,
    };

    Some((factor, tail))
}

fn resolve_suffix_internal(
    raw_suffix: &str,
    mode: SpiceCaseMode,
) -> Option<(ScaleFactor, Option<SpiceUnitTail>)> {
    if raw_suffix.is_ascii() {
        resolve_suffix_normalized(raw_suffix, mode)
    } else {
        let mut stack_buf = [0u8; 96];
        if let Some(len) = normalize_spice_into_buf(raw_suffix, &mut stack_buf)
            && let Ok(norm) = core::str::from_utf8(&stack_buf[..len])
        {
            return resolve_suffix_normalized(norm, mode);
        }
        let cleaned = normalize_spice_chars(raw_suffix);
        resolve_suffix_normalized(&cleaned, mode)
    }
}

/// Resolve an already-normalized or raw SPICE/SI suffix + optional unit tail
/// into `(decimal_multiplier, optional_unit_tail)` using [`SpiceDialect::hybrid`].
pub fn parse_spice_suffix(raw_suffix: &str) -> Option<(f64, Option<SpiceUnitTail>)> {
    SpiceDialect::hybrid().parse_suffix(raw_suffix)
}

/// Resolve a SPICE/SI suffix + optional unit tail into its decimal multiplier
/// using [`SpiceDialect::hybrid`].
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

/// Parse a full SPICE/SI scalar literal into `(finite_f64, optional_unit_tail)` using
/// [`SpiceDialect::hybrid`].
///
/// Supports optional quotes, internal space between number and unit (`"10 pF"`, `"15.50 MHz"`),
/// Unicode symbols (`µ`, `μ`, `−`, `Ω`, `Ω`), scientific notation, and SI/SPICE suffixes.
pub fn parse_spice_scalar_with_tail(raw: &str) -> Option<(f64, Option<SpiceUnitTail>)> {
    SpiceDialect::hybrid().parse_scalar_with_tail(raw)
}

/// Parse a single SPICE/SI scalar literal into a finite `f64` using [`SpiceDialect::hybrid`].
pub fn parse_spice_scalar(raw: &str) -> Option<f64> {
    SpiceDialect::hybrid().parse_scalar(raw)
}

/// Extract and parse the leading SPICE numeric value + optional unit tail from an attribute
/// string that may start with a `dc`/`ac` directive and contain trailing directives or spaced
/// units (e.g. `"dc 2.5 ac 1"` -> `2.5`, `"dc 10 mV ac 1"` -> `0.01`, `"10 pF"` -> `10e-12`).
pub fn parse_spice_leading_with_tail(raw: &str) -> Option<(f64, Option<SpiceUnitTail>)> {
    SpiceDialect::hybrid().parse_leading_with_tail(raw)
}

/// Extract and parse the leading SPICE numeric value from an attribute string.
pub fn parse_spice_leading(raw: &str) -> Option<f64> {
    SpiceDialect::hybrid().parse_leading(raw)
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
    SpiceDialect::hybrid().parse_quantity(raw)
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
    SpiceDialect::hybrid().parse_leading_quantity(raw)
}
