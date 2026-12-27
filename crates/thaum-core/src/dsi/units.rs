use alloc::borrow::ToOwned;
use alloc::format;
use alloc::string::String;
use core::fmt::Write as _;

use crate::conversion::LinearScale;
use crate::dimension::Dimension;
use crate::parsing::swar_find_byte;
use crate::ucum::{ParsedUcumUnit, format_ucum_unit, parse_ucum_unit_impl};
use crate::{PrefixedUnit, QuantityKind};

use super::types::{DsiCoverageInterval, DsiError, DsiExpandedUncertainty, DsiUnitFormat};

// --- D-SI unit translation & formatting ---

#[derive(Clone, Copy)]
enum DsiCommand {
    Per,
    Mul,
    PrefixPow(i16),
    Raiseto,
    Tothe,
    PostPow(i16),
    Prefix(&'static str),
    Unit(&'static str),
    Kilogram,
}

#[inline]
fn lookup_dsi_command(cmd: &str) -> Option<DsiCommand> {
    match cmd {
        // Operators & exponent keywords
        "per" => Some(DsiCommand::Per),
        "cdot" | "times" => Some(DsiCommand::Mul),
        "square" => Some(DsiCommand::PrefixPow(2)),
        "cubic" => Some(DsiCommand::PrefixPow(3)),
        "raiseto" => Some(DsiCommand::Raiseto),
        "tothe" => Some(DsiCommand::Tothe),
        "squared" => Some(DsiCommand::PostPow(2)),
        "cubed" => Some(DsiCommand::PostPow(3)),

        // SI decimal & IEC binary prefixes
        "quetta" => Some(DsiCommand::Prefix("Q")),
        "ronna" => Some(DsiCommand::Prefix("R")),
        "yotta" => Some(DsiCommand::Prefix("Y")),
        "zetta" => Some(DsiCommand::Prefix("Z")),
        "exa" => Some(DsiCommand::Prefix("E")),
        "peta" => Some(DsiCommand::Prefix("P")),
        "tera" => Some(DsiCommand::Prefix("T")),
        "giga" => Some(DsiCommand::Prefix("G")),
        "mega" => Some(DsiCommand::Prefix("M")),
        "kilo" => Some(DsiCommand::Prefix("k")),
        "hecto" => Some(DsiCommand::Prefix("h")),
        "deca" | "deka" => Some(DsiCommand::Prefix("da")),
        "deci" => Some(DsiCommand::Prefix("d")),
        "centi" => Some(DsiCommand::Prefix("c")),
        "milli" => Some(DsiCommand::Prefix("m")),
        "micro" => Some(DsiCommand::Prefix("u")),
        "nano" => Some(DsiCommand::Prefix("n")),
        "pico" => Some(DsiCommand::Prefix("p")),
        "femto" => Some(DsiCommand::Prefix("f")),
        "atto" => Some(DsiCommand::Prefix("a")),
        "zepto" => Some(DsiCommand::Prefix("z")),
        "yocto" => Some(DsiCommand::Prefix("y")),
        "ronto" => Some(DsiCommand::Prefix("r")),
        "quecto" => Some(DsiCommand::Prefix("q")),
        "kibi" => Some(DsiCommand::Prefix("Ki")),
        "mebi" => Some(DsiCommand::Prefix("Mi")),
        "gibi" => Some(DsiCommand::Prefix("Gi")),
        "tebi" => Some(DsiCommand::Prefix("Ti")),

        // Base & derived D-SI unit tokens
        "kilogram" => Some(DsiCommand::Kilogram),
        "gram" => Some(DsiCommand::Unit("g")),
        "metre" | "meter" => Some(DsiCommand::Unit("m")),
        "second" => Some(DsiCommand::Unit("s")),
        "ampere" => Some(DsiCommand::Unit("A")),
        "kelvin" => Some(DsiCommand::Unit("K")),
        "mole" => Some(DsiCommand::Unit("mol")),
        "candela" => Some(DsiCommand::Unit("cd")),
        "hertz" => Some(DsiCommand::Unit("Hz")),
        "newton" => Some(DsiCommand::Unit("N")),
        "pascal" => Some(DsiCommand::Unit("Pa")),
        "joule" => Some(DsiCommand::Unit("J")),
        "watt" => Some(DsiCommand::Unit("W")),
        "coulomb" => Some(DsiCommand::Unit("C")),
        "volt" => Some(DsiCommand::Unit("V")),
        "farad" => Some(DsiCommand::Unit("F")),
        "ohm" => Some(DsiCommand::Unit("Ohm")),
        "siemens" => Some(DsiCommand::Unit("S")),
        "weber" => Some(DsiCommand::Unit("Wb")),
        "tesla" => Some(DsiCommand::Unit("T")),
        "henry" => Some(DsiCommand::Unit("H")),
        "lumen" => Some(DsiCommand::Unit("lm")),
        "lux" => Some(DsiCommand::Unit("lx")),
        "becquerel" => Some(DsiCommand::Unit("Bq")),
        "gray" => Some(DsiCommand::Unit("Gy")),
        "sievert" => Some(DsiCommand::Unit("Sv")),
        "katal" => Some(DsiCommand::Unit("kat")),
        "radian" => Some(DsiCommand::Unit("rad")),
        "steradian" => Some(DsiCommand::Unit("sr")),
        "degreeCelsius" | "degreecelsius" | "celsius" => Some(DsiCommand::Unit("Cel")),
        "one" => Some(DsiCommand::Unit("1")),
        "percent" => Some(DsiCommand::Unit("%")),
        "ppm" => Some(DsiCommand::Unit("[ppm]")),
        "ppb" => Some(DsiCommand::Unit("[ppb]")),
        "degree" => Some(DsiCommand::Unit("deg")),
        "arcminute" => Some(DsiCommand::Unit("'")),
        "arcsecond" => Some(DsiCommand::Unit("''")),
        "minute" => Some(DsiCommand::Unit("min")),
        "hour" => Some(DsiCommand::Unit("h")),
        "day" => Some(DsiCommand::Unit("d")),
        "litre" | "liter" => Some(DsiCommand::Unit("L")),
        "tonne" => Some(DsiCommand::Unit("t")),
        "electronvolt" => Some(DsiCommand::Unit("eV")),
        "dalton" | "atomicmassunit" => Some(DsiCommand::Unit("u")),
        "bar" => Some(DsiCommand::Unit("bar")),
        "angstrom" => Some(DsiCommand::Unit("Ao")),
        "bit" => Some(DsiCommand::Unit("bit")),
        "byte" => Some(DsiCommand::Unit("By")),
        _ => None,
    }
}

/// Inline ASCII buffer avoiding heap allocation for translated UCUM strings up to 128 bytes.
enum SmallAsciiBuf {
    Inline { buf: [u8; 128], len: usize },
    Heap(String),
}

impl SmallAsciiBuf {
    #[inline]
    const fn new() -> Self {
        Self::Inline {
            buf: [0; 128],
            len: 0,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Inline { len, .. } => *len,
            Self::Heap(s) => s.len(),
        }
    }

    #[inline]
    fn as_str(&self) -> &str {
        match self {
            Self::Inline { buf, len } => {
                // Only valid ASCII bytes are ever pushed into `SmallAsciiBuf`.
                core::str::from_utf8(&buf[..*len]).unwrap_or("")
            }
            Self::Heap(s) => s.as_str(),
        }
    }

    #[inline]
    fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Inline { buf, len } => &buf[..*len],
            Self::Heap(s) => s.as_bytes(),
        }
    }

    #[inline]
    fn truncate(&mut self, new_len: usize) {
        match self {
            Self::Inline { len, .. } => *len = new_len.min(*len),
            Self::Heap(s) => s.truncate(new_len),
        }
    }

    #[inline]
    fn push_ascii_byte(&mut self, b: u8) {
        match self {
            Self::Inline { buf, len } => {
                if *len < buf.len() {
                    buf[*len] = b;
                    *len += 1;
                } else {
                    let mut s = String::with_capacity(256);
                    if let Ok(prefix) = core::str::from_utf8(&buf[..*len]) {
                        s.push_str(prefix);
                    }
                    s.push(b as char);
                    *self = Self::Heap(s);
                }
            }
            Self::Heap(s) => s.push(b as char),
        }
    }

    #[inline]
    fn push_ascii_str(&mut self, text: &str) {
        let bytes = text.as_bytes();
        match self {
            Self::Inline { buf, len } => {
                if *len + bytes.len() <= buf.len() {
                    buf[*len..*len + bytes.len()].copy_from_slice(bytes);
                    *len += bytes.len();
                } else {
                    let mut s = String::with_capacity((*len + bytes.len()).max(256));
                    if let Ok(prefix) = core::str::from_utf8(&buf[..*len]) {
                        s.push_str(prefix);
                    }
                    s.push_str(text);
                    *self = Self::Heap(s);
                }
            }
            Self::Heap(s) => s.push_str(text),
        }
    }

    #[inline]
    fn push_i16(&mut self, value: i16) {
        let mut digits = [0_u8; 6];
        let mut mag = value.unsigned_abs();
        let mut idx = digits.len();

        if mag == 0 {
            self.push_ascii_byte(b'0');
            return;
        }

        while mag > 0 {
            idx -= 1;
            digits[idx] = b'0' + (mag % 10) as u8;
            mag /= 10;
        }

        if value < 0 {
            idx -= 1;
            digits[idx] = b'-';
        }

        if let Ok(s) = core::str::from_utf8(&digits[idx..]) {
            self.push_ascii_str(s);
        }
    }

    #[inline]
    fn apply_ucum_exponent_from(&mut self, token_start: usize, exp: i16) {
        if &self.as_bytes()[token_start..] == b"1" || exp == 0 {
            self.truncate(token_start);
            self.push_ascii_byte(b'1');
        } else if exp != 1 {
            self.push_i16(exp);
        }
    }

    #[inline]
    fn into_string(self) -> String {
        match self {
            Self::Inline { buf, len } => core::str::from_utf8(&buf[..len]).unwrap_or("").to_owned(),
            Self::Heap(s) => s,
        }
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
    let close = swar_find_byte(bytes, start, b'}');

    if close >= bytes.len() {
        return Err(DsiError::InvalidUnit(format!(
            "unclosed '{{' in D-SI unit exponent '{input}'"
        )));
    }

    *pos = close + 1;
    let inner = input[start..close].trim();

    if inner.is_empty() {
        return Err(DsiError::InvalidUnit(format!(
            "empty exponent in D-SI unit '{input}'"
        )));
    }

    let ib = inner.as_bytes();
    let (neg, mut idx) = match ib[0] {
        b'-' => (true, 1),
        b'+' => (false, 1),
        _ => (false, 0),
    };

    if idx < ib.len() {
        let mut acc: i32 = 0;
        let mut ok = true;

        while idx < ib.len() {
            let d = ib[idx].wrapping_sub(b'0');
            if d > 9 {
                ok = false;
                break;
            }
            acc = acc * 10 + i32::from(d);
            if acc > 32768 {
                ok = false;
                break;
            }
            idx += 1;
        }

        if ok {
            let signed = if neg { -acc } else { acc };
            if let Ok(val) = i16::try_from(signed) {
                return Ok(val);
            }
        }
    }

    Err(DsiError::InvalidUnit(format!(
        "invalid integer exponent '{inner}' in D-SI unit '{input}'"
    )))
}

fn translate_dsi_backslash_to_buf(input: &str) -> Result<SmallAsciiBuf, DsiError> {
    let bytes = input.as_bytes();
    let mut pos = 0;

    let mut out = SmallAsciiBuf::new();
    let mut factor_count: usize = 0;
    let mut last_token_start: usize = 0;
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
            if factor_count == 0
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

        match lookup_dsi_command(cmd) {
            Some(DsiCommand::Per) => {
                if pending_div || pending_prefix.is_some() || pending_prefix_exp.is_some() {
                    return Err(DsiError::InvalidUnit(format!(
                        "unexpected '\\per' in D-SI unit '{input}'"
                    )));
                }

                pending_div = true;
                expect_factor = true;
            }
            Some(DsiCommand::Mul) => {
                if factor_count == 0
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
            Some(DsiCommand::PrefixPow(exp)) => {
                if pending_prefix.is_some() || pending_prefix_exp.is_some() {
                    return Err(DsiError::InvalidUnit(format!(
                        "unexpected '\\{cmd}' in D-SI unit '{input}'"
                    )));
                }

                pending_prefix_exp = Some(exp);
                expect_factor = true;
            }
            Some(DsiCommand::Raiseto) => {
                if pending_prefix.is_some() || pending_prefix_exp.is_some() {
                    return Err(DsiError::InvalidUnit(format!(
                        "unexpected '\\raiseto' in D-SI unit '{input}'"
                    )));
                }

                let exp = parse_braced_exponent(input, &mut pos)?;
                pending_prefix_exp = Some(exp);
                expect_factor = true;
            }
            Some(DsiCommand::Tothe) | Some(DsiCommand::PostPow(_)) => {
                if factor_count == 0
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

                let exp = match lookup_dsi_command(cmd) {
                    Some(DsiCommand::Tothe) => parse_braced_exponent(input, &mut pos)?,
                    Some(DsiCommand::PostPow(p)) => p,
                    _ => unreachable!(),
                };

                out.apply_ucum_exponent_from(last_token_start, exp);
                last_has_exp = true;
            }
            Some(DsiCommand::Prefix(ucum_prefix)) => {
                if pending_prefix.is_some() {
                    return Err(DsiError::InvalidUnit(format!(
                        "consecutive SI prefixes in D-SI unit '{input}'"
                    )));
                }

                pending_prefix = Some(ucum_prefix);
                expect_factor = true;
            }
            Some(DsiCommand::Kilogram) => {
                if pending_prefix.is_some() {
                    return Err(DsiError::InvalidUnit(format!(
                        "cannot apply SI prefix to '\\kilogram' in D-SI unit '{input}'"
                    )));
                }

                if factor_count == 0 {
                    if pending_div {
                        out.push_ascii_byte(b'/');
                    }
                } else {
                    out.push_ascii_byte(if pending_div { b'/' } else { b'.' });
                }

                last_token_start = out.len();
                out.push_ascii_str("kg");

                if let Some(exp) = pending_prefix_exp.take() {
                    out.apply_ucum_exponent_from(last_token_start, exp);
                    last_has_exp = true;
                } else {
                    last_has_exp = false;
                }

                factor_count += 1;
                pending_div = false;
                expect_factor = false;
            }
            Some(DsiCommand::Unit(ucum_unit)) => {
                if factor_count == 0 {
                    if pending_div {
                        out.push_ascii_byte(b'/');
                    }
                } else {
                    out.push_ascii_byte(if pending_div { b'/' } else { b'.' });
                }

                last_token_start = out.len();

                if let Some(prefix) = pending_prefix.take() {
                    out.push_ascii_str(prefix);
                }

                out.push_ascii_str(ucum_unit);

                if let Some(exp) = pending_prefix_exp.take() {
                    out.apply_ucum_exponent_from(last_token_start, exp);
                    last_has_exp = true;
                } else {
                    last_has_exp = false;
                }

                factor_count += 1;
                pending_div = false;
                expect_factor = false;
            }
            None => {
                return Err(DsiError::InvalidUnit(format!(
                    "unknown D-SI unit token '\\{cmd}'"
                )));
            }
        }
    }

    if factor_count == 0
        || pending_div
        || pending_prefix.is_some()
        || pending_prefix_exp.is_some()
        || expect_factor
    {
        return Err(DsiError::InvalidUnit(format!(
            "incomplete D-SI unit expression '{input}'"
        )));
    }

    Ok(out)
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

    let bytes = trimmed.as_bytes();
    if swar_find_byte(bytes, 0, b'\\') < bytes.len() {
        let buf = translate_dsi_backslash_to_buf(trimmed)?;
        let _ = parse_ucum_unit_impl::<false>(buf.as_str())
            .map_err(|err| DsiError::InvalidUnit(format!("invalid D-SI unit '{unit}': {err}")))?;
        Ok(buf.into_string())
    } else {
        let parsed = parse_ucum_unit_impl::<true>(trimmed)
            .map_err(|err| DsiError::InvalidUnit(format!("invalid D-SI unit '{unit}': {err}")))?;
        Ok(parsed.canonical_code().to_owned())
    }
}

#[inline]
pub(super) fn parse_dsi_unit_impl<const BUILD_CANONICAL: bool>(
    unit: &str,
) -> Result<ParsedUcumUnit, DsiError> {
    let trimmed = unit.trim();

    if trimmed.is_empty() {
        return Err(DsiError::InvalidUnit(
            "D-SI unit string is empty".to_owned(),
        ));
    }

    let bytes = trimmed.as_bytes();
    if swar_find_byte(bytes, 0, b'\\') < bytes.len() {
        let buf = translate_dsi_backslash_to_buf(trimmed)?;
        parse_ucum_unit_impl::<BUILD_CANONICAL>(buf.as_str())
            .map_err(|err| DsiError::InvalidUnit(format!("invalid D-SI unit '{unit}': {err}")))
    } else {
        parse_ucum_unit_impl::<BUILD_CANONICAL>(trimmed)
            .map_err(|err| DsiError::InvalidUnit(format!("invalid D-SI unit '{unit}': {err}")))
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
    parse_dsi_unit_impl::<true>(unit)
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

pub(super) fn format_dsi_unit_for_quantity<Q: PrefixedUnit>(format: DsiUnitFormat) -> String {
    let dimension = Dimension::from_exponents(Q::dimension_exponents());
    let kind = QuantityKind::of_linear::<Q>();

    format_dsi_unit(dimension, kind, format)
}

pub(super) fn linear_scale_of(unit: &ParsedUcumUnit) -> LinearScale {
    LinearScale::from_factors((unit.scale(), unit.inv_scale()))
}

pub(super) fn from_si_linear_clean(unit: &ParsedUcumUnit, si: f64) -> Result<f64, DsiError> {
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

pub(super) fn from_si_value_clean(unit: &ParsedUcumUnit, si: f64) -> Result<f64, DsiError> {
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

pub(super) fn rescale_expanded_uncertainty(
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

pub(super) fn rescale_coverage_interval(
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

pub(super) fn parse_dsi_unit_for_quantity<Q: PrefixedUnit>(
    unit_str: &str,
) -> Result<ParsedUcumUnit, DsiError> {
    let parsed = parse_dsi_unit_impl::<false>(unit_str)?;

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
