//! Parsing helpers for applications that choose the quantity kind at runtime.
//! For a known kind, use `text.parse::<Length>()` or the corresponding type.
#[cfg(feature = "alloc")]
pub(crate) mod expression;
#[cfg(feature = "alloc")]
pub mod spice;
pub use crate::dimension::Dimension;

#[cfg(feature = "alloc")]
use alloc::{borrow::ToOwned, format, string::String, vec::Vec};

#[cfg(feature = "alloc")]
#[doc(hidden)]
pub use expression::ParsedUnit;

#[cfg(feature = "alloc")]
impl ParsedUnit {
    /// Parse a linear unit expression using the built-in unit catalog.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if `units` has invalid syntax, unknown units,
    /// offset temperature units, or an overflowing dimension exponent.
    pub fn parse(units: &str) -> Result<Self, ParseQuantityError> {
        expression::parse(units, &named_unit)
    }

    /// Parse a linear unit expression and verify that it matches quantity type `Q`.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if `units` cannot be parsed or fails the
    /// dimension or quantity-kind check for `Q`.
    pub fn for_quantity<Q: crate::PrefixedUnit>(units: &str) -> Result<Self, ParseQuantityError> {
        let unit = Self::parse(units)?;
        unit.check_quantity::<Q>(units)?;
        Ok(unit)
    }

    /// Check a previously resolved header without reparsing its spelling.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError::DimensionMismatch`] if the parsed dimension is
    /// incompatible with `Q`, or [`ParseQuantityError::KindMismatch`] if a named unit
    /// belongs to a different quantity kind than `Q`.
    pub fn check_quantity<Q: crate::PrefixedUnit>(
        self,
        units: &str,
    ) -> Result<(), ParseQuantityError> {
        let expected = Dimension::from_exponents(Q::dimension_exponents());
        if !expected.accepts_input(self.dimension) {
            return Err(ParseQuantityError::DimensionMismatch {
                quantity: Q::LABEL,
                si_unit: Q::WIRE_BASE_UNIT,
                units: units.to_owned(),
            });
        }
        if expected == self.dimension && !accepts_kind(Q::wire_kind(), self.kind) {
            return Err(ParseQuantityError::KindMismatch {
                expected: Q::LABEL,
                unit: units.to_owned(),
            });
        }
        Ok(())
    }

    /// Convert `number` to coherent SI using this unit, checking for overflow and underflow.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError::Invalid`] if the unit scale is invalid or the
    /// converted value overflows to non-finite or underflows a nonzero input to zero.
    pub fn checked_si(self, number: f64) -> Result<f64, ParseQuantityError> {
        checked_si(number, self)
    }
}

#[cfg(feature = "alloc")]
#[doc(hidden)]
pub fn temperature_scale(units: &str) -> Result<(f64, f64), ParseQuantityError> {
    let conversion = temperature_conversion(units)?;
    Ok((conversion.linear.apply(1.0), conversion.offset))
}

/// Resolve an absolute temperature scale, keeping exact decimal divisors.
///
/// # Errors
///
/// Returns [`ParseQuantityError::Invalid`] if `units` is not a recognized absolute
/// temperature scale (`K`, `degC`, `degF`, or an accepted alias).
#[cfg(feature = "alloc")]
pub fn temperature_conversion(
    units: &str,
) -> Result<crate::conversion::AffineScale, ParseQuantityError> {
    let (unit, offset) = temperature_unit(units)?;
    Ok(crate::conversion::AffineScale {
        linear: crate::conversion::LinearScale::from_factors((unit.scale, unit.inv_scale)),
        offset,
    })
}

/// A quantity string that could not be interpreted or has incompatible units.
#[cfg(feature = "alloc")]
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ParseQuantityError {
    /// Malformed syntax, unknown unit, or out-of-range value.
    #[error("{0}")]
    Invalid(String),
    /// The parsed unit's physical dimension does not match the expected quantity.
    #[error("expected {quantity} ({si_unit}), found units '{units}'")]
    DimensionMismatch {
        /// Human-readable label of the expected quantity.
        quantity: &'static str,
        /// Coherent SI unit spelling for the expected quantity.
        si_unit: &'static str,
        /// Unit text that failed validation.
        units: String,
    },
    /// The parsed unit has the right dimension but a different nominal quantity kind.
    #[error("unit '{unit}' belongs to a different quantity kind than {expected}")]
    KindMismatch {
        /// Human-readable label of the expected quantity kind.
        expected: &'static str,
        /// Unit text that failed validation.
        unit: String,
    },
}

#[cfg(feature = "alloc")]
impl ParseQuantityError {
    /// Describe a parse failure in a custom unit or measurement format.
    pub fn new(message: impl Into<String>) -> Self {
        Self::Invalid(message.into())
    }
}

// These are the explicit scale retypings supported by Unit. A compound
// expression with no named kind is checked by dimension alone.
#[cfg(feature = "alloc")]
pub(crate) fn accepts_kind(expected: core::any::TypeId, kind: Option<core::any::TypeId>) -> bool {
    use crate::f64::*;
    use core::any::TypeId;

    let Some(kind) = kind else { return true };
    kind == expected
        || (kind == TypeId::of::<Pressure>() && expected == TypeId::of::<PressureDifference>())
        || (kind == TypeId::of::<VelocitySquared>()
            && [
                TypeId::of::<SpecificEnthalpy>(),
                TypeId::of::<SpecificInternalEnergy>(),
                TypeId::of::<HeatingValue>(),
            ]
            .contains(&expected))
        || (kind == TypeId::of::<SpecificHeatCapacity>()
            && [
                TypeId::of::<SpecificEntropy>(),
                TypeId::of::<SpecificGasConstant>(),
            ]
            .contains(&expected))
}

#[cfg(feature = "alloc")]
pub(crate) fn parse_with<Q: crate::PrefixedUnit>(
    text: &str,
    resolve: &dyn Fn(&str) -> Option<ParsedUnit>,
) -> Result<f64, ParseQuantityError> {
    let (number, units) = split_quantity(text)?;
    let unit = expression::parse(units, resolve).map_err(|error| {
        ParseQuantityError::new(format!(
            "{error} while parsing {} ({})",
            Q::LABEL,
            Q::WIRE_BASE_UNIT
        ))
    })?;
    unit.check_quantity::<Q>(units)?;
    checked_si(number, unit)
}

/// Convert a number and a linear unit expression to SI and its physical dimension.
/// Offset temperature points require the typed temperature parser.
///
/// ```
/// # extern crate thaum_core as thaum;
/// use thaum::parsing::{parse_si, Dimension};
/// let (value, dimension) = parse_si(2.2, "kΩ")?;
/// assert_eq!((value, dimension), (2200.0, Dimension::RESISTANCE));
/// # Ok::<(), thaum::ParseQuantityError>(())
/// ```
///
/// # Errors
///
/// Returns [`ParseQuantityError`] if `expression` is not a valid linear unit
/// expression or if converting `number` to SI overflows or underflows to zero.
#[cfg(feature = "alloc")]
pub fn parse_si(number: f64, expression: &str) -> Result<(f64, Dimension), ParseQuantityError> {
    let unit = ParsedUnit::parse(expression)?;
    Ok((checked_si(number, unit)?, unit.dimension))
}

#[cfg(feature = "alloc")]
pub(crate) fn checked_si(number: f64, unit: ParsedUnit) -> Result<f64, ParseQuantityError> {
    let value = unit.to_si(number);

    if !unit.scale.is_finite()
        || unit.scale <= 0.0
        || !value.is_finite()
        || (number != 0.0 && value == 0.0)
    {
        return Err(ParseQuantityError::new(
            "quantity is outside the representable range",
        ));
    }

    Ok(value)
}

// Offset units only describe points. Linear expressions use K or explicit
// delta units, so an offset can never leak into a product or denominator.
#[cfg(feature = "alloc")]
pub(crate) fn parse_temperature(text: &str) -> Result<f64, ParseQuantityError> {
    let (number, units) = split_quantity(text)?;
    let conversion = temperature_conversion(units)?;
    let scaled = conversion.linear.apply(number);
    let value = scaled + conversion.offset;

    if !value.is_finite() || (number != 0.0 && scaled == 0.0) {
        return Err(ParseQuantityError::new(
            "quantity is outside the representable range",
        ));
    }

    Ok(value)
}

#[cfg(feature = "alloc")]
pub(crate) fn temperature_unit(
    units: &str,
) -> Result<(crate::si::ResolvedUnit, f64), ParseQuantityError> {
    crate::si::resolve(units)
        .or_else(|| {
            let normalized = units
                .split_whitespace()
                .collect::<Vec<_>>()
                .join("_")
                .replace("degrees_", "degree_");
            crate::si::resolve(&normalized)
        })
        .and_then(|unit| unit.offset.map(|offset| (unit, offset)))
        .ok_or_else(|| {
            ParseQuantityError::new(format!(
                "expected a temperature point in K, degC, or degF, found '{units}'"
            ))
        })
}

/// Split the original decimal token from the unit suffix without rounding.
///
/// Accepts ASCII `+`/`-` and Unicode minus `−` (U+2212) in both the leading sign
/// and the scientific exponent.
///
/// # Errors
///
/// Returns [`ParseQuantityError::Invalid`] if `text` does not start with a decimal
/// numeric token.
#[cfg(feature = "alloc")]
pub fn split_quantity_tokens(text: &str) -> Result<(&str, &str), ParseQuantityError> {
    let text = text.trim();
    let mut position = 0;
    let bytes = text.as_bytes();

    if matches!(bytes.first(), Some(b'+' | b'-')) {
        position += 1;
    } else if text.starts_with('−') {
        position += '−'.len_utf8();
    }

    let digits_start = position;
    while bytes.get(position).is_some_and(u8::is_ascii_digit) {
        position += 1;
    }

    let mut digits = position - digits_start;

    if bytes.get(position) == Some(&b'.') {
        position += 1;
        let fraction_start = position;
        while bytes.get(position).is_some_and(u8::is_ascii_digit) {
            position += 1;
        }
        digits += position - fraction_start;
    }

    if digits == 0 {
        return Err(ParseQuantityError::new(
            "expected a numeric quantity followed by units",
        ));
    }

    if matches!(bytes.get(position), Some(b'e' | b'E')) {
        let mut exponent_digits = position + 1;

        if matches!(bytes.get(exponent_digits), Some(b'+' | b'-')) {
            exponent_digits += 1;
        } else if text[exponent_digits..].starts_with('−') {
            exponent_digits += '−'.len_utf8();
        }

        if bytes.get(exponent_digits).is_some_and(u8::is_ascii_digit) {
            position = exponent_digits;
            while bytes.get(position).is_some_and(u8::is_ascii_digit) {
                position += 1;
            }
        }
    }

    Ok((&text[..position], text[position..].trim()))
}

#[cfg(feature = "alloc")]
const POW10_EXACT: [f64; 23] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
    1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
];
#[cfg(feature = "alloc")]
const MAX_EXACT_F64_INT: u64 = 9_007_199_254_740_991; // 2^53 - 1
#[cfg(feature = "alloc")]
const MAX_MUL10_SAFE: u64 = 900_719_925_474_099;

/// Exact single-rounding IEEE-754 `f64` parser fast-path (Clinger's theorem):
/// handles up to 15-16 exact significand digits (`<= 2^53 - 1`) with effective base-10
/// exponent in `-22..=22` in one pass with bit-identical results to `str::parse::<f64>()`,
/// falling back to `str::parse::<f64>()` for all other inputs.
#[cfg(feature = "alloc")]
#[inline]
pub(crate) fn fast_parse_f64(s: &str) -> Result<f64, core::num::ParseFloatError> {
    let bytes = s.as_bytes();
    let n = bytes.len();
    if n == 0 || n > 32 {
        return s.parse::<f64>();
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

    if !saw_digit || overflow || mantissa > MAX_EXACT_F64_INT {
        return s.parse::<f64>();
    }

    let mut exp: i32 = 0;
    if i < n && matches!(bytes[i], b'e' | b'E') {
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
                }
                i += 1;
            } else {
                break;
            }
        }
        if i == exp_start || exp >= 1000 {
            return s.parse::<f64>();
        }
        if exp_neg {
            exp = -exp;
        }
    }

    if i != n {
        return s.parse::<f64>();
    }

    if mantissa == 0 {
        return Ok(if neg { -0.0 } else { 0.0 });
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
        return Ok(if neg { -val } else { val });
    }

    s.parse::<f64>()
}

/// Safe 8-byte SWAR scan returning the index of the first occurrence of `needle` in `bytes[start..]`,
/// or `bytes.len()` if absent.
#[cfg(feature = "d-si")]
#[inline]
pub(crate) fn swar_find_byte(bytes: &[u8], start: usize, needle: u8) -> usize {
    const LO_BITS: u64 = 0x0101_0101_0101_0101;
    const HI_BITS: u64 = 0x8080_8080_8080_8080;

    let n = bytes.len();
    let mut i = start;
    let mask = u64::from_ne_bytes([needle; 8]);

    while i + 8 <= n {
        let word = u64::from_ne_bytes([
            bytes[i],
            bytes[i + 1],
            bytes[i + 2],
            bytes[i + 3],
            bytes[i + 4],
            bytes[i + 5],
            bytes[i + 6],
            bytes[i + 7],
        ]);
        let x = word ^ mask;
        let hit = x.wrapping_sub(LO_BITS) & !x & HI_BITS;
        if hit != 0 {
            #[cfg(target_endian = "little")]
            let lane = (hit.trailing_zeros() >> 3) as usize;
            #[cfg(target_endian = "big")]
            let lane = (hit.leading_zeros() >> 3) as usize;
            return i + lane;
        }
        i += 8;
    }

    while i < n {
        if bytes[i] == needle {
            return i;
        }
        i += 1;
    }

    n
}

/// Safe 8-byte SWAR scan returning the earliest index of `n1` or `n2` in `bytes[start..]`,
/// or `bytes.len()` if neither is present.
#[cfg(feature = "alloc")]
#[inline]
pub(crate) fn swar_find_byte2(bytes: &[u8], start: usize, n1: u8, n2: u8) -> usize {
    const LO_BITS: u64 = 0x0101_0101_0101_0101;
    const HI_BITS: u64 = 0x8080_8080_8080_8080;

    let n = bytes.len();
    let mut i = start;
    let m1 = u64::from_ne_bytes([n1; 8]);
    let m2 = u64::from_ne_bytes([n2; 8]);

    while i + 8 <= n {
        let word = u64::from_ne_bytes([
            bytes[i],
            bytes[i + 1],
            bytes[i + 2],
            bytes[i + 3],
            bytes[i + 4],
            bytes[i + 5],
            bytes[i + 6],
            bytes[i + 7],
        ]);
        let x1 = word ^ m1;
        let x2 = word ^ m2;
        let hit =
            (x1.wrapping_sub(LO_BITS) & !x1 & HI_BITS) | (x2.wrapping_sub(LO_BITS) & !x2 & HI_BITS);
        if hit != 0 {
            #[cfg(target_endian = "little")]
            let lane = (hit.trailing_zeros() >> 3) as usize;
            #[cfg(target_endian = "big")]
            let lane = (hit.leading_zeros() >> 3) as usize;
            return i + lane;
        }
        i += 8;
    }

    while i < n {
        let b = bytes[i];
        if b == n1 || b == n2 {
            return i;
        }
        i += 1;
    }

    n
}

/// Read a finite decimal value and the remaining unit text. The suffix may be
/// empty and has not yet been checked against the unit catalog.
///
/// # Errors
///
/// Returns [`ParseQuantityError::Invalid`] if `text` lacks a valid numeric prefix,
/// fails to parse as `f64`, or overflows or underflows the finite `f64` range.
#[cfg(feature = "alloc")]
pub fn split_quantity(text: &str) -> Result<(f64, &str), ParseQuantityError> {
    let (token, units) = split_quantity_tokens(text)?;

    let number: f64 = if token.is_ascii() {
        fast_parse_f64(token)
    } else {
        token.replace('−', "-").parse()
    }
    .map_err(|_| ParseQuantityError::new("invalid numeric quantity"))?;

    if !number.is_finite() {
        return Err(ParseQuantityError::new(
            "quantity is outside the representable range",
        ));
    }
    if number == 0.0 {
        let tb = token.as_bytes();
        let mantissa_end = swar_find_byte2(tb, 0, b'e', b'E');
        if tb[..mantissa_end].iter().any(|&b| matches!(b, b'1'..=b'9')) {
            return Err(ParseQuantityError::new(
                "quantity is outside the representable range",
            ));
        }
    }

    Ok((number, units))
}

// Some compound expressions have catalog entries for their precise scale.
// Their spelling (e.g. A/m or m^2/s) still denotes a dimension.
#[cfg(feature = "alloc")]
pub(crate) fn nominal_kind(name: &str, kind: core::any::TypeId) -> Option<core::any::TypeId> {
    (!name.contains([
        '*', '/', '^', '·', '⋅', '⁰', '¹', '²', '³', '⁴', '⁵', '⁶', '⁷', '⁸', '⁹', '⁻', '⁺',
    ]))
    .then_some(kind)
}

#[cfg(feature = "alloc")]
pub(crate) fn named_unit(name: &str) -> Option<ParsedUnit> {
    if let Some(unit) = crate::si::resolve(name) {
        if unit.offset.is_some_and(|offset| offset != 0.0) {
            return None;
        }

        // In a linear expression K denotes an interval. Runtime point
        // headers are resolved separately before entering this parser.
        let kind = if unit.offset.is_some() {
            core::any::TypeId::of::<crate::f64::TemperatureDifference>()
        } else {
            unit.kind
        };
        return Some(ParsedUnit {
            kind: nominal_kind(name, kind),
            scale: unit.scale,
            inv_scale: unit.inv_scale,
            dimension: unit.dimension,
            #[cfg(feature = "exact")]
            exact: unit.exact,
        });
    }
    None
}

#[cfg(feature = "alloc")]
pub(crate) fn reserved_unit_name(name: &str) -> bool {
    // Include affine point units, even though the linear parser rejects them.
    (name.is_ascii() && crate::si::reserved_symbol(name)) || crate::si::resolve(name).is_some()
}
