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
        token.parse()
    } else {
        token.replace('−', "-").parse()
    }
    .map_err(|_| ParseQuantityError::new("invalid numeric quantity"))?;

    let mantissa = token.split(['e', 'E']).next().unwrap();
    if !number.is_finite() || (number == 0.0 && mantissa.bytes().any(|b| matches!(b, b'1'..=b'9')))
    {
        return Err(ParseQuantityError::new(
            "quantity is outside the representable range",
        ));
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
