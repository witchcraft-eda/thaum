use alloc::borrow::ToOwned;
use alloc::format;

use crate::conversion::LinearScale;
use crate::dimension::Dimension;
use crate::{DynQuantity, ParseQuantityError, PrefixedUnit, QuantityKind, RealScalar, Temperature};

use super::atoms::{UCUM_ATOM_BYTE_LUT, pow10_scale, resolve_atom_token};
use super::term::{ParsedUcumUnit, SmallCanonicalBuf, UcumTerm};

struct UcumParser<'a> {
    text: &'a str,
    bytes: &'a [u8],
    position: usize,
    depth: usize,
}

impl<'a> UcumParser<'a> {
    const MAX_DEPTH: usize = 32;

    #[inline]
    fn new(text: &'a str) -> Self {
        Self {
            text,
            bytes: text.as_bytes(),
            position: 0,
            depth: 0,
        }
    }

    #[inline(always)]
    fn peek_byte(&self) -> Option<u8> {
        self.bytes.get(self.position).copied()
    }

    #[inline]
    fn remaining(&self) -> &'a str {
        &self.text[self.position..]
    }

    fn expected(&self, what: &str) -> ParseQuantityError {
        ParseQuantityError::new(format!(
            "expected {what} at byte {} in UCUM expression '{}'",
            self.position, self.text
        ))
    }

    fn parse_annotation(&mut self) -> Result<(), ParseQuantityError> {
        if self.peek_byte() != Some(b'{') {
            return Err(self.expected("'{'"));
        }

        self.position += 1;
        let content_start = self.position;
        let stop = crate::parsing::swar_find_byte2(self.bytes, self.position, b'{', b'}');
        self.position = stop;

        if self.position >= self.bytes.len() {
            return Err(ParseQuantityError::new(format!(
                "unclosed '{{' in UCUM annotation in '{}'",
                self.text
            )));
        }

        if self.bytes[self.position] == b'{' {
            return Err(ParseQuantityError::new(format!(
                "nested '{{' in UCUM annotation at byte {} in '{}'",
                self.position, self.text
            )));
        }

        if self.position == content_start {
            return Err(ParseQuantityError::new(format!(
                "empty UCUM annotation '{{}}' in '{}'",
                self.text
            )));
        }

        self.position += 1;
        Ok(())
    }

    fn parse_signed_int(&mut self) -> Result<i16, ParseQuantityError> {
        let negative = match self.peek_byte() {
            Some(b'+') => {
                self.position += 1;
                false
            }
            Some(b'-') => {
                self.position += 1;
                true
            }
            _ => false,
        };

        let digits_start = self.position;
        let mut magnitude: i32 = 0;
        let mut overflowed = false;

        while let Some(&b) = self.bytes.get(self.position) {
            let d = b.wrapping_sub(b'0');

            if d > 9 {
                break;
            }

            self.position += 1;

            match magnitude
                .checked_mul(10)
                .and_then(|value| value.checked_add(i32::from(d)))
            {
                Some(next) => magnitude = next,
                None => overflowed = true,
            }
        }

        if self.position == digits_start {
            return Err(self.expected("a signed integer UCUM exponent"));
        }

        if overflowed {
            return Err(ParseQuantityError::new("UCUM unit exponent is too large"));
        }

        let signed = if negative { -magnitude } else { magnitude };

        i16::try_from(signed)
            .map_err(|_| ParseQuantityError::new("UCUM unit exponent is too large"))
    }

    #[inline]
    fn maybe_parse_exponent(&mut self) -> Result<Option<i16>, ParseQuantityError> {
        match self.peek_byte() {
            Some(b'+' | b'-' | b'0'..=b'9') => self.parse_signed_int().map(Some),
            _ => Ok(None),
        }
    }

    #[inline]
    fn scan_atom(&mut self) -> Result<&'a str, ParseQuantityError> {
        let start = self.position;
        let bytes = self.bytes;

        while self.position < bytes.len() {
            let b = bytes[self.position];

            if b == b'[' {
                self.position += 1;
                let mut closed = false;

                while self.position < bytes.len() {
                    let ib = bytes[self.position];

                    if ib == b']' {
                        self.position += 1;
                        closed = true;
                        break;
                    }

                    if ib < 0x80 {
                        if matches!(ib, b'[' | b'{' | b'}') || ib.is_ascii_whitespace() {
                            return Err(ParseQuantityError::new(format!(
                                "invalid character '{}' inside bracketed UCUM code in '{}'",
                                ib as char, self.text
                            )));
                        }

                        self.position += 1;
                    } else {
                        let inner = self.text[self.position..].chars().next().unwrap();

                        if inner.is_whitespace() {
                            return Err(ParseQuantityError::new(format!(
                                "invalid character '{inner}' inside bracketed UCUM code in '{}'",
                                self.text
                            )));
                        }

                        self.position += inner.len_utf8();
                    }
                }

                if !closed {
                    return Err(ParseQuantityError::new(format!(
                        "unclosed '[' in UCUM expression '{}'",
                        self.text
                    )));
                }

                break;
            }

            if UCUM_ATOM_BYTE_LUT[b as usize] {
                self.position += 1;
            } else {
                break;
            }
        }

        if self.position == start {
            return Err(self.expected("a UCUM unit symbol"));
        }

        Ok(&self.text[start..self.position])
    }

    fn expression<const BUILD_CANONICAL: bool>(&mut self) -> Result<UcumTerm, ParseQuantityError> {
        let mut result = if self.peek_byte() == Some(b'/') {
            UcumTerm::unity::<BUILD_CANONICAL>(false)
        } else {
            self.component::<BUILD_CANONICAL>()?
        };

        loop {
            let divide = match self.peek_byte() {
                Some(b'/') => {
                    self.position += 1;
                    true
                }
                Some(b'.') => {
                    self.position += 1;
                    false
                }
                _ => break,
            };

            let rhs = self.component::<BUILD_CANONICAL>()?;
            result = result.combine::<BUILD_CANONICAL>(rhs, divide)?;
        }

        Ok(result)
    }

    fn component<const BUILD_CANONICAL: bool>(&mut self) -> Result<UcumTerm, ParseQuantityError> {
        match self.peek_byte() {
            // Standalone curly-brace annotation acts as dimensionless unity `1`.
            Some(b'{') => {
                self.parse_annotation()?;
                return Ok(UcumTerm::unity::<BUILD_CANONICAL>(true));
            }
            // Parenthesized sub-expression `(term)` with optional exponent and annotation.
            Some(b'(') => {
                if self.depth >= Self::MAX_DEPTH {
                    return Err(ParseQuantityError::new(
                        "UCUM parentheses are nested too deeply",
                    ));
                }

                self.depth += 1;
                self.position += 1;
                let mut inner = self.expression::<BUILD_CANONICAL>()?;
                self.depth -= 1;

                if self.peek_byte() != Some(b')') {
                    return Err(self.expected("')'"));
                }

                self.position += 1;

                if let Some(exp) = self.maybe_parse_exponent()? {
                    inner = inner.power::<BUILD_CANONICAL>(exp)?;
                }

                if self.peek_byte() == Some(b'{') {
                    self.parse_annotation()?;
                }

                return Ok(inner);
            }
            Some(b'1') => {
                // Special UCUM base-10 power atoms: `10*n` and `10^n`.
                let rem_b = &self.bytes[self.position..];

                if rem_b.len() >= 3 && rem_b[1] == b'0' && (rem_b[2] == b'*' || rem_b[2] == b'^') {
                    let op = &self.remaining()[..3];
                    self.position += 3;
                    let exp = self.parse_signed_int()?;
                    let (scale, inv_scale) = pow10_scale(exp);

                    if !scale.is_finite() || scale <= 0.0 {
                        return Err(ParseQuantityError::new(
                            "UCUM base-10 factor is outside the representable range",
                        ));
                    }

                    if self.peek_byte() == Some(b'{') {
                        self.parse_annotation()?;
                    }

                    return Ok(UcumTerm {
                        dimension: Dimension::DIMENSIONLESS,
                        scale,
                        inv_scale,
                        offset: None,
                        kind: None,
                        canonical_code: if BUILD_CANONICAL {
                            let mut buf = SmallCanonicalBuf::from_str_inline(op);
                            buf.push_i16(exp);
                            buf
                        } else {
                            SmallCanonicalBuf::empty()
                        },
                        is_annotation: false,
                        is_compound: false,
                    });
                }

                // Dimensionless unity `1` when not followed by digits/letters/brackets.
                let next = self.bytes.get(self.position + 1).copied();
                let standalone = !next.is_some_and(|b| {
                    b.is_ascii_alphanumeric() || matches!(b, b'[' | b'_' | b'+' | b'-')
                });

                if standalone {
                    self.position += 1;

                    if self.peek_byte() == Some(b'{') {
                        self.parse_annotation()?;
                    }

                    return Ok(UcumTerm::unity::<BUILD_CANONICAL>(false));
                }
            }
            _ => {}
        }

        // Standard atom (optionally prefixed), followed by optional signed exponent and annotation.
        let token = self.scan_atom()?;
        let mut term = resolve_atom_token::<BUILD_CANONICAL>(token)?;

        if let Some(exp) = self.maybe_parse_exponent()? {
            term = term.power::<BUILD_CANONICAL>(exp)?;
        }

        if self.peek_byte() == Some(b'{') {
            self.parse_annotation()?;
        }

        Ok(term)
    }
}

#[inline]
pub(crate) fn parse_ucum_unit_impl<const BUILD_CANONICAL: bool>(
    expr: &str,
) -> Result<ParsedUcumUnit, ParseQuantityError> {
    let trimmed = expr.trim();

    if trimmed.is_empty() {
        return Err(ParseQuantityError::new("expected a UCUM unit expression"));
    }

    let mut parser = UcumParser::new(trimmed);
    let term = parser.expression::<BUILD_CANONICAL>()?;

    if parser.position != trimmed.len() {
        return Err(parser.expected("'.', '/', or the end of the UCUM unit expression"));
    }

    Ok(term.into_parsed())
}

/// Parse a case-sensitive UCUM (`c/s`) unit expression into a [`ParsedUcumUnit`].
///
/// Supports UCUM `.` multiplication, `/` division (including leading `/`), parentheses,
/// attached signed integer exponents (`m2`, `s-2`, `cm-3`, `(m.s)-1`, `m+2`), curly-brace
/// annotations (`{count}/s`, `Ohm/{square}`, `{cells}/mL`), all 24 case-sensitive SI decimal
/// prefixes on metric atoms, binary prefixes (`Ki`, `Mi`, `Gi`, `Ti`) on information atoms,
/// offset temperature units (`Cel`, `[degF]`), CGS units, and bracketed customary codes.
///
/// # Errors
///
/// Returns [`ParseQuantityError`] if `expr` is empty, has unbalanced braces, brackets, or
/// parentheses, uses unknown or wrongly cased UCUM codes, attaches a prefix to a non-metric
/// atom, uses an offset temperature unit inside a compound expression, or overflows exponent
/// or scale bounds.
pub fn parse_ucum_unit(expr: &str) -> Result<ParsedUcumUnit, ParseQuantityError> {
    parse_ucum_unit_impl::<true>(expr)
}

/// Parse a numeric literal paired with a UCUM `c/s` unit expression into a typed linear
/// quantity `Q`, verifying both physical dimension and nominal quantity kind.
///
/// # Errors
///
/// Returns [`ParseQuantityError`] if `text` cannot be split into a finite number and UCUM unit,
/// the UCUM expression is invalid, the unit is an offset temperature (`Cel`, `[degF]`), the
/// dimension or nominal kind does not match `Q` (for example `Gy` vs `Sv` or `Hz` vs `Bq`),
/// or the converted SI value overflows or underflows to zero in `Q`.
pub fn parse_ucum_quantity<Q: PrefixedUnit>(text: &str) -> Result<Q, ParseQuantityError> {
    let (number, unit_text) = crate::parsing::split_quantity(text)?;

    if unit_text.is_empty() {
        return Err(ParseQuantityError::new(format!(
            "expected a UCUM unit for {} ({})",
            Q::LABEL,
            Q::WIRE_BASE_UNIT
        )));
    }

    let unit = parse_ucum_unit_impl::<false>(unit_text)?;

    if unit.offset().is_some_and(|o| o != 0.0) {
        return Err(ParseQuantityError::new(format!(
            "'{unit_text}' is an offset temperature point unit and cannot be parsed as linear {}",
            Q::LABEL
        )));
    }

    let expected = Dimension::from_exponents(Q::dimension_exponents());

    if !expected.accepts_input(unit.dimension()) {
        return Err(ParseQuantityError::DimensionMismatch {
            quantity: Q::LABEL,
            si_unit: Q::WIRE_BASE_UNIT,
            units: unit_text.to_owned(),
        });
    }

    let linear_kind = if unit.offset() == Some(0.0) {
        Some(QuantityKind::TemperatureDifference.type_id())
    } else {
        unit.kind().map(QuantityKind::type_id)
    };

    if expected == unit.dimension() && !crate::parsing::accepts_kind(Q::wire_kind(), linear_kind) {
        return Err(ParseQuantityError::KindMismatch {
            expected: Q::LABEL,
            unit: unit_text.to_owned(),
        });
    }

    let si = unit.to_si(number);

    if !unit.scale().is_finite()
        || unit.scale() <= 0.0
        || !si.is_finite()
        || (number != 0.0 && si == 0.0)
    {
        return Err(ParseQuantityError::new(
            "quantity is outside the representable range",
        ));
    }

    let out = Q::from_si_f64(si);
    let stored = out.to_si_f64();

    if !stored.is_finite() || (si != 0.0 && stored == 0.0) {
        return Err(ParseQuantityError::new(
            "quantity is outside the representable range",
        ));
    }

    Ok(out)
}

/// Parse a UCUM temperature point (`K`, prefixed kelvin such as `mK`, `Cel`, or `[degF]`)
/// into a typed [`Temperature<F>`].
///
/// # Errors
///
/// Returns [`ParseQuantityError`] if `text` lacks a finite numeric value or valid UCUM
/// temperature unit (`K`, `Cel`, `[degF]`), or if the kelvin result is outside the
/// representable range of `F`.
pub fn parse_ucum_temperature<F: RealScalar>(
    text: &str,
) -> Result<Temperature<F>, ParseQuantityError> {
    let (number, unit_text) = crate::parsing::split_quantity(text)?;

    if unit_text.is_empty() {
        return Err(ParseQuantityError::new(
            "expected a UCUM temperature unit (K, Cel, or [degF])",
        ));
    }

    let unit = parse_ucum_unit_impl::<false>(unit_text)?;

    if unit.dimension() != Dimension::TEMPERATURE || !unit.is_temperature_point() {
        return Err(ParseQuantityError::new(format!(
            "expected a UCUM temperature point unit (K, Cel, or [degF]), found '{unit_text}'"
        )));
    }

    let linear = LinearScale::from_factors((unit.scale(), unit.inv_scale()));
    let scaled = linear.apply(number);
    let si = scaled + unit.offset().unwrap_or(0.0);

    if !si.is_finite() || (number != 0.0 && scaled == 0.0) {
        return Err(ParseQuantityError::new(
            "quantity is outside the representable range",
        ));
    }

    let stored = F::from_f64(si);

    if !broomstick_core::Arithmetic::is_finite(stored) || (si != 0.0 && stored.to_f64() == 0.0) {
        return Err(ParseQuantityError::new(
            "quantity is outside the representable range",
        ));
    }

    Ok(Temperature::from_kelvin(stored))
}

/// Parse any UCUM linear or temperature-point quantity string into a [`DynQuantity`].
///
/// # Errors
///
/// Returns [`ParseQuantityError`] if `text` cannot be split into a finite number and valid
/// UCUM unit expression, or if the converted SI value is outside the representable `f64` range.
pub fn parse_ucum_dyn(text: &str) -> Result<DynQuantity, ParseQuantityError> {
    let (number, unit_text) = crate::parsing::split_quantity(text)?;

    if unit_text.is_empty() {
        return Err(ParseQuantityError::new("expected a UCUM unit"));
    }

    let unit = parse_ucum_unit_impl::<false>(unit_text)?;
    let linear = LinearScale::from_factors((unit.scale(), unit.inv_scale()));
    let scaled = linear.apply(number);

    let si = match unit.offset() {
        Some(offset) if offset != 0.0 => scaled + offset,
        _ => scaled,
    };

    if !unit.scale().is_finite()
        || unit.scale() <= 0.0
        || !si.is_finite()
        || (number != 0.0 && scaled == 0.0)
    {
        return Err(ParseQuantityError::new(
            "quantity is outside the representable range",
        ));
    }

    if let Some(kind) = unit.kind() {
        Ok(DynQuantity::from_kind(si, kind))
    } else {
        Ok(DynQuantity::from_si(si, unit.dimension()))
    }
}
