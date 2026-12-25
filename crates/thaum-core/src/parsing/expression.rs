use crate::{ParseQuantityError, dimension::Dimension};
use alloc::format;
use broomstick_core::Elementary;

/// A resolved linear unit expression with its SI scale and physical dimension.
#[derive(Clone, Copy, Debug)]
pub struct ParsedUnit {
    pub(crate) kind: Option<core::any::TypeId>,
    /// Multiplicative factor converting a reading in this unit to coherent SI.
    pub scale: f64,
    /// Optional exact decimal divisor for sub-unit power-of-ten scales.
    pub inv_scale: Option<f64>,
    /// Physical dimension of the parsed unit expression.
    pub dimension: Dimension,
    #[cfg(feature = "exact")]
    pub(crate) exact: Option<crate::exact::Scale>,
}

impl ParsedUnit {
    /// The linear conversion for this parsed unit, suitable for reuse across a slice.
    pub fn conversion(self) -> crate::conversion::LinearScale {
        crate::conversion::LinearScale::from_factors((self.scale, self.inv_scale))
    }

    /// Convert a numeric reading in this unit into its coherent SI value.
    pub fn to_si(self, value: f64) -> f64 {
        self.conversion().apply(value)
    }

    fn combine(self, other: Self, divide: bool) -> Result<Self, ParseQuantityError> {
        let (scale, inv_scale) = crate::unit::combine_scales(
            (self.scale, self.inv_scale),
            (other.scale, other.inv_scale),
            divide,
        );
        // Pure numeric factors do not erase the named operand's kind.
        let kind = if other.dimension == Dimension::DIMENSIONLESS && other.kind.is_none() {
            self.kind
        } else if !divide && self.dimension == Dimension::DIMENSIONLESS && self.kind.is_none() {
            other.kind
        } else {
            None
        };
        Ok(Self {
            kind,
            #[cfg(feature = "exact")]
            exact: self
                .exact
                .zip(other.exact)
                .and_then(|(a, b)| a.combine(b, divide)),
            scale,
            inv_scale,
            dimension: self
                .dimension
                .combine(other.dimension, if divide { -1 } else { 1 })?,
        })
    }

    fn power(self, exponent: i16) -> Result<Self, ParseQuantityError> {
        let (scale, inv_scale) = if exponent == 0 {
            (1.0, None)
        } else if exponent > 0 {
            if let Some(inv) = self.inv_scale {
                let p = Elementary::powi(inv, i32::from(exponent));
                if p <= 1e22 && crate::unit::is_exact_pow10_f64(p) {
                    (1.0 / p, Some(p))
                } else {
                    (Elementary::powi(self.scale, i32::from(exponent)), None)
                }
            } else {
                (Elementary::powi(self.scale, i32::from(exponent)), None)
            }
        } else if let Some(inv) = self.inv_scale {
            (Elementary::powi(inv, -i32::from(exponent)), None)
        } else if crate::unit::is_exact_pow10_f64(self.scale) {
            let p = Elementary::powi(self.scale, -i32::from(exponent));
            if p <= 1e22 && crate::unit::is_exact_pow10_f64(p) {
                (1.0 / p, Some(p))
            } else {
                (Elementary::powi(self.scale, i32::from(exponent)), None)
            }
        } else {
            (Elementary::powi(self.scale, i32::from(exponent)), None)
        };
        Ok(Self {
            kind: if exponent == 1 { self.kind } else { None },
            #[cfg(feature = "exact")]
            exact: self.exact.and_then(|s| s.power(exponent)),
            scale,
            inv_scale,
            dimension: self.dimension.power(exponent)?,
        })
    }
}

pub(crate) fn parse(
    text: &str,
    resolve: &dyn Fn(&str) -> Option<ParsedUnit>,
) -> Result<ParsedUnit, ParseQuantityError> {
    let text = text.trim();

    // A catalog entry can contain a numeric scale in its spelling (L/100km).
    // Resolve the complete symbol before treating it as a product or quotient.
    if text.contains('/')
        && let Some(unit) = resolve(text)
    {
        return Ok(unit);
    }

    let mut parser = UnitParser {
        text,
        position: 0,
        depth: 0,
        resolve,
    };

    let unit = parser.expression()?;
    parser.skip_space();

    if parser.position != text.len() {
        return Err(parser.expected("an operator or the end of the unit expression"));
    }

    Ok(unit)
}

fn superscript_digit(c: char) -> Option<i32> {
    match c {
        '⁰' => Some(0),
        '¹' => Some(1),
        '²' => Some(2),
        '³' => Some(3),
        '⁴' => Some(4),
        '⁵' => Some(5),
        '⁶' => Some(6),
        '⁷' => Some(7),
        '⁸' => Some(8),
        '⁹' => Some(9),
        _ => None,
    }
}

fn is_superscript_start(c: char) -> bool {
    matches!(c, '⁺' | '⁻') || superscript_digit(c).is_some()
}

struct UnitParser<'a> {
    text: &'a str,
    position: usize,
    depth: usize,
    resolve: &'a dyn Fn(&str) -> Option<ParsedUnit>,
}

impl UnitParser<'_> {
    fn peek(&self) -> Option<char> {
        self.text[self.position..].chars().next()
    }

    fn skip_space(&mut self) -> bool {
        let start = self.position;
        while let Some(c) = self.peek().filter(|c| c.is_whitespace()) {
            self.position += c.len_utf8();
        }
        start != self.position
    }

    fn expected(&self, expected: &str) -> ParseQuantityError {
        ParseQuantityError::new(format!(
            "expected {expected} at byte {} in unit expression '{}'",
            self.position, self.text
        ))
    }

    fn expression(&mut self) -> Result<ParsedUnit, ParseQuantityError> {
        self.skip_space();

        let mut result = if self.peek() == Some('/') {
            ParsedUnit {
                kind: None,
                scale: 1.0,
                inv_scale: None,
                dimension: Dimension::DIMENSIONLESS,
                #[cfg(feature = "exact")]
                exact: Some(crate::exact::Scale::exact(1, 1, 0, 0)),
            }
        } else {
            self.factor()?
        };

        loop {
            let spaced = self.skip_space();
            let divide = match self.peek() {
                Some('/') => {
                    self.position += 1;
                    true
                }
                Some(c @ ('*' | '·' | '⋅')) => {
                    self.position += c.len_utf8();
                    false
                }
                Some(c)
                    if spaced
                        && (c.is_alphabetic()
                            || matches!(c, '(' | '°' | '℃' | '℉' | '∆' | '1')) =>
                {
                    false
                }
                _ => break,
            };

            result = result.combine(self.factor()?, divide)?;
        }

        Ok(result)
    }

    fn parse_caret_exponent(&mut self) -> Result<i16, ParseQuantityError> {
        let negative = match self.peek() {
            Some('+') => {
                self.position += 1;
                false
            }
            Some(c @ ('-' | '−')) => {
                self.position += c.len_utf8();
                true
            }
            _ => false,
        };

        let digits_start = self.position;
        let mut magnitude: i32 = 0;
        let mut overflowed = false;

        while let Some(c) = self.peek().filter(char::is_ascii_digit) {
            self.position += 1;
            let digit = i32::from(c as u8 - b'0');

            match magnitude
                .checked_mul(10)
                .and_then(|value| value.checked_add(digit))
            {
                Some(next) => magnitude = next,
                None => overflowed = true,
            }
        }

        if self.position == digits_start {
            return Err(self.expected("an integer unit exponent"));
        }

        if overflowed {
            return Err(ParseQuantityError::new("unit exponent is too large"));
        }

        let signed = if negative { -magnitude } else { magnitude };

        i16::try_from(signed).map_err(|_| ParseQuantityError::new("unit exponent is too large"))
    }

    fn parse_superscript_exponent(&mut self) -> Result<i16, ParseQuantityError> {
        let negative = match self.peek() {
            Some('⁺') => {
                self.position += '⁺'.len_utf8();
                false
            }
            Some('⁻') => {
                self.position += '⁻'.len_utf8();
                true
            }
            _ => false,
        };

        let digits_start = self.position;
        let mut magnitude: i32 = 0;
        let mut overflowed = false;

        while let Some((c, digit)) = self.peek().and_then(|c| Some((c, superscript_digit(c)?))) {
            self.position += c.len_utf8();

            match magnitude
                .checked_mul(10)
                .and_then(|value| value.checked_add(digit))
            {
                Some(next) => magnitude = next,
                None => overflowed = true,
            }
        }

        if self.position == digits_start {
            return Err(self.expected("an integer unit exponent"));
        }

        if overflowed {
            return Err(ParseQuantityError::new("unit exponent is too large"));
        }

        let signed = if negative { -magnitude } else { magnitude };

        i16::try_from(signed).map_err(|_| ParseQuantityError::new("unit exponent is too large"))
    }

    fn factor(&mut self) -> Result<ParsedUnit, ParseQuantityError> {
        self.skip_space();
        let mut already_powered = false;
        let mut unit = if self.peek() == Some('1')
            && !self
                .text
                .as_bytes()
                .get(self.position + 1)
                .is_some_and(u8::is_ascii_alphanumeric)
        {
            self.position += 1;
            ParsedUnit {
                kind: None,
                scale: 1.0,
                inv_scale: None,
                dimension: Dimension::DIMENSIONLESS,
                #[cfg(feature = "exact")]
                exact: Some(crate::exact::Scale::exact(1, 1, 0, 0)),
            }
        } else if self.peek() == Some('(') {
            if self.depth >= 32 {
                return Err(ParseQuantityError::new(
                    "unit parentheses are nested too deeply",
                ));
            }
            self.depth += 1;
            self.position += 1;
            let unit = self.expression()?;
            self.depth -= 1;
            self.skip_space();

            if self.peek() != Some(')') {
                return Err(self.expected("')'"));
            }
            self.position += 1;
            unit
        } else {
            let start = self.position;
            while let Some(c) = self.peek().filter(|c| {
                c.is_alphabetic() || c.is_ascii_digit() || matches!(c, '_' | '°' | '℃' | '℉' | '∆')
            }) {
                self.position += c.len_utf8();
            }

            if start == self.position {
                return Err(self.expected("a unit name"));
            }

            let name = &self.text[start..self.position];

            let unknown = || {
                if crate::si::resolve(name).is_some_and(|unit| unit.offset.is_some()) {
                    ParseQuantityError::new(format!(
                        "'{name}' is a temperature point unit. Use delta_degC or K for a difference"
                    ))
                } else {
                    ParseQuantityError::new(format!(
                        "unknown unit '{name}' at byte {start} in '{text}'",
                        text = self.text
                    ))
                }
            };

            if let Some(unit) = (self.resolve)(name) {
                unit
            } else if let Some(base) = name.strip_suffix('2').or_else(|| name.strip_suffix('3')) {
                let unit = (self.resolve)(base).ok_or_else(unknown)?;
                already_powered = true;
                unit.power(if name.ends_with('2') { 2 } else { 3 })?
            } else {
                return Err(unknown());
            }
        };

        // Preserve whitespace for expression() to recognize implicit products.
        let after_unit = self.position;
        let had_space = self.skip_space();

        if !already_powered && self.peek() == Some('^') {
            self.position += 1;
            self.skip_space();
            let exponent = self.parse_caret_exponent()?;
            unit = unit.power(exponent)?;
        } else if !already_powered && !had_space && self.peek().is_some_and(is_superscript_start) {
            let exponent = self.parse_superscript_exponent()?;
            unit = unit.power(exponent)?;
        } else {
            self.position = after_unit;
        }

        Ok(unit)
    }
}
