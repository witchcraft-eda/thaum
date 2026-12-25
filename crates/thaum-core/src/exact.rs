//! Exact unit definitions for computations that must defer rounding.
//! Enable the `exact` feature to retain this metadata in unit constants.
#[cfg(feature = "alloc")]
use crate::{Catalog, ParseQuantityError, parsing::Dimension};

/// Compact metadata retained in Copy unit constants. Exact scales are rational
/// × 10^decimal × π^pi. Overflow of metadata composition becomes unsupported,
/// never an implicit approximate conversion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scale {
    n: u128,
    d: u128,
    decimal: i16,
    pi: i16,
}
impl Scale {
    pub(crate) const fn exact(n: u128, d: u128, decimal: i16, pi: i16) -> Self {
        Self { n, d, decimal, pi }
    }
    #[cfg(feature = "alloc")]
    pub(crate) fn shifted(self, exponent: i16) -> Option<Self> {
        Some(Self {
            decimal: self.decimal.checked_add(exponent)?,
            ..self
        })
    }
    pub(crate) fn combine(self, rhs: Self, divide: bool) -> Option<Self> {
        let (rn, rd) = if divide {
            (rhs.d, rhs.n)
        } else {
            (rhs.n, rhs.d)
        };
        let gcd = |mut a: u128, mut b: u128| {
            while b != 0 {
                (a, b) = (b, a % b);
            }
            a
        };
        let a = gcd(self.n, rd);
        let b = gcd(rn, self.d);
        Some(Self {
            n: (self.n / a).checked_mul(rn / b)?,
            d: (self.d / b).checked_mul(rd / a)?,
            decimal: if divide {
                self.decimal.checked_sub(rhs.decimal)?
            } else {
                self.decimal.checked_add(rhs.decimal)?
            },
            pi: if divide {
                self.pi.checked_sub(rhs.pi)?
            } else {
                self.pi.checked_add(rhs.pi)?
            },
        })
    }
    #[cfg(feature = "alloc")]
    pub(crate) fn power(self, exponent: i16) -> Option<Self> {
        if exponent.unsigned_abs() > 128 {
            return None;
        }
        let (n, d) = if exponent < 0 {
            (self.d, self.n)
        } else {
            (self.n, self.d)
        };
        Some(Self {
            n: n.checked_pow(exponent.unsigned_abs().into())?,
            d: d.checked_pow(exponent.unsigned_abs().into())?,
            decimal: self.decimal.checked_mul(exponent)?,
            pi: self.pi.checked_mul(exponent)?,
        })
    }
    #[cfg(feature = "alloc")]
    pub(crate) fn is_coherent(self) -> bool {
        if self.pi != 0 || self.n == 0 || self.d == 0 {
            return false;
        }
        let (mut n, mut d, mut decimal) = (self.n, self.d, self.decimal);
        while decimal > 0 && d.is_multiple_of(10) {
            d /= 10;
            decimal -= 1;
        }
        while decimal < 0 && n.is_multiple_of(10) {
            n /= 10;
            decimal += 1;
        }
        decimal == 0 && n == d
    }
    /// The numerator, denominator and powers of ten and pi in the definition.
    pub const fn parts(self) -> (u128, u128, i16, i16) {
        (self.n, self.d, self.decimal, self.pi)
    }
}

impl<Q, S: crate::UnitSpec> crate::Unit<Q, S> {
    /// Exact conversion to base units if supplied by the catalog.
    pub fn exact_scale(&self) -> Option<Scale> {
        self.spec.certified()
    }
}

impl<Q, S> crate::TemperatureUnit<Q, S> {
    /// Exact scale and offset for conversion to kelvin.
    pub fn exact_definition(&self) -> Option<(Scale, Scale)> {
        self.certified
    }
}

#[cfg(feature = "alloc")]
fn parse(
    text: &str,
    catalog: Option<&Catalog>,
) -> Result<crate::parsing::ParsedUnit, ParseQuantityError> {
    crate::parsing::expression::parse(text, &|name| match catalog {
        Some(c) => c.resolve(name),
        None => crate::parsing::named_unit(name),
    })
}

/// Resolve a scale with the same dimension and named-kind checks as `Q`'s parser.
/// A valid unit with no certified scale returns `Ok(None)`.
///
/// # Errors
/// Returns [`ParseQuantityError`] if `text` is not a valid unit expression or its dimension or
/// nominal kind does not match `Q`.
#[cfg(feature = "alloc")]
pub fn resolve_for<Q: crate::PrefixedUnit>(
    text: &str,
    catalog: Option<&Catalog>,
) -> Result<Option<Scale>, ParseQuantityError> {
    let unit = parse(text, catalog)?;
    unit.check_quantity::<Q>(text)?;
    Ok(unit.exact)
}

/// Resolve a linear unit expression, preserving the distinction between an
/// approximate scale and an invalid expression.
///
/// # Errors
/// Returns [`ParseQuantityError`] if `text` cannot be parsed as a linear unit expression.
#[cfg(feature = "alloc")]
pub fn resolve(
    text: &str,
    catalog: Option<&Catalog>,
) -> Result<(Dimension, Option<Scale>), ParseQuantityError> {
    let unit = parse(text, catalog)?;
    Ok((unit.dimension, unit.exact))
}

/// Resolve the exact scale and offset of a temperature point.
///
/// # Errors
/// Returns [`ParseQuantityError`] if `text` is not a recognized temperature point unit.
#[cfg(feature = "alloc")]
pub fn temperature(text: &str) -> Result<Option<(Scale, Scale)>, ParseQuantityError> {
    let (unit, _) = crate::parsing::temperature_unit(text)?;
    Ok(unit.exact.zip(unit.exact_offset))
}
