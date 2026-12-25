use super::{
    Enclosure, EnclosureError, EnclosureValue,
    conversion::{Bounds, Decimal, Exact},
    scale::Scale,
};
use core::cmp::Ordering;
use thaum::Catalog;

/// Verdict for a nonempty enclosure against inclusive decimal limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[must_use]
pub enum BoundsCheck {
    /// Every possible value lies within the limits.
    Within,
    /// Every possible value lies strictly below or strictly above the limits.
    Outside,
    /// The enclosure straddles a limit or rounding prevents a definitive answer.
    Inconclusive,
}

#[derive(Clone, Copy)]
struct Definition {
    scale: Scale,
    offset: Scale,
    coefficient: Bounds,
    offset_bounds: Bounds,
}
impl Definition {
    fn resolve<Q: EnclosureValue>(
        text: &str,
        catalog: Option<&Catalog>,
    ) -> Result<Self, EnclosureError> {
        let (scale, offset) = if Q::IS_POINT {
            let (scale, offset) =
                thaum::exact::temperature(text)?.ok_or(EnclosureError::UnsupportedConversion)?;
            (Scale::from(scale), Scale::from(offset))
        } else {
            let scale = Q::linear_scale(text, catalog)?;
            (
                Scale::from(scale.ok_or(EnclosureError::UnsupportedConversion)?),
                Scale::ZERO,
            )
        };
        let coefficient = scale.coefficient_bounds()?;
        if !coefficient.positive() {
            return Err(EnclosureError::InvalidScale);
        }
        Ok(Self {
            scale,
            offset,
            coefficient,
            offset_bounds: offset.bounds()?,
        })
    }
    fn exact(self, value: Decimal<'_>) -> Option<Exact> {
        let scaled = self.scale.exact_reading(value)?;
        if self.offset_bounds == Bounds::ZERO {
            Some(scaled)
        } else {
            scaled.add(self.offset.exact_value()?)
        }
    }
}

#[derive(Clone, Copy)]
struct Endpoint<'a> {
    value: Decimal<'a>,
    unit: Definition,
    bounds: Bounds,
}
impl<'a> Endpoint<'a> {
    fn new(value: Decimal<'a>, unit: Definition) -> Result<Self, EnclosureError> {
        // Quantize only after the complete conversion. Normalizing 11 m to
        // 1.1 × 10 first would widen an exactly representable decimal limit.
        let bounds = if let Some(exact) = unit.exact(value) {
            exact.bounds()
        } else {
            // Cancel input/unit powers even when the ratio exceeds u128 or
            // the unit depends on π.
            let mut scaled = value;
            scaled.exponent += unit.scale.decimal_power();
            scaled.bounds()? * unit.coefficient + unit.offset_bounds
        };
        Ok(Self {
            value,
            unit,
            bounds,
        })
    }

    fn compare(&self, other: &Self) -> Result<Ordering, EnclosureError> {
        if self.unit.scale.same_ratio(other.unit.scale) && self.unit.offset == other.unit.offset {
            // Preserve every digit for shared exact coefficients and origins.
            // Rounded bounds must never hide reversed near-equal inputs.
            let mut a = self.value;
            let mut b = other.value;
            a.exponent += self.unit.scale.decimal_power();
            b.exponent += other.unit.scale.decimal_power();
            return Ok(a.cmp(b));
        }
        if self.bounds.hi < other.bounds.lo {
            return Ok(Ordering::Less);
        }
        if self.bounds.lo > other.bounds.hi {
            return Ok(Ordering::Greater);
        }
        if self.bounds.hi == other.bounds.lo {
            return Ok(if self.bounds.lo == other.bounds.hi {
                Ordering::Equal
            } else {
                Ordering::Less
            });
        }
        // Existing checked Ratio<u128> arithmetic resolves common mixed-unit
        // rational/affine comparisons without allocating or using big integers.
        match (self.unit.exact(self.value), other.unit.exact(other.value)) {
            (Some(a), Some(b)) => Ok(a.cmp(b)),
            _ => Err(EnclosureError::AmbiguousBounds),
        }
    }
}

fn unit_text<Q: EnclosureValue>(text: &str) -> &str {
    if text.is_empty() && Q::SI_UNIT == "1" {
        "1"
    } else {
        text
    }
}

impl<Q: EnclosureValue> Enclosure<Q> {
    /// Enclose decimal input and certified unit conversion using checked
    /// rational arithmetic with a directed fallback. Compound syntax and
    /// nominal-kind checks match ordinary parsing. Decimal tokens and exponent
    /// magnitudes are limited to 4096 and unit powers to 128. Mixed rational
    /// and affine ordering uses checked u128 arithmetic. Overlapping bounds
    /// whose exact order cannot be established return `AmbiguousBounds`.
    ///
    /// For compliance with decimal limits, use [`Self::check_bounds`]. Parsing
    /// the limits here can widen the permitted range through outward rounding.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::InvalidDecimal`] for malformed or oversized decimal literals,
    /// [`EnclosureError::Parse`] for invalid or incompatible units,
    /// [`EnclosureError::UnsupportedConversion`] or [`EnclosureError::InvalidScale`] if a unit
    /// lacks a supported certified definition, [`EnclosureError::AmbiguousBounds`] if
    /// mixed-unit bounds overlap without an exact comparison, or
    /// [`EnclosureError::ReversedBounds`] if `lower > upper`.
    pub fn parse_bounds(lower: &str, upper: &str) -> Result<Self, EnclosureError> {
        Self::parse_with(lower, upper, None)
    }
    /// Like [`Self::parse_bounds`], resolving units with a custom catalog.
    ///
    /// # Errors
    ///
    /// Returns the same [`EnclosureError`] variants as [`Self::parse_bounds`].
    pub fn parse_bounds_with_catalog(
        lower: &str,
        upper: &str,
        catalog: &Catalog,
    ) -> Result<Self, EnclosureError> {
        Self::parse_with(lower, upper, Some(catalog))
    }
    fn parse_with(
        lower: &str,
        upper: &str,
        catalog: Option<&Catalog>,
    ) -> Result<Self, EnclosureError> {
        let (a, b) = Self::parse_limits(lower, upper, catalog)?;
        Ok(Self::raw(Some((a.rounded().0, b.rounded().1))))
    }

    /// Check all possible values against exact, inclusive decimal limits.
    ///
    /// Only [`BoundsCheck::Within`] certifies compliance. This requires the
    /// enclosure to fit even after rounding the limits inward. A result of
    /// [`BoundsCheck::Outside`] requires disjointness after rounding outward.
    /// Limits follow the same syntax and ordering rules as [`Self::parse_bounds`].
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::Empty`] if `self` is empty, or any parsing, conversion, or
    /// bound-ordering [`EnclosureError`] from [`Self::parse_bounds`].
    pub fn check_bounds(self, lower: &str, upper: &str) -> Result<BoundsCheck, EnclosureError> {
        self.check_with(lower, upper, None)
    }

    /// Like [`Self::check_bounds`], resolving units with a custom catalog.
    ///
    /// # Errors
    ///
    /// Returns the same [`EnclosureError`] variants as [`Self::check_bounds`].
    pub fn check_bounds_with_catalog(
        self,
        lower: &str,
        upper: &str,
        catalog: &Catalog,
    ) -> Result<BoundsCheck, EnclosureError> {
        self.check_with(lower, upper, Some(catalog))
    }

    fn check_with(
        self,
        lower: &str,
        upper: &str,
        catalog: Option<&Catalog>,
    ) -> Result<BoundsCheck, EnclosureError> {
        let (lo, hi) = self.inner.endpoints().ok_or(EnclosureError::Empty)?;
        let (a, b) = Self::parse_limits(lower, upper, catalog)?;
        let (lower_down, lower_up) = a.rounded();
        let (upper_down, upper_up) = b.rounded();
        if lo >= lower_up && hi <= upper_down {
            Ok(BoundsCheck::Within)
        } else if hi < lower_down || lo > upper_up {
            Ok(BoundsCheck::Outside)
        } else {
            Ok(BoundsCheck::Inconclusive)
        }
    }

    fn parse_limits(
        lower: &str,
        upper: &str,
        catalog: Option<&Catalog>,
    ) -> Result<(Bounds, Bounds), EnclosureError> {
        broomstick_interval::with_nearest(lower, upper, |lower, upper| {
            let (lower_number, lower_unit) = thaum::parsing::split_quantity_tokens(lower)
                .map_err(|_| EnclosureError::InvalidDecimal)?;
            let (upper_number, upper_unit) = thaum::parsing::split_quantity_tokens(upper)
                .map_err(|_| EnclosureError::InvalidDecimal)?;
            let a = Decimal::new(lower_number)?;
            let b = Decimal::new(upper_number)?;
            let lower_unit = unit_text::<Q>(lower_unit);
            let upper_unit = unit_text::<Q>(upper_unit);
            let a_unit = Definition::resolve::<Q>(lower_unit, catalog)?;
            let b_unit = if lower_unit == upper_unit {
                a_unit
            } else {
                Definition::resolve::<Q>(upper_unit, catalog)?
            };
            let a = Endpoint::new(a, a_unit)?;
            let b = if lower_number == upper_number && lower_unit == upper_unit {
                a
            } else {
                Endpoint::new(b, b_unit)?
            };
            if a.compare(&b)?.is_gt() {
                return Err(EnclosureError::ReversedBounds);
            }
            Ok((a.bounds, b.bounds))
        })
    }
}
