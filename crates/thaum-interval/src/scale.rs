use super::conversion::{Bounds, Decimal, Exact};
use super::{Enclosure, EnclosureError, EnclosureValue};
use super::{EnclosureScalar, Endpoint};
use core::marker::PhantomData;

// Keep the arithmetic on exact catalog parameters independent of the
// representation of unit constants in the base crate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Scale {
    n: u128,
    d: u128,
    decimal: i16,
    pi: i16,
}
impl From<thaum::exact::Scale> for Scale {
    fn from(scale: thaum::exact::Scale) -> Self {
        let (n, d, decimal, pi) = scale.parts();
        Self { n, d, decimal, pi }
    }
}
impl Scale {
    pub(super) const ZERO: Self = Self {
        n: 0,
        d: 1,
        decimal: 0,
        pi: 0,
    };
    pub(super) fn bounds(self) -> Result<Bounds, EnclosureError> {
        Ok(self.coefficient_bounds()? * Bounds::decimal_power(i32::from(self.decimal)))
    }
    pub(super) fn coefficient_bounds(self) -> Result<Bounds, EnclosureError> {
        if self.d == 0 || self.decimal.unsigned_abs() > 4096 || self.pi.unsigned_abs() > 128 {
            return Err(EnclosureError::UnsupportedConversion);
        }
        let factor = Bounds::ratio(self.n, self.d);
        Ok(if self.pi == 0 {
            factor
        } else {
            factor * Bounds::pi().pow(i32::from(self.pi))
        })
    }
    pub(super) fn decimal_power(self) -> i32 {
        i32::from(self.decimal)
    }
    pub(super) fn same_ratio(self, other: Self) -> bool {
        self.n == other.n && self.d == other.d && self.pi == other.pi
    }
    pub(super) fn exact_reading(self, value: Decimal<'_>) -> Option<Exact> {
        if self.pi != 0 {
            return None;
        }
        value.exact(self.n, self.d, i32::from(self.decimal))
    }
    pub(super) fn exact_value(self) -> Option<Exact> {
        if self.pi != 0 {
            return None;
        }
        Exact::new(self.n, self.d, i32::from(self.decimal))
    }
}

/// A certified conversion definition. Exact ratios and supplied enclosing scales
/// have distinct constructors; an approximate ordinary unit is never promoted to
/// an exact definition. Definitions can be used with `from_readings`/`in_unit`.
#[derive(Clone, Copy, Debug)]
pub struct CertifiedUnit<Q> {
    pub(super) scale: Bounds,
    pub(super) offset: Bounds,
    marker: PhantomData<fn() -> Q>,
}

/// Typed unit conversion into a certified definition, or an explicit unsupported
/// error. Implemented for built-in units, temperature units and CertifiedUnit.
pub trait EnclosureUnit<Q: EnclosureValue> {
    /// Resolve this unit into a [`CertifiedUnit`] for `Q`.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::UnsupportedConversion`] if this unit does not have a
    /// supported certified definition for `Q`.
    fn certified(&self) -> Result<CertifiedUnit<Q>, EnclosureError>;
}
impl<Q: EnclosureValue> EnclosureUnit<Q> for CertifiedUnit<Q> {
    fn certified(&self) -> Result<CertifiedUnit<Q>, EnclosureError> {
        Ok(*self)
    }
}
impl<Q: EnclosureValue, U: EnclosureUnit<Q> + ?Sized> EnclosureUnit<Q> for &U {
    fn certified(&self) -> Result<CertifiedUnit<Q>, EnclosureError> {
        U::certified(self)
    }
}
impl<Q: EnclosureValue, S: thaum::UnitSpec> EnclosureUnit<Q> for thaum::Unit<Q, S> {
    fn certified(&self) -> Result<CertifiedUnit<Q>, EnclosureError> {
        if Q::IS_POINT {
            return Err(EnclosureError::UnsupportedConversion);
        }
        Ok(CertifiedUnit {
            scale: self
                .exact_scale()
                .map(Scale::from)
                .ok_or(EnclosureError::UnsupportedConversion)?
                .bounds()?,
            offset: Bounds::ZERO,
            marker: PhantomData,
        })
    }
}
impl<Q: EnclosureValue, S> EnclosureUnit<Q> for thaum::TemperatureUnit<Q, S> {
    fn certified(&self) -> Result<CertifiedUnit<Q>, EnclosureError> {
        if !Q::IS_POINT {
            return Err(EnclosureError::UnsupportedConversion);
        }
        let (scale, offset) = self
            .exact_definition()
            .ok_or(EnclosureError::UnsupportedConversion)?;
        Ok(CertifiedUnit {
            scale: Scale::from(scale).bounds()?,
            offset: Scale::from(offset).bounds()?,
            marker: PhantomData,
        })
    }
}
impl<Q: EnclosureValue> CertifiedUnit<Q> {
    /// An exact positive rational multiple of a certified reference unit.
    /// For temperature points the reference origin is preserved.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::InvalidScale`] if `numerator` or `denominator` is zero, or
    /// [`EnclosureError::UnsupportedConversion`] if `reference` is unsupported or the composed
    /// scale exceeds certified precision limits.
    pub fn exact_ratio(
        numerator: u128,
        denominator: u128,
        reference: impl EnclosureUnit<Q>,
    ) -> Result<Self, EnclosureError> {
        if numerator == 0 || denominator == 0 {
            return Err(EnclosureError::InvalidScale);
        }
        let mut unit = reference.certified()?;
        let factor = Bounds::ratio(numerator, denominator);
        unit.scale = unit.scale * factor;
        if !unit.scale.supported_scale() {
            return Err(EnclosureError::UnsupportedConversion);
        }
        Ok(unit)
    }
    /// A user-certified positive finite scale interval, expressed relative to a
    /// certified reference. The user supplies the modeling guarantee on the scale.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::InvalidScale`] if `lower` or `upper` is not finite,
    /// `lower <= 0.0`, or `lower > upper`; or [`EnclosureError::UnsupportedConversion`] if
    /// `reference` is unsupported or the composed scale exceeds certified precision limits.
    pub fn enclosing_scale(
        lower: f64,
        upper: f64,
        reference: impl EnclosureUnit<Q>,
    ) -> Result<Self, EnclosureError> {
        let lower = Endpoint::<f64>::from_float(lower);
        let upper = Endpoint::<f64>::from_float(upper);
        if !lower.is_finite() || !upper.is_finite() || lower <= Endpoint::ZERO || lower > upper {
            return Err(EnclosureError::InvalidScale);
        }
        let mut unit = reference.certified()?;
        unit.scale = unit.scale * Bounds::native(lower, upper);
        if !unit.scale.supported_scale() {
            return Err(EnclosureError::UnsupportedConversion);
        }
        Ok(unit)
    }
}

pub(super) fn transform<F: EnclosureScalar>(
    bounds: Option<(Endpoint<F>, Endpoint<F>)>,
    scale: Bounds,
    offset: Bounds,
    inverse: bool,
) -> Option<(Endpoint<F>, Endpoint<F>)> {
    let convert = |value| {
        if offset == Bounds::ZERO {
            if inverse {
                value / scale
            } else {
                value * scale
            }
        } else {
            if inverse {
                (value - offset) / scale
            } else {
                value * scale + offset
            }
        }
    };
    bounds.map(|(a, b)| {
        if a.is_finite() && b.is_finite() {
            return convert(Bounds::native(a, b)).rounded();
        }
        let endpoint = |value: Endpoint<F>, up| {
            if !value.is_finite() {
                value
            } else {
                let (lo, hi) = convert(Bounds::native(value, value)).rounded();
                if up { hi } else { lo }
            }
        };
        (endpoint(a, false), endpoint(b, true))
    })
}
impl<Q: EnclosureValue> Enclosure<Q> {
    /// Convert certified SI bounds into readings in a compatible unit. The
    /// conversion encloses each scale/offset operation before rounding endpoints.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::UnsupportedConversion`] if `unit` does not have a supported
    /// certified definition for `Q`.
    pub fn in_unit(
        self,
        unit: impl EnclosureUnit<Q>,
    ) -> Result<Enclosure<Q::Scalar>, EnclosureError>
    where
        Q::Scalar: EnclosureValue<Scalar = Q::Scalar>,
    {
        let unit = unit.certified()?;
        Ok(Enclosure::raw(transform(
            self.inner.endpoints(),
            unit.scale,
            unit.offset,
            true,
        )))
    }
    /// Enclose already-stored binary readings and their certified conversion.
    /// Use `parse_bounds` when the readings originate as exact decimal text.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::NaN`], [`EnclosureError::ReversedBounds`], or
    /// [`EnclosureError::InfinitePoint`] if `[lower, upper]` is not a valid enclosure, or
    /// [`EnclosureError::UnsupportedConversion`] if `unit` does not have a supported
    /// certified definition for `Q`.
    pub fn from_readings(
        lower: Q::Scalar,
        upper: Q::Scalar,
        unit: impl EnclosureUnit<Q>,
    ) -> Result<Self, EnclosureError>
    where
        Q::Scalar: EnclosureValue<Scalar = Q::Scalar>,
    {
        let readings = Enclosure::<Q::Scalar>::from_bounds(lower, upper)?;
        let unit = unit.certified()?;
        Ok(Self::raw(transform(
            readings.inner.endpoints(),
            unit.scale,
            unit.offset,
            false,
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_scale_composition_reports_resource_limit() {
        use thaum::f64::{Length, meter};

        for factor in [f64::MAX, f64::from_bits(1)] {
            let mut unit = meter.certified().unwrap();
            let error = (0..1000).find_map(|_| {
                match CertifiedUnit::<Length>::enclosing_scale(factor, factor, unit) {
                    Ok(next) => {
                        unit = next;
                        None
                    }
                    Err(error) => Some(error),
                }
            });
            assert!(matches!(error, Some(EnclosureError::UnsupportedConversion)));
        }

        let mut unit = meter.certified().unwrap();
        let error = (0..1000).find_map(|_| {
            match CertifiedUnit::<Length>::exact_ratio(u128::MAX, 1, unit) {
                Ok(next) => {
                    unit = next;
                    None
                }
                Err(error) => Some(error),
            }
        });
        assert!(matches!(error, Some(EnclosureError::UnsupportedConversion)));
    }
}
