use broomstick_core::Scaled;

use super::{is_exact_pow10_f64, pow10_exact};

/// A point scale with a linear step and an origin expressed in SI.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AffineScale {
    /// Multiplicative step size relative to the SI unit.
    pub linear: LinearScale,
    /// Origin offset expressed in canonical SI units.
    pub offset: f64,
}

impl AffineScale {
    /// Convert a reading to its SI coordinate.
    #[inline(always)]
    pub fn to_si(self, raw: f64) -> f64 {
        self.linear.apply(raw) + self.offset
    }

    /// Express an SI coordinate in this scale.
    #[inline(always)]
    pub fn from_si(self, si: f64) -> f64 {
        self.linear.inverse().apply(si - self.offset)
    }

    /// Avoid rounding through the origin when the two units share it.
    #[inline(always)]
    pub fn convert_to(self, raw: f64, target: Self) -> f64 {
        if self.offset == target.offset {
            self.linear.convert_to(raw, target.linear)
        } else {
            target.from_si(self.to_si(raw))
        }
    }
}

/// A linear conversion, shared by scalar, parsed and bulk readings.
///
/// Keep decimal divisors explicit. Dividing by 1000 and multiplying by its
/// rounded reciprocal can differ by one unit in the last place.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LinearScale {
    /// Multiply the raw reading by this factor to obtain the SI value.
    Multiply(f64),
    /// Divide the raw reading by this exact divisor to obtain the SI value.
    Divide(f64),
}

impl LinearScale {
    #[inline(always)]
    pub(crate) fn from_factors((scale, inverse): (f64, Option<f64>)) -> Self {
        inverse.map_or(Self::Multiply(scale), Self::Divide)
    }

    /// Convert a reading in `10^exp` SI units to its canonical magnitude.
    #[inline]
    pub fn decimal(exp: i8) -> Self {
        match pow10_exact(exp.unsigned_abs()) {
            Some(divisor) if exp < 0 => Self::Divide(divisor),
            Some(multiplier) => Self::Multiply(multiplier),
            None if exp == 0 => Self::Multiply(1.0),
            None => Self::Multiply(broomstick_core::Elementary::powi(10.0_f64, i32::from(exp))),
        }
    }

    /// Convert between compatible scales and check the final storage precision.
    ///
    /// # Errors
    /// Returns `ReadingError` if `value` is non-finite or converting to `target` in precision `P`
    /// overflows or underflows a nonzero value to zero.
    pub fn try_convert_to<P: crate::RealScalar>(
        self,
        value: f64,
        target: Self,
    ) -> Result<P, crate::ReadingError> {
        let raw = P::from_f64(self.convert_to(value, target));
        crate::ReadingError::check(value, raw.to_f64())?;
        Ok(raw)
    }

    /// Reverse the conversion without computing a rounded reciprocal.
    #[inline(always)]
    pub fn inverse(self) -> Self {
        match self {
            Self::Multiply(1.0) => self,
            Self::Multiply(factor) => Self::Divide(factor),
            Self::Divide(divisor) => Self::Multiply(divisor),
        }
    }

    /// Convert between two declared scales. Equal scales keep the original
    /// bits even when multiplication by the SI factor would round or overflow.
    #[inline]
    pub fn convert_to(self, value: f64, target: Self) -> f64 {
        if self == target {
            return value;
        }

        // Cancel common decimal powers before converting. For example,
        // km to Mm is one division by 1000, even when meters would overflow.
        match (self, target) {
            (Self::Multiply(1.0), _) => return target.inverse().apply(value),
            (_, Self::Multiply(1.0)) => return self.apply(value),
            (Self::Multiply(a), Self::Multiply(b)) | (Self::Divide(b), Self::Divide(a))
                if is_exact_pow10_f64(a) && is_exact_pow10_f64(b) =>
            {
                return if a > b {
                    value * (a / b)
                } else {
                    value / (b / a)
                };
            }
            _ => {}
        }

        let si = self.apply(value);
        let from_si = target.inverse();
        if si.is_normal() || value == 0.0 || !value.is_finite() {
            return from_si.apply(si);
        }

        // The intermediate SI value can be out of range even when both
        // readings fit. Carry the exponent separately until the final scale.
        from_si
            .apply_wide(self.apply_wide(Scaled::new(value)))
            .rounded()
    }

    pub(crate) fn apply_wide(self, value: Scaled<f64>) -> Scaled<f64> {
        match self {
            Self::Multiply(mul) => value.product(Scaled::new(mul)),
            Self::Divide(div) => value.quotient(Scaled::new(div)),
        }
    }

    /// Apply this linear conversion to `value`, producing its canonical SI magnitude.
    #[inline(always)]
    pub fn apply(self, value: f64) -> f64 {
        match self {
            Self::Multiply(factor) => value * factor,
            Self::Divide(divisor) => value / divisor,
        }
    }
}

/// Return the decimal threshold `10^exp10` for engineering prefix selection.
#[inline]
pub(crate) fn prefix_threshold(exp10: i8) -> f64 {
    LinearScale::decimal(exp10).apply(1.0)
}

/// Convert from SI to a decimal prefix, normalizing signed zero for text.
#[inline]
pub fn scale_to_prefix_exact(si: f64, exp10: i8) -> f64 {
    if si == 0.0 {
        return 0.0;
    }

    LinearScale::decimal(exp10).inverse().apply(si)
}

/// Convert a decimal prefix to SI, normalizing signed zero for text.
#[inline]
pub fn scale_from_prefix_exact(scaled: f64, exp10: i8) -> f64 {
    if scaled == 0.0 {
        return 0.0;
    }

    LinearScale::decimal(exp10).apply(scaled)
}
