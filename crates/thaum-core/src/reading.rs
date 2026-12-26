//! Measurements stored at their original scale.

use core::{
    cmp::Ordering,
    fmt,
    marker::PhantomData,
    ops::{Add, AddAssign, Neg, RangeBounds, Sub, SubAssign},
};

use crate::{Coordinate, DisplayUnit, FloatClassification, RealScalar, StaticUnit, Unit, UnitSpec};

/// Precision of a stored measurement. Temperature points also have a
/// precision, although only linear quantities implement [`Coordinate`].
pub trait ReadingQuantity: Copy {
    /// Underlying floating-point scalar type stored in the reading.
    type Raw: RealScalar;
}

impl<Q: Coordinate> ReadingQuantity for Q {
    type Raw = Q::Scalar;
}

/// A measurement stored in the specified scale, with no conversion on input.
/// The scale takes no space. Addition and subtraction require matching
/// scales. Products and quotients retain the compound unit when the unit
/// expression yields a physical quantity. Use `into_quantity` for SI arithmetic.
///
/// ```
/// # extern crate thaum_core as thaum;
/// use thaum::{f32::*, scales::Millimeter};
/// let bore: Reading<Length, Millimeter> = millimeter.reading(86.0);
/// let stroke = millimeter.reading(92.0);
/// let gap = stroke - bore;
/// assert_eq!(gap.raw(), 6.0);
/// assert_eq!(gap.into_quantity(), 6.0 * millimeter);
/// ```
///
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::f64::*;
/// let _ = centimeter.reading(3.0) + millimeter.reading(1.0);
/// ```
///
/// Subtracting temperature points gives a reading of a difference.
/// Points cannot be added.
///
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::f64::*;
/// let _ = celsius.reading(5.0) + celsius.reading(2.0);
/// ```
///
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::f64::*;
/// let _ = meter.erase().reading(2.0);
/// ```
///
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::f64::*;
/// let _: Length = millimeter.reading(2.0);
/// ```
///
/// Parsing and Serde keep the declared scale. A reading must use a scale
/// of the correct quantity kind.
///
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::{f64::Length, scales::Nanosecond, Reading};
/// let _ = "1 ns".parse::<Reading<Length, Nanosecond>>();
/// ```
#[repr(transparent)]
pub struct Reading<Q: ReadingQuantity, S> {
    raw: Q::Raw,
    scale: PhantomData<fn() -> S>,
}

impl<Q: ReadingQuantity, S> Copy for Reading<Q, S> {}

impl<Q: ReadingQuantity, S> Clone for Reading<Q, S> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Q: ReadingQuantity, S> fmt::Debug for Reading<Q, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Reading").field(&self.raw).finish()
    }
}

impl<Q: ReadingQuantity, S> PartialEq for Reading<Q, S> {
    fn eq(&self, other: &Self) -> bool {
        self.raw == other.raw
    }
}

impl<Q: ReadingQuantity, S> PartialOrd for Reading<Q, S> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self.raw.partial_cmp(&other.raw)
    }
}

impl<Q: ReadingQuantity, S> Reading<Q, S> {
    #[inline(always)]
    pub(crate) const fn from_raw(raw: Q::Raw) -> Self {
        Self {
            raw,
            scale: PhantomData,
        }
    }

    /// The original number, including the sign of zero.
    #[inline(always)]
    pub const fn raw(self) -> Q::Raw {
        self.raw
    }

    /// Return the smaller of two readings.
    #[inline(always)]
    pub fn min(self, other: Self) -> Self {
        Self::from_raw(self.raw.min(other.raw))
    }

    /// Return the larger of two readings.
    #[inline(always)]
    pub fn max(self, other: Self) -> Self {
        Self::from_raw(self.raw.max(other.raw))
    }

    /// Reject unordered or inverted bounds. A NaN input remains NaN.
    ///
    /// # Errors
    ///
    /// Returns [`ReadingError::InvalidBounds`] if `min > max` or either bound is NaN.
    pub fn clamp(self, min: Self, max: Self) -> Result<Self, ReadingError> {
        if min <= max {
            Ok(Self::from_raw(self.raw.clamp(min.raw, max.raw)))
        } else {
            Err(ReadingError::InvalidBounds)
        }
    }

    /// Checked clamp returning `None` for unordered or inverted bounds.
    pub fn try_clamp(self, min: Self, max: Self) -> Option<Self> {
        self.clamp(min, max).ok()
    }

    /// Check explicit inclusive, exclusive, or one-sided bounds on the stored reading.
    ///
    /// # Errors
    ///
    /// Returns [`crate::RangeError`] if the reading is NaN or lies outside `range`.
    pub fn ensure_within(
        self,
        range: impl RangeBounds<Self>,
    ) -> Result<(), crate::RangeError<Self>> {
        crate::validation::ensure_within(self, range)
    }

    /// Return `true` if the stored raw value is neither infinite nor NaN.
    pub fn is_finite(self) -> bool {
        self.raw.to_f64().is_finite()
    }

    /// Return `true` if the stored raw value is NaN.
    pub fn is_nan(self) -> bool {
        self.raw.is_nan()
    }

    /// Return `true` if the stored raw value is positive or negative infinity.
    pub fn is_infinite(self) -> bool {
        self.raw.is_infinite()
    }
}

impl<Q: ReadingQuantity, S> FloatClassification for Reading<Q, S> {
    fn is_finite(&self) -> bool {
        self.raw.to_f64().is_finite()
    }

    fn is_nan(&self) -> bool {
        self.raw.is_nan()
    }

    fn is_infinite(&self) -> bool {
        self.raw.is_infinite()
    }
}

/// A checked conversion could not represent a reading at the target scale.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ReadingError {
    /// The input reading or quantity was NaN or infinite.
    #[error("input reading must be finite")]
    NonFinite,
    /// Scaling to the destination unit overflowed to infinity.
    #[error("scaled reading overflowed")]
    Overflow,
    /// Scaling a nonzero reading rounded completely to zero.
    #[error("nonzero reading rounded to zero")]
    Underflow,
    /// Clamping bounds were inverted or unordered.
    #[error("lower bound must be less than or equal to upper bound")]
    InvalidBounds,
}

impl ReadingError {
    pub(crate) fn check(input: f64, output: f64) -> Result<(), Self> {
        Self::check_affine(input, output, 0.0)
    }

    // A shifted origin can legitimately map a nonzero reading to zero.
    fn check_affine(input: f64, output: f64, offset: f64) -> Result<(), Self> {
        if !input.is_finite() {
            Err(Self::NonFinite)
        } else if !output.is_finite() {
            Err(Self::Overflow)
        } else if offset == 0.0 && input != 0.0 && output == 0.0 {
            Err(Self::Underflow)
        } else {
            Ok(())
        }
    }
}

impl<Q: Coordinate, S: StaticUnit> Unit<Q, S> {
    /// Store the raw number in this unit without passing through SI.
    #[inline(always)]
    pub const fn reading(self, raw: Q::Scalar) -> Reading<Q, S> {
        Reading::from_raw(raw)
    }

    /// Convert a canonical quantity to a reading. The conversion can round.
    #[inline(always)]
    pub fn reading_from(self, quantity: Q) -> Reading<Q, S> {
        self.reading(Q::Scalar::from_f64(
            self.scale_from_si(quantity.into_si().to_f64()),
        ))
    }

    /// Reject non-finite inputs, overflow and complete underflow.
    ///
    /// # Errors
    ///
    /// Returns [`ReadingError::NonFinite`] if `quantity` is not finite,
    /// [`ReadingError::Overflow`] if scaling overflows to infinity, or
    /// [`ReadingError::Underflow`] if a nonzero quantity rounds to zero.
    pub fn try_reading_from(self, quantity: Q) -> Result<Reading<Q, S>, ReadingError> {
        let reading = self.reading_from(quantity);
        ReadingError::check(quantity.into_si().to_f64(), reading.raw.to_f64())?;
        Ok(reading)
    }
}

impl<Q: Coordinate, S: StaticUnit> Reading<Q, S> {
    /// Recover the unit, including its type-level scale.
    #[inline(always)]
    pub const fn unit(self) -> Unit<Q, S> {
        Unit::from_spec(S::SPEC)
    }

    /// Convert to a canonical SI quantity at the precision of `Q`.
    #[inline(always)]
    pub fn into_quantity(self) -> Q {
        Q::from_si(Q::Scalar::from_f64(
            self.unit().scale_to_si(self.raw.to_f64()),
        ))
    }

    /// Reject non-finite inputs, overflow and complete underflow.
    ///
    /// # Errors
    ///
    /// Returns [`ReadingError::NonFinite`] if this reading is not finite,
    /// [`ReadingError::Overflow`] if converting to SI overflows, or
    /// [`ReadingError::Underflow`] if a nonzero reading rounds to zero in SI.
    pub fn try_into_quantity(self) -> Result<Q, ReadingError> {
        let quantity = self.into_quantity();
        ReadingError::check(self.raw.to_f64(), quantity.into_si().to_f64())?;
        Ok(quantity)
    }

    /// Change scale while keeping the result typed.
    #[inline(always)]
    pub fn convert_to<T: StaticUnit>(self, target: Unit<Q, T>) -> Reading<Q, T> {
        target.reading(self.in_unit(target))
    }

    /// Reject overflow and complete underflow in the destination precision.
    ///
    /// # Errors
    ///
    /// Returns [`ReadingError::NonFinite`] if this reading is not finite,
    /// [`ReadingError::Overflow`] if the converted reading overflows, or
    /// [`ReadingError::Underflow`] if a nonzero reading rounds to zero in `target`.
    pub fn try_convert_to<T: StaticUnit>(
        self,
        target: Unit<Q, T>,
    ) -> Result<Reading<Q, T>, ReadingError> {
        let result = self.convert_to(target);
        ReadingError::check(self.raw.to_f64(), result.raw.to_f64())?;
        Ok(result)
    }

    /// Extract in another scale without rounding through a stored SI quantity.
    #[inline(always)]
    pub fn in_unit(self, target: Unit<Q, impl UnitSpec>) -> Q::Scalar {
        let source = self.unit().conversion();
        Q::Scalar::from_f64(source.convert_to(self.raw.to_f64(), target.conversion()))
    }
}

impl<Q: Coordinate, S: StaticUnit + DisplayUnit> fmt::Display for Reading<Q, S>
where
    Q::Scalar: fmt::Display,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        crate::format::write_reading(f, self.raw, &S::SPEC)
    }
}

impl<Q: Coordinate, S: StaticUnit> Add for Reading<Q, S> {
    type Output = Self;

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self::from_raw(self.raw + rhs.raw)
    }
}

impl<Q: Coordinate, S: StaticUnit> Sub for Reading<Q, S> {
    type Output = Self;

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self::from_raw(self.raw - rhs.raw)
    }
}

impl<Q: Coordinate, S: StaticUnit> AddAssign for Reading<Q, S> {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl<Q: Coordinate, S: StaticUnit> SubAssign for Reading<Q, S> {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl<Q: Coordinate, S: StaticUnit> Neg for Reading<Q, S> {
    type Output = Self;

    #[inline(always)]
    fn neg(self) -> Self {
        Self::from_raw(-self.raw)
    }
}

mod arithmetic;
mod temperature;
#[cfg(feature = "alloc")]
mod text;
