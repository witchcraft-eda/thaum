//! Keep affine point readings separate from linear readings.

#[cfg(feature = "alloc")]
use alloc::string::ToString;
use core::{
    fmt,
    ops::{Add, AddAssign, Sub, SubAssign},
};

use super::{Reading, ReadingError, ReadingQuantity};
use crate::{
    Coordinate, Quantity, RealScalar, Temperature, TemperatureScale, TemperatureUnit, kinds,
};

impl<F: RealScalar> ReadingQuantity for Temperature<F> {
    type Raw = F;
}

impl<F: RealScalar, S: TemperatureScale> TemperatureUnit<Temperature<F>, S> {
    /// Store a point at its original scale, including its origin.
    #[inline(always)]
    pub const fn reading(self, raw: F) -> Reading<Temperature<F>, S> {
        Reading::from_raw(raw)
    }

    /// Convert a canonical temperature to this scale.
    #[inline(always)]
    pub fn reading_from(self, point: Temperature<F>) -> Reading<Temperature<F>, S> {
        self.reading(point.in_unit(self))
    }

    /// Reject non-finite readings and range errors on conversion.
    ///
    /// # Errors
    ///
    /// Returns [`ReadingError::NonFinite`] if `point` is not finite,
    /// [`ReadingError::Overflow`] if converting to this scale overflows, or
    /// [`ReadingError::Underflow`] if a nonzero point rounds to zero on a zero-offset scale.
    pub fn try_reading_from(
        self,
        point: Temperature<F>,
    ) -> Result<Reading<Temperature<F>, S>, ReadingError> {
        let reading = self.reading_from(point);
        ReadingError::check_affine(
            point.as_kelvin().to_f64(),
            reading.raw().to_f64(),
            self.offset,
        )?;
        Ok(reading)
    }
}

impl<F: RealScalar, S: TemperatureScale> Reading<Temperature<F>, S> {
    /// Recover the temperature unit for this reading's scale.
    #[inline(always)]
    pub const fn unit(self) -> TemperatureUnit<Temperature<F>, S> {
        S::UNIT.retype()
    }

    /// Convert to a canonical temperature point in kelvin.
    #[inline(always)]
    pub fn into_quantity(self) -> Temperature<F> {
        self.unit().at(self.raw())
    }

    /// Convert to a canonical temperature point in kelvin, checking for range errors.
    ///
    /// # Errors
    ///
    /// Returns [`ReadingError::NonFinite`] if this reading is not finite,
    /// [`ReadingError::Overflow`] if converting to kelvin overflows, or
    /// [`ReadingError::Underflow`] if a nonzero reading rounds to zero on a zero-offset scale.
    pub fn try_into_quantity(self) -> Result<Temperature<F>, ReadingError> {
        let quantity = self.into_quantity();
        ReadingError::check_affine(
            self.raw().to_f64(),
            quantity.as_kelvin().to_f64(),
            S::UNIT.offset,
        )?;
        Ok(quantity)
    }

    /// Convert this temperature reading to another temperature scale.
    pub fn convert_to<T: TemperatureScale>(
        self,
        target: TemperatureUnit<Temperature<F>, T>,
    ) -> Reading<Temperature<F>, T> {
        target.reading(self.in_unit(target))
    }

    /// Convert this temperature reading to another scale, checking for range errors.
    ///
    /// # Errors
    ///
    /// Returns [`ReadingError::NonFinite`] if this reading is not finite,
    /// [`ReadingError::Overflow`] if the converted reading overflows, or
    /// [`ReadingError::Underflow`] if a nonzero reading rounds to zero between
    /// equal-offset scales.
    pub fn try_convert_to<T: TemperatureScale>(
        self,
        target: TemperatureUnit<Temperature<F>, T>,
    ) -> Result<Reading<Temperature<F>, T>, ReadingError> {
        let result = self.convert_to(target);
        ReadingError::check_affine(
            self.raw().to_f64(),
            result.raw().to_f64(),
            self.unit().offset - target.offset,
        )?;
        Ok(result)
    }

    /// Use the original readings for differences and absolute zero
    /// as the origin of the relative tolerance.
    pub fn is_close(
        self,
        other: Self,
        tolerance: crate::Tolerance<Quantity<kinds::TemperatureDifference, F>>,
    ) -> bool {
        tolerance.is_close(self, other)
    }

    /// Convert between point scales without storing an intermediate
    /// kelvin value at single precision.
    #[inline(always)]
    pub fn in_unit<P>(self, target: TemperatureUnit<Temperature<P>, impl Copy>) -> F {
        F::from_f64(
            self.unit()
                .conversion()
                .convert_to(self.raw().to_f64(), target.conversion()),
        )
    }
}

impl<F: RealScalar, S: TemperatureScale>
    crate::ToleranceValue<Quantity<kinds::TemperatureDifference, F>>
    for Reading<Temperature<F>, S>
{
    fn tolerance_error(
        self,
        other: Self,
        absolute: Quantity<kinds::TemperatureDifference, F>,
        relative: F,
    ) -> f64 {
        let from_kelvin = <Self as crate::SampleValue>::step_scale().inverse();
        crate::tolerance::affine_error(
            self.raw().to_f64(),
            other.raw().to_f64(),
            from_kelvin.apply(absolute.into_si().to_f64()),
            relative.to_f64(),
            from_kelvin.apply(S::UNIT.offset),
        )
    }
}

#[cfg(feature = "alloc")]
impl<F: RealScalar, S: TemperatureScale> core::str::FromStr for Reading<Temperature<F>, S> {
    type Err = crate::ParseQuantityError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let (raw, suffix) = crate::parsing::split_quantity(text)?;
        let source = crate::parsing::temperature_conversion(suffix)?;
        let target = S::UNIT.conversion();
        let narrowed = F::from_f64(source.convert_to(raw, target));
        ReadingError::check_affine(raw, narrowed.to_f64(), source.offset - target.offset)
            .map_err(|err| crate::ParseQuantityError::new(err.to_string()))?;
        Ok(Self::from_raw(narrowed))
    }
}

#[cfg(feature = "serde")]
impl<F: RealScalar + fmt::Display, S: TemperatureScale> serde::Serialize
    for Reading<Temperature<F>, S>
{
    fn serialize<T: serde::Serializer>(&self, serializer: T) -> Result<T::Ok, T::Error> {
        if !self.is_finite() {
            return Err(serde::ser::Error::custom(
                "temperature reading must be finite",
            ));
        }

        let symbol = crate::format::normalize_ascii_unit_symbol(S::UNIT.symbol);
        serializer.collect_str(&format_args!("{} {symbol}", self.raw()))
    }
}

impl<F: RealScalar + fmt::Display, S: TemperatureScale> fmt::Display
    for Reading<Temperature<F>, S>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        crate::format::write_reading(f, self.raw(), &S::UNIT.symbol)
    }
}

impl<F: RealScalar, S: TemperatureScale>
    Add<Reading<Quantity<kinds::TemperatureDifference, F>, S::Difference>>
    for Reading<Temperature<F>, S>
{
    type Output = Self;

    fn add(self, delta: Reading<Quantity<kinds::TemperatureDifference, F>, S::Difference>) -> Self {
        Self::from_raw(self.raw() + delta.raw())
    }
}

impl<F: RealScalar, S: TemperatureScale> Add<Reading<Temperature<F>, S>>
    for Reading<Quantity<kinds::TemperatureDifference, F>, S::Difference>
{
    type Output = Reading<Temperature<F>, S>;

    fn add(self, point: Reading<Temperature<F>, S>) -> Self::Output {
        point + self
    }
}

impl<F: RealScalar, S: TemperatureScale>
    Sub<Reading<Quantity<kinds::TemperatureDifference, F>, S::Difference>>
    for Reading<Temperature<F>, S>
{
    type Output = Self;

    fn sub(self, delta: Reading<Quantity<kinds::TemperatureDifference, F>, S::Difference>) -> Self {
        Self::from_raw(self.raw() - delta.raw())
    }
}

impl<F: RealScalar, S: TemperatureScale>
    AddAssign<Reading<Quantity<kinds::TemperatureDifference, F>, S::Difference>>
    for Reading<Temperature<F>, S>
{
    fn add_assign(
        &mut self,
        delta: Reading<Quantity<kinds::TemperatureDifference, F>, S::Difference>,
    ) {
        *self = *self + delta;
    }
}

impl<F: RealScalar, S: TemperatureScale>
    SubAssign<Reading<Quantity<kinds::TemperatureDifference, F>, S::Difference>>
    for Reading<Temperature<F>, S>
{
    fn sub_assign(
        &mut self,
        delta: Reading<Quantity<kinds::TemperatureDifference, F>, S::Difference>,
    ) {
        *self = *self - delta;
    }
}

impl<F: RealScalar, S: TemperatureScale> Sub for Reading<Temperature<F>, S> {
    type Output = Reading<Quantity<kinds::TemperatureDifference, F>, S::Difference>;

    fn sub(self, other: Self) -> Self::Output {
        Reading::from_raw(self.raw() - other.raw())
    }
}
