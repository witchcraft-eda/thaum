#[cfg(feature = "alloc")]
use alloc::{borrow::Cow, string::ToString};
use core::{marker::PhantomData, ops::Div};

use crate::conversion::LinearScale;
use crate::{
    Coordinate, LocalValue, Quantity, Reading, ReadingError, RealScalar, StaticUnit, Temperature,
    TemperatureScale, Unit, kinds,
};
#[cfg(feature = "alloc")]
use crate::{DisplayUnit, ParseQuantityError, PrefixedUnit, RuntimeQuantity, RuntimeReading};

/// A coordinate for grids and sampled data. Quantities use SI and readings
/// use the original scale. The step always uses the same scale as the point.
pub trait SampleValue: Copy {
    /// Backing floating-point precision for this coordinate.
    type Precision: RealScalar;
    /// Step coordinate type expressed in the same scale as `Self`.
    type Step: SampleValue<Precision = Self::Precision>;
    /// The physical quantity of a step, independent of its display scale.
    type StepQuantity: Coordinate<Scalar = Self::Precision>;

    /// Convert a step to SI without applying the origin of a point scale.
    fn step_scale() -> LinearScale {
        LinearScale::Multiply(1.0)
    }

    /// Extract the numeric sample coordinate as `f64` (SI for quantities, raw units for readings).
    fn sample_value(self) -> f64;

    /// Reconstruct a sample value from its `f64` coordinate, returning `None` if outside the valid domain.
    fn try_from_sample(value: f64) -> Option<Self>;

    /// Borrow contiguous raw float storage when `Self` is transparently backed by `f64` or `f32`.
    #[doc(hidden)]
    #[inline(always)]
    fn raw_sample_slice(_values: &[Self]) -> Option<crate::physical_quantity::RawSampleSlice<'_>> {
        None
    }
}

/// Change in `Y` per change in `X`, even if the quotient has no named unit.
/// Stored in SI, with no offset for a temperature or pressure reference.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Slope<X, Y>(f64, PhantomData<fn(X) -> Y>);

impl<X: SampleValue, Y: SampleValue> Slope<X, Y> {
    /// Convert a derivative calculated on the original sample coordinates.
    ///
    /// # Errors
    /// Returns [`ReadingError`] if `value` is non-finite or converting between the `X` and `Y`
    /// step scales overflows or underflows a nonzero value to zero.
    pub fn try_from_native(value: f64) -> Result<Self, ReadingError> {
        let si = Y::step_scale().try_convert_to(value, X::step_scale())?;
        Ok(Self(si, PhantomData))
    }

    /// Apply both physical scales before narrowing an extended-range secant.
    ///
    /// # Errors
    /// Returns [`ReadingError`] if `value` is non-finite or scaling to SI overflows or underflows
    /// a nonzero value to zero.
    pub fn try_from_scaled(value: broomstick_core::Scaled<f64>) -> Result<Self, ReadingError> {
        use broomstick_core::Scaled;
        if !value.is_finite() {
            return Err(ReadingError::NonFinite);
        }
        let native = value.rounded();
        if native.is_normal() || value.is_zero() {
            return Self::try_from_native(native);
        }
        let mut scaled = value;
        for scale in [Y::step_scale(), X::step_scale().inverse()] {
            scaled = match scale {
                LinearScale::Multiply(f) => scaled.product(Scaled::new(f)),
                LinearScale::Divide(f) => scaled.quotient(Scaled::new(f)),
            };
        }
        let result = scaled.rounded();
        ReadingError::check(1.0, result)?;
        Ok(Self(result, PhantomData))
    }

    /// Construct a finite derivative already expressed in SI.
    ///
    /// # Errors
    /// Returns [`ReadingError::NonFinite`] if `value` is not finite.
    pub fn try_from_si(value: f64) -> Result<Self, ReadingError> {
        ReadingError::check(value, value)?;
        Ok(Self(value, PhantomData))
    }

    /// The output change in SI for one SI unit of input change.
    pub fn per_si(self) -> f64 {
        self.0
    }

    /// Apply a physical input change to obtain a physical output change.
    pub fn apply(self, dx: X::StepQuantity) -> Y::StepQuantity {
        let change = self.0 * dx.into_si().to_f64();
        Y::StepQuantity::from_si(Y::Precision::from_f64(change))
    }

    /// Convert to a named quantity when the physical quotient is defined.
    ///
    /// # Errors
    /// Returns [`ReadingError`] if the SI slope is non-finite or overflows or underflows to zero
    /// when narrowed to `Z::Scalar`.
    pub fn try_quantity<Z: Coordinate>(self) -> Result<Z, ReadingError>
    where
        Y::StepQuantity: Div<X::StepQuantity, Output = Z>,
    {
        let value = Z::Scalar::from_f64(self.0);
        ReadingError::check(self.0, value.to_f64())?;
        Ok(Z::from_si(value))
    }
}

impl<Q: LocalValue> SampleValue for Q {
    type Precision = Q::Scalar;
    type Step = Q::Difference;
    type StepQuantity = Q::Difference;

    #[inline(always)]
    fn sample_value(self) -> f64 {
        self.nominal_si_f64()
    }

    #[inline(always)]
    fn try_from_sample(value: f64) -> Option<Self> {
        Self::try_from_nominal_si_f64(value)
    }

    #[inline(always)]
    fn raw_sample_slice(values: &[Self]) -> Option<crate::physical_quantity::RawSampleSlice<'_>> {
        Q::raw_local_slice(values)
    }
}

impl<Q: Coordinate, S: StaticUnit> SampleValue for Reading<Q, S> {
    type Precision = Q::Scalar;
    type Step = Self;
    type StepQuantity = Q;

    #[inline(always)]
    fn step_scale() -> LinearScale {
        Unit::<Q, S>::from_spec(S::SPEC).conversion()
    }

    #[inline(always)]
    fn sample_value(self) -> f64 {
        self.raw().to_f64()
    }

    #[inline(always)]
    fn try_from_sample(value: f64) -> Option<Self> {
        let raw = Q::Scalar::from_f64(value);
        raw.to_f64().is_finite().then(|| Self::from_raw(raw))
    }

    #[inline(always)]
    fn raw_sample_slice(values: &[Self]) -> Option<crate::physical_quantity::RawSampleSlice<'_>> {
        crate::physical_quantity::reading_sample_slice(values)
    }
}

impl<F: RealScalar, S: TemperatureScale> SampleValue for Reading<Temperature<F>, S> {
    type Precision = F;
    type Step = Reading<Quantity<kinds::TemperatureDifference, F>, S::Difference>;
    type StepQuantity = Quantity<kinds::TemperatureDifference, F>;

    #[inline(always)]
    fn step_scale() -> LinearScale {
        S::UNIT.conversion().linear
    }

    #[inline(always)]
    fn sample_value(self) -> f64 {
        self.raw().to_f64()
    }

    #[inline(always)]
    fn try_from_sample(value: f64) -> Option<Self> {
        let raw = F::from_f64(value);
        raw.to_f64().is_finite().then(|| Self::from_raw(raw))
    }

    #[inline(always)]
    fn raw_sample_slice(values: &[Self]) -> Option<crate::physical_quantity::RawSampleSlice<'_>> {
        crate::physical_quantity::reading_sample_slice(values)
    }
}

/// Samples that can be stored under a shared, portable unit header.
/// Native readings keep their scale. Local symbols use a coherent SI header.
#[cfg(feature = "alloc")]
pub trait SeriesSample: SampleValue {
    /// Canonical runtime quantity type corresponding to this series sample.
    type Quantity: RuntimeQuantity;
    /// Whether samples are stored directly in their native non-SI unit scale.
    const NATIVE: bool = false;

    /// Return the portable ASCII unit header label for a series of these samples.
    fn sample_unit() -> Cow<'static, str>;

    /// Convert this sample into the `f64` value stored under [`Self::sample_unit`].
    ///
    /// # Errors
    /// Returns [`ParseQuantityError`] if converting a local-unit reading to coherent SI
    /// overflows, underflows, or encounters a non-finite value.
    fn stored_value(self) -> Result<f64, ParseQuantityError> {
        Ok(self.sample_value())
    }

    /// Reconstruct a sample from a validated [`RuntimeReading`].
    ///
    /// # Errors
    /// Returns [`ParseQuantityError`] if `value` has an incompatible unit or falls outside the
    /// representable range of `Self`.
    fn from_reading(value: RuntimeReading<'_>) -> Result<Self, ParseQuantityError>;
}

#[cfg(feature = "alloc")]
impl<Q: PrefixedUnit + Coordinate + RuntimeQuantity> SeriesSample for Q {
    type Quantity = Q;

    fn sample_unit() -> Cow<'static, str> {
        Cow::Borrowed(Q::WIRE_BASE_UNIT)
    }

    fn from_reading(value: RuntimeReading<'_>) -> Result<Self, ParseQuantityError> {
        value.try_quantity()
    }
}

#[cfg(feature = "alloc")]
impl<Q, S> SeriesSample for Reading<Q, S>
where
    Q: PrefixedUnit + Coordinate + RuntimeQuantity,
    S: DisplayUnit + StaticUnit,
    Self: core::str::FromStr<Err = ParseQuantityError>,
{
    type Quantity = Q;
    const NATIVE: bool = !S::LOCAL;

    fn sample_unit() -> Cow<'static, str> {
        if S::LOCAL {
            return Cow::Borrowed(Q::WIRE_BASE_UNIT);
        }
        Cow::Owned(crate::format::normalize_ascii_unit_symbol(
            &S::SPEC.to_string(),
        ))
    }

    fn stored_value(self) -> Result<f64, ParseQuantityError> {
        if !S::LOCAL {
            return Ok(self.sample_value());
        }
        self.unit()
            .conversion()
            .try_convert_to(self.sample_value(), LinearScale::Multiply(1.0))
            .map_err(|e| ParseQuantityError::new(e.to_string()))
    }

    fn from_reading(value: RuntimeReading<'_>) -> Result<Self, ParseQuantityError> {
        value
            .in_unit(Unit::<Q, S>::from_spec(S::SPEC))
            .map(Self::from_raw)
    }
}

#[cfg(feature = "alloc")]
macro_rules! point_sample {
    ($q:ident, $label:literal) => {
        impl<F: RealScalar> SeriesSample for crate::$q<F>
        where
            crate::$q<F>: RuntimeQuantity,
        {
            type Quantity = Self;

            fn sample_unit() -> Cow<'static, str> {
                Cow::Borrowed($label)
            }

            fn from_reading(value: RuntimeReading<'_>) -> Result<Self, ParseQuantityError> {
                value.try_quantity()
            }
        }
    };
}

#[cfg(feature = "alloc")]
point_sample!(Temperature, "K");
#[cfg(feature = "alloc")]
point_sample!(AbsolutePressure, "Pa(a)");
#[cfg(feature = "alloc")]
point_sample!(GaugePressure, "Pa(g)");

#[cfg(feature = "alloc")]
impl<F: RealScalar, S: TemperatureScale> SeriesSample for Reading<Temperature<F>, S>
where
    Temperature<F>: RuntimeQuantity<Scalar = F>,
{
    type Quantity = Temperature<F>;
    const NATIVE: bool = true;

    fn sample_unit() -> Cow<'static, str> {
        Cow::Owned(crate::format::normalize_ascii_unit_symbol(S::UNIT.symbol))
    }

    fn from_reading(value: RuntimeReading<'_>) -> Result<Self, ParseQuantityError> {
        value
            .in_temperature_unit::<Temperature<F>, S>(S::UNIT.retype())
            .map(Self::from_raw)
    }
}
