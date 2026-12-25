//! Pressure references (`AbsolutePressure<R>` and `GaugePressure<R>`).

use core::fmt;
use core::ops::{Add, RangeBounds, Sub};

use crate::quantity::{Quantity, kinds};
use crate::{
    DisplayIn, DisplaySi, DisplayUnit, FloatClassification, RealScalar, Tolerance, Unit, UnitSpec,
};

/// Failure to construct a valid referenced pressure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PressureError;

impl fmt::Display for PressureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("pressure must be finite and absolute pressure must be nonnegative")
    }
}

impl core::error::Error for PressureError {}

/// A pressure referenced to vacuum, including the zero limit.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub struct AbsolutePressure<R = f64>(pub(crate) Quantity<kinds::Pressure, R>);

/// A signed pressure relative to a separately specified reference.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub struct GaugePressure<R = f64>(pub(crate) Quantity<kinds::Pressure, R>);

impl<R: Copy> AbsolutePressure<R> {
    /// Return the underlying pressure magnitude in pascals.
    #[inline(always)]
    pub const fn pressure(self) -> Quantity<kinds::Pressure, R> {
        self.0
    }
}

impl<R: Copy> GaugePressure<R> {
    /// Return the underlying pressure magnitude in pascals.
    #[inline(always)]
    pub const fn pressure(self) -> Quantity<kinds::Pressure, R> {
        self.0
    }
}

impl<F: RealScalar> AbsolutePressure<F> {
    /// Construct an absolute pressure, requiring a finite nonnegative value.
    ///
    /// # Errors
    ///
    /// Returns `PressureError` if `p` is negative, `NaN`, or infinite.
    #[inline]
    pub fn new(p: Quantity<kinds::Pressure, F>) -> Result<Self, PressureError> {
        if p.is_finite() && p.0 >= F::ZERO {
            Ok(Self(p))
        } else {
            Err(PressureError)
        }
    }

    /// Read the pressure in the supplied unit without changing its reference.
    #[inline]
    pub fn in_unit<P>(self, unit: Unit<Quantity<kinds::Pressure, P>, impl UnitSpec>) -> F {
        self.0.in_unit(unit)
    }

    /// Express this absolute pressure relative to `reference`.
    #[inline]
    pub fn gauge(self, reference: Self) -> GaugePressure<F> {
        GaugePressure(self.0 - reference.0)
    }

    /// Apply a signed pressure difference, rejecting negative or non-finite results.
    ///
    /// # Errors
    ///
    /// Returns `PressureError` if the resulting pressure is negative, `NaN`, or infinite.
    #[inline]
    pub fn checked_add(
        self,
        change: Quantity<kinds::PressureDifference, F>,
    ) -> Result<Self, PressureError> {
        Self::new(Quantity::from_repr(self.0.0 + change.0))
    }

    /// Whether the underlying pressure is finite.
    #[inline]
    pub fn is_finite(self) -> bool {
        self.0.is_finite()
    }

    /// Format the underlying pressure in a named or compound pressure unit.
    #[inline]
    pub fn display_in<P, S: UnitSpec + DisplayUnit>(
        self,
        unit: impl Into<Unit<Quantity<kinds::Pressure, P>, S>>,
    ) -> DisplayIn<S> {
        self.0.display_in(unit)
    }

    /// Format the underlying pressure with an explicit label.
    #[inline]
    pub fn display_in_as<P>(
        self,
        unit: Unit<Quantity<kinds::Pressure, P>, impl UnitSpec>,
        symbol: &str,
    ) -> DisplayIn<&str> {
        self.0.display_in_as(unit, symbol)
    }

    /// Format with automatic SI prefixing (in pascals).
    #[inline]
    pub fn display_si(self) -> DisplaySi {
        self.0.display_si()
    }

    /// Check explicit bounds of the same referenced pressure type.
    ///
    /// # Errors
    ///
    /// Returns `RangeError` if `self` is `NaN` or lies outside `range`.
    pub fn ensure_within(
        self,
        range: impl RangeBounds<Self>,
    ) -> Result<(), crate::RangeError<Self>> {
        crate::validation::ensure_within(self, range)
    }

    /// Compare using a pressure-difference tolerance.
    #[inline]
    pub fn is_close(
        self,
        other: Self,
        tolerance: Tolerance<Quantity<kinds::PressureDifference, F>>,
    ) -> bool {
        tolerance.is_close(self, other)
    }
}

impl<R: Sub<Output = R>> Sub for AbsolutePressure<R> {
    type Output = Quantity<kinds::PressureDifference, R>;

    #[inline]
    fn sub(self, other: Self) -> Self::Output {
        Quantity::from_repr(self.0.0 - other.0.0)
    }
}

impl<F: RealScalar> GaugePressure<F> {
    /// Construct a gauge pressure, requiring a finite value.
    ///
    /// # Errors
    ///
    /// Returns `PressureError` if `p` is `NaN` or infinite.
    #[inline]
    pub fn new(p: Quantity<kinds::Pressure, F>) -> Result<Self, PressureError> {
        if p.is_finite() {
            Ok(Self(p))
        } else {
            Err(PressureError)
        }
    }

    /// Read the pressure in the supplied unit without changing its reference.
    #[inline]
    pub fn in_unit<P>(self, unit: Unit<Quantity<kinds::Pressure, P>, impl UnitSpec>) -> F {
        self.0.in_unit(unit)
    }

    /// Combine with an absolute ambient `reference` to produce an absolute pressure.
    ///
    /// # Errors
    ///
    /// Returns `PressureError` if `self + reference` is negative, `NaN`, or infinite.
    #[inline]
    pub fn absolute(
        self,
        reference: AbsolutePressure<F>,
    ) -> Result<AbsolutePressure<F>, PressureError> {
        AbsolutePressure::new(self.0 + reference.pressure())
    }

    /// Whether the underlying pressure is finite.
    #[inline]
    pub fn is_finite(self) -> bool {
        self.0.is_finite()
    }

    /// Format the underlying pressure in a named or compound pressure unit.
    #[inline]
    pub fn display_in<P, S: UnitSpec + DisplayUnit>(
        self,
        unit: impl Into<Unit<Quantity<kinds::Pressure, P>, S>>,
    ) -> DisplayIn<S> {
        self.0.display_in(unit)
    }

    /// Format the underlying pressure with an explicit label.
    #[inline]
    pub fn display_in_as<P>(
        self,
        unit: Unit<Quantity<kinds::Pressure, P>, impl UnitSpec>,
        symbol: &str,
    ) -> DisplayIn<&str> {
        self.0.display_in_as(unit, symbol)
    }

    /// Format with automatic SI prefixing (in pascals).
    #[inline]
    pub fn display_si(self) -> DisplaySi {
        self.0.display_si()
    }

    /// Check explicit bounds of the same referenced pressure type.
    ///
    /// # Errors
    ///
    /// Returns `RangeError` if `self` is `NaN` or lies outside `range`.
    pub fn ensure_within(
        self,
        range: impl RangeBounds<Self>,
    ) -> Result<(), crate::RangeError<Self>> {
        crate::validation::ensure_within(self, range)
    }

    /// Compare using a pressure-difference tolerance.
    #[inline]
    pub fn is_close(
        self,
        other: Self,
        tolerance: Tolerance<Quantity<kinds::PressureDifference, F>>,
    ) -> bool {
        tolerance.is_close(self, other)
    }
}

impl<R: Sub<Output = R>> Sub for GaugePressure<R> {
    type Output = Quantity<kinds::PressureDifference, R>;

    #[inline]
    fn sub(self, other: Self) -> Self::Output {
        Quantity::from_repr(self.0.0 - other.0.0)
    }
}

impl<R: Add<Output = R>> Add<Quantity<kinds::PressureDifference, R>> for GaugePressure<R> {
    type Output = Self;

    #[inline]
    fn add(self, change: Quantity<kinds::PressureDifference, R>) -> Self {
        Self(Quantity::from_repr(self.0.0 + change.0))
    }
}

impl<R: Sub<Output = R>> Sub<Quantity<kinds::PressureDifference, R>> for GaugePressure<R> {
    type Output = Self;

    #[inline]
    fn sub(self, change: Quantity<kinds::PressureDifference, R>) -> Self {
        Self(Quantity::from_repr(self.0.0 - change.0))
    }
}

impl<F: RealScalar> Quantity<kinds::Pressure, F> {
    /// Interpret this pressure as referenced to vacuum (must be finite and nonnegative).
    ///
    /// # Errors
    ///
    /// Returns `PressureError` if `self` is negative, `NaN`, or infinite.
    #[inline]
    pub fn absolute(self) -> Result<AbsolutePressure<F>, PressureError> {
        AbsolutePressure::new(self)
    }

    /// Interpret this pressure as a gauge reading (must be finite).
    ///
    /// # Errors
    ///
    /// Returns `PressureError` if `self` is `NaN` or infinite.
    #[inline]
    pub fn gauge(self) -> Result<GaugePressure<F>, PressureError> {
        GaugePressure::new(self)
    }

    /// Interpret this pressure as a signed pressure difference.
    #[inline]
    pub const fn difference(self) -> Quantity<kinds::PressureDifference, F> {
        Quantity::from_repr(self.0)
    }
}

impl<F: RealScalar> FloatClassification for AbsolutePressure<F> {
    #[inline]
    fn is_finite(&self) -> bool {
        self.0.is_finite()
    }
    #[inline]
    fn is_nan(&self) -> bool {
        self.0.is_nan()
    }
    #[inline]
    fn is_infinite(&self) -> bool {
        self.0.is_infinite()
    }
}

impl<F: RealScalar> FloatClassification for GaugePressure<F> {
    #[inline]
    fn is_finite(&self) -> bool {
        self.0.is_finite()
    }
    #[inline]
    fn is_nan(&self) -> bool {
        self.0.is_nan()
    }
    #[inline]
    fn is_infinite(&self) -> bool {
        self.0.is_infinite()
    }
}

impl<F: RealScalar> crate::ToleranceValue<Quantity<kinds::PressureDifference, F>>
    for AbsolutePressure<F>
{
    fn tolerance_error(
        self,
        other: Self,
        absolute: Quantity<kinds::PressureDifference, F>,
        relative: F,
    ) -> f64 {
        crate::tolerance::scaled_error(
            self.0.0.to_f64(),
            other.0.0.to_f64(),
            absolute.0.to_f64(),
            relative.to_f64(),
        )
    }
}

impl<F: RealScalar> crate::ToleranceValue<Quantity<kinds::PressureDifference, F>>
    for GaugePressure<F>
{
    fn tolerance_error(
        self,
        other: Self,
        absolute: Quantity<kinds::PressureDifference, F>,
        relative: F,
    ) -> f64 {
        crate::tolerance::scaled_error(
            self.0.0.to_f64(),
            other.0.0.to_f64(),
            absolute.0.to_f64(),
            relative.to_f64(),
        )
    }
}

impl<R: fmt::Display> fmt::Display for AbsolutePressure<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, f)?;
        f.write_str("(a)")
    }
}

impl<R: fmt::Display> fmt::Display for GaugePressure<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, f)?;
        f.write_str("(g)")
    }
}

macro_rules! impl_pressure_io {
    ($name:ident, $tag:literal, $scalar:ty) => {
        #[cfg(feature = "alloc")]
        impl crate::RuntimeQuantity for $name<$scalar> {
            fn runtime_kind() -> core::any::TypeId {
                core::any::TypeId::of::<$name<f64>>()
            }

            fn runtime_dimension() -> crate::dimension::Dimension {
                crate::dimension::Dimension::PRESSURE
            }
        }

        #[cfg(feature = "alloc")]
        impl TryFrom<crate::RuntimeReading<'_>> for $name<$scalar> {
            type Error = crate::ParseQuantityError;

            fn try_from(value: crate::RuntimeReading<'_>) -> Result<Self, Self::Error> {
                value.try_quantity()
            }
        }

        #[cfg(feature = "alloc")]
        impl core::str::FromStr for $name<$scalar> {
            type Err = crate::ParseQuantityError;

            fn from_str(text: &str) -> Result<Self, Self::Err> {
                let (number, unit) = crate::parsing::split_quantity(text)?;
                crate::RuntimeUnit::parse(unit)?
                    .read(number)?
                    .try_quantity()
            }
        }

        #[cfg(feature = "serde")]
        impl serde::Serialize for $name<$scalar> {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                let pressure = crate::PrefixedUnit::format_wire(self.pressure())
                    .map_err(serde::ser::Error::custom)?;
                serializer.collect_str(&format_args!("{}{}", pressure, $tag))
            }
        }

        #[cfg(feature = "serde")]
        impl<'de> serde::Deserialize<'de> for $name<$scalar> {
            fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                crate::serde_support::deserialize(deserializer, stringify!($name))
            }
        }
    };
}

impl_pressure_io!(AbsolutePressure, "(a)", f32);
impl_pressure_io!(AbsolutePressure, "(a)", f64);
impl_pressure_io!(GaugePressure, "(g)", f32);
impl_pressure_io!(GaugePressure, "(g)", f64);
