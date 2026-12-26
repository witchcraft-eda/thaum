//! Affine thermodynamic temperature points `Temperature<R = f64>`.
//!
//! Temperature points use Kelvin as the canonical SI origin (`0 K = absolute zero`).
//! Adding two temperature points is forbidden; subtracting two points yields a
//! [`crate::kinds::TemperatureDifference`].

use core::fmt;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, RangeBounds, Sub, SubAssign};

use broomstick_core::Float;

use crate::quantity::{
    KindOutput, Quantity, ScalarDiv, ScalarMul, ThermodynamicDivKind, ThermodynamicMulKind, kinds,
};
use crate::{DisplayIn, FloatClassification, Number, RealScalar, TemperatureUnit, Tolerance, Zero};

/// An absolute temperature point, stored in kelvin (`K`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct Temperature<R = f64>(pub(crate) R);

impl<R> Temperature<R> {
    #[inline(always)]
    pub(crate) const fn from_repr(value: R) -> Self {
        Self(value)
    }

    /// Construct an absolute temperature from its stored SI reading in kelvin.
    #[must_use]
    #[inline(always)]
    pub const fn from_kelvin(value: R) -> Self {
        Self(value)
    }

    /// Return the stored SI reading in kelvin without a unit conversion.
    #[must_use]
    #[inline(always)]
    pub const fn as_kelvin(self) -> R
    where
        R: Copy,
    {
        self.0
    }
}

impl<R: Zero> Temperature<R> {
    /// Absolute zero (`0 K`).
    pub const ABSOLUTE_ZERO: Self = Self(R::ZERO);
}

impl<R: fmt::Display> fmt::Display for Temperature<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, f)?;
        f.write_str(" K")
    }
}

impl<R: fmt::LowerExp> fmt::LowerExp for Temperature<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::LowerExp::fmt(&self.0, f)?;
        f.write_str(" K")
    }
}

impl<R: fmt::UpperExp> fmt::UpperExp for Temperature<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::UpperExp::fmt(&self.0, f)?;
        f.write_str(" K")
    }
}

impl<F: RealScalar> Temperature<F> {
    #[cfg(feature = "alloc")]
    fn from_parsed_si(value: f64) -> Result<Self, crate::ParseQuantityError> {
        let stored = F::from_f64(value);
        if !broomstick_core::Arithmetic::is_finite(stored)
            || (value != 0.0 && stored.to_f64() == 0.0)
        {
            return Err(crate::ParseQuantityError::new(
                "quantity is outside the representable range",
            ));
        }
        Ok(Self(stored))
    }

    /// Whether the stored kelvin value is finite (neither NaN nor infinite).
    #[inline]
    pub fn is_finite(self) -> bool {
        broomstick_core::Arithmetic::is_finite(self.0)
    }

    /// Whether the stored kelvin value is NaN.
    #[inline]
    pub fn is_nan(self) -> bool {
        Float::is_nan(self.0)
    }

    /// Whether the stored kelvin value is positive or negative infinity.
    #[inline]
    pub fn is_infinite(self) -> bool {
        Float::is_infinite(self.0)
    }

    /// The lower temperature, following the backing float's `min` behavior.
    #[inline]
    pub fn min(self, other: Self) -> Self {
        Self(Float::min(self.0, other.0))
    }

    /// The higher temperature, following the backing float's `max` behavior.
    #[inline]
    pub fn max(self, other: Self) -> Self {
        Self(Float::max(self.0, other.0))
    }

    /// Limit this temperature to inclusive bounds.
    ///
    /// # Panics
    /// Panics when `lower > upper` or either bound is NaN.
    #[inline]
    pub fn clamp(self, lower: Self, upper: Self) -> Self {
        Self(Float::clamp(self.0, lower.0, upper.0))
    }

    /// Checked clamp returning `None` when `lower > upper` or either bound is NaN.
    #[inline]
    pub fn try_clamp(self, lower: Self, upper: Self) -> Option<Self> {
        if lower <= upper {
            Some(Self(Float::clamp(self.0, lower.0, upper.0)))
        } else {
            None
        }
    }

    /// Check explicit inclusive, exclusive, or one-sided bounds.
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

    /// Fourth power of thermodynamic temperature, using the Kelvin origin (`σT⁴`).
    #[inline]
    pub fn fourth_power(self) -> Quantity<kinds::TemperatureFourthPower, F> {
        let squared = self.0 * self.0;
        Quantity::from_repr(squared * squared)
    }

    /// Compare using typed differences and Kelvin-relative tolerance.
    #[inline]
    pub fn is_close(
        self,
        other: Self,
        tolerance: Tolerance<Quantity<kinds::TemperatureDifference, F>>,
    ) -> bool {
        tolerance.is_close(Quantity::from_repr(self.0), Quantity::from_repr(other.0))
    }

    /// Format a temperature point in an explicit unit, including its offset.
    #[inline]
    pub fn display_in<P>(
        self,
        unit: TemperatureUnit<Temperature<P>, impl Copy>,
    ) -> DisplayIn<&'static str> {
        let symbol = unit.symbol;
        self.display_in_as(unit, symbol)
    }

    /// Format using a caller-supplied label.
    #[inline]
    pub fn display_in_as<P>(
        self,
        unit: TemperatureUnit<Temperature<P>, impl Copy>,
        symbol: &str,
    ) -> DisplayIn<&str> {
        DisplayIn::new(self.in_unit(unit).to_f64(), symbol)
    }

    /// Extract a temperature reading in Kelvin, Celsius, or Fahrenheit.
    #[inline(always)]
    pub fn in_unit<P>(self, unit: TemperatureUnit<Temperature<P>, impl Copy>) -> F {
        F::from_f64(unit.conversion().from_si(self.0.to_f64()))
    }
}

impl<F: RealScalar, S> TemperatureUnit<Temperature<F>, S> {
    /// Construct a temperature point from a reading in this unit.
    #[inline(always)]
    pub fn at(self, value: F) -> Temperature<F> {
        Temperature(F::from_f64(self.conversion().to_si(value.to_f64())))
    }
}

impl<F: RealScalar> FloatClassification for Temperature<F> {
    #[inline]
    fn is_finite(&self) -> bool {
        broomstick_core::Arithmetic::is_finite(self.0)
    }
    #[inline]
    fn is_nan(&self) -> bool {
        Float::is_nan(self.0)
    }
    #[inline]
    fn is_infinite(&self) -> bool {
        Float::is_infinite(self.0)
    }
}

impl<F: RealScalar> crate::ToleranceValue<Quantity<kinds::TemperatureDifference, F>>
    for Temperature<F>
{
    fn tolerance_error(
        self,
        other: Self,
        absolute: Quantity<kinds::TemperatureDifference, F>,
        relative: F,
    ) -> f64 {
        crate::tolerance::scaled_error(
            self.0.to_f64(),
            other.0.to_f64(),
            absolute.0.to_f64(),
            relative.to_f64(),
        )
    }
}

// ── Affine & Thermodynamic Arithmetic ────────────────────────────────────────

impl<R: ScalarMul> Mul for Temperature<R> {
    type Output = Quantity<kinds::TemperatureSquared, R>;

    #[inline]
    fn mul(self, rhs: Self) -> Self::Output {
        Quantity::from_repr(self.0.scalar_mul(rhs.0))
    }
}

impl<R: Sub<Output = R>> Sub for Temperature<R> {
    type Output = Quantity<kinds::TemperatureDifference, R>;

    #[inline]
    fn sub(self, rhs: Self) -> Self::Output {
        Quantity::from_repr(self.0 - rhs.0)
    }
}

impl<R: Add<Output = R>> Add<Quantity<kinds::TemperatureDifference, R>> for Temperature<R> {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Quantity<kinds::TemperatureDifference, R>) -> Self {
        Self(self.0 + rhs.0)
    }
}

impl<R: Add<Output = R>> Add<Temperature<R>> for Quantity<kinds::TemperatureDifference, R> {
    type Output = Temperature<R>;

    #[inline]
    fn add(self, rhs: Temperature<R>) -> Temperature<R> {
        Temperature(rhs.0 + self.0)
    }
}

impl<R: Sub<Output = R>> Sub<Quantity<kinds::TemperatureDifference, R>> for Temperature<R> {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Quantity<kinds::TemperatureDifference, R>) -> Self {
        Self(self.0 - rhs.0)
    }
}

impl<R: AddAssign> AddAssign<Quantity<kinds::TemperatureDifference, R>> for Temperature<R> {
    #[inline]
    fn add_assign(&mut self, rhs: Quantity<kinds::TemperatureDifference, R>) {
        self.0 += rhs.0;
    }
}

impl<R: SubAssign> SubAssign<Quantity<kinds::TemperatureDifference, R>> for Temperature<R> {
    #[inline]
    fn sub_assign(&mut self, rhs: Quantity<kinds::TemperatureDifference, R>) {
        self.0 -= rhs.0;
    }
}

impl<R: ScalarDiv> Div for Temperature<R> {
    type Output = Number<R>;

    #[inline]
    fn div(self, rhs: Self) -> Self::Output {
        Number::from_inner(self.0.scalar_div(rhs.0))
    }
}

impl<R: ScalarMul> Mul<Number<R>> for Temperature<R> {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Number<R>) -> Self {
        Self(self.0.scalar_mul(rhs.into_inner()))
    }
}

impl<R: ScalarMul> Mul<Temperature<R>> for Number<R> {
    type Output = Temperature<R>;

    #[inline]
    fn mul(self, rhs: Temperature<R>) -> Temperature<R> {
        Temperature(rhs.0.scalar_mul(self.into_inner()))
    }
}

impl<R: ScalarDiv> Div<Number<R>> for Temperature<R> {
    type Output = Self;

    #[inline]
    fn div(self, rhs: Number<R>) -> Self {
        Self(self.0.scalar_div(rhs.into_inner()))
    }
}

impl<R: ScalarMul> MulAssign<Number<R>> for Temperature<R> {
    #[inline]
    fn mul_assign(&mut self, rhs: Number<R>) {
        self.0 = self.0.scalar_mul(rhs.into_inner());
    }
}

impl<R: ScalarDiv> DivAssign<Number<R>> for Temperature<R> {
    #[inline]
    fn div_assign(&mut self, rhs: Number<R>) {
        self.0 = self.0.scalar_div(rhs.into_inner());
    }
}

// Ratio scaling on absolute temperature (Kelvin origin).
impl<R: ScalarMul> Mul<Quantity<kinds::Ratio, R>> for Temperature<R> {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Quantity<kinds::Ratio, R>) -> Self {
        Self(self.0.scalar_mul(rhs.0))
    }
}

impl<R: ScalarMul> Mul<Temperature<R>> for Quantity<kinds::Ratio, R> {
    type Output = Temperature<R>;

    #[inline]
    fn mul(self, rhs: Temperature<R>) -> Temperature<R> {
        Temperature(rhs.0.scalar_mul(self.0))
    }
}

impl<R: ScalarDiv> Div<Quantity<kinds::Ratio, R>> for Temperature<R> {
    type Output = Self;

    #[inline]
    fn div(self, rhs: Quantity<kinds::Ratio, R>) -> Self {
        Self(self.0.scalar_div(rhs.0))
    }
}

impl<R: ScalarMul> MulAssign<Quantity<kinds::Ratio, R>> for Temperature<R> {
    #[inline]
    fn mul_assign(&mut self, rhs: Quantity<kinds::Ratio, R>) {
        self.0 = self.0.scalar_mul(rhs.0);
    }
}

impl<R: ScalarDiv> DivAssign<Quantity<kinds::Ratio, R>> for Temperature<R> {
    #[inline]
    fn div_assign(&mut self, rhs: Quantity<kinds::Ratio, R>) {
        self.0 = self.0.scalar_div(rhs.0);
    }
}

// Registered thermodynamic products and quotients (e.g. HeatCapacity * Temperature -> Energy).
impl<K, R> Mul<Quantity<K, R>> for Temperature<R>
where
    K: ThermodynamicMulKind,
    K::Output: KindOutput<R>,
    R: ScalarMul,
{
    type Output = <K::Output as KindOutput<R>>::Value;

    #[inline]
    fn mul(self, rhs: Quantity<K, R>) -> Self::Output {
        <K::Output as KindOutput<R>>::from_repr(self.0.scalar_mul(rhs.0))
    }
}

impl<K, R> Mul<Temperature<R>> for Quantity<K, R>
where
    K: ThermodynamicMulKind,
    K::Output: KindOutput<R>,
    R: ScalarMul,
{
    type Output = <K::Output as KindOutput<R>>::Value;

    #[inline]
    fn mul(self, rhs: Temperature<R>) -> Self::Output {
        <K::Output as KindOutput<R>>::from_repr(self.0.scalar_mul(rhs.0))
    }
}

impl<K, R> Div<Temperature<R>> for Quantity<K, R>
where
    K: ThermodynamicDivKind,
    K::Output: KindOutput<R>,
    R: ScalarDiv,
{
    type Output = <K::Output as KindOutput<R>>::Value;

    #[inline]
    fn div(self, rhs: Temperature<R>) -> Self::Output {
        <K::Output as KindOutput<R>>::from_repr(self.0.scalar_div(rhs.0))
    }
}

macro_rules! impl_float_temperature {
    ($scalar:ty, $bits:ty) => {
        impl Temperature<$scalar> {
            /// Raw IEEE-754 bit pattern of the canonical kelvin scalar.
            #[inline]
            pub const fn to_bits(self) -> $bits {
                self.0.to_bits()
            }

            /// Reconstruct a temperature point from its canonical kelvin IEEE-754 bit pattern.
            #[inline]
            pub const fn from_bits(bits: $bits) -> Self {
                Self(<$scalar>::from_bits(bits))
            }

            /// Bitwise equality on the canonical kelvin representation.
            #[inline]
            pub const fn bits_eq(self, other: Self) -> bool {
                self.0.to_bits() == other.0.to_bits()
            }
        }

        impl Mul<$scalar> for Temperature<$scalar> {
            type Output = Self;
            #[inline]
            fn mul(self, rhs: $scalar) -> Self {
                Self(self.0 * rhs)
            }
        }

        impl Mul<Temperature<$scalar>> for $scalar {
            type Output = Temperature<$scalar>;
            #[inline]
            fn mul(self, rhs: Temperature<$scalar>) -> Self::Output {
                Temperature(self * rhs.0)
            }
        }

        impl Div<$scalar> for Temperature<$scalar> {
            type Output = Self;
            #[inline]
            fn div(self, rhs: $scalar) -> Self {
                Self(self.0 / rhs)
            }
        }

        impl MulAssign<$scalar> for Temperature<$scalar> {
            #[inline]
            fn mul_assign(&mut self, rhs: $scalar) {
                self.0 *= rhs;
            }
        }

        impl DivAssign<$scalar> for Temperature<$scalar> {
            #[inline]
            fn div_assign(&mut self, rhs: $scalar) {
                self.0 /= rhs;
            }
        }

        #[cfg(feature = "alloc")]
        impl crate::catalog::sealed::Sealed for Temperature<$scalar> {}

        #[cfg(feature = "alloc")]
        impl crate::CatalogQuantity for Temperature<$scalar> {
            fn parse_with_catalog(
                text: &str,
                _catalog: &crate::Catalog,
            ) -> Result<Self, crate::ParseQuantityError> {
                text.parse()
            }
        }

        #[cfg(feature = "alloc")]
        impl crate::RuntimeQuantity for Temperature<$scalar> {
            fn runtime_kind() -> core::any::TypeId {
                core::any::TypeId::of::<Temperature<f64>>()
            }

            fn runtime_dimension() -> crate::dimension::Dimension {
                crate::dimension::Dimension::TEMPERATURE
            }
        }

        #[cfg(feature = "alloc")]
        impl TryFrom<crate::RuntimeReading<'_>> for Temperature<$scalar> {
            type Error = crate::ParseQuantityError;

            fn try_from(value: crate::RuntimeReading<'_>) -> Result<Self, Self::Error> {
                value.try_quantity()
            }
        }

        #[cfg(feature = "alloc")]
        impl core::str::FromStr for Temperature<$scalar> {
            type Err = crate::ParseQuantityError;

            fn from_str(text: &str) -> Result<Self, Self::Err> {
                Self::from_parsed_si(crate::parsing::parse_temperature(text)?)
            }
        }

        #[cfg(feature = "serde")]
        impl serde::Serialize for Temperature<$scalar> {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                if !self.0.is_finite() {
                    return Err(serde::ser::Error::custom(
                        "cannot serialize a non-finite quantity",
                    ));
                }
                serializer.collect_str(self)
            }
        }

        #[cfg(feature = "serde")]
        impl<'de> serde::Deserialize<'de> for Temperature<$scalar> {
            fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                crate::serde_support::deserialize(deserializer, "temperature point")
            }
        }
    };
}

impl_float_temperature!(f32, u32);
impl_float_temperature!(f64, u64);

#[cfg(feature = "autodiff")]
impl<R, D> crate::differentiation::DualResult<D> for Temperature<R> {
    type Output = crate::differentiation::Dual<Self, D>;
    fn with_tangent(self, tangent: D) -> Self::Output {
        crate::differentiation::Dual::new(self, tangent)
    }
}

#[cfg(feature = "autodiff")]
impl<R> crate::differentiation::NumberTangent for Temperature<R> {
    type Inner = Self;
    fn number_tangent(self) -> Self {
        self
    }
}
