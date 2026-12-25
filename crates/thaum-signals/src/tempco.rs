#[cfg(feature = "alloc")]
use alloc::{format, string::String};
use core::fmt;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};
#[cfg(feature = "alloc")]
use core::str::FromStr;
#[cfg(feature = "alloc")]
use thaum::ParseQuantityError;
use thaum::f64::{InverseTemperature, TemperatureDifference, delta_kelvin, reciprocal_kelvin};
use thaum::format::normalize_zero;
use thaum::{FloatClassification, Ppm, Zero};

/// Temperature coefficient in parts per million per degree Celsius (`ppm/degC`, equivalent to `ppm/K`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct TempCoPpm(f64);

impl TempCoPpm {
    /// Zero temperature coefficient (`0 ppm/degC`).
    pub const ZERO: Self = Self(0.0);

    /// Construct from a temperature coefficient in `ppm/degC` (equivalently `ppm/K`).
    #[inline]
    pub const fn new(ppm_per_deg_c: f64) -> Self {
        Self(ppm_per_deg_c)
    }

    /// Construct from an `f32` value in `ppm/degC`, widening to `f64`.
    #[inline]
    pub const fn from_f32(ppm_per_deg_c: f32) -> Self {
        Self(ppm_per_deg_c as f64)
    }

    /// Return the temperature coefficient in `ppm/degC`.
    #[inline]
    pub const fn value(self) -> f64 {
        self.0
    }

    /// Return the temperature coefficient in `ppm/degC`, narrowed to `f32`.
    #[inline]
    pub const fn to_f32(self) -> f32 {
        self.0 as f32
    }

    /// Convert from an [`InverseTemperature`] (`1/K`), scaling by `1e6`.
    #[inline]
    pub fn from_inverse_temperature(inv_t: InverseTemperature) -> Self {
        Self(inv_t.in_unit(reciprocal_kelvin) * 1e6)
    }

    /// Convert to an [`InverseTemperature`] (`1/K`), dividing by `1e6`.
    #[inline]
    pub fn to_inverse_temperature(self) -> InverseTemperature {
        (self.0 / 1e6) * reciprocal_kelvin
    }

    /// Return `true` if the underlying value is neither infinite nor `NaN`.
    #[inline]
    pub fn is_finite(self) -> bool {
        self.0.is_finite()
    }

    /// Return the absolute value of `self`.
    #[inline]
    pub fn abs(self) -> Self {
        Self(self.0.abs())
    }

    /// Return the minimum of `self` and `other`, following [`f64::min`] semantics.
    #[inline]
    pub fn min(self, other: Self) -> Self {
        Self(self.0.min(other.0))
    }

    /// Return the maximum of `self` and `other`, following [`f64::max`] semantics.
    #[inline]
    pub fn max(self, other: Self) -> Self {
        Self(self.0.max(other.0))
    }
}

impl Zero for TempCoPpm {
    const ZERO: Self = Self(0.0);

    #[inline]
    fn is_zero(&self) -> bool {
        self.0 == 0.0
    }
}

impl FloatClassification for TempCoPpm {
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

impl broomstick_core::Coordinate for TempCoPpm {
    type Repr = f64;

    #[inline]
    fn into_scalar(self) -> f64 {
        self.0
    }

    #[inline]
    fn from_scalar(value: f64) -> Self {
        Self(value)
    }
}

impl thaum::Coordinate for TempCoPpm {
    type Scalar = f64;
}

impl Add for TempCoPpm {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0)
    }
}

impl Sub for TempCoPpm {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self(self.0 - rhs.0)
    }
}

impl AddAssign for TempCoPpm {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.0 += rhs.0;
    }
}

impl SubAssign for TempCoPpm {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.0 -= rhs.0;
    }
}

impl Neg for TempCoPpm {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self(-self.0)
    }
}

impl Mul<f64> for TempCoPpm {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f64) -> Self {
        Self(self.0 * rhs)
    }
}

impl Mul<TempCoPpm> for f64 {
    type Output = TempCoPpm;
    #[inline]
    fn mul(self, rhs: TempCoPpm) -> TempCoPpm {
        TempCoPpm(self * rhs.0)
    }
}

impl MulAssign<f64> for TempCoPpm {
    #[inline]
    fn mul_assign(&mut self, rhs: f64) {
        self.0 *= rhs;
    }
}

impl Div<f64> for TempCoPpm {
    type Output = Self;
    #[inline]
    fn div(self, rhs: f64) -> Self {
        Self(self.0 / rhs)
    }
}

impl DivAssign<f64> for TempCoPpm {
    #[inline]
    fn div_assign(&mut self, rhs: f64) {
        self.0 /= rhs;
    }
}

/// Apply a temperature coefficient across a temperature change: `(ppm/K) * ΔK = ppm`.
impl Mul<TemperatureDifference> for TempCoPpm {
    type Output = Ppm;
    #[inline]
    fn mul(self, rhs: TemperatureDifference) -> Ppm {
        Ppm::new(self.0 * rhs.in_unit(delta_kelvin))
    }
}

impl Mul<TempCoPpm> for TemperatureDifference {
    type Output = Ppm;
    #[inline]
    fn mul(self, rhs: TempCoPpm) -> Ppm {
        Ppm::new(self.in_unit(delta_kelvin) * rhs.0)
    }
}

impl fmt::Display for TempCoPpm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&normalize_zero(self.0), f)?;
        f.write_str(" ppm/degC")
    }
}

#[cfg(feature = "alloc")]
impl FromStr for TempCoPpm {
    type Err = ParseQuantityError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let (v, unit) = thaum::parsing::split_quantity(text)?;
        let compact: String = unit
            .chars()
            .filter(|c| !c.is_whitespace())
            .flat_map(|c| match c {
                '℃' => ['°', 'C'].into_iter().take(2),
                other => [other, '\0'].into_iter().take(1),
            })
            .collect();
        let lo = compact.to_ascii_lowercase();
        match lo.as_str() {
            "ppm/degc" | "ppm/c" | "ppm/°c" | "ppm/k" | "ppm/delta_degc" | "ppm/delta_k"
            | "ppm/Δk" | "ppm/Δ°c" | "ppm/δk" | "ppm/δ°c" => Ok(Self(v)),
            "%/degc" | "%/c" | "%/°c" | "%/k" | "pct/degc" | "pct/c" | "pct/°c" | "pct/k" => {
                let scaled = v * 1e4;
                if !scaled.is_finite() {
                    return Err(ParseQuantityError::new(
                        "quantity is outside the representable range",
                    ));
                }
                Ok(Self(scaled))
            }
            _ => Err(ParseQuantityError::new(format!(
                "expected temperature coefficient (ppm/degC), found units '{unit}'"
            ))),
        }
    }
}

#[cfg(feature = "serde")]
impl serde::Serialize for TempCoPpm {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if !self.0.is_finite() {
            return Err(serde::ser::Error::custom(
                "cannot serialize a non-finite temperature coefficient value",
            ));
        }
        serializer.collect_str(self)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for TempCoPpm {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        thaum::serde_prefixed::deserialize_quantity(deserializer, "temperature coefficient")
    }
}
