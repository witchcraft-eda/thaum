use core::marker::PhantomData;

/// Return an exact decimal denominator for sub-unit powers of ten.
pub const fn pow10_exact(exp: u8) -> Option<f64> {
    match exp {
        1 => Some(1e1),
        2 => Some(1e2),
        3 => Some(1e3),
        4 => Some(1e4),
        5 => Some(1e5),
        6 => Some(1e6),
        7 => Some(1e7),
        8 => Some(1e8),
        9 => Some(1e9),
        10 => Some(1e10),
        11 => Some(1e11),
        12 => Some(1e12),
        13 => Some(1e13),
        14 => Some(1e14),
        15 => Some(1e15),
        16 => Some(1e16),
        17 => Some(1e17),
        18 => Some(1e18),
        19 => Some(1e19),
        20 => Some(1e20),
        21 => Some(1e21),
        22 => Some(1e22),
        _ => None,
    }
}

pub(crate) const fn inv_scale_for_exact_pow10(pow10: i16) -> Option<f64> {
    if pow10 >= -22 && pow10 <= -1 {
        pow10_exact((-pow10) as u8)
    } else {
        None
    }
}

pub(crate) const fn is_exact_pow10_f64(value: f64) -> bool {
    matches!(
        value,
        1e1 | 1e2
            | 1e3
            | 1e4
            | 1e5
            | 1e6
            | 1e7
            | 1e8
            | 1e9
            | 1e10
            | 1e11
            | 1e12
            | 1e13
            | 1e14
            | 1e15
            | 1e16
            | 1e17
            | 1e18
            | 1e19
            | 1e20
            | 1e21
            | 1e22
    )
}

pub(crate) const fn exact_pow10_product(a: f64, b: f64) -> Option<f64> {
    let prod = a * b;
    if prod <= 1e22 && is_exact_pow10_f64(prod) {
        Some(prod)
    } else {
        None
    }
}

pub(crate) const fn exact_pow10_quotient(num: f64, den: f64) -> Option<f64> {
    if num > den {
        let q = num / den;
        if q <= 1e22 && is_exact_pow10_f64(q) {
            return Some(q);
        }
    }
    None
}

mod scale;
pub(crate) use scale::prefix_threshold;
pub use scale::{AffineScale, LinearScale, scale_from_prefix_exact, scale_to_prefix_exact};

/// Keep the same rounding for parsed expressions and typed unit arithmetic.
/// Each operand carries its SI multiplier and, when exact, a decimal divisor.
pub(crate) const fn combine_scales(
    (left, left_inv): (f64, Option<f64>),
    (right, right_inv): (f64, Option<f64>),
    divide: bool,
) -> (f64, Option<f64>) {
    if divide {
        let inv = match (left_inv, right_inv) {
            (Some(a), None) if right == 1.0 => Some(a),
            (Some(a), None) if is_exact_pow10_f64(right) => exact_pow10_product(a, right),
            (Some(a), Some(b)) => exact_pow10_quotient(a, b),
            (None, None) if left == 1.0 && is_exact_pow10_f64(right) => Some(right),
            (None, None) if is_exact_pow10_f64(left) && is_exact_pow10_f64(right) => {
                exact_pow10_quotient(right, left)
            }
            _ => None,
        };
        let s = match inv {
            Some(d) => 1.0 / d,
            None => match (left_inv, right_inv) {
                (None, Some(b)) => left * b,
                (Some(a), Some(b)) => b / a,
                (Some(a), None) => 1.0 / (a * right),
                (None, None) => left / right,
            },
        };
        (s, inv)
    } else {
        let inv = match (left_inv, right_inv) {
            (Some(a), Some(b)) => exact_pow10_product(a, b),
            (Some(a), None) if right == 1.0 => Some(a),
            (Some(a), None) if is_exact_pow10_f64(right) => exact_pow10_quotient(a, right),
            (None, Some(b)) if left == 1.0 => Some(b),
            (None, Some(b)) if is_exact_pow10_f64(left) => exact_pow10_quotient(b, left),
            _ => None,
        };
        let s = match inv {
            Some(d) => 1.0 / d,
            None => match (left_inv, right_inv) {
                (Some(a), None) => right / a,
                (None, Some(b)) => left / b,
                _ => left * right,
            },
        };
        (s, inv)
    }
}

mod custom;
pub use custom::{custom_scale, custom_unit};
mod spec;
pub use spec::{Compound, Defined, Entry, Named, RuntimeScale, StaticUnit, UnitSpec, markers};

/// A measurement unit for a particular quantity kind.
///
/// Multiply a number by a unit to construct a quantity, then call `in_unit`
/// to read it in another unit.
///
/// Unit expressions preserve their quantity type, so `mole / liter` is a unit
/// of molar concentration and cannot be passed to a time's `in_unit` method.
/// When combined with a quantity or `Number`, a unit preserves that value's
/// precision and differentiation representation. Its import namespace determines
/// the precision of a bare literal construction such as `2.0 * meter`.
/// Conversion uses an f64 scale, then rounds to the value precision.
///
/// Dividing a quantity by a unit of the same kind returns `Number`. Use
/// `.in_unit(unit)` to extract an ordinary primitive instead.
///
/// ```
/// # extern crate thaum_core as thaum;
/// use thaum::f64::*;
/// let length = 2.0 * meter;
/// assert_eq!((length / centimeter).into_inner(), 200.0);
/// ```
///
/// Quantity values still require matching representations.
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// let _ = (2.0 * thaum::f32::meter) / (1.0 * thaum::f64::second);
/// ```
///
/// Affine point units require explicit construction.
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::f64::*;
/// let _ = 2.0_f64 * celsius;
/// ```
///
/// Built-in linear units and their products occupy zero bytes. Use [`Self::erase`]
/// when a runtime decision needs a common representation. To accept any
/// compatible scale as an argument, use `Unit<Q, impl UnitSpec>`.
///
/// ```
/// # extern crate thaum_core as thaum;
/// use thaum::{Unit, f64::*};
/// let choices: [Unit<Length>; 2] = [meter.erase(), centimeter.erase()];
/// assert_eq!((2.0 * meter).in_unit(choices[1]), 200.0);
/// ```
#[derive(Debug)]
pub struct Unit<Q, S = RuntimeScale> {
    pub(crate) spec: S,
    quantity: PhantomData<fn() -> Q>,
}

impl<Q, S: Copy> Copy for Unit<Q, S> {}
impl<Q, S: Clone> Clone for Unit<Q, S> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            spec: self.spec.clone(),
            quantity: PhantomData,
        }
    }
}

impl<R, S: Copy> Unit<crate::Quantity<crate::kinds::Pressure, R>, S> {
    /// Use the same scale for a signed pressure difference.
    pub const fn difference(self) -> Unit<crate::Quantity<crate::kinds::PressureDifference, R>, S> {
        self.retype()
    }
}
impl<R, S: Copy> Unit<crate::Quantity<crate::kinds::VelocitySquared, R>, S> {
    /// Express this scale as a unit of `SpecificEnthalpy`.
    pub const fn enthalpy(self) -> Unit<crate::Quantity<crate::kinds::SpecificEnthalpy, R>, S> {
        self.retype()
    }
    /// Express this scale as a unit of `SpecificInternalEnergy`.
    pub const fn internal_energy(
        self,
    ) -> Unit<crate::Quantity<crate::kinds::SpecificInternalEnergy, R>, S> {
        self.retype()
    }
    /// Express this scale as a unit of `HeatingValue`.
    pub const fn heating_value(self) -> Unit<crate::Quantity<crate::kinds::HeatingValue, R>, S> {
        self.retype()
    }
}

impl<R, S: Copy> Unit<crate::Quantity<crate::kinds::SpecificHeatCapacity, R>, S> {
    /// Express this scale as a unit of `SpecificEntropy`.
    pub const fn entropy(self) -> Unit<crate::Quantity<crate::kinds::SpecificEntropy, R>, S> {
        self.retype()
    }
    /// Express this scale as a unit of `SpecificGasConstant`.
    pub const fn gas_constant(
        self,
    ) -> Unit<crate::Quantity<crate::kinds::SpecificGasConstant, R>, S> {
        self.retype()
    }
}

impl<Q, E: Entry> Unit<Q, Named<E>> {
    pub(crate) const fn named() -> Self {
        Self::from_spec(Named::new())
    }
}

impl<Q, S> Unit<Q, S> {
    pub(crate) const fn from_spec(spec: S) -> Self {
        Self {
            spec,
            quantity: PhantomData,
        }
    }

    const fn retype<K>(self) -> Unit<K, S>
    where
        S: Copy,
    {
        Unit::from_spec(self.spec)
    }
}

impl<Q, S: UnitSpec> Unit<Q, S> {
    /// Retain the numeric conversion and any exact definition, discarding the
    /// expression type. Use `display_in_as` for a runtime-selected label.
    #[inline(always)]
    pub fn erase(self) -> Unit<Q> {
        Unit::from_spec(RuntimeScale {
            factors: self.spec.factors(),
            #[cfg(feature = "exact")]
            certified: self.spec.certified(),
        })
    }

    #[cfg_attr(not(feature = "alloc"), allow(dead_code))]
    #[inline(always)]
    pub(crate) fn scale(&self) -> f64 {
        self.spec.factors().0
    }

    /// The operation that converts a raw reading to canonical SI.
    #[inline(always)]
    pub fn conversion(&self) -> LinearScale {
        LinearScale::from_factors(self.spec.factors())
    }

    #[inline(always)]
    pub(crate) fn scale_to_si(&self, value: f64) -> f64 {
        self.conversion().apply(value)
    }

    #[inline(always)]
    pub(crate) fn scale_from_si(&self, si: f64) -> f64 {
        self.conversion().inverse().apply(si)
    }
}

/// A temperature point unit, including its offset from absolute zero.
///
/// Use `celsius.at(20.0)` to construct a point and `point.in_unit(celsius)`
/// to extract a reading. Differences use linear units such as `delta_kelvin`.
/// Point units do not participate in multiplication or compound unit expressions.
#[derive(Debug)]
pub struct TemperatureUnit<Q, S = ()> {
    pub(crate) symbol: &'static str,
    pub(crate) scale: LinearScale,
    pub(crate) offset: f64,
    #[cfg(feature = "exact")]
    pub(crate) certified: Option<(crate::exact::Scale, crate::exact::Scale)>,
    quantity: PhantomData<fn() -> (Q, S)>,
}

impl<Q, S> Copy for TemperatureUnit<Q, S> {}
impl<Q, S> Clone for TemperatureUnit<Q, S> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

/// A named temperature scale with a corresponding unit of differences.
pub trait TemperatureScale: Copy {
    /// Static linear unit for temperature differences on this scale.
    type Difference: StaticUnit;

    #[doc(hidden)]
    const UNIT: TemperatureUnit<(), Self>;
}

impl<Q, S> TemperatureUnit<Q, S> {
    /// The conversion from this point unit to kelvin.
    #[inline(always)]
    pub const fn conversion(&self) -> AffineScale {
        AffineScale {
            linear: self.scale,
            offset: self.offset,
        }
    }

    /// Retain the origin and scale when selecting a point unit at runtime.
    #[inline(always)]
    pub const fn erase(self) -> TemperatureUnit<Q> {
        self.retype()
    }

    #[inline(always)]
    pub(crate) const fn retype<K, R>(self) -> TemperatureUnit<K, R> {
        TemperatureUnit {
            symbol: self.symbol,
            scale: self.scale,
            offset: self.offset,
            #[cfg(feature = "exact")]
            certified: self.certified,
            quantity: PhantomData,
        }
    }

    pub(crate) const fn new(scale: f64, offset: f64, symbol: &'static str) -> Self {
        Self {
            symbol,
            scale: LinearScale::Multiply(scale),
            offset,
            #[cfg(feature = "exact")]
            certified: None,
            quantity: PhantomData,
        }
    }

    pub(crate) const fn with_definition(
        mut self,
        scale: (u128, u128, i16, i16),
        offset: (u128, u128, i16, i16),
    ) -> Self {
        if let (1, 1, exponent, 0) = scale
            && let Some(divisor) = inv_scale_for_exact_pow10(exponent)
        {
            self.scale = LinearScale::Divide(divisor);
        }
        #[cfg(feature = "exact")]
        {
            Self {
                certified: Some((
                    crate::exact::Scale::exact(scale.0, scale.1, scale.2, scale.3),
                    crate::exact::Scale::exact(offset.0, offset.1, offset.2, offset.3),
                )),
                ..self
            }
        }
        #[cfg(not(feature = "exact"))]
        {
            let _ = (scale, offset);
            self
        }
    }
}

/// Dispatch for a unit on the left of multiplication, including generic families.
#[doc(hidden)]
pub trait UnitMul<U, S = RuntimeScale> {
    type Output;
    fn unit_mul(self, unit: Unit<U, S>) -> Self::Output;
}

/// Dispatch for a unit on the left of division, including generic families.
#[doc(hidden)]
pub trait UnitDiv<U, S = RuntimeScale> {
    type Output;
    fn unit_div(self, unit: Unit<U, S>) -> Self::Output;
}

impl<U, S: UnitSpec, R: UnitMul<U, S>> core::ops::Mul<R> for Unit<U, S> {
    type Output = R::Output;

    #[inline(always)]
    fn mul(self, rhs: R) -> Self::Output {
        rhs.unit_mul(self)
    }
}

impl<U, S: UnitSpec, R: UnitDiv<U, S>> core::ops::Div<R> for Unit<U, S> {
    type Output = R::Output;

    #[inline(always)]
    fn div(self, rhs: R) -> Self::Output {
        rhs.unit_div(self)
    }
}
