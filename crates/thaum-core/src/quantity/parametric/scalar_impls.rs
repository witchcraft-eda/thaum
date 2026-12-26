use core::ops::{Div, DivAssign, Mul, MulAssign, Range, RangeInclusive};

use broomstick_core::Magnitude;

use super::ops::UnitScaleScalar;
use super::{BuiltinLinearKind, LinearKind, Quantity, ReciprocalKind};
#[cfg(feature = "alloc")]
use crate::dimension::Dimension;
use crate::unit::UnitSpec;
use crate::{Number, PhysicalKind, Unit, UnitMul};

// ── Concrete Scalar Operations (preserves bare-literal precision inference) ──

macro_rules! impl_float_quantity {
    ($scalar:ty, $bits:ty, $is_f32:tt) => {
        impl<K: LinearKind> Quantity<K, $scalar> {
            /// Raw IEEE-754 bit pattern of the canonical SI scalar.
            #[inline]
            pub const fn to_bits(self) -> $bits {
                self.0.to_bits()
            }

            /// Reconstruct a quantity from its canonical SI IEEE-754 bit pattern.
            #[inline]
            pub const fn from_bits(bits: $bits) -> Self {
                Self::from_repr(<$scalar>::from_bits(bits))
            }

            /// Bitwise equality on the canonical SI representation (distinguishes `-0.0`/`+0.0` and compares NaN payloads).
            #[inline]
            pub const fn bits_eq(self, other: Self) -> bool {
                self.0.to_bits() == other.0.to_bits()
            }
        }

        impl<K> Mul<$scalar> for Quantity<K, $scalar> {
            type Output = Self;

            #[inline(always)]
            fn mul(self, rhs: $scalar) -> Self {
                Self::from_repr(self.0 * rhs)
            }
        }

        impl<K> Mul<Quantity<K, $scalar>> for $scalar {
            type Output = Quantity<K, $scalar>;

            #[inline(always)]
            fn mul(self, rhs: Quantity<K, $scalar>) -> Self::Output {
                Quantity::from_repr(self * rhs.0)
            }
        }

        impl<K> Div<$scalar> for Quantity<K, $scalar> {
            type Output = Self;

            #[inline(always)]
            fn div(self, rhs: $scalar) -> Self {
                Self::from_repr(self.0 / rhs)
            }
        }

        impl<K: ReciprocalKind> Div<Quantity<K, $scalar>> for $scalar {
            type Output = Quantity<K::Output, $scalar>;

            #[inline(always)]
            fn div(self, rhs: Quantity<K, $scalar>) -> Self::Output {
                Quantity::from_repr(self / rhs.0)
            }
        }

        impl<K> MulAssign<$scalar> for Quantity<K, $scalar> {
            #[inline(always)]
            fn mul_assign(&mut self, rhs: $scalar) {
                self.0 *= rhs;
            }
        }

        impl<K> DivAssign<$scalar> for Quantity<K, $scalar> {
            #[inline(always)]
            fn div_assign(&mut self, rhs: $scalar) {
                self.0 /= rhs;
            }
        }

        impl<K, S: UnitSpec> Mul<Unit<Quantity<K, $scalar>, S>> for $scalar {
            type Output = Quantity<K, $scalar>;

            #[inline(always)]
            fn mul(self, unit: Unit<Quantity<K, $scalar>, S>) -> Self::Output {
                Quantity::from_repr(self.scale_to_si(&unit))
            }
        }

        impl<K, S: UnitSpec> UnitMul<Quantity<K, $scalar>, S> for $scalar {
            type Output = Quantity<K, $scalar>;

            #[inline(always)]
            fn unit_mul(self, unit: Unit<Quantity<K, $scalar>, S>) -> Self::Output {
                self * unit
            }
        }

        impl<K: ReciprocalKind, S: UnitSpec> Div<Unit<Quantity<K, $scalar>, S>> for $scalar {
            type Output = Quantity<K::Output, $scalar>;

            #[inline(always)]
            fn div(self, unit: Unit<Quantity<K, $scalar>, S>) -> Self::Output {
                Quantity::from_repr(self.scale_from_si(&unit))
            }
        }

        impl<K, P, S: UnitSpec> Mul<Unit<Quantity<K, P>, S>> for Number<$scalar> {
            type Output = Quantity<K, $scalar>;

            #[inline(always)]
            fn mul(self, unit: Unit<Quantity<K, P>, S>) -> Self::Output {
                Quantity::from_repr(self.into_inner().scale_to_si(&unit))
            }
        }

        impl<K, P, S: UnitSpec> UnitMul<Quantity<K, P>, S> for Number<$scalar> {
            type Output = Quantity<K, $scalar>;

            #[inline(always)]
            fn unit_mul(self, unit: Unit<Quantity<K, P>, S>) -> Self::Output {
                self * unit
            }
        }

        impl<K: ReciprocalKind, P, S: UnitSpec> Div<Unit<Quantity<K, P>, S>> for Number<$scalar> {
            type Output = Quantity<K::Output, $scalar>;

            #[inline(always)]
            fn div(self, unit: Unit<Quantity<K, P>, S>) -> Self::Output {
                Quantity::from_repr(self.into_inner().scale_from_si(&unit))
            }
        }

        impl<K, S: UnitSpec> Mul<Unit<Quantity<K, $scalar>, S>> for RangeInclusive<$scalar> {
            type Output = RangeInclusive<Quantity<K, $scalar>>;

            #[inline]
            fn mul(self, unit: Unit<Quantity<K, $scalar>, S>) -> Self::Output {
                let (start, end) = self.into_inner();
                start * unit..=end * unit
            }
        }

        impl<K, S: UnitSpec> Mul<Unit<Quantity<K, $scalar>, S>> for Range<$scalar> {
            type Output = Range<Quantity<K, $scalar>>;

            #[inline]
            fn mul(self, unit: Unit<Quantity<K, $scalar>, S>) -> Self::Output {
                self.start * unit..self.end * unit
            }
        }

        impl<K: BuiltinLinearKind> crate::physical_quantity::sealed::Sealed
            for Quantity<K, $scalar>
        {
            const DIMENSION_EXPONENTS: [i16; 8] = K::DIMENSION.to_exponents();
        }

        // SAFETY: `Quantity<K, $scalar>` is `#[repr(transparent)]` over `$scalar` storing canonical SI.
        #[allow(unsafe_code)]
        unsafe impl<K: BuiltinLinearKind> crate::PhysicalQuantity<$scalar>
            for Quantity<K, $scalar>
        {
            const KIND: PhysicalKind = K::KIND;
            const KIND_NAME: &'static str = K::LABEL;

            #[inline(always)]
            fn into_field(self) -> $scalar {
                const {
                    assert!(
                        core::mem::size_of::<Quantity<K, $scalar>>()
                            == core::mem::size_of::<$scalar>()
                    );
                    assert!(
                        core::mem::align_of::<Quantity<K, $scalar>>()
                            == core::mem::align_of::<$scalar>()
                    );
                }
                self.0
            }

            #[inline(always)]
            fn from_field(value: $scalar) -> Self {
                Self::from_repr(value)
            }
        }

        #[cfg(feature = "alloc")]
        impl<K: BuiltinLinearKind> crate::catalog::sealed::Sealed for Quantity<K, $scalar> {}

        #[cfg(feature = "alloc")]
        impl<K: BuiltinLinearKind> crate::RuntimeQuantity for Quantity<K, $scalar> {
            fn runtime_kind() -> core::any::TypeId {
                core::any::TypeId::of::<Quantity<K, f64>>()
            }

            fn runtime_dimension() -> Dimension {
                K::DIMENSION
            }
        }

        #[cfg(feature = "alloc")]
        impl<K: BuiltinLinearKind> TryFrom<crate::RuntimeReading<'_>> for Quantity<K, $scalar> {
            type Error = crate::ParseQuantityError;

            fn try_from(value: crate::RuntimeReading<'_>) -> Result<Self, Self::Error> {
                value.try_quantity()
            }
        }

        #[cfg(feature = "alloc")]
        impl<K: BuiltinLinearKind> crate::PrefixedUnit for Quantity<K, $scalar> {
            const WIRE_BASE_UNIT: &'static str = K::WIRE_BASE_UNIT;
            const WIRE_PREFIXABLE: bool = K::WIRE_PREFIXABLE;
            const LABEL: &'static str = K::LABEL;

            #[inline]
            fn to_si_f64(self) -> f64 {
                self.0 as f64
            }

            #[inline]
            fn from_si_f64(si: f64) -> Self {
                Self::from_repr(si as $scalar)
            }

            fn dimension_exponents() -> [i16; 8] {
                K::DIMENSION.to_exponents()
            }

            fn wire_kind() -> core::any::TypeId {
                core::any::TypeId::of::<Quantity<K, f64>>()
            }

            fn parse_wire(text: &str) -> Result<Self, crate::ParseQuantityError> {
                text.parse()
            }

            fn format_wire(self) -> Result<alloc::string::String, &'static str> {
                impl_float_quantity!(@format_wire $is_f32, self, Self::WIRE_PREFIXABLE, Self::WIRE_BASE_UNIT)
            }
        }

        #[cfg(feature = "alloc")]
        impl<K: BuiltinLinearKind> core::str::FromStr for Quantity<K, $scalar> {
            type Err = crate::ParseQuantityError;

            fn from_str(text: &str) -> Result<Self, Self::Err> {
                let value =
                    crate::parsing::parse_with::<Self>(text, &crate::parsing::named_unit)?;
                Self::from_parsed_si(value)
            }
        }

        #[cfg(feature = "alloc")]
        impl<K: BuiltinLinearKind> crate::CatalogQuantity for Quantity<K, $scalar> {
            fn parse_with_catalog(
                text: &str,
                catalog: &crate::Catalog,
            ) -> Result<Self, crate::ParseQuantityError> {
                let value = crate::parsing::parse_with::<Self>(text, &|name| catalog.resolve(name))?;
                Self::from_parsed_si(value)
            }
        }

        #[cfg(feature = "alloc")]
        impl<K: BuiltinLinearKind> crate::CatalogUnit for Quantity<K, $scalar> {
            fn make_definition(
                symbol: &str,
                name: &str,
                scale: crate::UnitScale,
            ) -> Result<crate::UnitDefinition<Self>, crate::CatalogError> {
                crate::UnitDefinition::from_parts(symbol, name, scale, K::DIMENSION)
            }
        }

        #[cfg(feature = "serde")]
        impl<K: BuiltinLinearKind> serde::Serialize for Quantity<K, $scalar> {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                crate::serde_prefixed::serialize(self, serializer)
            }
        }

        #[cfg(feature = "serde")]
        impl<'de, K: BuiltinLinearKind> serde::Deserialize<'de> for Quantity<K, $scalar> {
            fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                crate::serde_support::deserialize(deserializer, K::LABEL)
            }
        }
    };
    (@format_wire true, $self:expr, $prefixable:expr, $base:expr) => {{
        let si: f32 = $self.0;
        if !si.is_finite() {
            return Err("cannot serialize a non-finite quantity");
        }
        if $prefixable {
            crate::prefixed::format_ascii_prefixed_f32(si, $base)
        } else {
            let v = if si == 0.0 { 0.0_f32 } else { si };
            Ok(alloc::format!("{v} {}", $base))
        }
    }};
    (@format_wire false, $self:expr, $prefixable:expr, $base:expr) => {{
        let si: f64 = $self.0;
        if !si.is_finite() {
            return Err("cannot serialize a non-finite quantity");
        }
        if $prefixable {
            crate::prefixed::format_ascii_prefixed(si, $base)
        } else {
            let v = if si == 0.0 { 0.0_f64 } else { si };
            Ok(alloc::format!("{v} {}", $base))
        }
    }};
}

impl_float_quantity!(f32, u32, true);
impl_float_quantity!(f64, u64, false);

// ── Integer (exact / DBU) quantity support ───────────────────────────────────

/// Backing scalar with sign predicates and absolute value (floats and signed integers).
#[doc(hidden)]
pub trait SignedScalar: Copy {
    fn abs_scalar(self) -> Self;
    fn is_positive_scalar(self) -> bool;
    fn is_non_negative_scalar(self) -> bool;
    fn is_negative_scalar(self) -> bool;
}

macro_rules! impl_signed_float {
    ($f:ty) => {
        impl SignedScalar for $f {
            #[inline]
            fn abs_scalar(self) -> Self {
                Magnitude::abs(self)
            }
            #[inline]
            fn is_positive_scalar(self) -> bool {
                self > 0.0
            }
            #[inline]
            fn is_non_negative_scalar(self) -> bool {
                self >= 0.0
            }
            #[inline]
            fn is_negative_scalar(self) -> bool {
                self < 0.0
            }
        }
    };
}

macro_rules! impl_signed_int {
    ($i:ty) => {
        impl SignedScalar for $i {
            #[inline]
            fn abs_scalar(self) -> Self {
                self.abs()
            }
            #[inline]
            fn is_positive_scalar(self) -> bool {
                self > 0
            }
            #[inline]
            fn is_non_negative_scalar(self) -> bool {
                self >= 0
            }
            #[inline]
            fn is_negative_scalar(self) -> bool {
                self < 0
            }
        }
    };
}

impl_signed_float!(f32);
impl_signed_float!(f64);
impl_signed_int!(i32);
impl_signed_int!(i64);

impl<K: LinearKind, R: SignedScalar> Quantity<K, R> {
    /// Magnitude with the same quantity kind.
    #[inline]
    pub fn abs(self) -> Self {
        Self::from_repr(self.0.abs_scalar())
    }

    /// True if strictly greater than zero (`self > 0`).
    #[inline]
    pub fn is_positive(self) -> bool {
        self.0.is_positive_scalar()
    }

    /// True if greater than or equal to zero (`self >= 0`).
    #[inline]
    pub fn is_non_negative(self) -> bool {
        self.0.is_non_negative_scalar()
    }

    /// True if strictly less than zero (`self < 0`).
    #[inline]
    pub fn is_negative(self) -> bool {
        self.0.is_negative_scalar()
    }
}

/// Backing signed integer scalar for exact/DBU quantities (`i32`, `i64`).
#[doc(hidden)]
pub trait IntScalar: Copy + Sized {
    fn checked_add_int(self, rhs: Self) -> Option<Self>;
    fn checked_sub_int(self, rhs: Self) -> Option<Self>;
    fn saturating_add_int(self, rhs: Self) -> Self;
    fn saturating_sub_int(self, rhs: Self) -> Self;
}

impl<K: LinearKind, I: IntScalar> Quantity<K, I> {
    /// Construct an exact integer quantity from its raw integer coordinate.
    #[inline]
    pub const fn from_raw(value: I) -> Self {
        Self::from_repr(value)
    }

    /// Extract the raw integer coordinate.
    #[inline]
    pub const fn raw(self) -> I
    where
        I: Copy,
    {
        self.0
    }

    /// Checked addition, returning `None` on integer overflow.
    #[inline]
    pub fn checked_add(self, rhs: Self) -> Option<Self> {
        self.0.checked_add_int(rhs.0).map(Self::from_repr)
    }

    /// Checked subtraction, returning `None` on integer overflow.
    #[inline]
    pub fn checked_sub(self, rhs: Self) -> Option<Self> {
        self.0.checked_sub_int(rhs.0).map(Self::from_repr)
    }

    /// Saturating addition, clamping at the integer type's bounds on overflow.
    #[inline]
    pub fn saturating_add(self, rhs: Self) -> Self {
        Self::from_repr(self.0.saturating_add_int(rhs.0))
    }

    /// Saturating subtraction, clamping at the integer type's bounds on overflow.
    #[inline]
    pub fn saturating_sub(self, rhs: Self) -> Self {
        Self::from_repr(self.0.saturating_sub_int(rhs.0))
    }
}

macro_rules! impl_int_quantity {
    ($int:ty) => {
        impl IntScalar for $int {
            #[inline]
            fn checked_add_int(self, rhs: Self) -> Option<Self> {
                self.checked_add(rhs)
            }
            #[inline]
            fn checked_sub_int(self, rhs: Self) -> Option<Self> {
                self.checked_sub(rhs)
            }
            #[inline]
            fn saturating_add_int(self, rhs: Self) -> Self {
                self.saturating_add(rhs)
            }
            #[inline]
            fn saturating_sub_int(self, rhs: Self) -> Self {
                self.saturating_sub(rhs)
            }
        }

        impl<K> Mul<$int> for Quantity<K, $int> {
            type Output = Self;
            #[inline]
            fn mul(self, rhs: $int) -> Self {
                Self::from_repr(self.0 * rhs)
            }
        }

        impl<K> Mul<Quantity<K, $int>> for $int {
            type Output = Quantity<K, $int>;
            #[inline]
            fn mul(self, rhs: Quantity<K, $int>) -> Self::Output {
                Quantity::from_repr(self * rhs.0)
            }
        }

        impl<K> Div<$int> for Quantity<K, $int> {
            type Output = Self;
            #[inline]
            fn div(self, rhs: $int) -> Self {
                Self::from_repr(self.0 / rhs)
            }
        }

        impl<K> MulAssign<$int> for Quantity<K, $int> {
            #[inline]
            fn mul_assign(&mut self, rhs: $int) {
                self.0 *= rhs;
            }
        }

        impl<K> DivAssign<$int> for Quantity<K, $int> {
            #[inline]
            fn div_assign(&mut self, rhs: $int) {
                self.0 /= rhs;
            }
        }
    };
}

impl_int_quantity!(i32);
impl_int_quantity!(i64);
