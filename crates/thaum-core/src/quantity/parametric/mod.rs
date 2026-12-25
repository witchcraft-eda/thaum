//! Parametric physical quantities `Quantity<K, R = f64>` and nominal kind algebra.
//!
//! All built-in linear quantities in [`crate::f64`] and [`crate::f32`] are type aliases
//! of [`Quantity<K, f64>`] and [`Quantity<K, f32>`], with `K` drawn from [`kinds`].
//! Downstream crates can define their own nominal kinds via [`crate::define_quantity!`].

use core::cmp::Ordering;
use core::fmt;
use core::hash::{Hash, Hasher};
use core::marker::PhantomData;

use crate::dimension::Dimension;
use crate::unit::{Compound, LinearScale, UnitSpec};
use crate::{Number, PhysicalKind, RealScalar, Unit};

pub(crate) mod sealed_kind {
    pub trait Sealed {}
}

/// Metadata for a nominal linear quantity kind `K` used in [`Quantity<K, R>`].
///
/// Built-in kinds live in [`crate::kinds`]. Downstream crates may implement this trait
/// (or use [`crate::define_quantity!`]) to introduce custom nominal kinds with full
/// additive, scaling, tolerance, and accumulation support.
pub trait LinearKind: 'static {
    /// Rust type name used in `Debug` output (e.g. `"Length"`).
    const NAME: &'static str;
    /// Human-readable lowercase name used in diagnostics (e.g. `"length"`).
    const LABEL: &'static str;
    /// Canonical SI unit spelling used by `Display` (e.g. `"m"`, `"ohm"`, `"s^-1"`).
    const SI_UNIT: &'static str;
    /// Preferred human-readable SI symbol for [`Quantity::display_si`] (e.g. `"Ω"`, `"Hz"`).
    const DISPLAY_SYMBOL: &'static str = Self::SI_UNIT;
    /// Canonical ASCII wire-format base unit symbol (e.g. `"ohm"`, `"Hz"`).
    const WIRE_BASE_UNIT: &'static str = Self::SI_UNIT;
    /// Whether SI engineering prefixes attach directly to [`Self::WIRE_BASE_UNIT`].
    const WIRE_PREFIXABLE: bool = false;
    /// Physical dimension in the SI + angle + luminous intensity basis.
    const DIMENSION: Dimension = Dimension::DIMENSIONLESS;
}

/// Sealed marker for built-in registry kinds with a [`PhysicalKind`] variant.
pub trait BuiltinLinearKind: LinearKind + sealed_kind::Sealed {
    /// Runtime [`PhysicalKind`] tag identifying this built-in quantity kind.
    const KIND: PhysicalKind;
}

/// Registered nominal multiplication `Self * Rhs -> Output`.
#[diagnostic::on_unimplemented(
    message = "cannot multiply `{Self}` by `{Rhs}`",
    label = "no registered physical product for `{Self}` * `{Rhs}`",
    note = "equal dimensions alone do not define a nominal product; convert explicitly if intended"
)]
pub trait MulKind<Rhs> {
    /// Resulting kind produced by multiplying `Self` by `Rhs`.
    type Output;
}

/// Registered nominal division `Self / Rhs -> Output`.
#[diagnostic::on_unimplemented(
    message = "cannot divide `{Self}` by `{Rhs}`",
    label = "no registered physical quotient for `{Self}` / `{Rhs}`",
    note = "equal dimensions alone do not define a nominal quotient; convert explicitly if intended"
)]
pub trait DivKind<Rhs> {
    /// Resulting kind produced by dividing `Self` by `Rhs`.
    type Output;
}

/// Registered reciprocal `1 / Self -> Output`.
#[diagnostic::on_unimplemented(
    message = "no registered reciprocal for `{Self}`",
    label = "cannot divide a dimensionless scalar by `{Self}`"
)]
pub trait ReciprocalKind {
    /// Resulting kind produced by taking the reciprocal `1 / Self`.
    type Output: LinearKind;
}

/// Registered square root `sqrt(Self) -> Output`.
#[diagnostic::on_unimplemented(
    message = "no registered square root for `{Self}`",
    label = "`{Self}` does not have a registered square-root quantity kind"
)]
pub trait SqrtKind {
    /// Resulting kind produced by taking the square root of `Self`.
    type Output: LinearKind;
}

/// Registered thermodynamic multiplication `Self * Temperature -> Output`.
#[diagnostic::on_unimplemented(
    message = "cannot multiply `{Self}` by absolute `Temperature`",
    label = "no registered thermodynamic product for `{Self}` * `Temperature`"
)]
pub trait ThermodynamicMulKind {
    /// Resulting kind produced by multiplying `Self` by absolute `Temperature`.
    type Output: LinearKind;
}

/// Registered thermodynamic division `Self / Temperature -> Output`.
#[diagnostic::on_unimplemented(
    message = "cannot divide `{Self}` by absolute `Temperature`",
    label = "no registered thermodynamic quotient for `{Self}` / `Temperature`"
)]
pub trait ThermodynamicDivKind {
    /// Resulting kind produced by dividing `Self` by absolute `Temperature`.
    type Output: LinearKind;
}

/// Registered dot-product component multiplication `Self · Rhs -> Output`.
#[cfg(feature = "linear")]
#[diagnostic::on_unimplemented(
    message = "no registered dot product between `{Self}` and `{Rhs}`",
    label = "cannot form dot product of `{Self}` and `{Rhs}`"
)]
pub trait DotKind<Rhs> {
    /// Resulting kind of each dot-product component `Self · Rhs`.
    type Output: LinearKind;
}

/// Registered cross-product component multiplication `Self × Rhs -> Output`.
#[cfg(feature = "linear")]
#[diagnostic::on_unimplemented(
    message = "no registered cross product between `{Self}` and `{Rhs}`",
    label = "cannot form cross product of `{Self}` and `{Rhs}`"
)]
pub trait CrossKind<Rhs> {
    /// Resulting kind of each cross-product component `Self × Rhs`.
    type Output: LinearKind;
}

/// Maps a kind-algebra output (`kinds::Number` or any `K: LinearKind`) to its value type.
pub trait KindOutput<R> {
    /// Concrete value type (`Number<R>` or `Quantity<K, R>`).
    type Value;

    /// Wrap a raw canonical SI representation in [`Self::Value`].
    fn from_repr(value: R) -> Self::Value;
}

impl<R> KindOutput<R> for kinds::Number {
    type Value = Number<R>;

    #[inline(always)]
    fn from_repr(value: R) -> Self::Value {
        Number::from_inner(value)
    }
}

impl<K: LinearKind, R> KindOutput<R> for K {
    type Value = Quantity<K, R>;

    #[inline(always)]
    fn from_repr(value: R) -> Self::Value {
        Quantity::from_repr(value)
    }
}

/// Maps a unit-expression output kind to either a compound [`Unit`] or a cancellation [`Number`].
pub trait UnitKindOutput<P, L, R, const DIVIDE: bool> {
    type Output;
    fn from_units(left: L, right: R) -> Self::Output;
}

impl<K: LinearKind, P, L: UnitSpec, R: UnitSpec, const DIVIDE: bool> UnitKindOutput<P, L, R, DIVIDE>
    for K
{
    type Output = Unit<Quantity<K, P>, Compound<L, R, DIVIDE>>;

    #[inline]
    fn from_units(left: L, right: R) -> Self::Output {
        Unit::from_spec(Compound(left, right))
    }
}

impl<P: RealScalar, L: UnitSpec, R: UnitSpec, const DIVIDE: bool> UnitKindOutput<P, L, R, DIVIDE>
    for kinds::Number
{
    type Output = Number<P>;

    #[inline]
    fn from_units(left: L, right: R) -> Self::Output {
        let value = if DIVIDE {
            LinearScale::from_factors(left.factors())
                .convert_to(1.0, LinearScale::from_factors(right.factors()))
        } else {
            crate::unit::combine_scales(left.factors(), right.factors(), false).0
        };
        Number::from_inner(P::from_f64(value))
    }
}

/// A linear physical quantity of nominal kind `K`, stored in canonical SI units
/// with backing representation `R` (defaulting to `f64`).
#[repr(transparent)]
pub struct Quantity<K, R = f64>(pub(crate) R, PhantomData<fn() -> K>);

impl<K, R> Quantity<K, R> {
    #[inline(always)]
    pub(crate) const fn from_repr(value: R) -> Self {
        Self(value, PhantomData)
    }
}

impl<K, R: Copy> Copy for Quantity<K, R> {}

impl<K, R: Clone> Clone for Quantity<K, R> {
    #[inline]
    fn clone(&self) -> Self {
        Self(self.0.clone(), PhantomData)
    }
}

impl<K, R: Default> Default for Quantity<K, R> {
    #[inline]
    fn default() -> Self {
        Self(R::default(), PhantomData)
    }
}

impl<K, R: PartialEq> PartialEq for Quantity<K, R> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl<K, R: Eq> Eq for Quantity<K, R> {}

impl<K, R: PartialOrd> PartialOrd for Quantity<K, R> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self.0.partial_cmp(&other.0)
    }
}

impl<K, R: Ord> Ord for Quantity<K, R> {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.cmp(&other.0)
    }
}

impl<K, R: Hash> Hash for Quantity<K, R> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.hash(state);
    }
}

impl<K: LinearKind, R: fmt::Debug> fmt::Debug for Quantity<K, R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple(K::NAME).field(&self.0).finish()
    }
}

impl<K: LinearKind, R: fmt::Display> fmt::Display for Quantity<K, R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, f)?;
        f.write_str(" ")?;
        f.write_str(K::SI_UNIT)
    }
}

impl<K: LinearKind, R: fmt::LowerExp> fmt::LowerExp for Quantity<K, R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::LowerExp::fmt(&self.0, f)?;
        f.write_str(" ")?;
        f.write_str(K::SI_UNIT)
    }
}

impl<K: LinearKind, R: fmt::UpperExp> fmt::UpperExp for Quantity<K, R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::UpperExp::fmt(&self.0, f)?;
        f.write_str(" ")?;
        f.write_str(K::SI_UNIT)
    }
}

mod methods;
mod ops;
mod scalar_impls;

pub use ops::{ScalarDiv, ScalarMul};

impl SqrtKind for kinds::Ratio {
    type Output = kinds::Ratio;
}

/// Define a custom nominal linear quantity kind usable with [`Quantity`].
///
/// ```
/// # extern crate thaum_core as thaum;
/// use thaum::{Quantity, define_quantity};
///
/// define_quantity!(pub Pixel, "pixel", "px");
///
/// let a: Quantity<Pixel, i64> = Quantity::from_raw(120);
/// let b: Quantity<Pixel, i64> = Quantity::from_raw(80);
/// assert_eq!(a + b, Quantity::from_raw(200));
/// assert_eq!(format!("{a}"), "120 px");
/// ```
#[macro_export]
macro_rules! define_quantity {
    (
        $(#[$attr:meta])*
        $vis:vis $name:ident, $label:literal, $unit:literal $(, dimension = $dim:expr)? $(,)?
    ) => {
        $(#[$attr])*
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
        $vis struct $name;

        impl $crate::LinearKind for $name {
            const NAME: &'static str = stringify!($name);
            const LABEL: &'static str = $label;
            const SI_UNIT: &'static str = $unit;
            $(const DIMENSION: $crate::parsing::Dimension = $dim;)?
        }

        impl $crate::MulKind<$name> for $crate::kinds::Ratio {
            type Output = $name;
        }

        impl $crate::DivKind<$crate::kinds::Ratio> for $name {
            type Output = $name;
        }
    };
}

// Generated nominal kinds, kind-algebra impls, precision aliases, and companion macros.
include!(concat!(env!("OUT_DIR"), "/kinds.rs"));
