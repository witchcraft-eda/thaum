//! Parametric physical quantities `Quantity<K, R = f64>` and nominal kind algebra.
//!
//! All built-in linear quantities in [`crate::f64`] and [`crate::f32`] are type aliases
//! of [`Quantity<K, f64>`] and [`Quantity<K, f32>`], with `K` drawn from [`kinds`].
//! Downstream crates can define their own nominal kinds via [`crate::define_quantity!`].

use core::cmp::Ordering;
use core::fmt;
use core::hash::{Hash, Hasher};
use core::marker::PhantomData;
use core::ops::{
    Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Range, RangeBounds, RangeInclusive, Sub,
    SubAssign,
};

use broomstick_core::{Elementary, Float, Magnitude};

use crate::dimension::Dimension;
use crate::unit::{Compound, LinearScale, UnitSpec};
use crate::{
    Accumulable, Coordinate, DisplayIn, DisplaySi, DisplayUnit, FloatClassification, Number, One,
    PhysicalKind, RealScalar, SumAlgorithm, Unit, UnitDiv, UnitMul, Zero,
};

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
    const KIND: PhysicalKind;
}

/// Registered nominal multiplication `Self * Rhs -> Output`.
#[diagnostic::on_unimplemented(
    message = "cannot multiply `{Self}` by `{Rhs}`",
    label = "no registered physical product for `{Self}` * `{Rhs}`",
    note = "equal dimensions alone do not define a nominal product; convert explicitly if intended"
)]
pub trait MulKind<Rhs> {
    type Output;
}

/// Registered nominal division `Self / Rhs -> Output`.
#[diagnostic::on_unimplemented(
    message = "cannot divide `{Self}` by `{Rhs}`",
    label = "no registered physical quotient for `{Self}` / `{Rhs}`",
    note = "equal dimensions alone do not define a nominal quotient; convert explicitly if intended"
)]
pub trait DivKind<Rhs> {
    type Output;
}

/// Registered reciprocal `1 / Self -> Output`.
#[diagnostic::on_unimplemented(
    message = "no registered reciprocal for `{Self}`",
    label = "cannot divide a dimensionless scalar by `{Self}`"
)]
pub trait ReciprocalKind {
    type Output: LinearKind;
}

/// Registered square root `sqrt(Self) -> Output`.
#[diagnostic::on_unimplemented(
    message = "no registered square root for `{Self}`",
    label = "`{Self}` does not have a registered square-root quantity kind"
)]
pub trait SqrtKind {
    type Output: LinearKind;
}

/// Registered thermodynamic multiplication `Self * Temperature -> Output`.
#[diagnostic::on_unimplemented(
    message = "cannot multiply `{Self}` by absolute `Temperature`",
    label = "no registered thermodynamic product for `{Self}` * `Temperature`"
)]
pub trait ThermodynamicMulKind {
    type Output: LinearKind;
}

/// Registered thermodynamic division `Self / Temperature -> Output`.
#[diagnostic::on_unimplemented(
    message = "cannot divide `{Self}` by absolute `Temperature`",
    label = "no registered thermodynamic quotient for `{Self}` / `Temperature`"
)]
pub trait ThermodynamicDivKind {
    type Output: LinearKind;
}

/// Registered dot-product component multiplication `Self · Rhs -> Output`.
#[cfg(feature = "linear")]
#[diagnostic::on_unimplemented(
    message = "no registered dot product between `{Self}` and `{Rhs}`",
    label = "cannot form dot product of `{Self}` and `{Rhs}`"
)]
pub trait DotKind<Rhs> {
    type Output: LinearKind;
}

/// Registered cross-product component multiplication `Self × Rhs -> Output`.
#[cfg(feature = "linear")]
#[diagnostic::on_unimplemented(
    message = "no registered cross product between `{Self}` and `{Rhs}`",
    label = "cannot form cross product of `{Self}` and `{Rhs}`"
)]
pub trait CrossKind<Rhs> {
    type Output: LinearKind;
}

/// Maps a kind-algebra output (`kinds::Number` or any `K: LinearKind`) to its value type.
pub trait KindOutput<R> {
    type Value;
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

// ── Backing scalar operation hooks ───────────────────────────────────────────

/// Backing scalar multiplication, allowing AD representations to use overflow recovery.
pub trait ScalarMul: Copy {
    fn scalar_mul(self, rhs: Self) -> Self;
}

/// Backing scalar division, allowing AD representations to use overflow recovery.
pub trait ScalarDiv: Copy {
    fn scalar_div(self, rhs: Self) -> Self;
}

/// Backing scalar unit scaling (exact decimal divisor preservation + AD tangent scaling).
pub trait UnitScaleScalar: Copy {
    fn scale_to_si<U, S: UnitSpec>(self, unit: &Unit<U, S>) -> Self;
    fn scale_from_si<U, S: UnitSpec>(self, unit: &Unit<U, S>) -> Self;
    fn unit_div<U, S: UnitSpec>(self, unit: &Unit<U, S>) -> Self;
}

macro_rules! impl_prim_scalar_ops {
    ($ty:ty) => {
        impl ScalarMul for $ty {
            #[inline(always)]
            fn scalar_mul(self, rhs: Self) -> Self {
                self * rhs
            }
        }
        impl ScalarDiv for $ty {
            #[inline(always)]
            fn scalar_div(self, rhs: Self) -> Self {
                self / rhs
            }
        }
    };
}

impl_prim_scalar_ops!(f32);
impl_prim_scalar_ops!(f64);
impl_prim_scalar_ops!(i32);
impl_prim_scalar_ops!(i64);

#[inline]
fn f64_unit_div<U, S: UnitSpec>(unit: &Unit<U, S>, rhs: f64) -> f64 {
    match unit.conversion() {
        LinearScale::Multiply(s) => s / rhs,
        LinearScale::Divide(d) => {
            let denom = d * rhs;
            if denom.is_infinite() && rhs.is_finite() {
                (1.0 / d) / rhs
            } else {
                1.0 / denom
            }
        }
    }
}

impl UnitScaleScalar for f64 {
    #[inline]
    fn scale_to_si<U, S: UnitSpec>(self, unit: &Unit<U, S>) -> Self {
        unit.scale_to_si(self)
    }
    #[inline]
    fn scale_from_si<U, S: UnitSpec>(self, unit: &Unit<U, S>) -> Self {
        unit.scale_from_si(self)
    }
    #[inline]
    fn unit_div<U, S: UnitSpec>(self, unit: &Unit<U, S>) -> Self {
        f64_unit_div(unit, self)
    }
}

impl UnitScaleScalar for f32 {
    #[inline]
    fn scale_to_si<U, S: UnitSpec>(self, unit: &Unit<U, S>) -> Self {
        unit.scale_to_si(self as f64) as f32
    }
    #[inline]
    fn scale_from_si<U, S: UnitSpec>(self, unit: &Unit<U, S>) -> Self {
        unit.scale_from_si(self as f64) as f32
    }
    #[inline]
    fn unit_div<U, S: UnitSpec>(self, unit: &Unit<U, S>) -> Self {
        f64_unit_div(unit, self as f64) as f32
    }
}

#[cfg(feature = "autodiff")]
mod autodiff_repr {
    use super::*;
    use broomstick_differentiation::{Dual as BDual, Jet};

    macro_rules! impl_broomstick_ad {
        ($f:ty) => {
            impl ScalarMul for BDual<$f> {
                #[inline]
                fn scalar_mul(self, rhs: Self) -> Self {
                    self.mul_recovered(rhs)
                }
            }
            impl ScalarDiv for BDual<$f> {
                #[inline]
                fn scalar_div(self, rhs: Self) -> Self {
                    self.div_recovered(rhs)
                }
            }
            impl UnitScaleScalar for BDual<$f> {
                #[inline]
                fn scale_to_si<U, S: UnitSpec>(self, unit: &Unit<U, S>) -> Self {
                    BDual::new(self.value.scale_to_si(unit), self.tangent.scale_to_si(unit))
                }
                #[inline]
                fn scale_from_si<U, S: UnitSpec>(self, unit: &Unit<U, S>) -> Self {
                    BDual::new(
                        self.value.scale_from_si(unit),
                        self.tangent.scale_from_si(unit),
                    )
                }
                #[inline]
                fn unit_div<U, S: UnitSpec>(self, unit: &Unit<U, S>) -> Self {
                    let s = unit.scale() as $f;
                    BDual::constant(s).div_recovered(self)
                }
            }

            impl<const N: usize> ScalarMul for Jet<$f, N> {
                #[inline]
                fn scalar_mul(self, rhs: Self) -> Self {
                    self * rhs
                }
            }
            impl<const N: usize> ScalarDiv for Jet<$f, N> {
                #[inline]
                fn scalar_div(self, rhs: Self) -> Self {
                    self / rhs
                }
            }
            impl<const N: usize> UnitScaleScalar for Jet<$f, N> {
                #[inline]
                fn scale_to_si<U, S: UnitSpec>(self, unit: &Unit<U, S>) -> Self {
                    Jet::new(
                        self.value.scale_to_si(unit),
                        self.partials.map(|p| p.scale_to_si(unit)),
                    )
                }
                #[inline]
                fn scale_from_si<U, S: UnitSpec>(self, unit: &Unit<U, S>) -> Self {
                    Jet::new(
                        self.value.scale_from_si(unit),
                        self.partials.map(|p| p.scale_from_si(unit)),
                    )
                }
                #[inline]
                fn unit_div<U, S: UnitSpec>(self, unit: &Unit<U, S>) -> Self {
                    let s = unit.scale() as $f;
                    Jet::constant(s) / self
                }
            }

            impl<K: LinearKind> Quantity<K, BDual<$f>> {
                /// Construct a differentiated quantity from a primal value and directional tangent.
                #[inline]
                pub const fn from_dual(value: Quantity<K, $f>, tangent: Quantity<K, $f>) -> Self {
                    Self::from_repr(BDual::new(value.0, tangent.0))
                }

                /// Lift a constant quantity with zero tangent.
                #[inline]
                pub const fn constant_dual(value: Quantity<K, $f>) -> Self {
                    Self::from_repr(BDual::new(value.0, 0.0))
                }

                /// Primal quantity value.
                #[inline]
                pub const fn value(self) -> Quantity<K, $f> {
                    Quantity::from_repr(self.0.value)
                }

                /// Directional derivative of the same quantity kind.
                #[inline]
                pub const fn tangent(self) -> Quantity<K, $f> {
                    Quantity::from_repr(self.0.tangent)
                }
            }

            impl<K: LinearKind, const N: usize> Quantity<K, Jet<$f, N>> {
                /// Construct a multi-tangent quantity from a primal value and `N` partial derivatives.
                #[inline]
                pub fn from_jet(value: Quantity<K, $f>, partials: [Quantity<K, $f>; N]) -> Self {
                    Self::from_repr(Jet::new(value.0, partials.map(|p| p.0)))
                }

                /// Primal quantity value.
                #[inline]
                pub const fn value(self) -> Quantity<K, $f> {
                    Quantity::from_repr(self.0.value)
                }

                /// Array of `N` first-order partial derivatives of the same quantity kind.
                #[inline]
                pub fn partials(self) -> [Quantity<K, $f>; N] {
                    self.0.partials.map(Quantity::from_repr)
                }
            }

            impl<K: LinearKind> Mul<BDual<$f>> for Quantity<K, BDual<$f>> {
                type Output = Self;
                #[inline]
                fn mul(self, rhs: BDual<$f>) -> Self {
                    Self::from_repr(self.0.mul_recovered(rhs))
                }
            }
            impl<K: LinearKind> Mul<Quantity<K, BDual<$f>>> for BDual<$f> {
                type Output = Quantity<K, BDual<$f>>;
                #[inline]
                fn mul(self, rhs: Quantity<K, BDual<$f>>) -> Self::Output {
                    rhs * self
                }
            }
            impl<K: LinearKind> Div<BDual<$f>> for Quantity<K, BDual<$f>> {
                type Output = Self;
                #[inline]
                fn div(self, rhs: BDual<$f>) -> Self {
                    Self::from_repr(self.0.div_recovered(rhs))
                }
            }
            impl<K: ReciprocalKind> Div<Quantity<K, BDual<$f>>> for BDual<$f> {
                type Output = Quantity<K::Output, BDual<$f>>;
                #[inline]
                fn div(self, rhs: Quantity<K, BDual<$f>>) -> Self::Output {
                    Quantity::from_repr(self.div_recovered(rhs.0))
                }
            }
            impl<K: LinearKind, P, S: UnitSpec> Mul<Unit<Quantity<K, P>, S>> for BDual<$f> {
                type Output = Quantity<K, BDual<$f>>;
                #[inline]
                fn mul(self, unit: Unit<Quantity<K, P>, S>) -> Self::Output {
                    Quantity::from_repr(self.scale_to_si(&unit))
                }
            }
            impl<K: LinearKind, P, S: UnitSpec> UnitMul<Quantity<K, P>, S> for BDual<$f> {
                type Output = Quantity<K, BDual<$f>>;
                #[inline]
                fn unit_mul(self, unit: Unit<Quantity<K, P>, S>) -> Self::Output {
                    self * unit
                }
            }

            impl<K: LinearKind, const N: usize> Mul<Jet<$f, N>> for Quantity<K, Jet<$f, N>> {
                type Output = Self;
                #[inline]
                fn mul(self, rhs: Jet<$f, N>) -> Self {
                    Self::from_repr(self.0 * rhs)
                }
            }
            impl<K: LinearKind, const N: usize> Mul<Quantity<K, Jet<$f, N>>> for Jet<$f, N> {
                type Output = Quantity<K, Jet<$f, N>>;
                #[inline]
                fn mul(self, rhs: Quantity<K, Jet<$f, N>>) -> Self::Output {
                    rhs * self
                }
            }
            impl<K: LinearKind, const N: usize> Div<Jet<$f, N>> for Quantity<K, Jet<$f, N>> {
                type Output = Self;
                #[inline]
                fn div(self, rhs: Jet<$f, N>) -> Self {
                    Self::from_repr(self.0 / rhs)
                }
            }
            impl<K: ReciprocalKind, const N: usize> Div<Quantity<K, Jet<$f, N>>> for Jet<$f, N> {
                type Output = Quantity<K::Output, Jet<$f, N>>;
                #[inline]
                fn div(self, rhs: Quantity<K, Jet<$f, N>>) -> Self::Output {
                    Quantity::from_repr(self / rhs.0)
                }
            }
            impl<K: LinearKind, P, S: UnitSpec, const N: usize> Mul<Unit<Quantity<K, P>, S>>
                for Jet<$f, N>
            {
                type Output = Quantity<K, Jet<$f, N>>;
                #[inline]
                fn mul(self, unit: Unit<Quantity<K, P>, S>) -> Self::Output {
                    Quantity::from_repr(self.scale_to_si(&unit))
                }
            }
            impl<K: LinearKind, P, S: UnitSpec, const N: usize> UnitMul<Quantity<K, P>, S>
                for Jet<$f, N>
            {
                type Output = Quantity<K, Jet<$f, N>>;
                #[inline]
                fn unit_mul(self, unit: Unit<Quantity<K, P>, S>) -> Self::Output {
                    self * unit
                }
            }

            impl<K: LinearKind, P, S: UnitSpec> Mul<Unit<Quantity<K, P>, S>> for Number<BDual<$f>> {
                type Output = Quantity<K, BDual<$f>>;
                #[inline]
                fn mul(self, unit: Unit<Quantity<K, P>, S>) -> Self::Output {
                    self.into_inner() * unit
                }
            }
            impl<K: LinearKind, P, S: UnitSpec> UnitMul<Quantity<K, P>, S> for Number<BDual<$f>> {
                type Output = Quantity<K, BDual<$f>>;
                #[inline]
                fn unit_mul(self, unit: Unit<Quantity<K, P>, S>) -> Self::Output {
                    self * unit
                }
            }
            impl<K: ReciprocalKind, P, S: UnitSpec> Div<Unit<Quantity<K, P>, S>>
                for Number<BDual<$f>>
            {
                type Output = Quantity<K::Output, BDual<$f>>;
                #[inline]
                fn div(self, unit: Unit<Quantity<K, P>, S>) -> Self::Output {
                    Quantity::from_repr(self.into_inner().scale_from_si(&unit))
                }
            }

            impl<K: LinearKind, P, S: UnitSpec, const N: usize> Mul<Unit<Quantity<K, P>, S>>
                for Number<Jet<$f, N>>
            {
                type Output = Quantity<K, Jet<$f, N>>;
                #[inline]
                fn mul(self, unit: Unit<Quantity<K, P>, S>) -> Self::Output {
                    self.into_inner() * unit
                }
            }
            impl<K: LinearKind, P, S: UnitSpec, const N: usize> UnitMul<Quantity<K, P>, S>
                for Number<Jet<$f, N>>
            {
                type Output = Quantity<K, Jet<$f, N>>;
                #[inline]
                fn unit_mul(self, unit: Unit<Quantity<K, P>, S>) -> Self::Output {
                    self * unit
                }
            }
            impl<K: ReciprocalKind, P, S: UnitSpec, const N: usize> Div<Unit<Quantity<K, P>, S>>
                for Number<Jet<$f, N>>
            {
                type Output = Quantity<K::Output, Jet<$f, N>>;
                #[inline]
                fn div(self, unit: Unit<Quantity<K, P>, S>) -> Self::Output {
                    Quantity::from_repr(self.into_inner().scale_from_si(&unit))
                }
            }
        };
    }

    impl_broomstick_ad!(f32);
    impl_broomstick_ad!(f64);

    impl<K: LinearKind, F: RealScalar, const N: usize> Quantity<K, Jet<F, N>> {
        /// Construct a quantity from a raw canonical-SI [`Jet`].
        #[inline]
        pub const fn from_raw_jet(jet: Jet<F, N>) -> Self {
            Self::from_repr(jet)
        }

        /// Lift a constant quantity with all partial derivatives equal to zero.
        #[inline]
        pub fn constant_jet(value: Quantity<K, F>) -> Self {
            Self::from_repr(Jet::constant(value.0))
        }

        /// Seed input lane `index` with a unit canonical-SI partial derivative.
        #[inline]
        pub fn variable_jet(value: Quantity<K, F>, index: usize) -> Self {
            Self::from_repr(Jet::variable(value.0, index))
        }

        /// Extract the underlying canonical-SI [`Jet`].
        #[inline]
        pub const fn into_jet(self) -> Jet<F, N> {
            self.0
        }
    }
}

// ── Zero / One / Additive / Multiplicative Arithmetic ────────────────────────

impl<K, R: Zero> Quantity<K, R> {
    pub const ZERO: Self = Self(R::ZERO, PhantomData);
}

impl<K, R: Zero> Zero for Quantity<K, R> {
    const ZERO: Self = Self(R::ZERO, PhantomData);

    #[inline]
    fn is_zero(&self) -> bool {
        self.0.is_zero()
    }
}

#[cfg(feature = "num-traits")]
impl<K, R: Zero> num_traits::Zero for Quantity<K, R> {
    fn zero() -> Self {
        Self::ZERO
    }
    fn is_zero(&self) -> bool {
        Zero::is_zero(self)
    }
}

impl<R: One + PartialEq + ScalarMul> One for Quantity<kinds::Ratio, R> {
    const ONE: Self = Self(R::ONE, PhantomData);

    #[inline]
    fn is_one(&self) -> bool {
        self.0.is_one()
    }
}

#[cfg(feature = "num-traits")]
impl<R: One + PartialEq + ScalarMul> num_traits::One for Quantity<kinds::Ratio, R> {
    fn one() -> Self {
        <Self as One>::ONE
    }
    fn is_one(&self) -> bool {
        One::is_one(self)
    }
}

impl<K, R: Add<Output = R>> Add for Quantity<K, R> {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::from_repr(self.0 + rhs.0)
    }
}

impl<K, R: Sub<Output = R>> Sub for Quantity<K, R> {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::from_repr(self.0 - rhs.0)
    }
}

impl<K, R: AddAssign> AddAssign for Quantity<K, R> {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.0 += rhs.0;
    }
}

impl<K, R: SubAssign> SubAssign for Quantity<K, R> {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.0 -= rhs.0;
    }
}

impl<K, R: Neg<Output = R>> Neg for Quantity<K, R> {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        Self::from_repr(-self.0)
    }
}

// Blanket kind algebra rules that apply to every LinearKind (including user-defined kinds).
impl<K: LinearKind> DivKind<K> for K {
    type Output = kinds::Number;
}

impl<K: LinearKind> MulKind<kinds::Ratio> for K {
    type Output = K;
}

// Quantity * Quantity and Quantity / Quantity
impl<A, B, R> Mul<Quantity<B, R>> for Quantity<A, R>
where
    A: MulKind<B>,
    A::Output: KindOutput<R>,
    R: ScalarMul,
{
    type Output = <A::Output as KindOutput<R>>::Value;

    #[inline]
    fn mul(self, rhs: Quantity<B, R>) -> Self::Output {
        <A::Output as KindOutput<R>>::from_repr(self.0.scalar_mul(rhs.0))
    }
}

impl<A, B, R> Div<Quantity<B, R>> for Quantity<A, R>
where
    A: DivKind<B>,
    A::Output: KindOutput<R>,
    R: ScalarDiv,
{
    type Output = <A::Output as KindOutput<R>>::Value;

    #[inline]
    fn div(self, rhs: Quantity<B, R>) -> Self::Output {
        <A::Output as KindOutput<R>>::from_repr(self.0.scalar_div(rhs.0))
    }
}

impl<K: LinearKind, R: ScalarMul> MulAssign<Quantity<kinds::Ratio, R>> for Quantity<K, R> {
    #[inline]
    fn mul_assign(&mut self, rhs: Quantity<kinds::Ratio, R>) {
        self.0 = self.0.scalar_mul(rhs.0);
    }
}

impl<K: LinearKind, R: ScalarDiv> DivAssign<Quantity<kinds::Ratio, R>> for Quantity<K, R> {
    #[inline]
    fn div_assign(&mut self, rhs: Quantity<kinds::Ratio, R>) {
        self.0 = self.0.scalar_div(rhs.0);
    }
}

// Number<R> * Quantity<K, R>, Quantity<K, R> * Number<R>, Quantity<K, R> / Number<R>, Number<R> / Quantity<K, R>
impl<K: LinearKind, R: ScalarMul> Mul<Number<R>> for Quantity<K, R> {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Number<R>) -> Self {
        Self::from_repr(self.0.scalar_mul(rhs.into_inner()))
    }
}

impl<K: LinearKind, R: ScalarMul> Mul<Quantity<K, R>> for Number<R> {
    type Output = Quantity<K, R>;

    #[inline]
    fn mul(self, rhs: Quantity<K, R>) -> Self::Output {
        Quantity::from_repr(self.into_inner().scalar_mul(rhs.0))
    }
}

impl<K: LinearKind, R: ScalarDiv> Div<Number<R>> for Quantity<K, R> {
    type Output = Self;

    #[inline]
    fn div(self, rhs: Number<R>) -> Self {
        Self::from_repr(self.0.scalar_div(rhs.into_inner()))
    }
}

impl<K: ReciprocalKind, R: ScalarDiv> Div<Quantity<K, R>> for Number<R> {
    type Output = Quantity<K::Output, R>;

    #[inline]
    fn div(self, rhs: Quantity<K, R>) -> Self::Output {
        Quantity::from_repr(self.into_inner().scalar_div(rhs.0))
    }
}

impl<K: LinearKind, R: ScalarMul> MulAssign<Number<R>> for Quantity<K, R> {
    #[inline]
    fn mul_assign(&mut self, rhs: Number<R>) {
        self.0 = self.0.scalar_mul(rhs.into_inner());
    }
}

impl<K: LinearKind, R: ScalarDiv> DivAssign<Number<R>> for Quantity<K, R> {
    #[inline]
    fn div_assign(&mut self, rhs: Number<R>) {
        self.0 = self.0.scalar_div(rhs.into_inner());
    }
}

// ── Unit Arithmetic (replaces ~7,200 lines of generated unit_arithmetic.rs) ──

impl<A, B, P, L, R> UnitMul<Quantity<A, P>, L> for Unit<Quantity<B, P>, R>
where
    A: MulKind<B>,
    L: UnitSpec,
    R: UnitSpec,
    A::Output: UnitKindOutput<P, L, R, false>,
{
    type Output = <A::Output as UnitKindOutput<P, L, R, false>>::Output;

    #[inline]
    fn unit_mul(self, left: Unit<Quantity<A, P>, L>) -> Self::Output {
        <A::Output as UnitKindOutput<P, L, R, false>>::from_units(left.spec, self.spec)
    }
}

impl<A, B, P, L, R> UnitDiv<Quantity<A, P>, L> for Unit<Quantity<B, P>, R>
where
    A: DivKind<B>,
    L: UnitSpec,
    R: UnitSpec,
    A::Output: UnitKindOutput<P, L, R, true>,
{
    type Output = <A::Output as UnitKindOutput<P, L, R, true>>::Output;

    #[inline]
    fn unit_div(self, left: Unit<Quantity<A, P>, L>) -> Self::Output {
        <A::Output as UnitKindOutput<P, L, R, true>>::from_units(left.spec, self.spec)
    }
}

impl<A, B, P, R, S> Mul<Unit<Quantity<B, P>, S>> for Quantity<A, R>
where
    A: MulKind<B>,
    A::Output: KindOutput<R>,
    R: UnitScaleScalar,
    S: UnitSpec,
{
    type Output = <A::Output as KindOutput<R>>::Value;

    #[inline]
    fn mul(self, unit: Unit<Quantity<B, P>, S>) -> Self::Output {
        <A::Output as KindOutput<R>>::from_repr(self.0.scale_to_si(&unit))
    }
}

impl<A, B, P, R, S> Div<Unit<Quantity<B, P>, S>> for Quantity<A, R>
where
    A: DivKind<B>,
    A::Output: KindOutput<R>,
    R: UnitScaleScalar,
    S: UnitSpec,
{
    type Output = <A::Output as KindOutput<R>>::Value;

    #[inline]
    fn div(self, unit: Unit<Quantity<B, P>, S>) -> Self::Output {
        <A::Output as KindOutput<R>>::from_repr(self.0.scale_from_si(&unit))
    }
}

impl<A, B, P, R, S> UnitMul<Quantity<A, P>, S> for Quantity<B, R>
where
    A: MulKind<B>,
    A::Output: KindOutput<R>,
    R: UnitScaleScalar,
    S: UnitSpec,
{
    type Output = <A::Output as KindOutput<R>>::Value;

    #[inline]
    fn unit_mul(self, unit: Unit<Quantity<A, P>, S>) -> Self::Output {
        <A::Output as KindOutput<R>>::from_repr(self.0.scale_to_si(&unit))
    }
}

impl<A, B, P, R, S> UnitDiv<Quantity<A, P>, S> for Quantity<B, R>
where
    A: DivKind<B>,
    A::Output: KindOutput<R>,
    R: UnitScaleScalar,
    S: UnitSpec,
{
    type Output = <A::Output as KindOutput<R>>::Value;

    #[inline]
    fn unit_div(self, unit: Unit<Quantity<A, P>, S>) -> Self::Output {
        <A::Output as KindOutput<R>>::from_repr(self.0.unit_div(&unit))
    }
}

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

            #[inline]
            fn mul(self, rhs: $scalar) -> Self {
                Self::from_repr(self.0 * rhs)
            }
        }

        impl<K> Mul<Quantity<K, $scalar>> for $scalar {
            type Output = Quantity<K, $scalar>;

            #[inline]
            fn mul(self, rhs: Quantity<K, $scalar>) -> Self::Output {
                Quantity::from_repr(self * rhs.0)
            }
        }

        impl<K> Div<$scalar> for Quantity<K, $scalar> {
            type Output = Self;

            #[inline]
            fn div(self, rhs: $scalar) -> Self {
                Self::from_repr(self.0 / rhs)
            }
        }

        impl<K: ReciprocalKind> Div<Quantity<K, $scalar>> for $scalar {
            type Output = Quantity<K::Output, $scalar>;

            #[inline]
            fn div(self, rhs: Quantity<K, $scalar>) -> Self::Output {
                Quantity::from_repr(self / rhs.0)
            }
        }

        impl<K> MulAssign<$scalar> for Quantity<K, $scalar> {
            #[inline]
            fn mul_assign(&mut self, rhs: $scalar) {
                self.0 *= rhs;
            }
        }

        impl<K> DivAssign<$scalar> for Quantity<K, $scalar> {
            #[inline]
            fn div_assign(&mut self, rhs: $scalar) {
                self.0 /= rhs;
            }
        }

        impl<K, S: UnitSpec> Mul<Unit<Quantity<K, $scalar>, S>> for $scalar {
            type Output = Quantity<K, $scalar>;

            #[inline]
            fn mul(self, unit: Unit<Quantity<K, $scalar>, S>) -> Self::Output {
                Quantity::from_repr(self.scale_to_si(&unit))
            }
        }

        impl<K, S: UnitSpec> UnitMul<Quantity<K, $scalar>, S> for $scalar {
            type Output = Quantity<K, $scalar>;

            #[inline]
            fn unit_mul(self, unit: Unit<Quantity<K, $scalar>, S>) -> Self::Output {
                self * unit
            }
        }

        impl<K: ReciprocalKind, S: UnitSpec> Div<Unit<Quantity<K, $scalar>, S>> for $scalar {
            type Output = Quantity<K::Output, $scalar>;

            #[inline]
            fn div(self, unit: Unit<Quantity<K, $scalar>, S>) -> Self::Output {
                Quantity::from_repr(self.scale_from_si(&unit))
            }
        }

        impl<K, P, S: UnitSpec> Mul<Unit<Quantity<K, P>, S>> for Number<$scalar> {
            type Output = Quantity<K, $scalar>;

            #[inline]
            fn mul(self, unit: Unit<Quantity<K, P>, S>) -> Self::Output {
                Quantity::from_repr(self.into_inner().scale_to_si(&unit))
            }
        }

        impl<K, P, S: UnitSpec> UnitMul<Quantity<K, P>, S> for Number<$scalar> {
            type Output = Quantity<K, $scalar>;

            #[inline]
            fn unit_mul(self, unit: Unit<Quantity<K, P>, S>) -> Self::Output {
                self * unit
            }
        }

        impl<K: ReciprocalKind, P, S: UnitSpec> Div<Unit<Quantity<K, P>, S>> for Number<$scalar> {
            type Output = Quantity<K::Output, $scalar>;

            #[inline]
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

    #[inline]
    pub fn checked_add(self, rhs: Self) -> Option<Self> {
        self.0.checked_add_int(rhs.0).map(Self::from_repr)
    }

    #[inline]
    pub fn checked_sub(self, rhs: Self) -> Option<Self> {
        self.0.checked_sub_int(rhs.0).map(Self::from_repr)
    }

    #[inline]
    pub fn saturating_add(self, rhs: Self) -> Self {
        Self::from_repr(self.0.saturating_add_int(rhs.0))
    }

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

// ── Generic Float Coordinate & Convenience Methods ───────────────────────────

impl<K: LinearKind, F: RealScalar> broomstick_core::Coordinate for Quantity<K, F> {
    type Repr = F;

    #[inline(always)]
    fn into_scalar(self) -> F {
        self.0
    }

    #[inline(always)]
    fn from_scalar(value: F) -> Self {
        Self::from_repr(value)
    }
}

impl<K: LinearKind, F: RealScalar> Coordinate for Quantity<K, F> {
    type Scalar = F;
}

impl<K: LinearKind, F: RealScalar> FloatClassification for Quantity<K, F> {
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

impl<K: LinearKind, F: RealScalar> Accumulable for Quantity<K, F> {
    type Total = Self;
    type State<A: SumAlgorithm> = A::State<F>;

    fn start<A: SumAlgorithm>() -> Self::State<A> {
        A::start::<F>()
    }

    fn accumulate<A: SumAlgorithm>(&self, state: &mut Self::State<A>) {
        A::add::<F>(state, self.0);
    }

    fn merge<A: SumAlgorithm>(state: &mut Self::State<A>, other: Self::State<A>) {
        A::merge::<F>(state, other);
    }

    fn finish<A: SumAlgorithm>(state: Self::State<A>) -> Self {
        Self::from_repr(A::total::<F>(state))
    }
}

crate::accumulation::default_sum!([K: LinearKind, F: RealScalar] Quantity<K, F>);

impl<K: LinearKind, F: RealScalar> Quantity<K, F> {
    #[cfg(feature = "alloc")]
    pub(crate) fn from_parsed_si(value: f64) -> Result<Self, crate::ParseQuantityError> {
        let stored = F::from_f64(value);
        if !broomstick_core::Arithmetic::is_finite(stored)
            || (value != 0.0 && stored.to_f64() == 0.0)
        {
            return Err(crate::ParseQuantityError::new(
                "quantity is outside the representable range",
            ));
        }
        Ok(Self::from_repr(stored))
    }

    /// Whether the stored value is finite (neither NaN nor infinite).
    #[inline]
    pub fn is_finite(self) -> bool {
        broomstick_core::Arithmetic::is_finite(self.0)
    }

    /// Whether the stored value is NaN.
    #[inline]
    pub fn is_nan(self) -> bool {
        Float::is_nan(self.0)
    }

    /// Whether the stored value is positive or negative infinity.
    #[inline]
    pub fn is_infinite(self) -> bool {
        Float::is_infinite(self.0)
    }

    /// Dimensionless sign (`+1`, `-1`, or `NaN` for `NaN`), matching IEEE-754 `signum`.
    #[inline]
    pub fn signum(self) -> Number<F> {
        Number::from_inner(Float::signum(self.0))
    }

    /// Relative difference `|self - other| / max(|self|, |other|)`, returning `0` when both are zero.
    #[inline]
    pub fn rel_diff(self, other: Self) -> Number<F> {
        let denom = Magnitude::abs(self.0).max(Magnitude::abs(other.0));
        if denom == F::ZERO {
            Number::from_inner(F::ZERO)
        } else {
            Number::from_inner(Magnitude::abs(self.0 - other.0) / denom)
        }
    }

    /// Overflow-safe Euclidean magnitude `sqrt(self^2 + other^2)` in the same quantity kind.
    #[inline]
    pub fn hypot(self, other: Self) -> Self {
        Self::from_repr(Float::hypot(self.0, other.0))
    }

    /// The smaller quantity, following the backing float's `min` behavior.
    #[inline]
    pub fn min(self, other: Self) -> Self {
        Self::from_repr(Float::min(self.0, other.0))
    }

    /// The larger quantity, following the backing float's `max` behavior.
    #[inline]
    pub fn max(self, other: Self) -> Self {
        Self::from_repr(Float::max(self.0, other.0))
    }

    /// Limit this value to inclusive bounds of the same quantity kind.
    ///
    /// # Panics
    /// Panics when `lower > upper` or either bound is NaN.
    #[inline]
    pub fn clamp(self, lower: Self, upper: Self) -> Self {
        Self::from_repr(Float::clamp(self.0, lower.0, upper.0))
    }

    /// Checked clamp returning `None` when `lower > upper` or either bound is NaN.
    #[inline]
    pub fn try_clamp(self, lower: Self, upper: Self) -> Option<Self> {
        if lower <= upper {
            Some(Self::from_repr(Float::clamp(self.0, lower.0, upper.0)))
        } else {
            None
        }
    }

    /// Extract the numeric value in a compatible measurement unit.
    #[inline]
    pub fn in_unit<P>(self, unit: Unit<Quantity<K, P>, impl UnitSpec>) -> F {
        F::from_f64(unit.scale_from_si(self.0.to_f64()))
    }

    /// Require named units to match this physical kind.
    #[cfg(feature = "alloc")]
    pub fn parse_strict(text: &str) -> Result<Self, crate::ParseQuantityError>
    where
        Self: core::str::FromStr<Err = crate::ParseQuantityError>,
    {
        text.parse()
    }

    /// Format in a named, compound or borrowed custom unit.
    #[inline]
    pub fn display_in<P, S: UnitSpec + DisplayUnit>(
        self,
        unit: impl Into<Unit<Quantity<K, P>, S>>,
    ) -> DisplayIn<S> {
        let unit = unit.into();
        DisplayIn::new(unit.scale_from_si(self.0.to_f64()), unit.spec)
    }

    /// Format using an explicit label supplied by the caller.
    #[inline]
    pub fn display_in_as<P>(
        self,
        unit: Unit<Quantity<K, P>, impl UnitSpec>,
        symbol: &str,
    ) -> DisplayIn<&str> {
        DisplayIn::new(unit.scale_from_si(self.0.to_f64()), symbol)
    }

    /// Format this quantity using its canonical SI symbol with automatic engineering prefix selection.
    #[inline]
    pub fn display_si(self) -> DisplaySi {
        DisplaySi::new(self.0.to_f64(), K::DISPLAY_SYMBOL)
    }

    /// Format this quantity in the supplied coherent SI symbol with automatic prefix selection.
    #[inline]
    pub fn display_si_as(self, base_symbol: &'static str) -> DisplaySi {
        DisplaySi::new(self.0.to_f64(), base_symbol)
    }

    /// Format this quantity using a configurable [`crate::DisplayStyle`] (Unicode SI, ASCII, SPICE, or LaTeX).
    #[inline]
    pub fn display_with(self, style: crate::DisplayStyle) -> crate::DisplayWith<'static> {
        crate::DisplayWith::new(self.0.to_f64(), K::DISPLAY_SYMBOL, style)
    }

    /// Check explicit inclusive, exclusive, or one-sided bounds.
    pub fn ensure_within(
        self,
        range: impl RangeBounds<Self>,
    ) -> Result<(), crate::RangeError<Self>> {
        crate::validation::ensure_within(self, range)
    }

    /// Check the inclusive interval from zero to `maximum`.
    pub fn ensure_between_zero_and(self, maximum: Self) -> Result<(), crate::RangeError<Self>> {
        self.ensure_within(Self::ZERO..=maximum)
    }
}

impl<K, R> Quantity<K, R>
where
    K: MulKind<K>,
    K::Output: KindOutput<R>,
    R: ScalarMul + Copy,
{
    /// Square this quantity (`self * self`), preserving the registered squared kind.
    #[inline]
    pub fn sq(self) -> <K::Output as KindOutput<R>>::Value {
        self * self
    }
}

impl<K: SqrtKind, R: Elementary> Quantity<K, R> {
    /// Principal square root returning the registered root quantity kind.
    #[inline]
    pub fn sqrt(self) -> Quantity<K::Output, R> {
        Quantity::from_repr(Elementary::sqrt(self.0))
    }
}

// ── Grid / Range Iteration ───────────────────────────────────────────────────

impl<K: LinearKind, F: RealScalar> crate::QuantityRangeExt for RangeInclusive<Quantity<K, F>> {
    type Quantity = Quantity<K, F>;

    fn steps(self, width: Quantity<K, F>) -> crate::Steps<Quantity<K, F>> {
        crate::Steps {
            intervals: self.intervals(width),
        }
    }

    fn try_intervals(
        self,
        width: Quantity<K, F>,
    ) -> Result<crate::TryIntervals<Quantity<K, F>>, crate::GridError> {
        let (start, end) = self.into_inner();
        crate::Intervals::checked(
            start.0.to_f64(),
            end.0.to_f64(),
            width.0.to_f64(),
            F::EPSILON.to_f64(),
            |computed, end| {
                let computed = F::from_f64(computed);
                let end = F::from_f64(end);
                broomstick_core::Arithmetic::is_finite(computed)
                    && (computed == end
                        || computed == end.next_float()
                        || computed == end.previous_float())
            },
            |value| Quantity::from_repr(F::from_f64(value)),
        )
    }
}

impl<K: LinearKind, F: RealScalar> crate::QuantityRangeExt for Range<Quantity<K, F>> {
    type Quantity = Quantity<K, F>;

    fn steps(self, width: Quantity<K, F>) -> crate::Steps<Quantity<K, F>> {
        crate::Steps {
            intervals: self.intervals(width),
        }
    }

    fn try_intervals(
        self,
        width: Quantity<K, F>,
    ) -> Result<crate::TryIntervals<Quantity<K, F>>, crate::GridError> {
        (self.start..=self.end).try_intervals(width)
    }
}

// ── Model / Autodiff Hooks (replaces 272+ macro expansions) ──────────────────

#[cfg(feature = "model")]
impl<K: LinearKind, F: RealScalar> crate::QuantitySpace for Quantity<K, F> {
    type Scalar = F;
    type Array<T: Copy> = [T; 1];
    const DIMENSION: usize = 1;

    fn splat<T: Copy>(value: T) -> Self::Array<T> {
        [value]
    }
    fn into_coordinates(self) -> Self::Array<Self::Scalar> {
        [self.0]
    }
    fn from_coordinates(values: Self::Array<Self::Scalar>) -> Self {
        Self::from_repr(values[0])
    }
}

#[cfg(feature = "autodiff")]
impl<K: LinearKind, F: RealScalar> crate::differentiation::UnitOperand for Quantity<K, F> {
    type Value = Self;

    fn unit_operand(self) -> Self {
        self
    }
}

#[cfg(feature = "autodiff")]
impl<K: LinearKind, R, D> crate::differentiation::DualResult<D> for Quantity<K, R> {
    type Output = crate::differentiation::Dual<Self, D>;

    fn with_tangent(self, tangent: D) -> Self::Output {
        crate::differentiation::Dual::new(self, tangent)
    }
}

#[cfg(feature = "autodiff")]
impl<K: LinearKind, R> crate::differentiation::NumberTangent for Quantity<K, R> {
    type Inner = Self;

    fn number_tangent(self) -> Self {
        self
    }
}

#[cfg(feature = "autodiff")]
impl<K: LinearKind, F: RealScalar> crate::differentiation::DifferentiableSpace for Quantity<K, F> {
    type Seeded = crate::differentiation::Dual<Self, Self>;

    fn seed(self, direction: Self) -> Self::Seeded {
        crate::differentiation::Dual::new(self, direction)
    }
}

// ── Custom Nominal Quantity Macro ────────────────────────────────────────────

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
