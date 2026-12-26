//! Numeric conversions for statically known and runtime-selected units.
//! A compound stores its two operands. For catalog units both operands are
//! zero-sized, and Rust evaluates the conversion factors at compile time.

use core::{fmt, marker::PhantomData};

use super::{combine_scales, inv_scale_for_exact_pow10};

type Factors = (f64, Option<f64>);

mod sealed {
    pub trait Sealed {}
}

/// The conversion carried by a typed unit. Generic APIs can accept
/// `Unit<Q, impl UnitSpec>` to support catalog, compound and runtime units.
pub trait UnitSpec: sealed::Sealed + Copy {
    #[doc(hidden)]
    const STATIC: Option<Factors> = None;

    #[doc(hidden)]
    fn factors(self) -> Factors;

    #[cfg(feature = "exact")]
    #[doc(hidden)]
    fn certified(self) -> Option<crate::exact::Scale>;
}

/// Numeric representation used by `Unit<Q>` after erasing an expression.
#[derive(Clone, Copy, Debug)]
pub struct RuntimeScale {
    pub(crate) factors: Factors,
    #[cfg(feature = "exact")]
    pub(crate) certified: Option<crate::exact::Scale>,
}

impl RuntimeScale {
    pub(crate) const fn new(scale: f64) -> Self {
        Self {
            factors: (scale, None),
            #[cfg(feature = "exact")]
            certified: None,
        }
    }

    pub(crate) const fn with_definition(self, (n, d, decimal, pi): (u128, u128, i16, i16)) -> Self {
        let inverse = if n == 1 && d == 1 && pi == 0 {
            inv_scale_for_exact_pow10(decimal)
        } else {
            None
        };

        Self {
            factors: (self.factors.0, inverse),
            #[cfg(feature = "exact")]
            certified: Some(crate::exact::Scale::exact(n, d, decimal, pi)),
        }
    }
}

impl sealed::Sealed for RuntimeScale {}
impl UnitSpec for RuntimeScale {
    #[inline(always)]
    fn factors(self) -> Factors {
        self.factors
    }

    #[cfg(feature = "exact")]
    fn certified(self) -> Option<crate::exact::Scale> {
        self.certified
    }
}

// Empty enums identify catalog entries without storing or copying metadata.
#[allow(non_camel_case_types)]
pub mod markers {
    include!(concat!(env!("OUT_DIR"), "/unit_definitions.rs"));
}

/// Static metadata describing a named catalog or custom unit.
pub trait Entry: 'static {
    /// Whether the unit symbol is local to a user catalog rather than built-in SI.
    const LOCAL: bool = false;
    /// Single-precision (`f32`) quantity type associated with this unit.
    type Single;
    /// Double-precision (`f64`) quantity type associated with this unit.
    type Double;
    /// Canonical symbol used to format and parse this unit.
    const SYMBOL: &'static str;
    /// Conversion scale to canonical SI units.
    const SCALE: RuntimeScale;
}

/// A zero-sized reference to a single named unit.
pub struct Named<E>(PhantomData<fn() -> E>);

impl<E> Named<E> {
    pub(super) const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<E> Copy for Named<E> {}
impl<E> Clone for Named<E> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<E: Entry> fmt::Debug for Named<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(E::SYMBOL)
    }
}

impl<E: Entry> sealed::Sealed for Named<E> {}
impl<E: Entry> UnitSpec for Named<E> {
    const STATIC: Option<Factors> = Some(E::SCALE.factors);

    #[inline(always)]
    fn factors(self) -> Factors {
        E::SCALE.factors
    }

    #[cfg(feature = "exact")]
    fn certified(self) -> Option<crate::exact::Scale> {
        E::SCALE.certified
    }
}

/// A runtime definition with its original borrowed label.
#[derive(Clone, Copy, Debug)]
pub struct Defined<'a> {
    pub(crate) scale: RuntimeScale,
    pub(crate) symbol: &'a str,
}

impl sealed::Sealed for Defined<'_> {}
impl UnitSpec for Defined<'_> {
    #[inline(always)]
    fn factors(self) -> Factors {
        self.scale.factors
    }

    #[cfg(feature = "exact")]
    fn certified(self) -> Option<crate::exact::Scale> {
        self.scale.certified
    }
}

/// A product or quotient of two unit expressions.
#[derive(Clone, Copy, Debug)]
pub struct Compound<L, R, const DIVIDE: bool>(pub(crate) L, pub(crate) R);

impl<L: UnitSpec, R: UnitSpec, const D: bool> sealed::Sealed for Compound<L, R, D> {}
impl<L: UnitSpec, R: UnitSpec, const D: bool> UnitSpec for Compound<L, R, D> {
    const STATIC: Option<Factors> = match (L::STATIC, R::STATIC) {
        (Some(left), Some(right)) => Some(combine_scales(left, right, D)),
        _ => None,
    };

    #[inline(always)]
    fn factors(self) -> Factors {
        match Self::STATIC {
            Some(factors) => factors,
            None => combine_scales(self.0.factors(), self.1.factors(), D),
        }
    }

    #[cfg(feature = "exact")]
    fn certified(self) -> Option<crate::exact::Scale> {
        self.0.certified()?.combine(self.1.certified()?, D)
    }
}

/// A linear scale determined entirely by its type. Runtime definitions and erased scales
/// carry runtime data, so they cannot identify the scale of a stored reading.
pub trait StaticUnit: UnitSpec + 'static {
    #[doc(hidden)]
    const SPEC: Self;

    /// True when the symbol requires the defining application’s catalog.
    const LOCAL: bool;
}

impl<E: Entry> StaticUnit for Named<E> {
    const SPEC: Self = Self::new();
    const LOCAL: bool = E::LOCAL;
}

impl<L: StaticUnit, R: StaticUnit, const D: bool> StaticUnit for Compound<L, R, D> {
    const SPEC: Self = Self(L::SPEC, R::SPEC);
    const LOCAL: bool = L::LOCAL || R::LOCAL;
}
