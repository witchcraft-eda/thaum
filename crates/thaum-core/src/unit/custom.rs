use super::{Entry, Named, RuntimeScale, StaticUnit, Unit, combine_scales};
#[cfg(feature = "alloc")]
use crate::{CatalogError, CatalogUnit, UnitDefinition};

/// Define a zero-sized linear unit in terms of an existing `f64` unit.
///
/// Give the constant and its scale type separate names. The quantity kind
/// checks the reference at compile time. The scale factor may be a numeric
/// literal or a parenthesized `const` `f64` expression such as `(1852.0 / 3600.0)`.
/// The symbol must be a single ASCII identifier, starting with a letter. Built-in
/// names and prefixes (including `bar`, `eV`, `rpm`, `Å`, and `mil`), trailing
/// powers `2` and `3`, and the `delta_` prefix are reserved.
///
/// ```
/// # extern crate thaum_core as thaum;
/// use thaum::{define_unit, f64::*};
///
/// define_unit! {
///     pub crank_revolution as CrankRevolution: Angle {
///         symbol: "rev_crank",
///         scale: 360.0 * degree,
///     }
/// }
///
/// define_unit! {
///     pub knot as Knot: Velocity {
///         symbol: "kn",
///         scale: (1852.0 / 3600.0) * meter_per_second,
///     }
/// }
///
/// let turns: Reading<Angle, CrankRevolution> = "1.5 rev_crank".parse()?;
/// assert_eq!(turns, crank_revolution.reading(1.5));
/// assert_eq!(turns.in_unit(degree), 540.0);
///
/// let speed: Reading<Velocity, Knot> = "180 kn".parse()?;
/// assert!((speed.in_unit(meter_per_second) - 92.6).abs() < 1e-12);
///
/// let catalog = Catalog::si().with(knot.definition("knot")?.alias("kt")?)?;
/// let wind: Velocity = catalog.parse("25 kt")?;
/// assert!((wind.in_unit(knot) - 25.0).abs() < 1e-12);
/// # Ok::<_, Box<dyn std::error::Error>>(())
/// ```
///
/// Typed readings know their symbol directly, including with Serde. For
/// runtime input use `Catalog::si().with_unit(knot)?` or
/// `Catalog::si().with(knot.definition("knot")?)?`. The scale has floating-point
/// precision; use [`UnitDefinition::exact_ratio`] for certified rational scales.
///
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::{define_unit, f64::*};
/// define_unit! { width as Width: Length { symbol: "width", scale: 2.0 * second } }
/// ```
///
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::{define_unit, f64::*};
/// define_unit! { step as Step: Length { symbol: "step", scale: 0.0 * meter } }
/// ```
///
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::{define_unit, f64::*};
/// define_unit! { stride as Stride: Length { symbol: "m", scale: 2.0 * meter } }
/// ```
///
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::{define_unit, f64::*};
/// define_unit! { span as Span: Length { symbol: "mm", scale: 2.0 * meter } }
/// ```
///
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::{define_unit, f64::*};
/// define_unit! { axle as Axle: Length { symbol: "axle2", scale: 2.0 * meter } }
/// ```
#[macro_export]
macro_rules! define_unit {
    (
        $(#[$attr:meta])*
        $vis:vis $unit:ident as $marker:ident: $quantity:ident {
            symbol: $symbol:literal, scale: $factor:literal * $reference:path $(,)?
        }
    ) => {
        $crate::define_unit! {
            @impl
            $(#[$attr])*
            $vis $unit as $marker: $quantity {
                symbol: $symbol, scale: ($factor) * $reference,
            }
        }
    };
    (
        $(#[$attr:meta])*
        $vis:vis $unit:ident as $marker:ident: $quantity:ident {
            symbol: $symbol:literal, scale: ($factor:expr) * $reference:path $(,)?
        }
    ) => {
        $crate::define_unit! {
            @impl
            $(#[$attr])*
            $vis $unit as $marker: $quantity {
                symbol: $symbol, scale: ($factor) * $reference,
            }
        }
    };
    (
        @impl
        $(#[$attr:meta])*
        $vis:vis $unit:ident as $marker:ident: $quantity:ident {
            symbol: $symbol:literal, scale: ($factor:expr) * $reference:path $(,)?
        }
    ) => {
        #[doc(hidden)]
        #[allow(non_camel_case_types)]
        $vis enum $unit {}

        impl $crate::__custom::Entry for $unit {
            type Single = $crate::f32::$quantity;
            type Double = $crate::f64::$quantity;

            const LOCAL: bool = true;
            const SYMBOL: &'static str = $symbol;
            const SCALE: $crate::__custom::RuntimeScale =
                $crate::__custom::custom_scale::<Self::Double, _>($reference, $factor, $symbol);
        }

        #[doc = concat!("Scale for readings in `", $symbol, "`.")]
        $vis type $marker = $crate::__custom::Named<$unit>;

        $(#[$attr])*
        #[allow(non_upper_case_globals)]
        $vis const $unit: $crate::Unit<$crate::f64::$quantity, $marker> =
            $crate::__custom::custom_unit::<$unit>();
    };
}

/// Compute and validate a static `RuntimeScale` for a custom linear unit defined by `define_unit!`.
pub const fn custom_scale<Q, S: StaticUnit>(
    _: Unit<Q, S>,
    factor: f64,
    symbol: &str,
) -> RuntimeScale {
    assert!(crate::si::valid_symbol(symbol), "invalid unit symbol");
    assert!(
        !crate::si::reserved_symbol(symbol),
        "unit symbol already in use"
    );

    let Some(base_factors) = S::STATIC else {
        panic!("expected a static reference unit");
    };
    let factors = combine_scales((factor, None), base_factors, false);
    assert!(
        factors.0.is_finite() && factors.0 > 0.0,
        "unit scale must be finite and positive"
    );
    RuntimeScale {
        factors,
        #[cfg(feature = "exact")]
        certified: None,
    }
}

/// Construct a validated custom unit constant from its generated `Entry` marker.
pub const fn custom_unit<E: Entry>() -> Unit<E::Double, Named<E>> {
    // Force validation even if no readings are constructed.
    let _ = E::SCALE;
    Unit::named()
}

impl<E: Entry> Unit<E::Double, Named<E>> {
    /// Use the same named unit for single-precision readings.
    pub const fn as_f32(self) -> Unit<E::Single, Named<E>> {
        Unit::named()
    }
}

#[cfg(feature = "alloc")]
impl<Q: CatalogUnit, E: Entry> Unit<Q, Named<E>> {
    /// Create a runtime catalog entry using the named unit's symbol and scale.
    ///
    /// # Errors
    /// Returns [`CatalogError`] if `name` is invalid or the unit's symbol or scale fails catalog validation.
    pub fn definition(self, name: &str) -> Result<UnitDefinition<Q>, CatalogError> {
        UnitDefinition::scaled(E::SYMBOL, name, 1.0, self)
    }
}
