use super::CatalogUnit;
use crate::{Unit, dimension::Dimension};
use alloc::{borrow::ToOwned, string::String, vec, vec::Vec};
use core::{fmt, marker::PhantomData};

/// Provenance of a custom unit's scale relative to canonical SI coordinates.
///
/// Exact ratios retain their integer definition. Ordinary arithmetic and parsing
/// still use a rounded f64 scale. With the `exact` feature, certified enclosure
/// conversion uses the exact ratio; approximate scales remain unsupported.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum UnitScale {
    /// Exact positive rational scale relative to the coherent SI unit.
    ExactRatio {
        /// Positive numerator of the reduced ratio.
        numerator: u128,
        /// Positive denominator of the reduced ratio.
        denominator: u128,
    },
    /// Positive finite floating-point scale relative to the coherent SI unit.
    Approximate(f64),
}

impl UnitScale {
    pub(super) fn value(self) -> f64 {
        match self {
            Self::ExactRatio {
                numerator,
                denominator,
            } => numerator as f64 / denominator as f64,
            Self::Approximate(scale) => scale,
        }
    }

    pub(super) fn factors(self) -> (f64, Option<f64>) {
        match self {
            Self::ExactRatio {
                numerator: 1,
                denominator,
            } => {
                let d = denominator as f64;
                if d as u128 == denominator && crate::unit::is_exact_pow10_f64(d) {
                    return (1.0 / d, Some(d));
                }
                (1.0 / d, None)
            }
            _ => (self.value(), None),
        }
    }

    fn checked(self) -> Result<Self, CatalogError> {
        let result = match self {
            Self::ExactRatio { numerator: 0, .. } | Self::ExactRatio { denominator: 0, .. } => {
                return Err(CatalogError::InvalidScale);
            }
            Self::ExactRatio {
                numerator,
                denominator,
            } => {
                let mut a = numerator;
                let mut b = denominator;
                while b != 0 {
                    (a, b) = (b, a % b);
                }
                Self::ExactRatio {
                    numerator: numerator / a,
                    denominator: denominator / a,
                }
            }
            scale => scale,
        };
        checked_scale(result.value())?;

        Ok(result)
    }
}

/// A rejected catalog definition or merge. Existing catalogs are never mutated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CatalogError {
    /// A symbol, name, or alias violates the unit token syntax.
    InvalidName(String),
    /// A spelling collides with an existing custom unit or expanded prefix alias.
    DuplicateName(String),
    /// A spelling collides with a built-in unit or reserved symbol.
    ReservedName(String),
    /// A scale factor or ratio term is non-finite, non-positive, or zero.
    InvalidScale,
    /// An exact ratio was defined against a reference unit whose SI scale is not one.
    NonCoherentReference,
}

impl fmt::Display for CatalogError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidName(name) => write!(f, "invalid custom unit name '{name}'"),
            Self::DuplicateName(name) => write!(f, "duplicate or ambiguous unit name '{name}'"),
            Self::ReservedName(name) => write!(f, "unit name '{name}' is reserved by the built-in catalog"),
            Self::InvalidScale => f.write_str("unit scales must be finite and positive, with nonzero ratio terms"),
            Self::NonCoherentReference => f.write_str("exact ratios require a reference unit with SI scale one; use scaled for other references"),
        }
    }
}

impl core::error::Error for CatalogError {}

pub(super) fn checked_scale(value: f64) -> Result<f64, CatalogError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(CatalogError::InvalidScale)
    }
}

fn check_name(name: &str) -> Result<(), CatalogError> {
    // A single grammar token. Reserve trailing 2/3 for the existing power syntax,
    // and delta prefixes for affine temperature parsing. No recursive expansion.
    if name.is_ascii() {
        return crate::si::valid_symbol(name)
            .then_some(())
            .ok_or_else(|| CatalogError::InvalidName(name.to_owned()));
    }
    // Runtime aliases can also use Unicode letters.
    if !name.chars().next().is_some_and(char::is_alphabetic)
        || !name
            .chars()
            .all(|c| c.is_alphabetic() || c.is_ascii_digit() || c == '_')
        || name.ends_with(['2', '3'])
        || name.starts_with("delta_")
        || name.starts_with(['Δ', '∆'])
    {
        return Err(CatalogError::InvalidName(name.to_owned()));
    }

    Ok(())
}

/// Read-only metadata for one custom definition (independent of numeric precision).
#[derive(Clone, Debug, PartialEq)]
pub struct UnitDescription {
    symbol: String,
    name: String,
    aliases: Vec<String>,
    scale: UnitScale,
    prefixes: bool,
}

impl UnitDescription {
    /// Primary unit symbol.
    pub fn symbol(&self) -> &str {
        &self.symbol
    }

    /// Human-readable name. Its whitespace-separated words form an underscore alias.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Accepted unprefixed tokens, including the symbol and normalized name.
    pub fn aliases(&self) -> &[String] {
        &self.aliases
    }

    /// Scale provenance relative to the coherent SI unit.
    pub fn scale(&self) -> UnitScale {
        self.scale
    }

    /// Whether SI prefixes are accepted before each alias.
    pub fn accepts_prefixes(&self) -> bool {
        self.prefixes
    }
}

/// A custom linear unit for an existing quantity kind.
///
/// ```
/// # extern crate thaum_core as thaum;
/// use thaum::f64::*;
/// let pitch = UnitDefinition::exact_ratio("fpitch", "fixture pitch", 1, 50, meter)?;
/// let fixture_pitch = pitch.unit().erase();
/// let catalog = Catalog::si().with(pitch)?;
/// let travel: Length = catalog.parse("3 fpitch")?;
/// assert_eq!(travel, 3.0 * fixture_pitch);
/// assert_eq!(catalog.parse::<Velocity>("3 fpitch/s")?, travel / (1.0 * second));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::f64::*;
/// let pitch = UnitDefinition::exact_ratio("pitch", "pitch", 1, 50, meter).unwrap();
/// let invalid = (1.0 * second).in_unit(pitch.unit());
/// ```
///
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::f64::*;
/// let point_unit = UnitDefinition::<Temperature>::exact_ratio("point", "point", 1, 1, kelvin);
/// ```
#[derive(Clone, Debug)]
pub struct UnitDefinition<Q> {
    pub(super) description: UnitDescription,
    pub(super) dimension: Dimension,
    quantity: PhantomData<fn() -> Q>,
}

impl<Q: CatalogUnit> UnitDefinition<Q> {
    /// Define an exact ratio of a coherent SI unit (a reference with scale one).
    ///
    /// This restriction avoids treating an already-rounded scale such as inch or
    /// degree as exact. For a different reference use [`Self::scaled`], whose
    /// provenance is explicitly approximate. Integers are reduced and retained.
    ///
    /// # Errors
    ///
    /// Returns [`CatalogError::NonCoherentReference`] if `reference` does not have
    /// an exact SI scale of one, [`CatalogError::InvalidName`] if `symbol` or `name`
    /// is invalid, or [`CatalogError::InvalidScale`] if `numerator` or `denominator`
    /// is zero or fails to yield a positive finite `f64` scale.
    pub fn exact_ratio(
        symbol: &str,
        name: &str,
        numerator: u128,
        denominator: u128,
        reference: Unit<Q, impl crate::UnitSpec>,
    ) -> Result<Self, CatalogError> {
        if reference.scale() != 1.0 {
            return Err(CatalogError::NonCoherentReference);
        }
        #[cfg(feature = "exact")]
        if !reference.exact_scale().is_some_and(|s| s.is_coherent()) {
            return Err(CatalogError::NonCoherentReference);
        }
        Q::make_definition(
            symbol,
            name,
            UnitScale::ExactRatio {
                numerator,
                denominator,
            },
        )
    }

    /// Define a positive approximate multiple of any existing linear unit.
    ///
    /// # Errors
    ///
    /// Returns [`CatalogError::InvalidScale`] if `factor`, `reference`'s scale, or
    /// their product is not positive and finite, or [`CatalogError::InvalidName`] if
    /// `symbol` or `name` is invalid.
    pub fn scaled(
        symbol: &str,
        name: &str,
        factor: f64,
        reference: Unit<Q, impl crate::UnitSpec>,
    ) -> Result<Self, CatalogError> {
        checked_scale(factor)?;
        checked_scale(reference.scale())?;
        let (scale, _) =
            crate::unit::combine_scales((factor, None), reference.spec.factors(), false);
        Q::make_definition(symbol, name, UnitScale::Approximate(scale))
    }

    pub(crate) fn from_parts(
        symbol: &str,
        name: &str,
        scale: UnitScale,
        dimension: Dimension,
    ) -> Result<Self, CatalogError> {
        check_name(symbol)?;
        let normalized = name.split_whitespace().collect::<Vec<_>>().join("_");
        check_name(&normalized)?;
        let mut aliases = vec![symbol.to_owned()];

        if normalized != symbol {
            aliases.push(normalized);
        }

        Ok(Self {
            description: UnitDescription {
                symbol: symbol.to_owned(),
                name: name.to_owned(),
                aliases,
                scale: scale.checked()?,
                prefixes: false,
            },
            dimension,
            quantity: PhantomData,
        })
    }

    /// Add an exact, case-sensitive token. Plurals must be added explicitly.
    ///
    /// # Errors
    ///
    /// Returns [`CatalogError::InvalidName`] if `alias` violates the unit token syntax,
    /// or [`CatalogError::DuplicateName`] if `alias` is already registered on this definition.
    pub fn alias(mut self, alias: &str) -> Result<Self, CatalogError> {
        check_name(alias)?;

        if self.description.aliases.iter().any(|s| s == alias) {
            return Err(CatalogError::DuplicateName(alias.to_owned()));
        }
        self.description.aliases.push(alias.to_owned());

        Ok(self)
    }

    /// Accept a single SI prefix before each alias (short or long spelling).
    /// All expanded spellings and scales are validated when adding to a catalog.
    pub fn with_prefixes(mut self) -> Self {
        self.description.prefixes = true;
        self
    }

    /// Borrow this definition's symbol and numeric scale for unit arithmetic.
    /// Call [`Unit::erase`] on the result for a conversion independent of this borrow.
    pub fn unit(&self) -> Unit<Q, crate::unit::Defined<'_>> {
        let scale = crate::unit::RuntimeScale::new(self.description.scale.value());
        let scale = match self.description.scale {
            UnitScale::ExactRatio {
                numerator,
                denominator,
            } => scale.with_definition((numerator, denominator, 0, 0)),
            UnitScale::Approximate(_) => scale,
        };
        Unit::from_spec(crate::unit::Defined {
            scale,
            symbol: self.description.symbol(),
        })
    }

    /// Read-only metadata describing this unit definition.
    pub fn description(&self) -> &UnitDescription {
        &self.description
    }
}

impl<'a, Q: CatalogUnit> From<&'a UnitDefinition<Q>> for Unit<Q, crate::unit::Defined<'a>> {
    fn from(definition: &'a UnitDefinition<Q>) -> Self {
        definition.unit()
    }
}
