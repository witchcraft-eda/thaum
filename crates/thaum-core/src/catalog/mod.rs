use crate::dimension::Dimension;
use crate::parsing::ParsedUnit;
use crate::{Coordinate, ParseQuantityError, SiPrefix};
use alloc::{borrow::Cow, collections::BTreeMap, format, string::String, vec::Vec};

mod definition;
#[cfg(feature = "serde")]
mod serde;

use definition::checked_scale;
pub use definition::{CatalogError, UnitDefinition, UnitDescription, UnitScale};
#[cfg(feature = "serde")]
pub use serde::CatalogSeed;

pub(crate) mod sealed {
    pub trait Sealed {}
}

/// Built-in quantity kinds that can be parsed with an explicit [`Catalog`].
///
/// Sealed: defining new quantity kinds is separate from adding measurement units.
/// Temperature points retain their built-in parser; custom units are linear.
pub trait CatalogQuantity: sealed::Sealed + Sized {
    #[doc(hidden)]
    fn parse_with_catalog(text: &str, catalog: &Catalog) -> Result<Self, ParseQuantityError>;
}

/// Linear built-in quantity kinds for which custom measurement units can be defined.
pub trait CatalogUnit:
    CatalogQuantity + Coordinate + crate::RuntimeQuantity + crate::PrefixedUnit
{
    #[doc(hidden)]
    fn make_definition(
        symbol: &str,
        name: &str,
        scale: UnitScale,
    ) -> Result<UnitDefinition<Self>, CatalogError>;
}

/// An immutable extension of the built-in SI/Imperial input vocabulary.
///
/// Catalogs are explicit values: ordinary `FromStr` and Serde never consult them.
/// Definitions registered in either precision can be parsed in both. Input uses
/// the same quantity kinds and dimension checks as the built-in parser.
///
/// Common engineering non-SI units such as `bar`/`mbar`, `eV`/`keV`/`MeV`,
/// `rpm`, `Å`/`Å`, and `mil` are built into [`Catalog::si`]. Extend a catalog
/// with [`Catalog::with`] or [`Catalog::with_unit`] to add domain-specific
/// units such as `knot` (`kn`/`kt`) or SI-prefixed `Torr`:
///
/// ```
/// # extern crate thaum_core as thaum;
/// use thaum::f64::*;
///
/// let knot = UnitDefinition::exact_ratio("kn", "knot", 1852, 3600, meter / second)?
///     .alias("kt")?
///     .alias("knots")?;
/// let torr = UnitDefinition::exact_ratio("Torr", "torr", 101_325, 760, pascal)?
///     .with_prefixes();
/// let catalog = Catalog::si().with(knot)?.with(torr)?;
///
/// // Built-in non-SI engineering units resolve directly through Catalog::si().
/// let pressure: Pressure = catalog.parse("1013.25 mbar")?;
/// let photon: Energy = catalog.parse("511 keV")?;
/// let spin: AngularVelocity = catalog.parse("3000 rpm")?;
/// let bond: Length = catalog.parse("1.54 Å")?;
/// let bond_sign: Length = catalog.parse("1.54 Å")?;
/// let trace: Length = catalog.parse("10 mil")?;
/// assert_eq!(pressure, 101_325.0 * pascal);
/// assert_eq!(photon, 511.0 * kiloelectronvolt);
/// assert_eq!(spin, 3000.0 * rpm);
/// assert_eq!(bond, 1.54 * angstrom);
/// assert_eq!(bond_sign, bond);
/// assert_eq!(trace, 10.0 * imperial::mil);
///
/// // Custom units support aliases, SI prefixes, and compound expressions.
/// let airspeed: Velocity = catalog.parse("180 kn")?;
/// let vacuum: Pressure = catalog.parse("5 mTorr")?;
/// let accel: Acceleration = catalog.parse("10 kt/s")?;
/// assert!((airspeed.in_unit(meter_per_second) - 92.6).abs() < 1e-12);
/// assert!((vacuum.in_unit(pascal) - 5.0e-3 * 101_325.0 / 760.0).abs() < 1e-12);
/// assert!((accel.in_unit(meter_per_second_squared) - 18_520.0 / 3600.0).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug, Default)]
pub struct Catalog {
    definitions: Vec<UnitDescription>,
    spellings: BTreeMap<String, (ParsedUnit, &'static str)>,
}

fn canonicalize_lookup(name: &str) -> Cow<'_, str> {
    if name.is_ascii() || !name.contains(['Å', 'Ω']) {
        return Cow::Borrowed(name);
    }

    Cow::Owned(name.replace('Å', "Å").replace('Ω', "Ω"))
}

impl Catalog {
    /// Start with the existing built-in parser vocabulary, including normal inch/foot.
    pub fn si() -> Self {
        Self::default()
    }

    /// Return an extended catalog, rejecting collisions with built-ins or customs.
    ///
    /// # Errors
    ///
    /// Returns [`CatalogError::ReservedName`] if any alias or prefixed expansion collides
    /// with a built-in unit, [`CatalogError::DuplicateName`] if it collides with an
    /// existing custom spelling, or [`CatalogError::InvalidScale`] if a prefixed scale
    /// overflows or underflows `f64`.
    pub fn with<Q: CatalogUnit>(
        &self,
        definition: UnitDefinition<Q>,
    ) -> Result<Self, CatalogError> {
        let mut next = self.clone();
        next.insert(
            definition.description,
            definition.dimension,
            Q::runtime_kind(),
            Q::WIRE_BASE_UNIT,
        )?;

        Ok(next)
    }

    /// Register a named unit under its own symbol. For aliases and prefixes
    /// pass `unit.definition(name)?` to [`Self::with`] instead.
    ///
    /// # Errors
    ///
    /// Returns [`CatalogError`] if the unit's symbol or scale is invalid or collides
    /// with a built-in or existing custom spelling.
    pub fn with_unit<Q: CatalogUnit, E: crate::unit::Entry>(
        &self,
        unit: crate::Unit<Q, crate::unit::Named<E>>,
    ) -> Result<Self, CatalogError> {
        self.with(unit.definition(E::SYMBOL)?)
    }

    /// The portable SI header and conversion for a registered symbol or alias.
    pub fn custom_scale(
        &self,
        symbol: &str,
    ) -> Option<(&'static str, crate::conversion::LinearScale)> {
        let key = canonicalize_lookup(symbol.trim());

        self.spellings
            .get(key.as_ref())
            .map(|(unit, base)| (*base, unit.conversion()))
    }

    /// Resolve a linear expression, including products of local and built-in units.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if `label` is not a valid linear unit expression
    /// or fails the dimension or quantity-kind check for `Q`.
    pub fn linear_scale<Q: crate::PrefixedUnit>(
        &self,
        label: &str,
    ) -> Result<crate::conversion::LinearScale, ParseQuantityError> {
        let unit = crate::parsing::expression::parse(label.trim(), &|name| self.resolve(name))?;
        unit.check_quantity::<Q>(label)?;
        Ok(unit.conversion())
    }

    /// Merge two catalogs without mutating either. Duplicate definitions are errors,
    /// even when their scales agree; there is no registration-order override.
    ///
    /// # Errors
    ///
    /// Returns [`CatalogError::DuplicateName`] if `other` contains any spelling already
    /// registered in `self`.
    pub fn merge(&self, other: &Self) -> Result<Self, CatalogError> {
        for name in other.spellings.keys() {
            if self.spellings.contains_key(name) {
                return Err(CatalogError::DuplicateName(name.clone()));
            }
        }

        let mut next = self.clone();
        next.spellings.extend(other.spellings.clone());
        next.definitions.extend(other.definitions.iter().cloned());

        Ok(next)
    }

    /// Parse a quantity, checking dimensions and the selected precision's range.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if `text` is malformed, uses unknown or
    /// incompatible units, or falls outside the representable range of `Q`.
    pub fn parse<Q: CatalogQuantity>(&self, text: &str) -> Result<Q, ParseQuantityError> {
        Q::parse_with_catalog(text, self)
    }

    /// Custom definitions, in insertion order. Built-in definitions are not included.
    pub fn definitions(&self) -> impl ExactSizeIterator<Item = &UnitDescription> {
        self.definitions.iter()
    }

    pub(crate) fn resolve(&self, name: &str) -> Option<ParsedUnit> {
        let key = canonicalize_lookup(name);

        self.spellings
            .get(key.as_ref())
            .map(|&(parsed, _)| parsed)
            .or_else(|| crate::parsing::named_unit(name))
    }

    fn insert(
        &mut self,
        description: UnitDescription,
        dimension: Dimension,
        kind: core::any::TypeId,
        base: &'static str,
    ) -> Result<(), CatalogError> {
        // Construct the whole expansion before mutation. No recursive prefix lookup,
        // global state, or symbolic definition graph is needed.
        let mut expanded = BTreeMap::new();
        let mut add = |name: String, factor: f64, exponent: i16| -> Result<(), CatalogError> {
            let key = canonicalize_lookup(&name).into_owned();

            if crate::parsing::reserved_unit_name(&name)
                || (key != name && crate::parsing::reserved_unit_name(&key))
            {
                return Err(CatalogError::ReservedName(name));
            }

            if self.spellings.contains_key(&key) {
                return Err(CatalogError::DuplicateName(name));
            }

            checked_scale(description.scale().value() * factor)?;

            if expanded
                .insert(key, (factor, exponent))
                .is_some_and(|previous| previous != (factor, exponent))
            {
                return Err(CatalogError::DuplicateName(name));
            }

            Ok(())
        };

        for alias in description.aliases() {
            add(alias.clone(), 1.0, 0)?;

            if description.accepts_prefixes() {
                for prefix in SiPrefix::ALL {
                    for spelling in prefix.input_names().chain(prefix.input_symbols()) {
                        add(
                            format!("{spelling}{alias}"),
                            prefix.factor(),
                            i16::from(prefix.exponent()),
                        )?;
                    }
                }
            }
        }

        let base_factors = description.scale().factors();
        self.spellings
            .extend(expanded.into_iter().map(|(name, (factor, exponent))| {
                let prefix_inv = crate::unit::inv_scale_for_exact_pow10(exponent);
                let prefix_factors = match prefix_inv {
                    Some(d) => (1.0 / d, Some(d)),
                    None => (factor, None),
                };
                let (scale, inv_scale) =
                    crate::unit::combine_scales(base_factors, prefix_factors, false);
                (
                    name,
                    (
                        ParsedUnit {
                            kind: Some(kind),
                            scale,
                            inv_scale,
                            dimension,
                            #[cfg(feature = "exact")]
                            exact: match description.scale() {
                                UnitScale::ExactRatio {
                                    numerator,
                                    denominator,
                                } => Some(crate::exact::Scale::exact(
                                    numerator,
                                    denominator,
                                    exponent,
                                    0,
                                )),
                                UnitScale::Approximate(_) => None,
                            },
                        },
                        base,
                    ),
                )
            }));
        self.definitions.push(description);

        Ok(())
    }
}
