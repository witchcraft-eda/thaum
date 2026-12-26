//! Dimension-aware waveform strip grouping, unit-label classification, and spine-width alignment.

use alloc::borrow::ToOwned;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::hash::{Hash, Hasher};

use crate::dimension::Dimension;
use crate::format::normalize_ascii_unit_symbol;
use crate::{ParseQuantityError, PrefixedUnit, QuantityKind, RuntimeUnit, SiPrefix};

use super::types::{DbScaleKind, FormattedAxis, PhaseUnit};

/// Canonical strip-grouping key separating incompatible physical dimensions, nominal quantity
/// kinds, logarithmic decibel scales, noise spectral densities, phase angles, and digital buses.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum DimensionGroupKey {
    /// Linear SI physical quantity grouped by dimension and optional nominal quantity kind
    /// (e.g. distinguishing `Energy` in `J` from `Torque` in `N·m`).
    Si {
        /// Physical base-dimension exponents.
        #[cfg_attr(feature = "serde", serde(with = "serde_dimension"))]
        dimension: Dimension,
        /// Optional nominal quantity kind preserving semantic distinctions at equal dimension.
        #[cfg_attr(feature = "serde", serde(with = "serde_opt_quantity_kind"))]
        kind: Option<QuantityKind>,
    },
    /// Logarithmic decibel scale (`dB`, `dBm`, `dBc/Hz`, `dBV`, `dBµV`).
    Logarithmic(DbScaleKind),
    /// Spectral noise density canonicalized to its coherent ASCII density unit
    /// (e.g. `"V/rtHz"`, `"A/rtHz"`, `"V^2/Hz"`, `"A^2/Hz"`).
    NoiseDensity {
        /// Canonical ASCII noise density unit string.
        unit: String,
    },
    /// Angular phase strip (`Degrees` or `Radians`).
    Phase(PhaseUnit),
    /// Digital logic or multi-bit bus waveform strip.
    DigitalBus,
    /// Application-defined custom strip grouping key.
    Custom(String),
}

impl DimensionGroupKey {
    /// Build a strip key for any compile-time typed linear quantity `Q`.
    pub fn of_quantity<Q: PrefixedUnit>() -> Self {
        Self::Si {
            dimension: Dimension::from_exponents(Q::dimension_exponents()),
            kind: QuantityKind::of_linear::<Q>(),
        }
    }

    /// Classify a unit label string into a canonical [`DimensionGroupKey`].
    ///
    /// Recognizes decibel scales (`dB`, `dBm`, `dBc/Hz`, `dBV`, `dBuV`, `dBµV`), noise
    /// spectral densities (`V/rtHz`, `V/√Hz`, `nV/√Hz`, `pA/rtHz`, `V^2/Hz`, `A^2/Hz`),
    /// phase units (`deg`, `°`, `rad`), torque expressions (`N·m`, `N*m`), and arbitrary
    /// SI or UCUM unit expressions.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if `label` is empty or cannot be parsed as a known
    /// decibel, noise-density, phase, SI, or UCUM unit expression.
    pub fn from_unit_label(label: &str) -> Result<Self, ParseQuantityError> {
        let trimmed = label.trim();

        if trimmed.is_empty() {
            return Err(ParseQuantityError::new("expected a unit label"));
        }

        if let Some(db_kind) = parse_db_unit_label(trimmed) {
            return Ok(Self::Logarithmic(db_kind));
        }

        if let Some(noise_unit) = parse_noise_density_label(trimmed) {
            return Ok(Self::NoiseDensity {
                unit: noise_unit.to_owned(),
            });
        }

        if let Some(phase_unit) = parse_phase_unit_label(trimmed) {
            return Ok(Self::Phase(phase_unit));
        }

        if is_torque_unit_label(trimmed) {
            return Ok(Self::Si {
                dimension: Dimension::ENERGY,
                kind: Some(QuantityKind::Torque),
            });
        }

        if let Ok(unit) = RuntimeUnit::parse(trimmed) {
            let kind = unit.kind_id().and_then(QuantityKind::lookup);

            return Ok(Self::Si {
                dimension: unit.dimension(),
                kind,
            });
        }

        let ucum = crate::ucum::parse_ucum_unit(trimmed)?;

        Ok(Self::Si {
            dimension: ucum.dimension(),
            kind: ucum.kind(),
        })
    }

    /// Construct a logarithmic decibel strip key.
    #[inline]
    pub const fn logarithmic(kind: DbScaleKind) -> Self {
        Self::Logarithmic(kind)
    }

    /// Construct an angular phase strip key.
    #[inline]
    pub const fn phase(unit: PhaseUnit) -> Self {
        Self::Phase(unit)
    }

    /// Construct a digital bus strip key.
    #[inline]
    pub const fn digital_bus() -> Self {
        Self::DigitalBus
    }

    fn variant_rank(&self) -> u8 {
        match self {
            Self::Si { .. } => 0,
            Self::Logarithmic(_) => 1,
            Self::NoiseDensity { .. } => 2,
            Self::Phase(_) => 3,
            Self::DigitalBus => 4,
            Self::Custom(_) => 5,
        }
    }
}

impl Hash for DimensionGroupKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.variant_rank().hash(state);

        match self {
            Self::Si { dimension, kind } => {
                dimension.to_exponents().hash(state);
                kind.hash(state);
            }
            Self::Logarithmic(kind) => kind.hash(state),
            Self::NoiseDensity { unit } => unit.hash(state),
            Self::Phase(unit) => unit.hash(state),
            Self::DigitalBus => {}
            Self::Custom(label) => label.hash(state),
        }
    }
}

impl PartialOrd for DimensionGroupKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for DimensionGroupKey {
    fn cmp(&self, other: &Self) -> Ordering {
        self.variant_rank()
            .cmp(&other.variant_rank())
            .then_with(|| match (self, other) {
                (
                    Self::Si {
                        dimension: d_a,
                        kind: k_a,
                    },
                    Self::Si {
                        dimension: d_b,
                        kind: k_b,
                    },
                ) => d_a.to_exponents().cmp(&d_b.to_exponents()).then_with(|| {
                    k_a.map(QuantityKind::as_str)
                        .cmp(&k_b.map(QuantityKind::as_str))
                }),
                (Self::Logarithmic(a), Self::Logarithmic(b)) => a.cmp(b),
                (Self::NoiseDensity { unit: a }, Self::NoiseDensity { unit: b }) => a.cmp(b),
                (Self::Phase(a), Self::Phase(b)) => a.cmp(b),
                (Self::Custom(a), Self::Custom(b)) => a.cmp(b),
                _ => Ordering::Equal,
            })
    }
}

/// A single stacked plot strip containing all items that share a compatible [`DimensionGroupKey`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StripGroup<T> {
    /// Shared dimensional or scale key for every item in this strip.
    pub key: DimensionGroupKey,
    /// Items assigned to this strip in deterministic first-seen order.
    pub items: Vec<T>,
}

/// Partition `(key, item)` pairs into [`StripGroup`] strips sharing a [`DimensionGroupKey`],
/// preserving deterministic first-seen order of both strips and items within each strip.
pub fn group_into_strips<T>(
    items: impl IntoIterator<Item = (DimensionGroupKey, T)>,
) -> Vec<StripGroup<T>> {
    let mut index_by_key: BTreeMap<DimensionGroupKey, usize> = BTreeMap::new();
    let mut groups: Vec<StripGroup<T>> = Vec::new();

    for (key, item) in items {
        if let Some(&idx) = index_by_key.get(&key) {
            groups[idx].items.push(item);
        } else {
            let idx = groups.len();
            index_by_key.insert(key.clone(), idx);
            groups.push(StripGroup {
                key,
                items: vec![item],
            });
        }
    }

    groups
}

/// Compute the uniform left-spine character width required to align all stacked plot axes.
pub fn aligned_spine_chars(axes: &[FormattedAxis]) -> usize {
    axes.iter()
        .map(|axis| axis.max_label_chars)
        .max()
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// DimensionGroupKey classification helpers
// ---------------------------------------------------------------------------

fn parse_db_unit_label(label: &str) -> Option<DbScaleKind> {
    match label {
        "dB" | "db" | "dB20" => Some(DbScaleKind::Db20),
        "dB10" => Some(DbScaleKind::Db10),
        "dBm" | "dbm" => Some(DbScaleKind::Dbm),
        "dBc/Hz" | "dbc/Hz" | "dBc/hz" => Some(DbScaleKind::DbcPerHz),
        "dBV" | "dbV" => Some(DbScaleKind::Dbv),
        "dBuV" | "dBµV" | "dBμV" | "dbuV" => Some(DbScaleKind::Dbuv),
        _ => None,
    }
}

fn parse_phase_unit_label(label: &str) -> Option<PhaseUnit> {
    match label {
        "°" | "deg" | "degree" | "degrees" => Some(PhaseUnit::Degrees),
        "rad" | "radian" | "radians" => Some(PhaseUnit::Radians),
        _ => None,
    }
}

fn strip_optional_si_prefix(token: &str, target_base: &str) -> bool {
    if token == target_base {
        return true;
    }

    let Some(prefix_str) = token.strip_suffix(target_base) else {
        return false;
    };

    SiPrefix::from_symbol(prefix_str).is_some()
}

fn parse_noise_density_label(label: &str) -> Option<&'static str> {
    let (raw_num, raw_den) = label.split_once('/')?;
    let num = raw_num.trim();
    let den = raw_den.trim();

    if matches!(
        den,
        "rtHz" | "√Hz" | "sqrt(Hz)" | "sqrtHz" | "Hz^0.5" | "Hz^(1/2)" | "Hz^(0.5)"
    ) {
        if strip_optional_si_prefix(num, "V") {
            return Some("V/rtHz");
        }

        if strip_optional_si_prefix(num, "A") {
            return Some("A/rtHz");
        }
    }

    if den == "Hz" {
        let ascii_num = normalize_ascii_unit_symbol(num);
        let squared_base = ascii_num
            .strip_suffix("^2")
            .or_else(|| ascii_num.strip_suffix('2'))
            .map(|s| s.trim().trim_start_matches('(').trim_end_matches(')'));

        if let Some(base) = squared_base {
            if strip_optional_si_prefix(base, "V") {
                return Some("V^2/Hz");
            }

            if strip_optional_si_prefix(base, "A") {
                return Some("A^2/Hz");
            }
        }
    }

    None
}

fn is_torque_unit_label(label: &str) -> bool {
    if matches!(label, "newton_meter" | "newton_metre" | "N_m") {
        return true;
    }

    if label.contains('/') || label.contains('^') {
        return false;
    }

    let mut parts = label.split(['*', '·', '⋅', '.']);
    let Some(lhs) = parts.next().map(str::trim) else {
        return false;
    };
    let Some(rhs) = parts.next().map(str::trim) else {
        return false;
    };

    if parts.next().is_some() {
        return false;
    }

    strip_optional_si_prefix(lhs, "N") && strip_optional_si_prefix(rhs, "m")
}

// ---------------------------------------------------------------------------
// Optional serde field adapters for types lacking upstream serde impls
// ---------------------------------------------------------------------------

#[cfg(feature = "serde")]
mod serde_dimension {
    use crate::dimension::Dimension;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(dim: &Dimension, serializer: S) -> Result<S::Ok, S::Error> {
        dim.to_exponents().serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Dimension, D::Error> {
        let exponents = <[i16; 8]>::deserialize(deserializer)?;
        Ok(Dimension::from_exponents(exponents))
    }
}

#[cfg(feature = "serde")]
mod serde_opt_quantity_kind {
    use crate::QuantityKind;
    use alloc::string::String;
    use serde::{Deserialize, Deserializer, Serializer, de::Error as _};

    pub fn serialize<S: Serializer>(
        kind: &Option<QuantityKind>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        match kind {
            Some(k) => serializer.serialize_some(k.as_str()),
            None => serializer.serialize_none(),
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<QuantityKind>, D::Error> {
        let name = Option::<String>::deserialize(deserializer)?;

        match name {
            Some(s) => QuantityKind::from_name(&s)
                .map(Some)
                .ok_or_else(|| D::Error::custom("unknown QuantityKind name")),
            None => Ok(None),
        }
    }
}
