//! Use ordinary Serde derives for automatically prefixed quantities, including
//! arrays, maps and optional fields. Use [`celsius`] or [`degree`] for a
//! preferred unit or [`scalar_f64`] for a raw number. The typed adapters fall
//! back to SI when the preferred unit would lose precision.
//!
//! Fixed adapters provide `option`, `vec`, `option_vec`, `pair` and `btree_map`
//! submodules. Readers reject bare numbers, incompatible units and non-finite values.
//!
//! ```rust
//! # extern crate thaum_core as thaum;
//! use serde::{Deserialize, Serialize};
//! use thaum::f64::{Voltage, millivolt};
//!
//! #[derive(Serialize, Deserialize)]
//! struct Limits {
//!     voltage: Option<Voltage>,
//! }
//!
//! fn main() {
//!     let limits = Limits { voltage: Some(125.0 * millivolt) };
//!     assert_eq!(serde_json::to_string(&limits).unwrap(), r#"{"voltage":"125 mV"}"#);
//!     assert!(serde_json::from_str::<Limits>(r#"{"voltage":125}"#).is_err());
//! }
//! ```

mod collections;
mod fixed;
pub mod scalar_f64;

pub use fixed::*;

use crate::PrefixedUnit;
use serde::{Deserializer, Serializer, ser::Error as _};

#[doc(hidden)]
pub use super::{deserialize as deserialize_quantity, deserialize_with};

/// Serialize a [`PrefixedUnit`] quantity as an auto-prefixed ASCII string (e.g. `"5 pF"`, `"3.3 V"`).
///
/// # Errors
///
/// Returns a serializer error if `value` is non-finite or cannot be formatted or serialized.
pub fn serialize<Q, S>(value: &Q, serializer: S) -> Result<S::Ok, S::Error>
where
    Q: PrefixedUnit,
    S: Serializer,
{
    let formatted = value.format_wire().map_err(S::Error::custom)?;
    serializer.serialize_str(&formatted)
}

/// Strictly deserialize an explicit-unit string into `Q`, rejecting bare JSON floats and wrong units.
///
/// # Errors
///
/// Returns a deserializer error if the input is not a string, lacks valid units, or mismatches `Q`.
pub fn deserialize<'de, Q, D>(deserializer: D) -> Result<Q, D::Error>
where
    Q: PrefixedUnit,
    D: Deserializer<'de>,
{
    crate::serde_support::deserialize_with(
        deserializer,
        format_args!(
            "a {} string containing a value and explicit units",
            Q::LABEL
        ),
        Q::parse_wire,
    )
}

/// Serialize a reading as its automatically prefixed SI quantity. Use
/// `serialize_with` when an archive mandates the quantity's spelling.
///
/// # Errors
///
/// Returns a serializer error if converting the reading to SI or formatting fails.
pub fn serialize_reading<Q, U, S>(
    value: &crate::Reading<Q, U>,
    serializer: S,
) -> Result<S::Ok, S::Error>
where
    Q: PrefixedUnit + crate::Coordinate,
    U: crate::StaticUnit,
    S: Serializer,
{
    serialize(
        &value.try_into_quantity().map_err(S::Error::custom)?,
        serializer,
    )
}

/// Optional counterpart to [`serialize_reading`].
///
/// # Errors
///
/// Returns a serializer error if converting a present reading to SI or serializing fails.
pub fn serialize_optional_reading<Q, U, S>(
    value: &Option<crate::Reading<Q, U>>,
    serializer: S,
) -> Result<S::Ok, S::Error>
where
    Q: PrefixedUnit + crate::Coordinate + serde::Serialize,
    U: crate::StaticUnit,
    S: Serializer,
{
    match value {
        Some(reading) => {
            serializer.serialize_some(&reading.try_into_quantity().map_err(S::Error::custom)?)
        }
        None => serializer.serialize_none(),
    }
}
