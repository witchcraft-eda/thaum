//! Keep a field in coherent SI even when an engineering prefix would be shorter.
//!
//! `#[serde(with = "thaum::serde_canonical")]` writes `0.005 V` for five millivolts.
//! Input accepts the same explicit units as the quantity's ordinary deserializer.

use crate::PrefixedUnit;
use core::fmt::Display;
use serde::{Deserialize, Deserializer, Serializer, ser::Error as _};

/// Serialize a finite quantity in its coherent SI display representation.
///
/// # Errors
///
/// Returns a serializer error if `value` is not finite or if serialization fails.
pub fn serialize<Q: PrefixedUnit + Display, S: Serializer>(
    value: &Q,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    if !value.to_si_f64().is_finite() {
        return Err(S::Error::custom("cannot serialize a non-finite quantity"));
    }

    serializer.collect_str(value)
}

/// Deserialize a quantity using its standard [`Deserialize`] implementation.
///
/// # Errors
///
/// Returns a deserializer error if the input cannot be deserialized as `Q`.
pub fn deserialize<'de, Q: Deserialize<'de>, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Q, D::Error> {
    Q::deserialize(deserializer)
}
