//! Keep a field in coherent SI even when an engineering prefix would be shorter.
//!
//! `#[serde(with = "thaum::serde_canonical")]` writes `0.005 V` for five millivolts.
//! Input accepts the same explicit units as the quantity's ordinary deserializer.

use crate::PrefixedUnit;
use core::fmt::Display;
use serde::{Deserialize, Deserializer, Serializer, ser::Error as _};

pub fn serialize<Q: PrefixedUnit + Display, S: Serializer>(
    value: &Q,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    if !value.to_si_f64().is_finite() {
        return Err(S::Error::custom("cannot serialize a non-finite quantity"));
    }

    serializer.collect_str(value)
}

pub fn deserialize<'de, Q: Deserialize<'de>, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Q, D::Error> {
    Q::deserialize(deserializer)
}
