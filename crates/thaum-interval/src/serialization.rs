use alloc::string::String;
use core::{fmt, str::FromStr};

use super::{Enclosure, EnclosureError, EnclosureValue, Endpoint};

impl<Q: EnclosureValue> Enclosure<Q> {
    /// Format the lower endpoint downward and the upper endpoint upward to
    /// `places` decimal places. Use [`Self::in_unit`] first for non-SI readings.
    /// The returned strings enclose the stored values even when interpreted as
    /// exact decimals. Ordinary float formatting can round either endpoint inward.
    ///
    /// Empty sets return `None`. Unbounded directions print as `-inf` or `inf`.
    /// Precision is capped at 1074 places, enough for every finite binary64 value.
    /// Use [`alloc::string::ToString::to_string`] for the lossless interval encoding.
    pub fn decimal_bounds(self, places: usize) -> Option<(String, String)> {
        self.inner.decimal_bounds(places)
    }
}

// Versioned canonical-SI bit encoding. Endpoint bits avoid decimal re-rounding,
// locale dependence, JSON's non-finite-number limitation and display precision.
impl<Q: EnclosureValue> fmt::Display for Enclosure<Q> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let precision = Endpoint::<Q::Scalar>::BITS;
        write!(f, "enclosure/v1;{};{};", Q::KIND, precision)?;
        match self.inner.endpoints() {
            None => f.write_str("empty"),
            Some((lo, hi)) => write!(f, "{:016x};{:016x}", lo.to_bits(), hi.to_bits()),
        }
    }
}
impl<Q: EnclosureValue> FromStr for Enclosure<Q> {
    type Err = EnclosureError;
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let mut fields = text.split(';');
        let precision = if Endpoint::<Q::Scalar>::BITS == 32 {
            "32"
        } else {
            "64"
        };
        if fields.next() != Some("enclosure/v1")
            || fields.next() != Some(Q::KIND)
            || fields.next() != Some(precision)
        {
            return Err(EnclosureError::InvalidEncoding);
        }
        let first = fields.next().ok_or(EnclosureError::InvalidEncoding)?;
        if first == "empty" {
            return if fields.next().is_none() {
                Ok(Self::empty())
            } else {
                Err(EnclosureError::InvalidEncoding)
            };
        }
        let second = fields.next().ok_or(EnclosureError::InvalidEncoding)?;
        if fields.next().is_some() {
            return Err(EnclosureError::InvalidEncoding);
        }
        let decode = |s: &str| {
            if s.len() != 16 || !s.bytes().all(|c| c.is_ascii_hexdigit()) {
                return Err(EnclosureError::InvalidEncoding);
            }
            let bits = u64::from_str_radix(s, 16).map_err(|_| EnclosureError::InvalidEncoding)?;
            if Endpoint::<Q::Scalar>::BITS == 32 && bits > u32::MAX.into() {
                return Err(EnclosureError::InvalidEncoding);
            }
            Ok(Q::from_endpoint(
                Endpoint::<Q::Scalar>::from_bits(bits).to_float(),
            ))
        };
        Self::from_bounds(decode(first)?, decode(second)?)
    }
}
#[cfg(feature = "serde")]
impl<Q: EnclosureValue> serde::Serialize for Enclosure<Q> {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.collect_str(self)
    }
}
#[cfg(feature = "serde")]
impl<'de, Q: EnclosureValue> serde::Deserialize<'de> for Enclosure<Q> {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let text = String::deserialize(d)?;
        text.parse().map_err(serde::de::Error::custom)
    }
}
