use core::{fmt, str::FromStr};
use serde::de::{Error, Visitor};

pub mod canonical;
pub mod prefixed;
#[cfg(feature = "linear")]
mod shapes;

/// Deserialize a string value using `Q`'s [`FromStr`] implementation.
///
/// # Errors
///
/// Returns a deserializer error if the input is not a string or fails to parse as `Q`.
pub fn deserialize<'de, Q, D>(deserializer: D, quantity: &'static str) -> Result<Q, D::Error>
where
    Q: FromStr,
    Q::Err: fmt::Display,
    D: serde::Deserializer<'de>,
{
    deserialize_with(
        deserializer,
        format_args!("a {quantity} string containing a value and units"),
        str::parse::<Q>,
    )
}

/// Deserialize a string value using a custom parser closure and expectation message.
///
/// # Errors
///
/// Returns a deserializer error if the input is not a string or `parse` returns an error.
pub fn deserialize_with<'de, Q, E: fmt::Display, D: serde::Deserializer<'de>>(
    deserializer: D,
    expectation: impl fmt::Display,
    parse: impl FnOnce(&str) -> Result<Q, E>,
) -> Result<Q, D::Error> {
    struct QuantityVisitor<P, Expectation> {
        parse: P,
        expectation: Expectation,
    }

    impl<'de, Q, E, P, Expectation> Visitor<'de> for QuantityVisitor<P, Expectation>
    where
        P: FnOnce(&str) -> Result<Q, E>,
        E: fmt::Display,
        Expectation: fmt::Display,
    {
        type Value = Q;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            self.expectation.fmt(f)
        }

        fn visit_str<ErrorType: Error>(self, value: &str) -> Result<Q, ErrorType> {
            (self.parse)(value).map_err(ErrorType::custom)
        }
    }
    deserializer.deserialize_str(QuantityVisitor { parse, expectation })
}
