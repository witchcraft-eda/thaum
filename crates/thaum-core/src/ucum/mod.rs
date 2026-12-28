//! Unified Code for Units of Measure (UCUM) case-sensitive (`c/s`) parser and formatter.
//!
//! Implements strict case-sensitive UCUM unit parsing, curly-brace `{...}` annotation handling,
//! decimal SI and binary prefixes restricted to prefixable atoms, compound `.` / `/` / signed
//! exponent expressions, typed quantity and temperature parsing, dynamic quantity interop, and
//! lossless UCUM formatting.

#![cfg(feature = "alloc")]

mod atoms;
mod format;
mod parser;
mod term;

#[cfg(test)]
mod tests;

pub use format::{
    format_ucum_dyn, format_ucum_quantity, format_ucum_temperature, format_ucum_unit,
    ucum_code_for_kind,
};
#[allow(unused_imports)]
pub(crate) use parser::parse_ucum_unit_impl;
pub use parser::{parse_ucum_dyn, parse_ucum_quantity, parse_ucum_temperature, parse_ucum_unit};
pub use term::ParsedUcumUnit;
