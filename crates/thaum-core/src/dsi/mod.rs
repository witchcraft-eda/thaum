//! PTB/BIPM Digital SI (`D-SI` v2.2.0) JSON and XML interchange.
//!
//! Implements the official PTB/BIPM Digital SI data model (`si:real`, `si:realList`,
//! `si:expandedUnc`, and `si:coverageInterval`) under XML namespace [`DSI_XML_NAMESPACE`]
//! (`https://ptb.de/si`) in pure safe Rust with full `#![no_std]` + `alloc` support.
//!
//! Both official PTB backslash unit strings (for example `\volt`, `\milli\volt`, `\kilo\ohm`,
//! `\kilogram`, `\metre\second\tothe{-1}`, `\metre\per\second`) and case-sensitive UCUM unit
//! strings (`"V"`, `"mV"`, `"kOhm"`, `"m/s"`, `"kg.m/s2"`, `"Cel"`) are parsed and verified
//! against physical dimensions and nominal quantity kinds.

#![cfg(feature = "d-si")]

mod json;
mod records;
mod types;
mod units;
mod xml;

pub use records::{DsiReal, DsiRealDyn, DsiRealList};
pub use types::{
    DSI_VERSION, DSI_XML_NAMESPACE, DsiCoverageInterval, DsiDistribution, DsiError,
    DsiExpandedUncertainty, DsiUnitFormat,
};
pub use units::{dsi_code_for_kind, dsi_unit_to_ucum, format_dsi_unit, parse_dsi_unit};
