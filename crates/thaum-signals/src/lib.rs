#![cfg_attr(not(feature = "std"), no_std)]
#![doc = include_str!("../README.md")]
#![deny(missing_docs)]
//! # Compile-time safety
//!
//! Adding two absolute power levels or mixing incompatible references is rejected:
//!
//! ```compile_fail
//! use thaum_signals::Dbm;
//! let _ = Dbm::new(0.0) + Dbm::new(0.0);
//! ```
//!
//! ```compile_fail
//! use thaum_signals::{Dbm, Dbv};
//! let _ = Dbm::new(0.0) - Dbv::new(0.0);
//! ```
//!
//! ```compile_fail
//! use thaum_signals::{CurrentNoiseDensity, VoltageNoiseDensity};
//! let _ = VoltageNoiseDensity::from_nv_per_rthz(1.0) + CurrentNoiseDensity::from_pa_per_rthz(1.0);
//! ```
//!
//! ```compile_fail
//! use thaum_signals::{VoltageNoiseDensity, VoltagePsd};
//! let _ = VoltageNoiseDensity::from_nv_per_rthz(1.0) + VoltagePsd::from_v2_per_hz(1e-18);
//! ```
//!
//! ```compile_fail
//! use thaum::f64::*;
//! use thaum_signals::VoltageNoiseDensity;
//! let _ = VoltageNoiseDensity::from_nv_per_rthz(1.0) + 1.0 * volt;
//! ```
#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
extern crate alloc;
#[cfg(all(test, not(feature = "std")))]
extern crate std;

mod log;
mod noise;
mod tempco;

/// Explicit-unit strings for signal measurements.
#[cfg(feature = "serde")]
pub mod serde_prefixed {
    pub mod scalar_f64;
}

pub use log::{
    DbOhm, DbPerDecade, Dbc, DbcPerHz, Dbfs, Dbm, DbmPerHz, Dbu, Dbuv, Dbv, Dbw, Decade, Decibel,
    LogError, Neper, NoiseFigure, Octave,
};
pub use noise::{CurrentNoiseDensity, CurrentPsd, NoiseError, VoltageNoiseDensity, VoltagePsd};
#[doc(hidden)]
pub use noise::{psd_unit, spectral_unit};
pub use tempco::TempCoPpm;
