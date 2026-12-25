#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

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
