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
//!
//! Semiconductor IC engineering units cannot be mixed with base quantities or each other:
//!
//! ```compile_fail
//! use thaum::f64::ohm;
//! use thaum_signals::SheetResistance;
//! let _ = SheetResistance::from_ohms_per_square(100.0) + 50.0 * ohm;
//! ```
//!
//! ```compile_fail
//! use thaum_signals::{GateCapPerWidth, GmPerWidth};
//! let _ = GateCapPerWidth::from_ff_per_um(1.2) + GmPerWidth::from_ms_per_mm(600.0);
//! ```
//!
//! ```compile_fail
//! use thaum::f64::volt;
//! use thaum_signals::TransconductanceEfficiency;
//! let _ = TransconductanceEfficiency::from_per_volt(15.0) + 1.0 * volt;
//! ```
#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
extern crate alloc;
#[cfg(all(test, not(feature = "std")))]
extern crate std;

mod log;
mod noise;
mod rf {
    use crate::{Dbm, Dbuv, Dbv, Dbw, LogError};
    use thaum::f64::{Power, Resistance, Voltage};

    /// Standard RF reference characteristic impedance (`50 Ω`).
    pub const Z0_50_OHM: Resistance = Resistance::from_bits(50.0_f64.to_bits());

    /// RF logarithmic voltage-level conversions for [`Voltage`].
    pub trait RfVoltageExt: Sized {
        /// Convert this RMS voltage across characteristic impedance `z0` to [`Dbm`].
        ///
        /// # Errors
        ///
        /// Returns [`LogError::InvalidImpedance`] if `z0` is not finite and strictly positive,
        /// [`LogError::NonPositiveInput`] if `self` is zero or non-finite, or
        /// [`LogError::Overflow`] if the resulting level is not finite.
        fn to_dbm(self, z0: Resistance) -> Result<Dbm, LogError>;

        /// Convert this RMS voltage across a standard `50 Ω` load ([`Z0_50_OHM`]) to [`Dbm`].
        ///
        /// # Errors
        ///
        /// Returns [`LogError::NonPositiveInput`] if `self` is zero or non-finite, or
        /// [`LogError::Overflow`] if the resulting level is not finite.
        fn to_dbm_50ohm(self) -> Result<Dbm, LogError>;

        /// Convert this RMS voltage to [`Dbv`].
        ///
        /// # Errors
        ///
        /// Returns [`LogError::NonPositiveInput`] if `self` is zero or non-finite, or
        /// [`LogError::Overflow`] if the resulting level is not finite.
        fn to_dbv(self) -> Result<Dbv, LogError>;

        /// Convert this RMS voltage to [`Dbuv`].
        ///
        /// # Errors
        ///
        /// Returns [`LogError::NonPositiveInput`] if `self` is zero or non-finite, or
        /// [`LogError::Overflow`] if the resulting level is not finite.
        fn to_dbuv(self) -> Result<Dbuv, LogError>;

        /// Convert a [`Dbm`] power level across characteristic impedance `z0` into RMS voltage.
        ///
        /// # Errors
        ///
        /// Returns [`LogError::InvalidImpedance`] if `z0` is not finite and strictly positive,
        /// [`LogError::NonFinite`] if `level` is not finite, or [`LogError::Overflow`] if the
        /// resulting voltage overflows or underflows to zero.
        fn from_dbm(level: Dbm, z0: Resistance) -> Result<Self, LogError>;

        /// Convert a [`Dbm`] power level across a `50 Ω` load ([`Z0_50_OHM`]) into RMS voltage.
        ///
        /// # Errors
        ///
        /// Returns [`LogError::NonFinite`] if `level` is not finite, or [`LogError::Overflow`]
        /// if the resulting voltage overflows or underflows to zero.
        fn from_dbm_50ohm(level: Dbm) -> Result<Self, LogError>;
    }

    impl RfVoltageExt for Voltage {
        #[inline]
        fn to_dbm(self, z0: Resistance) -> Result<Dbm, LogError> {
            Dbm::try_from_rms_voltage(self, z0)
        }

        #[inline]
        fn to_dbm_50ohm(self) -> Result<Dbm, LogError> {
            Dbm::try_from_rms_voltage_50ohm(self)
        }

        #[inline]
        fn to_dbv(self) -> Result<Dbv, LogError> {
            Dbv::try_from_voltage(self)
        }

        #[inline]
        fn to_dbuv(self) -> Result<Dbuv, LogError> {
            Dbuv::try_from_voltage(self)
        }

        #[inline]
        fn from_dbm(level: Dbm, z0: Resistance) -> Result<Self, LogError> {
            level.try_to_rms_voltage(z0)
        }

        #[inline]
        fn from_dbm_50ohm(level: Dbm) -> Result<Self, LogError> {
            level.try_to_rms_voltage_50ohm()
        }
    }

    /// RF logarithmic power-level conversions for [`Power`].
    pub trait RfPowerExt: Sized {
        /// Convert this physical power to [`Dbm`].
        ///
        /// # Errors
        ///
        /// Returns [`LogError::NonPositiveInput`] if `self` is not finite and strictly positive,
        /// or [`LogError::Overflow`] if the resulting level is not finite.
        fn to_dbm(self) -> Result<Dbm, LogError>;

        /// Convert this physical power to [`Dbw`].
        ///
        /// # Errors
        ///
        /// Returns [`LogError::NonPositiveInput`] if `self` is not finite and strictly positive,
        /// or [`LogError::Overflow`] if the resulting level is not finite.
        fn to_dbw(self) -> Result<Dbw, LogError>;

        /// Convert a [`Dbm`] power level to physical [`Power`].
        ///
        /// # Errors
        ///
        /// Returns [`LogError::NonFinite`] if `level` is not finite, or [`LogError::Overflow`]
        /// if the resulting power overflows or underflows to zero.
        fn from_dbm(level: Dbm) -> Result<Self, LogError>;

        /// Convert a [`Dbw`] power level to physical [`Power`].
        ///
        /// # Errors
        ///
        /// Returns [`LogError::NonFinite`] if `level` is not finite, or [`LogError::Overflow`]
        /// if the resulting power overflows or underflows to zero.
        fn from_dbw(level: Dbw) -> Result<Self, LogError>;
    }

    impl RfPowerExt for Power {
        #[inline]
        fn to_dbm(self) -> Result<Dbm, LogError> {
            Dbm::try_from_power(self)
        }

        #[inline]
        fn to_dbw(self) -> Result<Dbw, LogError> {
            Dbw::try_from_power(self)
        }

        #[inline]
        fn from_dbm(level: Dbm) -> Result<Self, LogError> {
            level.try_to_power()
        }

        #[inline]
        fn from_dbw(level: Dbw) -> Result<Self, LogError> {
            level.try_to_power()
        }
    }
}
mod semiconductor;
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
pub use rf::{RfPowerExt, RfVoltageExt, Z0_50_OHM};
pub use semiconductor::{
    GainBandwidth, GateCapPerWidth, GmPerWidth, SemiconductorError, SheetResistance,
    TransconductanceEfficiency,
};
pub use tempco::TempCoPpm;
