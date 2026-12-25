//! Serde adapters for signal measurements stored in `f64` fields.
//!
//! Use `#[serde(with = "thaum_signals::serde_prefixed::scalar_f64::db")]`
//! to read and write a gain as an explicit-unit string such as `"60 dB"`.

use crate::{
    CurrentNoiseDensity, DbOhm, DbPerDecade, Dbc, DbcPerHz, Dbfs, Dbm, DbmPerHz, Dbu, Dbuv, Dbv,
    Dbw, Decibel, NoiseFigure, TempCoPpm, VoltageNoiseDensity,
};
use serde::{Deserialize, Deserializer, Serialize, Serializer, ser::Error as _};
use thaum::format::normalize_zero;

macro_rules! delegate_value_adapter {
    ($mod_name:ident, $ty:ident, $doc:literal) => {
        #[doc = $doc]
        pub mod $mod_name {
            use super::*;

            pub fn serialize<S: Serializer>(value: &f64, serializer: S) -> Result<S::Ok, S::Error> {
                $ty::new(*value).serialize(serializer)
            }

            pub fn deserialize<'de, D: Deserializer<'de>>(
                deserializer: D,
            ) -> Result<f64, D::Error> {
                $ty::deserialize(deserializer).map($ty::value)
            }

            thaum::__thaum_serde_collections!(f64);
        }
    };
}

delegate_value_adapter!(db, Decibel, "Gain or attenuation in decibels (`dB`).");
delegate_value_adapter!(dbm, Dbm, "Absolute power level in `dBm`.");
delegate_value_adapter!(dbw, Dbw, "Absolute power level in `dBW`.");
delegate_value_adapter!(dbv, Dbv, "RMS voltage level in `dBV`.");
delegate_value_adapter!(dbuv, Dbuv, "RMS voltage level in `dBuV`.");
delegate_value_adapter!(dbu, Dbu, "RMS voltage level in `dBu`.");
delegate_value_adapter!(
    dbfs,
    Dbfs,
    "Level in decibels relative to full scale (`dBFS`)."
);
delegate_value_adapter!(db_ohm, DbOhm, "Impedance level in `dBohm`.");
delegate_value_adapter!(dbc, Dbc, "Carrier-relative level in `dBc`.");
delegate_value_adapter!(
    dbc_per_hz,
    DbcPerHz,
    "Phase-noise spectral density in `dBc/Hz`."
);
delegate_value_adapter!(dbm_per_hz, DbmPerHz, "Power spectral density in `dBm/Hz`.");
delegate_value_adapter!(db_per_decade, DbPerDecade, "Filter slope in `dB/dec`.");
delegate_value_adapter!(noise_figure, NoiseFigure, "Noise figure in `dB`.");
delegate_value_adapter!(
    ppm_per_degc,
    TempCoPpm,
    "Temperature coefficient in `ppm/degC`."
);

/// Voltage noise density in volts per square root hertz.
pub mod v_per_rthz {
    use super::*;

    pub fn serialize<S: Serializer>(value: &f64, serializer: S) -> Result<S::Ok, S::Error> {
        VoltageNoiseDensity::from_v_per_rthz(*value).serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
        VoltageNoiseDensity::deserialize(deserializer).map(VoltageNoiseDensity::v_per_rthz)
    }

    thaum::__thaum_serde_collections!(f64);
}

/// Current noise density in amperes per square root hertz.
pub mod a_per_rthz {
    use super::*;

    pub fn serialize<S: Serializer>(value: &f64, serializer: S) -> Result<S::Ok, S::Error> {
        CurrentNoiseDensity::from_a_per_rthz(*value).serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
        CurrentNoiseDensity::deserialize(deserializer).map(CurrentNoiseDensity::a_per_rthz)
    }

    thaum::__thaum_serde_collections!(f64);
}

/// Converter resolution in bits.
pub mod bits {
    use super::*;

    pub fn serialize<S: Serializer>(value: &f64, serializer: S) -> Result<S::Ok, S::Error> {
        if !value.is_finite() {
            return Err(S::Error::custom("cannot serialize a non-finite bits value"));
        }
        let v = normalize_zero(*value);
        serializer.collect_str(&format_args!("{v} bits"))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
        thaum::serde_prefixed::deserialize_with(
            deserializer,
            "a bit-resolution string such as \"9.4 bits\"",
            |s| {
                let (v, unit) = thaum::parsing::split_quantity(s)?;
                if !unit.eq_ignore_ascii_case("bits") && !unit.eq_ignore_ascii_case("bit") {
                    return Err(thaum::ParseQuantityError::new(format!(
                        "expected 'bits' unit in '{}'",
                        s.trim()
                    )));
                }
                Ok(v)
            },
        )
    }

    thaum::__thaum_serde_collections!(f64);
}
