use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use super::{PrefixedSeries, UnitSeries, validate_all_finite};
use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error as _, ser::Error as _};
use thaum::PrefixedUnit;
use thaum_signals::{
    CurrentNoiseDensity, Dbc, DbcPerHz, Dbfs, Dbm, DbmPerHz, Dbv, Dbw, Decibel, VoltageNoiseDensity,
};

/// Serialize `Vec<Q>` as `PrefixedSeries<Q>` (`{ "prefix", "unit", "values" }`).
///
/// # Errors
///
/// Returns `S::Error` if any value is non-finite or outside `Q`'s representable range,
/// or if serialization fails.
pub fn serialize<Q, S>(values: &[Q], serializer: S) -> Result<S::Ok, S::Error>
where
    Q: PrefixedUnit,
    S: Serializer,
{
    PrefixedSeries::<Q>::from_quantities(values).serialize(serializer)
}

/// Deserialize `PrefixedSeries<Q>` into `Vec<Q>`, strictly rejecting bare JSON arrays.
///
/// # Errors
///
/// Returns `D::Error` if the input is not a valid headered [`PrefixedSeries`] for `Q`
/// or if deserialization fails.
pub fn deserialize<'de, Q, D>(deserializer: D) -> Result<Vec<Q>, D::Error>
where
    Q: PrefixedUnit,
    D: Deserializer<'de>,
{
    PrefixedSeries::<Q>::deserialize(deserializer).map(|s| s.to_quantities())
}

/// Serde adapter for `Option<Vec<Q>>` serialized as an optional [`PrefixedSeries`].
pub mod option {
    use super::*;

    /// Serialize `Option<Vec<Q>>` as an optional [`PrefixedSeries`].
    ///
    /// # Errors
    ///
    /// Returns `S::Error` if any sample is non-finite or outside `Q`'s representable range,
    /// or if serialization fails.
    pub fn serialize<Q, S>(values: &Option<Vec<Q>>, serializer: S) -> Result<S::Ok, S::Error>
    where
        Q: PrefixedUnit,
        S: Serializer,
    {
        match values {
            Some(v) => PrefixedSeries::<Q>::from_quantities(v).serialize(serializer),
            None => serializer.serialize_none(),
        }
    }

    /// Deserialize an optional [`PrefixedSeries`] into `Option<Vec<Q>>`.
    ///
    /// # Errors
    ///
    /// Returns `D::Error` if the input is neither null/absent nor a valid headered
    /// [`PrefixedSeries`] for `Q`.
    pub fn deserialize<'de, Q, D>(deserializer: D) -> Result<Option<Vec<Q>>, D::Error>
    where
        Q: PrefixedUnit,
        D: Deserializer<'de>,
    {
        Option::<PrefixedSeries<Q>>::deserialize(deserializer)
            .map(|opt| opt.map(|s| s.to_quantities()))
    }
}

macro_rules! si_f64_series_adapter {
    ($mod_name:ident, $qty:path, $desc:literal) => {
        #[doc = concat!(
            "Serde adapter for `Vec<f64>` storing ",
            $desc,
            " values as a headered [`PrefixedSeries`].",
        )]
        pub mod $mod_name {
            use super::*;

            #[doc = concat!(
                "Serialize SI `f64` values as a headered ",
                $desc,
                " [`PrefixedSeries`].\n\n",
                "# Errors\n\n",
                "Returns `S::Error` if any value is non-finite or outside the representable ",
                "range, or if serialization fails.",
            )]
            pub fn serialize<S: Serializer>(
                values: &[f64],
                serializer: S,
            ) -> Result<S::Ok, S::Error> {
                PrefixedSeries::<$qty>::from_si_slice(values).serialize(serializer)
            }

            #[doc = concat!(
                "Deserialize a headered ",
                $desc,
                " [`PrefixedSeries`] into SI `Vec<f64>` values.\n\n",
                "# Errors\n\n",
                "Returns `D::Error` if the input is not a valid headered ",
                $desc,
                " [`PrefixedSeries`] or if deserialization fails.",
            )]
            pub fn deserialize<'de, D: Deserializer<'de>>(
                deserializer: D,
            ) -> Result<Vec<f64>, D::Error> {
                PrefixedSeries::<$qty>::deserialize(deserializer).map(|s| s.to_si_vec())
            }
        }
    };
}

si_f64_series_adapter!(time_s, thaum::f64::Time, "SI time (`s`)");
si_f64_series_adapter!(freq_hz, thaum::f64::Frequency, "SI frequency (`Hz`)");
si_f64_series_adapter!(voltage_v, thaum::f64::Voltage, "SI voltage (`V`)");
si_f64_series_adapter!(current_a, thaum::f64::Current, "SI current (`A`)");
si_f64_series_adapter!(
    resistance_ohm,
    thaum::f64::Resistance,
    "SI resistance (`ohm`)"
);
si_f64_series_adapter!(
    capacitance_f,
    thaum::f64::Capacitance,
    "SI capacitance (`F`)"
);

/// Serde adapter for `Vec<f64>` storing angle values in degrees (`deg`).
pub mod deg_f64 {
    use super::*;

    /// Serialize degree values as a headered angle [`PrefixedSeries`].
    ///
    /// # Errors
    ///
    /// Returns `S::Error` if any value is non-finite or outside the representable range,
    /// or if serialization fails.
    pub fn serialize<S: Serializer>(values: &[f64], serializer: S) -> Result<S::Ok, S::Error> {
        PrefixedSeries::<thaum::f64::Angle>::from_degree_values(values.to_vec())
            .map_err(S::Error::custom)?
            .serialize(serializer)
    }

    /// Deserialize a headered angle [`PrefixedSeries`] into `Vec<f64>` values in degrees (`deg`).
    ///
    /// # Errors
    ///
    /// Returns `D::Error` if the input is not a valid angle [`PrefixedSeries`], if any
    /// converted degree value is non-finite, or if deserialization fails.
    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<f64>, D::Error> {
        let degrees = PrefixedSeries::<thaum::f64::Angle>::deserialize(deserializer)?.to_deg_vec();
        validate_all_finite(&degrees).map_err(D::Error::custom)?;
        Ok(degrees)
    }
}

/// Serde adapter for `BTreeMap<String, Vec<f64>>` storing named SI voltage (`V`) series.
pub mod voltage_v_map {
    use super::*;
    use serde::ser::SerializeMap;

    /// Serialize a map of named SI voltage vectors as headered [`PrefixedSeries`] entries.
    ///
    /// # Errors
    ///
    /// Returns `S::Error` if any value is non-finite or outside the representable range,
    /// or if serialization fails.
    pub fn serialize<S: Serializer>(
        map: &BTreeMap<String, Vec<f64>>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let mut ser = serializer.serialize_map(Some(map.len()))?;
        for (k, vals) in map {
            let series = PrefixedSeries::<thaum::f64::Voltage>::from_si_slice(vals);
            ser.serialize_entry(k, &series)?;
        }
        ser.end()
    }

    /// Deserialize a map of headered voltage [`PrefixedSeries`] entries into SI `Vec<f64>` values.
    ///
    /// # Errors
    ///
    /// Returns `D::Error` if any entry is not a valid voltage [`PrefixedSeries`] or if
    /// deserialization fails.
    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<BTreeMap<String, Vec<f64>>, D::Error> {
        let raw =
            BTreeMap::<String, PrefixedSeries<thaum::f64::Voltage>>::deserialize(deserializer)?;
        Ok(raw.into_iter().map(|(k, s)| (k, s.to_si_vec())).collect())
    }
}

/// Serde adapter for `Vec<Decibel>` serialized as a `dB` [`UnitSeries`].
pub mod decibels {
    use super::*;

    /// Serialize [`Decibel`] values as a headered `dB` [`UnitSeries`].
    ///
    /// # Errors
    ///
    /// Returns `S::Error` if any value is non-finite or if serialization fails.
    pub fn serialize<S: Serializer>(values: &[Decibel], serializer: S) -> Result<S::Ok, S::Error> {
        UnitSeries::from_decibels(values)
            .map_err(S::Error::custom)?
            .serialize(serializer)
    }

    /// Deserialize a headered `dB` [`UnitSeries`] into `Vec<Decibel>`.
    ///
    /// # Errors
    ///
    /// Returns `D::Error` if the input is not a valid [`UnitSeries`] with unit `"dB"`.
    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<Decibel>, D::Error> {
        let s = UnitSeries::deserialize(deserializer)?;
        if s.unit() != "dB" {
            return Err(D::Error::custom(format!(
                "expected unit 'dB' in decibel series, found '{}'",
                s.unit_label()
            )));
        }
        Ok(s.values().iter().copied().map(Decibel::new).collect())
    }
}

/// Serde adapter for `Vec<Dbm>` serialized as a `dBm` [`UnitSeries`].
pub mod dbm {
    use super::*;

    /// Serialize [`Dbm`] values as a headered `dBm` [`UnitSeries`].
    ///
    /// # Errors
    ///
    /// Returns `S::Error` if any value is non-finite or if serialization fails.
    pub fn serialize<S: Serializer>(values: &[Dbm], serializer: S) -> Result<S::Ok, S::Error> {
        UnitSeries::from_dbm(values)
            .map_err(S::Error::custom)?
            .serialize(serializer)
    }

    /// Deserialize a headered `dBm` [`UnitSeries`] into `Vec<Dbm>`.
    ///
    /// # Errors
    ///
    /// Returns `D::Error` if the input is not a valid [`UnitSeries`] with unit `"dBm"`.
    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<Dbm>, D::Error> {
        let s = UnitSeries::deserialize(deserializer)?;
        if s.unit() != "dBm" {
            return Err(D::Error::custom(format!(
                "expected unit 'dBm' in power series, found '{}'",
                s.unit_label()
            )));
        }
        Ok(s.values().iter().copied().map(Dbm::new).collect())
    }
}

/// Serde adapter for `Vec<Dbc>` serialized as a `dBc` [`UnitSeries`].
pub mod dbc {
    use super::*;

    /// Serialize [`Dbc`] values as a headered `dBc` [`UnitSeries`].
    ///
    /// # Errors
    ///
    /// Returns `S::Error` if any value is non-finite or if serialization fails.
    pub fn serialize<S: Serializer>(values: &[Dbc], serializer: S) -> Result<S::Ok, S::Error> {
        UnitSeries::from_dbc(values)
            .map_err(S::Error::custom)?
            .serialize(serializer)
    }

    /// Deserialize a headered `dBc` [`UnitSeries`] into `Vec<Dbc>`.
    ///
    /// # Errors
    ///
    /// Returns `D::Error` if the input is not a valid [`UnitSeries`] with unit `"dBc"`.
    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<Dbc>, D::Error> {
        let s = UnitSeries::deserialize(deserializer)?;
        if s.unit() != "dBc" {
            return Err(D::Error::custom(format!(
                "expected unit 'dBc' in carrier-relative series, found '{}'",
                s.unit_label()
            )));
        }
        Ok(s.values().iter().copied().map(Dbc::new).collect())
    }
}

/// Serde adapter for `Vec<DbcPerHz>` serialized as a `dBc/Hz` [`UnitSeries`].
pub mod dbc_per_hz {
    use super::*;

    /// Serialize [`DbcPerHz`] values as a headered `dBc/Hz` [`UnitSeries`].
    ///
    /// # Errors
    ///
    /// Returns `S::Error` if any value is non-finite or if serialization fails.
    pub fn serialize<S: Serializer>(values: &[DbcPerHz], serializer: S) -> Result<S::Ok, S::Error> {
        UnitSeries::from_dbc_per_hz(values)
            .map_err(S::Error::custom)?
            .serialize(serializer)
    }

    /// Deserialize a headered `dBc/Hz` [`UnitSeries`] into `Vec<DbcPerHz>`.
    ///
    /// # Errors
    ///
    /// Returns `D::Error` if the input is not a valid [`UnitSeries`] with unit `"dBc/Hz"`.
    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<DbcPerHz>, D::Error> {
        let s = UnitSeries::deserialize(deserializer)?;
        if s.unit() != "dBc/Hz" {
            return Err(D::Error::custom(format!(
                "expected unit 'dBc/Hz' in phase-noise series, found '{}'",
                s.unit_label()
            )));
        }
        Ok(s.values().iter().copied().map(DbcPerHz::new).collect())
    }
}

/// Serde adapter for `Vec<VoltageNoiseDensity>` serialized as a `V/rtHz` [`UnitSeries`].
pub mod voltage_noise {
    use super::*;

    /// Serialize [`VoltageNoiseDensity`] values as a headered `V/rtHz` [`UnitSeries`].
    ///
    /// # Errors
    ///
    /// Returns `S::Error` if any sample is non-finite or outside the representable range,
    /// or if serialization fails.
    pub fn serialize<S: Serializer>(
        values: &[VoltageNoiseDensity],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        UnitSeries::from_voltage_noise(values)
            .map_err(S::Error::custom)?
            .serialize(serializer)
    }

    /// Deserialize a headered `V/rtHz` [`UnitSeries`] into `Vec<VoltageNoiseDensity>`.
    ///
    /// # Errors
    ///
    /// Returns `D::Error` if the input is not a valid [`UnitSeries`] with unit `"V/rtHz"`
    /// or if SI conversion fails.
    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<VoltageNoiseDensity>, D::Error> {
        let s = UnitSeries::deserialize(deserializer)?;
        if s.unit() != "V/rtHz" {
            return Err(D::Error::custom(format!(
                "expected unit 'V/rtHz' in voltage noise series, found '{}'",
                s.unit_label()
            )));
        }
        let si = s.to_si_vec().map_err(D::Error::custom)?;
        Ok(si
            .into_iter()
            .map(VoltageNoiseDensity::from_v_per_rthz)
            .collect())
    }
}

/// Serde adapter for `Vec<f64>` storing SI voltage noise density (`V/rtHz`) as a [`UnitSeries`].
pub mod voltage_noise_f64 {
    use super::*;

    /// Serialize SI voltage noise density values as a headered `V/rtHz` [`UnitSeries`].
    ///
    /// # Errors
    ///
    /// Returns `S::Error` if any sample is non-finite or outside the representable range,
    /// or if serialization fails.
    pub fn serialize<S: Serializer>(values: &[f64], serializer: S) -> Result<S::Ok, S::Error> {
        UnitSeries::from_voltage_noise_si(values)
            .map_err(S::Error::custom)?
            .serialize(serializer)
    }

    /// Deserialize a headered `V/rtHz` [`UnitSeries`] into SI `Vec<f64>` values.
    ///
    /// # Errors
    ///
    /// Returns `D::Error` if the input is not a valid [`UnitSeries`] with unit `"V/rtHz"`
    /// or if SI conversion fails.
    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<f64>, D::Error> {
        let s = UnitSeries::deserialize(deserializer)?;
        if s.unit() != "V/rtHz" {
            return Err(D::Error::custom(format!(
                "expected unit 'V/rtHz' in voltage noise series, found '{}'",
                s.unit_label()
            )));
        }
        s.to_si_vec().map_err(D::Error::custom)
    }
}

/// Serde adapter for `Vec<f64>` storing raw decibel (`dB`) values as a [`UnitSeries`].
pub mod db_f64 {
    use super::*;

    /// Serialize raw decibel values as a headered `dB` [`UnitSeries`].
    ///
    /// # Errors
    ///
    /// Returns `S::Error` if any value is non-finite or if serialization fails.
    pub fn serialize<S: Serializer>(values: &[f64], serializer: S) -> Result<S::Ok, S::Error> {
        UnitSeries::from_db(values.to_vec())
            .map_err(S::Error::custom)?
            .serialize(serializer)
    }

    /// Deserialize a headered `dB` [`UnitSeries`] into raw `Vec<f64>` values.
    ///
    /// # Errors
    ///
    /// Returns `D::Error` if the input is not a valid [`UnitSeries`] with unit `"dB"`.
    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<f64>, D::Error> {
        let s = UnitSeries::deserialize(deserializer)?;
        if s.unit() != "dB" {
            return Err(D::Error::custom(format!(
                "expected unit 'dB', found '{}'",
                s.unit_label()
            )));
        }
        Ok(s.values().to_vec())
    }
}

/// Serde adapter for `Vec<f64>` storing raw full-scale decibel (`dBFS`) values as a [`UnitSeries`].
pub mod dbfs_f64 {
    use super::*;

    /// Serialize raw full-scale decibel values as a headered `dBFS` [`UnitSeries`].
    ///
    /// # Errors
    ///
    /// Returns `S::Error` if any value is non-finite or if serialization fails.
    pub fn serialize<S: Serializer>(values: &[f64], serializer: S) -> Result<S::Ok, S::Error> {
        UnitSeries::from_dbfs(values.to_vec())
            .map_err(S::Error::custom)?
            .serialize(serializer)
    }

    /// Deserialize a headered `dBFS` [`UnitSeries`] into raw `Vec<f64>` values.
    ///
    /// # Errors
    ///
    /// Returns `D::Error` if the input is not a valid [`UnitSeries`] with unit `"dBFS"`.
    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<f64>, D::Error> {
        let s = UnitSeries::deserialize(deserializer)?;
        if s.unit() != "dBFS" {
            return Err(D::Error::custom(format!(
                "expected unit 'dBFS', found '{}'",
                s.unit_label()
            )));
        }
        Ok(s.values().to_vec())
    }
}

/// Serde adapter for `Vec<f64>` storing raw voltage-level (`dBV`) values as a [`UnitSeries`].
pub mod dbv_f64 {
    use super::*;

    /// Serialize raw `dBV` values as a headered `dBV` [`UnitSeries`].
    ///
    /// # Errors
    ///
    /// Returns `S::Error` if any value is non-finite or if serialization fails.
    pub fn serialize<S: Serializer>(values: &[f64], serializer: S) -> Result<S::Ok, S::Error> {
        UnitSeries::from_dbv(values.to_vec())
            .map_err(S::Error::custom)?
            .serialize(serializer)
    }

    /// Deserialize a headered `dBV` [`UnitSeries`] into raw `Vec<f64>` values.
    ///
    /// # Errors
    ///
    /// Returns `D::Error` if the input is not a valid [`UnitSeries`] with unit `"dBV"`.
    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<f64>, D::Error> {
        let s = UnitSeries::deserialize(deserializer)?;
        if s.unit() != "dBV" {
            return Err(D::Error::custom(format!(
                "expected unit 'dBV', found '{}'",
                s.unit_label()
            )));
        }
        Ok(s.values().to_vec())
    }
}

/// Serde adapter for `Vec<Dbw>` serialized as a `dBW` [`UnitSeries`].
pub mod dbw {
    use super::*;

    /// Serialize [`Dbw`] values as a headered `dBW` [`UnitSeries`].
    ///
    /// # Errors
    ///
    /// Returns `S::Error` if any value is non-finite or if serialization fails.
    pub fn serialize<S: Serializer>(values: &[Dbw], serializer: S) -> Result<S::Ok, S::Error> {
        UnitSeries::from_dbw(values)
            .map_err(S::Error::custom)?
            .serialize(serializer)
    }

    /// Deserialize a headered `dBW` [`UnitSeries`] into `Vec<Dbw>`.
    ///
    /// # Errors
    ///
    /// Returns `D::Error` if the input is not a valid [`UnitSeries`] with unit `"dBW"`.
    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<Dbw>, D::Error> {
        let s = UnitSeries::deserialize(deserializer)?;
        if s.unit() != "dBW" {
            return Err(D::Error::custom(format!(
                "expected unit 'dBW' in power series, found '{}'",
                s.unit_label()
            )));
        }
        Ok(s.values().iter().copied().map(Dbw::new).collect())
    }
}

/// Serde adapter for `Vec<Dbv>` serialized as a `dBV` [`UnitSeries`].
pub mod dbv {
    use super::*;

    /// Serialize [`Dbv`] values as a headered `dBV` [`UnitSeries`].
    ///
    /// # Errors
    ///
    /// Returns `S::Error` if any value is non-finite or if serialization fails.
    pub fn serialize<S: Serializer>(values: &[Dbv], serializer: S) -> Result<S::Ok, S::Error> {
        UnitSeries::from_dbv_typed(values)
            .map_err(S::Error::custom)?
            .serialize(serializer)
    }

    /// Deserialize a headered `dBV` [`UnitSeries`] into `Vec<Dbv>`.
    ///
    /// # Errors
    ///
    /// Returns `D::Error` if the input is not a valid [`UnitSeries`] with unit `"dBV"`.
    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<Dbv>, D::Error> {
        let s = UnitSeries::deserialize(deserializer)?;
        if s.unit() != "dBV" {
            return Err(D::Error::custom(format!(
                "expected unit 'dBV' in voltage series, found '{}'",
                s.unit_label()
            )));
        }
        Ok(s.values().iter().copied().map(Dbv::new).collect())
    }
}

/// Serde adapter for `Vec<Dbfs>` serialized as a `dBFS` [`UnitSeries`].
pub mod dbfs {
    use super::*;

    /// Serialize [`Dbfs`] values as a headered `dBFS` [`UnitSeries`].
    ///
    /// # Errors
    ///
    /// Returns `S::Error` if any value is non-finite or if serialization fails.
    pub fn serialize<S: Serializer>(values: &[Dbfs], serializer: S) -> Result<S::Ok, S::Error> {
        UnitSeries::from_dbfs_typed(values)
            .map_err(S::Error::custom)?
            .serialize(serializer)
    }

    /// Deserialize a headered `dBFS` [`UnitSeries`] into `Vec<Dbfs>`.
    ///
    /// # Errors
    ///
    /// Returns `D::Error` if the input is not a valid [`UnitSeries`] with unit `"dBFS"`.
    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<Dbfs>, D::Error> {
        let s = UnitSeries::deserialize(deserializer)?;
        if s.unit() != "dBFS" {
            return Err(D::Error::custom(format!(
                "expected unit 'dBFS', found '{}'",
                s.unit_label()
            )));
        }
        Ok(s.values().iter().copied().map(Dbfs::new).collect())
    }
}

/// Serde adapter for `Vec<DbmPerHz>` serialized as a `dBm/Hz` [`UnitSeries`].
pub mod dbm_per_hz {
    use super::*;

    /// Serialize [`DbmPerHz`] values as a headered `dBm/Hz` [`UnitSeries`].
    ///
    /// # Errors
    ///
    /// Returns `S::Error` if any value is non-finite or if serialization fails.
    pub fn serialize<S: Serializer>(values: &[DbmPerHz], serializer: S) -> Result<S::Ok, S::Error> {
        UnitSeries::from_dbm_per_hz(values)
            .map_err(S::Error::custom)?
            .serialize(serializer)
    }

    /// Deserialize a headered `dBm/Hz` [`UnitSeries`] into `Vec<DbmPerHz>`.
    ///
    /// # Errors
    ///
    /// Returns `D::Error` if the input is not a valid [`UnitSeries`] with unit `"dBm/Hz"`.
    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<DbmPerHz>, D::Error> {
        let s = UnitSeries::deserialize(deserializer)?;
        if s.unit() != "dBm/Hz" {
            return Err(D::Error::custom(format!(
                "expected unit 'dBm/Hz', found '{}'",
                s.unit_label()
            )));
        }
        Ok(s.values().iter().copied().map(DbmPerHz::new).collect())
    }
}

/// Serde adapter for `Vec<CurrentNoiseDensity>` serialized as an `A/rtHz` [`UnitSeries`].
pub mod current_noise {
    use super::*;

    /// Serialize [`CurrentNoiseDensity`] values as a headered `A/rtHz` [`UnitSeries`].
    ///
    /// # Errors
    ///
    /// Returns `S::Error` if any sample is non-finite or outside the representable range,
    /// or if serialization fails.
    pub fn serialize<S: Serializer>(
        values: &[CurrentNoiseDensity],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        UnitSeries::from_current_noise(values)
            .map_err(S::Error::custom)?
            .serialize(serializer)
    }

    /// Deserialize a headered `A/rtHz` [`UnitSeries`] into `Vec<CurrentNoiseDensity>`.
    ///
    /// # Errors
    ///
    /// Returns `D::Error` if the input is not a valid [`UnitSeries`] with unit `"A/rtHz"`
    /// or if SI conversion fails.
    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<CurrentNoiseDensity>, D::Error> {
        let s = UnitSeries::deserialize(deserializer)?;
        if s.unit() != "A/rtHz" {
            return Err(D::Error::custom(format!(
                "expected unit 'A/rtHz' in current noise series, found '{}'",
                s.unit_label()
            )));
        }
        let si = s.to_si_vec().map_err(D::Error::custom)?;
        Ok(si
            .into_iter()
            .map(CurrentNoiseDensity::from_a_per_rthz)
            .collect())
    }
}

/// Serde adapter for `Vec<f64>` storing voltage ratios (`V/V`) as a [`UnitSeries`].
pub mod v_per_v_f64 {
    use super::*;

    /// Serialize voltage-ratio values as a headered `V/V` [`UnitSeries`].
    ///
    /// # Errors
    ///
    /// Returns `S::Error` if any value is non-finite or if serialization fails.
    pub fn serialize<S: Serializer>(values: &[f64], serializer: S) -> Result<S::Ok, S::Error> {
        UnitSeries::from_v_per_v(values.to_vec())
            .map_err(S::Error::custom)?
            .serialize(serializer)
    }

    /// Deserialize a headered `V/V` or `1` [`UnitSeries`] into `Vec<f64>`.
    ///
    /// # Errors
    ///
    /// Returns `D::Error` if the input is not a valid dimensionless ratio [`UnitSeries`]
    /// with unit `"V/V"` or `"1"`.
    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<f64>, D::Error> {
        let s = UnitSeries::deserialize(deserializer)?;
        if s.quantity_kind()
            .is_some_and(|k| k != thaum::QuantityKind::Ratio)
        {
            return Err(D::Error::custom(format!(
                "expected dimensionless ratio series, found kind '{}'",
                s.quantity_kind().unwrap().as_str()
            )));
        }
        if s.unit() != "V/V" && s.unit() != "1" {
            return Err(D::Error::custom(format!(
                "expected unit 'V/V' or '1', found '{}'",
                s.unit_label()
            )));
        }
        Ok(s.values().to_vec())
    }
}

/// Serde adapter for `Vec<f64>` storing dimensionless (`1`) values as a [`UnitSeries`].
pub mod unitless_f64 {
    use super::*;

    /// Serialize dimensionless values as a headered `1` [`UnitSeries`].
    ///
    /// # Errors
    ///
    /// Returns `S::Error` if any value is non-finite or if serialization fails.
    pub fn serialize<S: Serializer>(values: &[f64], serializer: S) -> Result<S::Ok, S::Error> {
        UnitSeries::from_dimensionless(values.to_vec())
            .map_err(S::Error::custom)?
            .serialize(serializer)
    }

    /// Deserialize a headered `1` [`UnitSeries`] into `Vec<f64>`.
    ///
    /// # Errors
    ///
    /// Returns `D::Error` if the input is not a valid dimensionless ratio [`UnitSeries`]
    /// with unit `"1"`.
    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<f64>, D::Error> {
        let s = UnitSeries::deserialize(deserializer)?;
        if s.quantity_kind()
            .is_some_and(|k| k != thaum::QuantityKind::Ratio)
        {
            return Err(D::Error::custom(format!(
                "expected dimensionless ratio series, found kind '{}'",
                s.quantity_kind().unwrap().as_str()
            )));
        }
        if s.unit() != "1" {
            return Err(D::Error::custom(format!(
                "expected unit '1', found '{}'",
                s.unit_label()
            )));
        }
        Ok(s.values().to_vec())
    }
}
