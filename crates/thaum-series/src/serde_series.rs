use super::{PrefixedSeries, UnitSeries, validate_all_finite};
use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error as _, ser::Error as _};
use std::collections::BTreeMap;
use thaum::PrefixedUnit;
use thaum_signals::{
    CurrentNoiseDensity, Dbc, DbcPerHz, Dbfs, Dbm, DbmPerHz, Dbv, Dbw, Decibel, VoltageNoiseDensity,
};

/// Serialize `Vec<Q>` as `PrefixedSeries<Q>` (`{ "prefix", "unit", "values" }`).
pub fn serialize<Q, S>(values: &[Q], serializer: S) -> Result<S::Ok, S::Error>
where
    Q: PrefixedUnit,
    S: Serializer,
{
    PrefixedSeries::<Q>::from_quantities(values).serialize(serializer)
}

/// Deserialize `PrefixedSeries<Q>` into `Vec<Q>`, strictly rejecting bare JSON arrays.
pub fn deserialize<'de, Q, D>(deserializer: D) -> Result<Vec<Q>, D::Error>
where
    Q: PrefixedUnit,
    D: Deserializer<'de>,
{
    PrefixedSeries::<Q>::deserialize(deserializer).map(|s| s.to_quantities())
}

pub mod option {
    use super::*;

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
    ($mod_name:ident, $qty:path) => {
        pub mod $mod_name {
            use super::*;

            pub fn serialize<S: Serializer>(
                values: &[f64],
                serializer: S,
            ) -> Result<S::Ok, S::Error> {
                PrefixedSeries::<$qty>::from_si_slice(values).serialize(serializer)
            }

            pub fn deserialize<'de, D: Deserializer<'de>>(
                deserializer: D,
            ) -> Result<Vec<f64>, D::Error> {
                PrefixedSeries::<$qty>::deserialize(deserializer).map(|s| s.to_si_vec())
            }
        }
    };
}

si_f64_series_adapter!(time_s, thaum::f64::Time);
si_f64_series_adapter!(freq_hz, thaum::f64::Frequency);
si_f64_series_adapter!(voltage_v, thaum::f64::Voltage);
si_f64_series_adapter!(current_a, thaum::f64::Current);
si_f64_series_adapter!(resistance_ohm, thaum::f64::Resistance);
si_f64_series_adapter!(capacitance_f, thaum::f64::Capacitance);

pub mod deg_f64 {
    use super::*;

    pub fn serialize<S: Serializer>(values: &[f64], serializer: S) -> Result<S::Ok, S::Error> {
        PrefixedSeries::<thaum::f64::Angle>::from_degree_values(values.to_vec())
            .map_err(S::Error::custom)?
            .serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<f64>, D::Error> {
        let degrees = PrefixedSeries::<thaum::f64::Angle>::deserialize(deserializer)?.to_deg_vec();
        validate_all_finite(&degrees).map_err(D::Error::custom)?;
        Ok(degrees)
    }
}

pub mod voltage_v_map {
    use super::*;
    use serde::ser::SerializeMap;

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

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<BTreeMap<String, Vec<f64>>, D::Error> {
        let raw =
            BTreeMap::<String, PrefixedSeries<thaum::f64::Voltage>>::deserialize(deserializer)?;
        Ok(raw.into_iter().map(|(k, s)| (k, s.to_si_vec())).collect())
    }
}

pub mod decibels {
    use super::*;

    pub fn serialize<S: Serializer>(values: &[Decibel], serializer: S) -> Result<S::Ok, S::Error> {
        UnitSeries::from_decibels(values)
            .map_err(S::Error::custom)?
            .serialize(serializer)
    }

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

pub mod dbm {
    use super::*;

    pub fn serialize<S: Serializer>(values: &[Dbm], serializer: S) -> Result<S::Ok, S::Error> {
        UnitSeries::from_dbm(values)
            .map_err(S::Error::custom)?
            .serialize(serializer)
    }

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

pub mod dbc {
    use super::*;

    pub fn serialize<S: Serializer>(values: &[Dbc], serializer: S) -> Result<S::Ok, S::Error> {
        UnitSeries::from_dbc(values)
            .map_err(S::Error::custom)?
            .serialize(serializer)
    }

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

pub mod dbc_per_hz {
    use super::*;

    pub fn serialize<S: Serializer>(values: &[DbcPerHz], serializer: S) -> Result<S::Ok, S::Error> {
        UnitSeries::from_dbc_per_hz(values)
            .map_err(S::Error::custom)?
            .serialize(serializer)
    }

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

pub mod voltage_noise {
    use super::*;

    pub fn serialize<S: Serializer>(
        values: &[VoltageNoiseDensity],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        UnitSeries::from_voltage_noise(values)
            .map_err(S::Error::custom)?
            .serialize(serializer)
    }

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

pub mod voltage_noise_f64 {
    use super::*;

    pub fn serialize<S: Serializer>(values: &[f64], serializer: S) -> Result<S::Ok, S::Error> {
        UnitSeries::from_voltage_noise_si(values)
            .map_err(S::Error::custom)?
            .serialize(serializer)
    }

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

pub mod db_f64 {
    use super::*;

    pub fn serialize<S: Serializer>(values: &[f64], serializer: S) -> Result<S::Ok, S::Error> {
        UnitSeries::from_db(values.to_vec())
            .map_err(S::Error::custom)?
            .serialize(serializer)
    }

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

pub mod dbfs_f64 {
    use super::*;

    pub fn serialize<S: Serializer>(values: &[f64], serializer: S) -> Result<S::Ok, S::Error> {
        UnitSeries::from_dbfs(values.to_vec())
            .map_err(S::Error::custom)?
            .serialize(serializer)
    }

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

pub mod dbv_f64 {
    use super::*;

    pub fn serialize<S: Serializer>(values: &[f64], serializer: S) -> Result<S::Ok, S::Error> {
        UnitSeries::from_dbv(values.to_vec())
            .map_err(S::Error::custom)?
            .serialize(serializer)
    }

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

pub mod dbw {
    use super::*;

    pub fn serialize<S: Serializer>(values: &[Dbw], serializer: S) -> Result<S::Ok, S::Error> {
        UnitSeries::from_dbw(values)
            .map_err(S::Error::custom)?
            .serialize(serializer)
    }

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

pub mod dbv {
    use super::*;

    pub fn serialize<S: Serializer>(values: &[Dbv], serializer: S) -> Result<S::Ok, S::Error> {
        UnitSeries::from_dbv_typed(values)
            .map_err(S::Error::custom)?
            .serialize(serializer)
    }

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

pub mod dbfs {
    use super::*;

    pub fn serialize<S: Serializer>(values: &[Dbfs], serializer: S) -> Result<S::Ok, S::Error> {
        UnitSeries::from_dbfs_typed(values)
            .map_err(S::Error::custom)?
            .serialize(serializer)
    }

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

pub mod dbm_per_hz {
    use super::*;

    pub fn serialize<S: Serializer>(values: &[DbmPerHz], serializer: S) -> Result<S::Ok, S::Error> {
        UnitSeries::from_dbm_per_hz(values)
            .map_err(S::Error::custom)?
            .serialize(serializer)
    }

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

pub mod current_noise {
    use super::*;

    pub fn serialize<S: Serializer>(
        values: &[CurrentNoiseDensity],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        UnitSeries::from_current_noise(values)
            .map_err(S::Error::custom)?
            .serialize(serializer)
    }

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

pub mod v_per_v_f64 {
    use super::*;

    pub fn serialize<S: Serializer>(values: &[f64], serializer: S) -> Result<S::Ok, S::Error> {
        UnitSeries::from_v_per_v(values.to_vec())
            .map_err(S::Error::custom)?
            .serialize(serializer)
    }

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

pub mod unitless_f64 {
    use super::*;

    pub fn serialize<S: Serializer>(values: &[f64], serializer: S) -> Result<S::Ok, S::Error> {
        UnitSeries::from_dimensionless(values.to_vec())
            .map_err(S::Error::custom)?
            .serialize(serializer)
    }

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
