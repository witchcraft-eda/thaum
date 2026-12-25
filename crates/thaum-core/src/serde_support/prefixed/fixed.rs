use crate::PrefixedUnit;
use crate::format::{normalize_zero, try_roundtrip_value};
use serde::{Deserializer, Serializer, ser::Error as _};

macro_rules! fixed_unit_adapter {
    ($mod_name:ident, $ty:path, $unit_const:path, $wire_unit:literal, $label:literal, $doc:literal) => {
        #[doc = $doc]
        /// Falls back to the coherent SI unit when the preferred unit would lose precision.
        pub mod $mod_name {
            use super::*;

            /// Serialize a finite value in the preferred unit, falling back to coherent SI if needed.
            ///
            /// # Errors
            ///
            /// Returns a serializer error if `value` is not finite or if serialization fails.
            pub fn serialize<S: Serializer>(value: &$ty, serializer: S) -> Result<S::Ok, S::Error> {
                let si = crate::PrefixedUnit::to_si_f64(*value);
                if !si.is_finite() {
                    return Err(S::Error::custom(concat!(
                        "cannot serialize a non-finite ",
                        $label
                    )));
                }
                if let Some(refined) = try_roundtrip_value(si, value.in_unit($unit_const), |c| {
                    (c * $unit_const).to_si_f64()
                }) {
                    serializer.collect_str(&format_args!("{refined} {}", $wire_unit))
                } else {
                    serializer.collect_str(&format_args!(
                        "{si:e} {}",
                        <$ty as PrefixedUnit>::WIRE_BASE_UNIT
                    ))
                }
            }

            /// Deserialize an explicit-unit string into this quantity type.
            ///
            /// # Errors
            ///
            /// Returns a deserializer error if the input is not a string, lacks valid units,
            /// or cannot be parsed into this quantity type.
            pub fn deserialize<'de, D: Deserializer<'de>>(
                deserializer: D,
            ) -> Result<$ty, D::Error> {
                crate::serde_prefixed::deserialize_quantity::<$ty, D>(deserializer, $label)
            }

            crate::__thaum_serde_collections!($ty);
        }
    };
}

/// Strict string serde for affine [`crate::f64::Temperature`] formatted in `"degC"`
/// (`"27 degC"`, `"-40 degC"`), accepting `"°C"`, `"℃"`, `"degC"`, or `"K"` on input
/// while rejecting bare floats and temperature differences (`delta_K`).
/// Falls back to `"K"` when converting to Celsius would lose precision.
pub mod celsius {
    use super::*;
    use crate::f64::{Temperature, degree_celsius, kelvin as kelvin_unit};

    /// Serialize a finite temperature point in `"degC"`, falling back to `"K"` if needed.
    ///
    /// # Errors
    ///
    /// Returns a serializer error if `value` is not finite or if serialization fails.
    pub fn serialize<S: Serializer>(value: &Temperature, serializer: S) -> Result<S::Ok, S::Error> {
        let k = value.in_unit(kelvin_unit);
        let c = value.in_unit(degree_celsius);
        if !k.is_finite() || !c.is_finite() {
            return Err(S::Error::custom(
                "cannot serialize a non-finite temperature",
            ));
        }
        if let Some(refined) =
            try_roundtrip_value(k, c, |cand| degree_celsius.at(cand).in_unit(kelvin_unit))
        {
            serializer.collect_str(&format_args!("{refined} degC"))
        } else {
            super::kelvin::serialize(value, serializer)
        }
    }

    /// Deserialize an explicit-unit temperature string into [`Temperature`].
    ///
    /// # Errors
    ///
    /// Returns a deserializer error if the input is not a string or is not a valid
    /// temperature point.
    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Temperature, D::Error> {
        crate::serde_prefixed::deserialize_quantity::<Temperature, D>(
            deserializer,
            "temperature point",
        )
    }

    crate::__thaum_serde_collections!(Temperature);
}

/// Strict string serde for affine [`crate::f64::Temperature`] formatted in `"K"`
/// (`"300.15 K"`), accepting `"K"`, `"degC"`, `"°C"`, or `"℃"` on input.
pub mod kelvin {
    use super::*;
    use crate::f64::{Temperature, kelvin as kelvin_unit};

    /// Serialize a finite temperature point in `"K"`.
    ///
    /// # Errors
    ///
    /// Returns a serializer error if `value` is not finite or if serialization fails.
    pub fn serialize<S: Serializer>(value: &Temperature, serializer: S) -> Result<S::Ok, S::Error> {
        let k = value.in_unit(kelvin_unit);
        if !k.is_finite() {
            return Err(S::Error::custom(
                "cannot serialize a non-finite temperature",
            ));
        }
        let clean = normalize_zero(k);
        serializer.collect_str(&format_args!("{clean} K"))
    }

    /// Deserialize an explicit-unit temperature string into [`Temperature`].
    ///
    /// # Errors
    ///
    /// Returns a deserializer error if the input is not a string or is not a valid
    /// temperature point.
    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Temperature, D::Error> {
        crate::serde_prefixed::deserialize_quantity::<Temperature, D>(
            deserializer,
            "temperature point",
        )
    }

    crate::__thaum_serde_collections!(Temperature);
}

fixed_unit_adapter!(
    delta_celsius,
    crate::f64::TemperatureDifference,
    crate::f64::delta_celsius,
    "delta_degC",
    "temperature difference",
    "Strict string serde for [`crate::f64::TemperatureDifference`] formatted in `\"delta_degC\"`, accepting `\"delta_K\"`, `\"Δ°C\"`, and `\"ΔK\"`."
);

fixed_unit_adapter!(
    degree,
    crate::f64::Angle,
    crate::f64::degree,
    "deg",
    "angle",
    "Strict string serde for [`crate::f64::Angle`] formatted in `\"deg\"`, accepting `\"°\"`, `\"deg\"`, and `\"rad\"`."
);

fixed_unit_adapter!(
    mv_um,
    crate::f64::VoltageLength,
    crate::f64::millivolt_micrometer,
    "mV*um",
    "Pelgrom Avt (voltage times length)",
    "Strict string serde for [`crate::f64::VoltageLength`] formatted in `\"mV*um\"`."
);

fixed_unit_adapter!(
    ff_per_um2,
    crate::f64::CapacitancePerArea,
    crate::f64::femtofarad_per_square_micrometer,
    "fF/um^2",
    "capacitance per area",
    "Strict string serde for [`crate::f64::CapacitancePerArea`] formatted in `\"fF/um^2\"`."
);

fixed_unit_adapter!(
    ff_per_um,
    crate::f64::CapacitancePerLength,
    crate::f64::femtofarad_per_micrometer,
    "fF/um",
    "capacitance per length",
    "Strict string serde for [`crate::f64::CapacitancePerLength`] formatted in `\"fF/um\"`."
);

fixed_unit_adapter!(
    ma_per_um,
    crate::f64::CurrentPerLength,
    crate::f64::milliampere_per_micrometer,
    "mA/um",
    "current per length",
    "Strict string serde for [`crate::f64::CurrentPerLength`] formatted in `\"mA/um\"`."
);

fixed_unit_adapter!(
    ma_per_um2,
    crate::f64::CurrentDensity,
    crate::f64::milliampere_per_square_micrometer,
    "mA/um^2",
    "current density",
    "Strict string serde for [`crate::f64::CurrentDensity`] formatted in `\"mA/um^2\"`."
);

fixed_unit_adapter!(
    um2,
    crate::f64::Area,
    crate::f64::square_micrometer,
    "um^2",
    "area",
    "Strict string serde for [`crate::f64::Area`] formatted in `\"um^2\"`."
);

fixed_unit_adapter!(
    mm2,
    crate::f64::Area,
    crate::f64::square_millimeter,
    "mm^2",
    "area",
    "Strict string serde for [`crate::f64::Area`] formatted in `\"mm^2\"`."
);

fixed_unit_adapter!(
    v_per_us,
    crate::f64::VoltageRate,
    crate::f64::volt_per_microsecond,
    "V/us",
    "slew rate",
    "Strict string serde for [`crate::f64::VoltageRate`] formatted in `\"V/us\"`."
);

fixed_unit_adapter!(
    ohm_per_mm,
    crate::f64::ResistancePerLength,
    crate::f64::ohm_per_millimeter,
    "ohm/mm",
    "resistance per length",
    "Strict string serde for [`crate::f64::ResistancePerLength`] formatted in `\"ohm/mm\"`."
);

fixed_unit_adapter!(
    nh_per_mm,
    crate::f64::InductancePerLength,
    crate::f64::nanohenry_per_millimeter,
    "nH/mm",
    "inductance per length",
    "Strict string serde for [`crate::f64::InductancePerLength`] formatted in `\"nH/mm\"`."
);

fixed_unit_adapter!(
    k_per_w,
    crate::f64::ThermalResistance,
    crate::f64::kelvin_per_watt,
    "K/W",
    "thermal resistance",
    "Strict string serde for [`crate::f64::ThermalResistance`] formatted in `\"K/W\"`."
);

fixed_unit_adapter!(
    w_per_k,
    crate::f64::ThermalConductance,
    crate::f64::watt_per_kelvin,
    "W/K",
    "thermal conductance",
    "Strict string serde for [`crate::f64::ThermalConductance`] formatted in `\"W/K\"`."
);

fixed_unit_adapter!(
    per_v,
    crate::f64::InverseVoltage,
    crate::f64::reciprocal_volt,
    "V^-1",
    "inverse voltage",
    "Strict string serde for [`crate::f64::InverseVoltage`] formatted in `\"V^-1\"`."
);

fixed_unit_adapter!(
    per_k,
    crate::f64::InverseTemperature,
    crate::f64::reciprocal_kelvin,
    "K^-1",
    "inverse temperature",
    "Strict string serde for [`crate::f64::InverseTemperature`] formatted in `\"K^-1\"`."
);

fixed_unit_adapter!(
    um,
    crate::f64::Length,
    crate::f64::micrometer,
    "um",
    "length",
    "Strict string serde for [`crate::f64::Length`] formatted explicitly in `\"um\"`."
);
