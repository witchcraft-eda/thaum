//! Explicit-unit adapters for raw `f64` fields.
//!
//! For example, `#[serde(with = "thaum::serde_prefixed::scalar_f64::voltage_mv")]`
//! stores millivolts as `"4.2 mV"`. Input in the declared unit preserves the
//! original reading, including values too small to represent in SI. Other
//! units must convert back to the same SI value.

use crate::format::{normalize_zero, try_roundtrip_value};
use crate::{Percent, PrefixedUnit};
use alloc::format;
use broomstick_core::Magnitude;
use serde::{Deserialize, Deserializer, Serialize, Serializer, ser::Error as _};

macro_rules! scalar_f64_from_qty {
    ($mod_name:ident, $qty:path, $unit_const:path, $doc:literal) => {
        #[doc = $doc]
        pub mod $mod_name {
            use super::*;

            /// Serialize a finite raw `f64` value as an auto-prefixed explicit-unit string.
            ///
            /// # Errors
            ///
            /// Returns a serializer error if `value` is not finite or if serialization fails.
            pub fn serialize<S: Serializer>(value: &f64, serializer: S) -> Result<S::Ok, S::Error> {
                let q: $qty = (*value) * $unit_const;
                crate::serde_prefixed::serialize(&q, serializer)
            }

            /// Deserialize an explicit-unit string into a raw `f64` value.
            ///
            /// # Errors
            ///
            /// Returns a deserializer error if the input is not a string, lacks valid units,
            /// or cannot be parsed into the expected quantity kind.
            pub fn deserialize<'de, D: Deserializer<'de>>(
                deserializer: D,
            ) -> Result<f64, D::Error> {
                let q: $qty = crate::serde_prefixed::deserialize(deserializer)?;
                Ok(q.in_unit($unit_const))
            }

            crate::__thaum_serde_collections!(f64);
        }
    };
}

scalar_f64_from_qty!(
    time_s,
    crate::f64::Time,
    crate::f64::second,
    "Explicit-unit Serde adapter for raw `f64` time values in seconds."
);
scalar_f64_from_qty!(
    freq_hz,
    crate::f64::Frequency,
    crate::f64::hertz,
    "Explicit-unit Serde adapter for raw `f64` frequency values in hertz."
);
scalar_f64_from_qty!(
    voltage_v,
    crate::f64::Voltage,
    crate::f64::volt,
    "Explicit-unit Serde adapter for raw `f64` voltage values in volts."
);
scalar_f64_from_qty!(
    current_a,
    crate::f64::Current,
    crate::f64::ampere,
    "Explicit-unit Serde adapter for raw `f64` current values in amperes."
);
scalar_f64_from_qty!(
    conductance_s,
    crate::f64::ElectricalConductance,
    crate::f64::siemens,
    "Explicit-unit Serde adapter for raw `f64` electrical conductance values in siemens."
);
scalar_f64_from_qty!(
    power_w,
    crate::f64::Power,
    crate::f64::watt,
    "Explicit-unit Serde adapter for raw `f64` power values in watts."
);
scalar_f64_from_qty!(
    capacitance_f,
    crate::f64::Capacitance,
    crate::f64::farad,
    "Explicit-unit Serde adapter for raw `f64` capacitance values in farads."
);
scalar_f64_from_qty!(
    resistance_ohm,
    crate::f64::Resistance,
    crate::f64::ohm,
    "Explicit-unit Serde adapter for raw `f64` resistance values in ohms."
);

fn read_linear<Q: PrefixedUnit>(
    text: &str,
    unit: crate::Unit<Q, impl crate::UnitSpec>,
    symbol: &str,
) -> Result<f64, crate::ParseQuantityError> {
    let (reading, suffix) = crate::parsing::split_quantity(text)?;
    if suffix == symbol {
        return Ok(reading);
    }
    let input = crate::parsing::ParsedUnit::for_quantity::<Q>(suffix)?;
    let scale = unit.conversion();
    // Aliases such as µm and um describe the same native reading.
    if input.conversion() == scale {
        return Ok(reading);
    }

    let si = input.checked_si(reading)?;
    let native = scale.inverse().apply(si);
    try_roundtrip_value(si, native, |x| scale.apply(x)).ok_or_else(|| {
        crate::ParseQuantityError::new(format!(
            "reading cannot be represented losslessly in {symbol}"
        ))
    })
}

fn read_celsius(text: &str) -> Result<f64, crate::ParseQuantityError> {
    use crate::f64::{degree_celsius, kelvin};
    let (reading, suffix) = crate::parsing::split_quantity(text)?;
    let unit = crate::parsing::temperature_scale(suffix)?;
    if unit == crate::conversion::affine_scale(&degree_celsius) {
        return Ok(reading);
    }
    let k = text.parse::<crate::f64::Temperature>()?.in_unit(kelvin);
    try_roundtrip_value(k, kelvin.at(k).in_unit(degree_celsius), |x| {
        degree_celsius.at(x).in_unit(kelvin)
    })
    .ok_or_else(|| {
        crate::ParseQuantityError::new("temperature cannot be represented losslessly in degC")
    })
}

fn write_scalar<S: Serializer>(value: f64, symbol: &str, serializer: S) -> Result<S::Ok, S::Error> {
    if !value.is_finite() {
        return Err(S::Error::custom(format_args!(
            "non-finite reading in {symbol}"
        )));
    }
    let value = normalize_zero(value);
    if value != 0.0 && !(1e-6..1e15).contains(&Magnitude::abs(value)) {
        serializer.collect_str(&format_args!("{value:e} {symbol}"))
    } else {
        serializer.collect_str(&format_args!("{value} {symbol}"))
    }
}

macro_rules! fixed_scalar {
    ($name:ident, $symbol:literal, parse = $parse:expr) => {
        #[doc = concat!("Explicit-unit Serde adapter for raw `f64` readings in `\"", $symbol, "\"`.")]
        pub mod $name {
            use super::*;

            /// Serialize a finite raw `f64` reading with its declared unit symbol.
            ///
            /// # Errors
            ///
            /// Returns a serializer error if `value` is not finite or if serialization fails.
            pub fn serialize<S: Serializer>(value: &f64, serializer: S) -> Result<S::Ok, S::Error> {
                write_scalar(*value, $symbol, serializer)
            }

            /// Deserialize an explicit-unit string losslessly into the declared unit.
            ///
            /// # Errors
            ///
            /// Returns a deserializer error if the input is not a string, has incompatible
            /// units, or cannot be represented losslessly in the declared unit.
            pub fn deserialize<'de, D: Deserializer<'de>>(
                deserializer: D,
            ) -> Result<f64, D::Error> {
                crate::serde_prefixed::deserialize_with(
                    deserializer,
                    concat!("a quantity convertible to ", $symbol),
                    $parse,
                )
            }

            crate::__thaum_serde_collections!(f64);
        }
    };
    ($name:ident, $symbol:literal, unit = $unit:ident) => {
        fixed_scalar!(
            $name,
            $symbol,
            parse = |text| read_linear(text, crate::f64::$unit, $symbol)
        );
    };
}

fixed_scalar!(temp_c, "degC", parse = read_celsius);
fixed_scalar!(voltage_mv, "mV", unit = millivolt);
fixed_scalar!(current_ma, "mA", unit = milliampere);
fixed_scalar!(length_um, "um", unit = micrometer);
fixed_scalar!(per_v, "V^-1", unit = reciprocal_volt);
fixed_scalar!(deg, "deg", unit = degree);
fixed_scalar!(v_per_us, "V/us", unit = volt_per_microsecond);
fixed_scalar!(ma_per_um, "mA/um", unit = milliampere_per_micrometer);

/// Explicit-unit Serde adapter for raw `f64` percentage values (`"%"`).
pub mod pct {
    use super::*;

    /// Serialize a finite raw `f64` percentage value using [`Percent`].
    ///
    /// # Errors
    ///
    /// Returns a serializer error if `value` is not finite or if serialization fails.
    pub fn serialize<S: Serializer>(value: &f64, serializer: S) -> Result<S::Ok, S::Error> {
        Percent::new(*value).serialize(serializer)
    }

    /// Deserialize a percentage string into its raw `f64` percentage value.
    ///
    /// # Errors
    ///
    /// Returns a deserializer error if the input cannot be deserialized as [`Percent`].
    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
        Percent::deserialize(deserializer).map(Percent::value)
    }

    crate::__thaum_serde_collections!(f64);
}
