use super::*;
use alloc::{borrow::ToOwned, format, string::String};
use core::str::FromStr;
use thaum::ParseQuantityError;

fn ensure_finite(value: f64) -> Result<f64, ParseQuantityError> {
    if !value.is_finite() {
        return Err(ParseQuantityError::new(
            "quantity is outside the representable range",
        ));
    }

    Ok(value)
}

fn unexpected_unit(expected: &str, unit: &str) -> ParseQuantityError {
    ParseQuantityError::new(format!("expected {expected}, found units '{unit}'"))
}

fn normalize_micro(unit: &str) -> String {
    unit.chars()
        .map(|c| match c {
            'µ' | 'μ' => 'u',
            other => other,
        })
        .collect()
}

fn compact_unit(unit: &str) -> String {
    unit.chars().filter(|c| !c.is_whitespace()).collect()
}

macro_rules! impl_exact_from_str {
    ($ty:ident, $label:literal, $($spelling:literal)|+) => {
        impl FromStr for $ty {
            type Err = ParseQuantityError;

            fn from_str(text: &str) -> Result<Self, Self::Err> {
                let (v, unit) = thaum::parsing::split_quantity(text)?;
                let lo = unit.to_ascii_lowercase();

                if matches!(lo.as_str(), $($spelling)|+) {
                    Ok(Self(v))
                } else {
                    Err(unexpected_unit($label, unit))
                }
            }
        }
    };
}

macro_rules! impl_compact_from_str {
    ($ty:ident, $label:literal, $spelling:literal) => {
        impl FromStr for $ty {
            type Err = ParseQuantityError;

            fn from_str(text: &str) -> Result<Self, Self::Err> {
                let (v, unit) = thaum::parsing::split_quantity(text)?;

                if compact_unit(unit).eq_ignore_ascii_case($spelling) {
                    Ok(Self(v))
                } else {
                    Err(unexpected_unit($label, unit))
                }
            }
        }
    };
}

macro_rules! impl_offset_from_str {
    ($ty:ident, $label:literal, $primary:literal, $alt:literal, $offset:expr, micro = $micro:tt) => {
        impl FromStr for $ty {
            type Err = ParseQuantityError;

            fn from_str(text: &str) -> Result<Self, Self::Err> {
                let (v, unit) = thaum::parsing::split_quantity(text)?;
                let normalized = if $micro {
                    normalize_micro(unit)
                } else {
                    unit.to_owned()
                };

                let offset = if normalized.eq_ignore_ascii_case($primary) {
                    0.0
                } else if normalized.eq_ignore_ascii_case($alt) {
                    $offset
                } else {
                    return Err(unexpected_unit($label, unit));
                };

                ensure_finite(v + offset).map(Self)
            }
        }
    };
}

impl_exact_from_str!(Decibel, "decibel (dB)", "db");
impl_exact_from_str!(Dbu, "voltage level (dBu)", "dbu");
impl_exact_from_str!(Dbfs, "full-scale level (dBFS)", "dbfs");
impl_exact_from_str!(Dbc, "carrier-relative level (dBc)", "dbc");
impl_exact_from_str!(NoiseFigure, "noise figure (dB)", "db");
impl_exact_from_str!(Neper, "neper (Np)", "np" | "neper");
impl_exact_from_str!(Octave, "octave (oct)", "oct" | "octave" | "octaves");
impl_exact_from_str!(Decade, "decade (dec)", "dec" | "decade" | "decades");

impl_compact_from_str!(DbcPerHz, "phase noise spectral density (dBc/Hz)", "dbc/hz");
impl_compact_from_str!(DbmPerHz, "power spectral density (dBm/Hz)", "dbm/hz");

impl_offset_from_str!(Dbm, "power level (dBm)", "dbm", "dbw", 30.0, micro = false);
impl_offset_from_str!(Dbw, "power level (dBW)", "dbw", "dbm", -30.0, micro = false);
impl_offset_from_str!(
    Dbv,
    "voltage level (dBV)",
    "dbv",
    "dbuv",
    -120.0,
    micro = true
);
impl_offset_from_str!(
    Dbuv,
    "voltage level (dBuV)",
    "dbuv",
    "dbv",
    120.0,
    micro = true
);

impl FromStr for DbOhm {
    type Err = ParseQuantityError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let (v, unit) = thaum::parsing::split_quantity(text)?;
        let normalized = unit.replace(['Ω', 'Ω', 'ω'], "ohm");

        if !normalized.eq_ignore_ascii_case("dbohm") {
            return Err(unexpected_unit("impedance level (dBohm)", unit));
        }

        Ok(Self(v))
    }
}

impl FromStr for DbPerDecade {
    type Err = ParseQuantityError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let (v, unit) = thaum::parsing::split_quantity(text)?;
        let lo = compact_unit(unit).to_ascii_lowercase();

        match lo.as_str() {
            "db/dec" | "db/decade" => Ok(Self(v)),
            "db/oct" | "db/octave" => ensure_finite(v * OCTAVES_PER_DECADE).map(Self),
            _ => Err(unexpected_unit("roll-off slope (dB/dec or dB/oct)", unit)),
        }
    }
}
