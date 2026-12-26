use alloc::borrow::ToOwned;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

use crate::conversion::LinearScale;
use crate::dimension::Dimension;
use crate::ucum::{ParsedUcumUnit, format_ucum_unit, parse_ucum_unit};
use crate::{PrefixedUnit, QuantityKind};

use super::types::{DsiCoverageInterval, DsiError, DsiExpandedUncertainty, DsiUnitFormat};

// --- D-SI unit translation & formatting ---

fn dsi_prefix_to_ucum(cmd: &str) -> Option<&'static str> {
    match cmd {
        "quetta" => Some("Q"),
        "ronna" => Some("R"),
        "yotta" => Some("Y"),
        "zetta" => Some("Z"),
        "exa" => Some("E"),
        "peta" => Some("P"),
        "tera" => Some("T"),
        "giga" => Some("G"),
        "mega" => Some("M"),
        "kilo" => Some("k"),
        "hecto" => Some("h"),
        "deca" | "deka" => Some("da"),
        "deci" => Some("d"),
        "centi" => Some("c"),
        "milli" => Some("m"),
        "micro" => Some("u"),
        "nano" => Some("n"),
        "pico" => Some("p"),
        "femto" => Some("f"),
        "atto" => Some("a"),
        "zepto" => Some("z"),
        "yocto" => Some("y"),
        "ronto" => Some("r"),
        "quecto" => Some("q"),
        "kibi" => Some("Ki"),
        "mebi" => Some("Mi"),
        "gibi" => Some("Gi"),
        "tebi" => Some("Ti"),
        _ => None,
    }
}

fn dsi_unit_token_to_ucum(cmd: &str) -> Option<&'static str> {
    match cmd {
        "kilogram" => Some("kg"),
        "gram" => Some("g"),
        "metre" | "meter" => Some("m"),
        "second" => Some("s"),
        "ampere" => Some("A"),
        "kelvin" => Some("K"),
        "mole" => Some("mol"),
        "candela" => Some("cd"),
        "hertz" => Some("Hz"),
        "newton" => Some("N"),
        "pascal" => Some("Pa"),
        "joule" => Some("J"),
        "watt" => Some("W"),
        "coulomb" => Some("C"),
        "volt" => Some("V"),
        "farad" => Some("F"),
        "ohm" => Some("Ohm"),
        "siemens" => Some("S"),
        "weber" => Some("Wb"),
        "tesla" => Some("T"),
        "henry" => Some("H"),
        "lumen" => Some("lm"),
        "lux" => Some("lx"),
        "becquerel" => Some("Bq"),
        "gray" => Some("Gy"),
        "sievert" => Some("Sv"),
        "katal" => Some("kat"),
        "radian" => Some("rad"),
        "steradian" => Some("sr"),
        "degreeCelsius" | "degreecelsius" | "celsius" => Some("Cel"),
        "one" => Some("1"),
        "percent" => Some("%"),
        "ppm" => Some("[ppm]"),
        "ppb" => Some("[ppb]"),
        "degree" => Some("deg"),
        "arcminute" => Some("'"),
        "arcsecond" => Some("''"),
        "minute" => Some("min"),
        "hour" => Some("h"),
        "day" => Some("d"),
        "litre" | "liter" => Some("L"),
        "tonne" => Some("t"),
        "electronvolt" => Some("eV"),
        "dalton" | "atomicmassunit" => Some("u"),
        "bar" => Some("bar"),
        "angstrom" => Some("Ao"),
        "bit" => Some("bit"),
        "byte" => Some("By"),
        _ => None,
    }
}

fn parse_braced_exponent(input: &str, pos: &mut usize) -> Result<i16, DsiError> {
    let bytes = input.as_bytes();

    while *pos < bytes.len() && bytes[*pos].is_ascii_whitespace() {
        *pos += 1;
    }

    if *pos >= bytes.len() || bytes[*pos] != b'{' {
        return Err(DsiError::InvalidUnit(format!(
            "expected '{{exponent}}' in D-SI unit '{input}'"
        )));
    }

    *pos += 1;
    let start = *pos;

    while *pos < bytes.len() && bytes[*pos] != b'}' {
        *pos += 1;
    }

    if *pos >= bytes.len() || bytes[*pos] != b'}' {
        return Err(DsiError::InvalidUnit(format!(
            "unclosed '{{' in D-SI unit exponent '{input}'"
        )));
    }

    let inner = input[start..*pos].trim();
    *pos += 1;

    if inner.is_empty() {
        return Err(DsiError::InvalidUnit(format!(
            "empty exponent in D-SI unit '{input}'"
        )));
    }

    inner.parse::<i16>().map_err(|_| {
        DsiError::InvalidUnit(format!(
            "invalid integer exponent '{inner}' in D-SI unit '{input}'"
        ))
    })
}

fn apply_ucum_exponent(token: &mut String, exp: i16) {
    if token == "1" || exp == 0 {
        token.clear();
        token.push('1');
    } else if exp != 1 {
        let _ = write!(token, "{exp}");
    }
}

fn translate_dsi_backslash_to_ucum(input: &str) -> Result<String, DsiError> {
    let bytes = input.as_bytes();
    let mut pos = 0;

    let mut factors: Vec<(bool, String)> = Vec::new();
    let mut pending_div = false;
    let mut pending_prefix: Option<&'static str> = None;
    let mut pending_prefix_exp: Option<i16> = None;
    let mut expect_factor = false;
    let mut last_has_exp = false;

    while pos < bytes.len() {
        let b = bytes[pos];

        if b.is_ascii_whitespace() {
            pos += 1;
            continue;
        }

        if b == b'/' {
            if pending_div || pending_prefix.is_some() || pending_prefix_exp.is_some() {
                return Err(DsiError::InvalidUnit(format!(
                    "unexpected '/' in D-SI unit '{input}'"
                )));
            }

            pending_div = true;
            expect_factor = true;
            pos += 1;
            continue;
        }

        if b == b'.' || b == b'*' {
            if factors.is_empty()
                || pending_div
                || pending_prefix.is_some()
                || pending_prefix_exp.is_some()
                || expect_factor
            {
                return Err(DsiError::InvalidUnit(format!(
                    "unexpected separator '{}' in D-SI unit '{input}'",
                    b as char
                )));
            }

            expect_factor = true;
            pos += 1;
            continue;
        }

        if b != b'\\' {
            let ch = input[pos..].chars().next().unwrap_or('?');
            return Err(DsiError::InvalidUnit(format!(
                "unexpected character '{ch}' in D-SI unit '{input}'"
            )));
        }

        pos += 1;
        let cmd_start = pos;

        while pos < bytes.len() && bytes[pos].is_ascii_alphabetic() {
            pos += 1;
        }

        let cmd = &input[cmd_start..pos];

        if cmd.is_empty() {
            return Err(DsiError::InvalidUnit(format!(
                "empty backslash token in D-SI unit '{input}'"
            )));
        }

        match cmd {
            "per" => {
                if pending_div || pending_prefix.is_some() || pending_prefix_exp.is_some() {
                    return Err(DsiError::InvalidUnit(format!(
                        "unexpected '\\per' in D-SI unit '{input}'"
                    )));
                }

                pending_div = true;
                expect_factor = true;
            }
            "cdot" | "times" => {
                if factors.is_empty()
                    || pending_div
                    || pending_prefix.is_some()
                    || pending_prefix_exp.is_some()
                    || expect_factor
                {
                    return Err(DsiError::InvalidUnit(format!(
                        "unexpected '\\{cmd}' in D-SI unit '{input}'"
                    )));
                }

                expect_factor = true;
            }
            "square" | "cubic" => {
                if pending_prefix.is_some() || pending_prefix_exp.is_some() {
                    return Err(DsiError::InvalidUnit(format!(
                        "unexpected '\\{cmd}' in D-SI unit '{input}'"
                    )));
                }

                pending_prefix_exp = Some(if cmd == "square" { 2 } else { 3 });
                expect_factor = true;
            }
            "raiseto" => {
                if pending_prefix.is_some() || pending_prefix_exp.is_some() {
                    return Err(DsiError::InvalidUnit(format!(
                        "unexpected '\\raiseto' in D-SI unit '{input}'"
                    )));
                }

                let exp = parse_braced_exponent(input, &mut pos)?;
                pending_prefix_exp = Some(exp);
                expect_factor = true;
            }
            "tothe" | "squared" | "cubed" => {
                if factors.is_empty()
                    || pending_div
                    || pending_prefix.is_some()
                    || pending_prefix_exp.is_some()
                    || expect_factor
                    || last_has_exp
                {
                    return Err(DsiError::InvalidUnit(format!(
                        "unexpected '\\{cmd}' in D-SI unit '{input}'"
                    )));
                }

                let exp = match cmd {
                    "tothe" => parse_braced_exponent(input, &mut pos)?,
                    "squared" => 2,
                    _ => 3,
                };

                if let Some(last) = factors.last_mut() {
                    apply_ucum_exponent(&mut last.1, exp);
                }

                last_has_exp = true;
            }
            other => {
                if let Some(ucum_prefix) = dsi_prefix_to_ucum(other) {
                    if pending_prefix.is_some() {
                        return Err(DsiError::InvalidUnit(format!(
                            "consecutive SI prefixes in D-SI unit '{input}'"
                        )));
                    }

                    pending_prefix = Some(ucum_prefix);
                    expect_factor = true;
                } else if let Some(ucum_unit) = dsi_unit_token_to_ucum(other) {
                    let mut token = if let Some(prefix) = pending_prefix.take() {
                        if other == "kilogram" {
                            return Err(DsiError::InvalidUnit(format!(
                                "cannot apply SI prefix to '\\kilogram' in D-SI unit '{input}'"
                            )));
                        }

                        format!("{prefix}{ucum_unit}")
                    } else {
                        ucum_unit.to_owned()
                    };

                    if let Some(exp) = pending_prefix_exp.take() {
                        apply_ucum_exponent(&mut token, exp);
                        last_has_exp = true;
                    } else {
                        last_has_exp = false;
                    }

                    factors.push((pending_div, token));
                    pending_div = false;
                    expect_factor = false;
                } else {
                    return Err(DsiError::InvalidUnit(format!(
                        "unknown D-SI unit token '\\{other}'"
                    )));
                }
            }
        }
    }

    if factors.is_empty()
        || pending_div
        || pending_prefix.is_some()
        || pending_prefix_exp.is_some()
        || expect_factor
    {
        return Err(DsiError::InvalidUnit(format!(
            "incomplete D-SI unit expression '{input}'"
        )));
    }

    let mut ucum = String::new();

    for (idx, (is_div, tok)) in factors.into_iter().enumerate() {
        if idx == 0 {
            if is_div {
                ucum.push('/');
            }

            ucum.push_str(&tok);
        } else {
            ucum.push(if is_div { '/' } else { '.' });
            ucum.push_str(&tok);
        }
    }

    Ok(ucum)
}

/// Translate a PTB/BIPM D-SI backslash unit string (or direct UCUM unit string) into a
/// validated case-sensitive UCUM unit expression.
///
/// Accepts official D-SI tokens (`\volt`, `\milli\volt`, `\kilo\ohm`, `\kilogram`,
/// `\metre\second\tothe{-1}`, `\metre\per\second`, `\degreeCelsius`, `\one`, etc.) as well as
/// direct UCUM codes (`"V"`, `"mV"`, `"kOhm"`, `"m/s"`, `"kg.m/s2"`, `"Cel"`).
///
/// # Errors
///
/// Returns [`DsiError::InvalidUnit`] if `unit` is empty, contains unknown or malformed D-SI
/// tokens, or fails UCUM validation.
pub fn dsi_unit_to_ucum(unit: &str) -> Result<String, DsiError> {
    let trimmed = unit.trim();

    if trimmed.is_empty() {
        return Err(DsiError::InvalidUnit(
            "D-SI unit string is empty".to_owned(),
        ));
    }

    let candidate = if trimmed.contains('\\') {
        translate_dsi_backslash_to_ucum(trimmed)?
    } else {
        trimmed.to_owned()
    };

    let parsed = parse_ucum_unit(&candidate)
        .map_err(|err| DsiError::InvalidUnit(format!("invalid D-SI unit '{unit}': {err}")))?;

    if trimmed.contains('\\') {
        Ok(candidate)
    } else {
        Ok(parsed.canonical_code().to_owned())
    }
}

/// Parse a PTB/BIPM D-SI unit string or UCUM unit string into exact SI conversion metadata
/// ([`ParsedUcumUnit`]), carrying physical [`Dimension`], exact scale/divisor, optional
/// temperature offset, and optional nominal [`QuantityKind`].
///
/// # Errors
///
/// Returns [`DsiError::InvalidUnit`] if `unit` cannot be translated or parsed as a valid D-SI
/// or UCUM unit expression.
pub fn parse_dsi_unit(unit: &str) -> Result<ParsedUcumUnit, DsiError> {
    let ucum = dsi_unit_to_ucum(unit)?;

    parse_ucum_unit(&ucum)
        .map_err(|err| DsiError::InvalidUnit(format!("invalid D-SI unit '{unit}': {err}")))
}

/// Return the canonical PTB/BIPM D-SI backslash unit string for a [`QuantityKind`].
pub const fn dsi_code_for_kind(kind: QuantityKind) -> &'static str {
    match kind {
        QuantityKind::Temperature | QuantityKind::TemperatureDifference => r"\kelvin",
        QuantityKind::AbsolutePressure
        | QuantityKind::GaugePressure
        | QuantityKind::Pressure
        | QuantityKind::PressureDifference => r"\pascal",
        QuantityKind::Action => r"\joule\second",
        QuantityKind::InverseAmountOfSubstance => r"\mole\tothe{-1}",
        QuantityKind::GravitationalConstant => {
            r"\metre\tothe{3}\kilogram\tothe{-1}\second\tothe{-2}"
        }
        QuantityKind::ChargePerAmount => r"\coulomb\mole\tothe{-1}",
        QuantityKind::LuminousEfficacy => r"\lumen\watt\tothe{-1}",
        QuantityKind::Time => r"\second",
        QuantityKind::Volume => r"\metre\tothe{3}",
        QuantityKind::AmountOfSubstance => r"\mole",
        QuantityKind::MolarConcentration => r"\mole\metre\tothe{-3}",
        QuantityKind::InverseMolarConcentration => r"\metre\tothe{3}\mole\tothe{-1}",
        QuantityKind::SecondOrderRateConstant => r"\metre\tothe{3}\mole\tothe{-1}\second\tothe{-1}",
        QuantityKind::InverseTime => r"\hertz",
        QuantityKind::MolarConcentrationRate => r"\mole\metre\tothe{-3}\second\tothe{-1}",
        QuantityKind::Length => r"\metre",
        QuantityKind::Area => r"\metre\tothe{2}",
        QuantityKind::Energy => r"\joule",
        QuantityKind::Power => r"\watt",
        QuantityKind::HeatCapacity => r"\joule\kelvin\tothe{-1}",
        QuantityKind::ThermalConductance => r"\watt\kelvin\tothe{-1}",
        QuantityKind::ThermalDiffusivity | QuantityKind::KinematicViscosity => {
            r"\metre\tothe{2}\second\tothe{-1}"
        }
        QuantityKind::TemperatureRate => r"\kelvin\second\tothe{-1}",
        QuantityKind::Angle => r"\radian",
        QuantityKind::AngularVelocity => r"\radian\second\tothe{-1}",
        QuantityKind::AngularAcceleration => r"\radian\second\tothe{-2}",
        QuantityKind::Velocity => r"\metre\second\tothe{-1}",
        QuantityKind::VelocitySquared => r"\metre\tothe{2}\second\tothe{-2}",
        QuantityKind::SpecificEnthalpy
        | QuantityKind::SpecificInternalEnergy
        | QuantityKind::HeatingValue => r"\joule\kilogram\tothe{-1}",
        QuantityKind::Mass => r"\kilogram",
        QuantityKind::MassDensity => r"\kilogram\metre\tothe{-3}",
        QuantityKind::LinearMassDensity => r"\kilogram\metre\tothe{-1}",
        QuantityKind::GravitationalParameter => r"\metre\tothe{3}\second\tothe{-2}",
        QuantityKind::Force => r"\newton",
        QuantityKind::Stiffness => r"\newton\metre\tothe{-1}",
        QuantityKind::Damping => r"\newton\second\metre\tothe{-1}",
        QuantityKind::Momentum => r"\kilogram\metre\second\tothe{-1}",
        QuantityKind::MassLength => r"\kilogram\metre",
        QuantityKind::MomentOfInertia => r"\kilogram\metre\tothe{2}",
        QuantityKind::ForceLengthProduct | QuantityKind::Torque => r"\newton\metre",
        QuantityKind::AngularMomentum => r"\kilogram\metre\tothe{2}\second\tothe{-1}",
        QuantityKind::Acceleration => r"\metre\second\tothe{-2}",
        QuantityKind::LengthPerAngle => r"\metre\radian\tothe{-1}",
        QuantityKind::Charge => r"\coulomb",
        QuantityKind::Current => r"\ampere",
        QuantityKind::CurrentRate => r"\ampere\second\tothe{-1}",
        QuantityKind::Voltage => r"\volt",
        QuantityKind::Resistance => r"\ohm",
        QuantityKind::Inductance => r"\henry",
        QuantityKind::Capacitance => r"\farad",
        QuantityKind::InverseCapacitance => r"\farad\tothe{-1}",
        QuantityKind::TimeSquared => r"\second\tothe{2}",
        QuantityKind::InverseTimeSquared => r"\second\tothe{-2}",
        QuantityKind::Ratio => r"\one",
        QuantityKind::LuminousIntensity => r"\candela",
        QuantityKind::SolidAngle => r"\steradian",
        QuantityKind::ElectricalConductance => r"\siemens",
        QuantityKind::MagneticFlux => r"\weber",
        QuantityKind::MagneticFluxDensity => r"\tesla",
        QuantityKind::LuminousFlux => r"\lumen",
        QuantityKind::Illuminance => r"\lux",
        QuantityKind::Activity => r"\becquerel",
        QuantityKind::AbsorbedDose => r"\gray",
        QuantityKind::EquivalentDose => r"\sievert",
        QuantityKind::CatalyticActivity => r"\katal",
        QuantityKind::WaveNumber => r"\metre\tothe{-1}",
        QuantityKind::SurfaceMassDensity => r"\kilogram\metre\tothe{-2}",
        QuantityKind::SpecificVolume => r"\metre\tothe{3}\kilogram\tothe{-1}",
        QuantityKind::CurrentDensity => r"\ampere\metre\tothe{-2}",
        QuantityKind::MagneticFieldStrength | QuantityKind::CurrentPerLength => {
            r"\ampere\metre\tothe{-1}"
        }
        QuantityKind::Luminance => r"\candela\metre\tothe{-2}",
        QuantityKind::DynamicViscosity => r"\pascal\second",
        QuantityKind::Irradiance => r"\watt\metre\tothe{-2}",
        QuantityKind::SpecificHeatCapacity
        | QuantityKind::SpecificEntropy
        | QuantityKind::SpecificGasConstant => r"\joule\kilogram\tothe{-1}\kelvin\tothe{-1}",
        QuantityKind::ThermalConductivity => r"\watt\metre\tothe{-1}\kelvin\tothe{-1}",
        QuantityKind::EnergyDensity => r"\joule\metre\tothe{-3}",
        QuantityKind::ElectricFieldStrength => r"\volt\metre\tothe{-1}",
        QuantityKind::ChargeDensity => r"\coulomb\metre\tothe{-3}",
        QuantityKind::SurfaceChargeDensity => r"\coulomb\metre\tothe{-2}",
        QuantityKind::Permittivity | QuantityKind::CapacitancePerLength => {
            r"\farad\metre\tothe{-1}"
        }
        QuantityKind::Permeability | QuantityKind::InductancePerLength => r"\henry\metre\tothe{-1}",
        QuantityKind::MolarEnergy => r"\joule\mole\tothe{-1}",
        QuantityKind::MolarMass => r"\kilogram\mole\tothe{-1}",
        QuantityKind::MolarHeatCapacity => r"\joule\mole\tothe{-1}\kelvin\tothe{-1}",
        QuantityKind::Exposure => r"\coulomb\kilogram\tothe{-1}",
        QuantityKind::AbsorbedDoseRate => r"\gray\second\tothe{-1}",
        QuantityKind::RadiantIntensity => r"\watt\steradian\tothe{-1}",
        QuantityKind::Radiance => r"\watt\metre\tothe{-2}\steradian\tothe{-1}",
        QuantityKind::CatalyticActivityConcentration => r"\katal\metre\tothe{-3}",
        QuantityKind::MagneticMoment => r"\joule\tesla\tothe{-1}",
        QuantityKind::TemperatureSquared => r"\kelvin\tothe{2}",
        QuantityKind::TemperatureFourthPower => r"\kelvin\tothe{4}",
        QuantityKind::ThermalRadiationCoefficient => r"\watt\metre\tothe{-2}\kelvin\tothe{-4}",
        QuantityKind::WavelengthTemperature => r"\metre\kelvin",
        QuantityKind::FrequencyPerTemperature => r"\hertz\kelvin\tothe{-1}",
        QuantityKind::InverseVoltage => r"\volt\tothe{-1}",
        QuantityKind::TransconductanceParameter => r"\ampere\volt\tothe{-2}",
        QuantityKind::CarrierMobility => r"\metre\tothe{2}\volt\tothe{-1}\second\tothe{-1}",
        QuantityKind::LinearChargeDensity => r"\coulomb\metre\tothe{-1}",
        QuantityKind::SurfaceNumberDensity => r"\metre\tothe{-2}",
        QuantityKind::CapacitancePerVoltage => r"\farad\volt\tothe{-1}",
        QuantityKind::VoltagePerTemperature => r"\volt\kelvin\tothe{-1}",
        QuantityKind::VolumetricNumberDensity => r"\metre\tothe{-3}",
        QuantityKind::CapacitancePerArea => r"\farad\metre\tothe{-2}",
        QuantityKind::VoltageRate => r"\volt\second\tothe{-1}",
        QuantityKind::ResistancePerLength => r"\ohm\metre\tothe{-1}",
        QuantityKind::Resistivity => r"\ohm\metre",
        QuantityKind::Conductivity => r"\siemens\metre\tothe{-1}",
        QuantityKind::ThermalResistance => r"\kelvin\watt\tothe{-1}",
        QuantityKind::InverseTemperature => r"\kelvin\tothe{-1}",
        QuantityKind::VoltageLength => r"\volt\metre",
        QuantityKind::MassFlow => r"\kilogram\second\tothe{-1}",
        QuantityKind::VolumeFlow => r"\metre\tothe{3}\second\tothe{-1}",
        QuantityKind::MassFlux => r"\kilogram\metre\tothe{-2}\second\tothe{-1}",
        QuantityKind::PressureRate => r"\pascal\second\tothe{-1}",
        QuantityKind::Compressibility => r"\pascal\tothe{-1}",
        QuantityKind::HeatTransferCoefficient => r"\watt\metre\tothe{-2}\kelvin\tothe{-1}",
        QuantityKind::RotationalStiffness => r"\newton\metre\radian\tothe{-1}",
        QuantityKind::RotationalDamping => r"\newton\metre\second\radian\tothe{-1}",
        QuantityKind::Jerk => r"\metre\second\tothe{-3}",
        QuantityKind::Compliance => r"\metre\newton\tothe{-1}",
        QuantityKind::SpecificFuelConsumption => r"\kilogram\joule\tothe{-1}",
        QuantityKind::FuelConsumption => r"\metre\tothe{3}\metre\tothe{-1}",
        QuantityKind::VoltageSquared => r"\volt\tothe{2}",
        QuantityKind::CurrentSquared => r"\ampere\tothe{2}",
        QuantityKind::ChargeDensityRate => r"\ampere\metre\tothe{-3}",
        QuantityKind::TemperatureGradient => r"\kelvin\metre\tothe{-1}",
        QuantityKind::VolumetricPowerDensity => r"\watt\metre\tothe{-3}",
    }
}

/// Format a [`Dimension`] and optional nominal [`QuantityKind`] in either official PTB D-SI
/// backslash syntax ([`DsiUnitFormat::DsiBackslash`]) or UCUM notation ([`DsiUnitFormat::Ucum`]).
pub fn format_dsi_unit(
    dimension: Dimension,
    kind: Option<QuantityKind>,
    format: DsiUnitFormat,
) -> String {
    match format {
        DsiUnitFormat::Ucum => format_ucum_unit(dimension, kind),
        DsiUnitFormat::DsiBackslash => {
            if let Some(k) = kind {
                return dsi_code_for_kind(k).to_owned();
            }

            let exp = dimension.to_exponents();
            let ordered: [(&str, i16); 8] = [
                (r"\kilogram", exp[3]),
                (r"\metre", exp[0]),
                (r"\second", exp[2]),
                (r"\ampere", exp[5]),
                (r"\kelvin", exp[4]),
                (r"\mole", exp[1]),
                (r"\candela", exp[7]),
                (r"\radian", exp[6]),
            ];

            let mut out = String::new();

            for (tok, power) in ordered {
                if power == 1 {
                    out.push_str(tok);
                } else if power != 0 {
                    out.push_str(tok);
                    let _ = write!(out, "\\tothe{{{power}}}");
                }
            }

            if out.is_empty() {
                r"\one".to_owned()
            } else {
                out
            }
        }
    }
}

pub(super) fn format_dsi_unit_for_quantity<Q: PrefixedUnit>(format: DsiUnitFormat) -> String {
    let dimension = Dimension::from_exponents(Q::dimension_exponents());
    let kind = QuantityKind::of_linear::<Q>();

    format_dsi_unit(dimension, kind, format)
}

pub(super) fn linear_scale_of(unit: &ParsedUcumUnit) -> LinearScale {
    LinearScale::from_factors((unit.scale(), unit.inv_scale()))
}

pub(super) fn from_si_linear_clean(unit: &ParsedUcumUnit, si: f64) -> Result<f64, DsiError> {
    if !si.is_finite() {
        return Err(DsiError::NonFinite);
    }

    let linear = linear_scale_of(unit);
    let approx = linear.inverse().apply(si);

    if !approx.is_finite() {
        return Err(DsiError::NonFinite);
    }

    let clean = crate::format::roundtrip_value(si, approx, |v| linear.apply(v));

    if !clean.is_finite() {
        return Err(DsiError::NonFinite);
    }

    Ok(clean)
}

pub(super) fn from_si_value_clean(unit: &ParsedUcumUnit, si: f64) -> Result<f64, DsiError> {
    if !si.is_finite() {
        return Err(DsiError::NonFinite);
    }

    let approx = unit.from_si(si);

    if !approx.is_finite() {
        return Err(DsiError::NonFinite);
    }

    let clean = crate::format::roundtrip_value(si, approx, |v| unit.to_si(v));

    if !clean.is_finite() {
        return Err(DsiError::NonFinite);
    }

    Ok(clean)
}

pub(super) fn rescale_expanded_uncertainty(
    eu: &DsiExpandedUncertainty,
    old_unit: &ParsedUcumUnit,
    new_unit: &ParsedUcumUnit,
) -> Result<DsiExpandedUncertainty, DsiError> {
    eu.validate()?;

    let old_linear = linear_scale_of(old_unit);
    let new_linear = linear_scale_of(new_unit);

    let new_uncertainty = if old_linear == new_linear {
        eu.uncertainty
    } else {
        let unc_si = old_linear.apply(eu.uncertainty);
        from_si_linear_clean(new_unit, unc_si)?
    };

    DsiExpandedUncertainty::new(
        new_uncertainty,
        eu.coverage_factor,
        eu.coverage_probability,
        eu.distribution.clone(),
    )
}

pub(super) fn rescale_coverage_interval(
    ci: &DsiCoverageInterval,
    old_unit: &ParsedUcumUnit,
    new_unit: &ParsedUcumUnit,
    affine_endpoints: bool,
) -> Result<DsiCoverageInterval, DsiError> {
    ci.validate()?;

    let old_linear = linear_scale_of(old_unit);
    let new_linear = linear_scale_of(new_unit);

    let new_std = if old_linear == new_linear {
        ci.standard_uncertainty
    } else {
        let std_si = old_linear.apply(ci.standard_uncertainty);
        from_si_linear_clean(new_unit, std_si)?
    };

    let (new_min, new_max) = if old_linear == new_linear && old_unit.offset() == new_unit.offset() {
        (ci.interval_min, ci.interval_max)
    } else if affine_endpoints {
        let min_si = old_unit.to_si(ci.interval_min);
        let max_si = old_unit.to_si(ci.interval_max);
        (
            from_si_value_clean(new_unit, min_si)?,
            from_si_value_clean(new_unit, max_si)?,
        )
    } else {
        let min_si = old_linear.apply(ci.interval_min);
        let max_si = old_linear.apply(ci.interval_max);
        (
            from_si_linear_clean(new_unit, min_si)?,
            from_si_linear_clean(new_unit, max_si)?,
        )
    };

    DsiCoverageInterval::new(
        new_std,
        new_min,
        new_max,
        ci.coverage_probability,
        ci.distribution.clone(),
    )
}

pub(super) fn parse_dsi_unit_for_quantity<Q: PrefixedUnit>(
    unit_str: &str,
) -> Result<ParsedUcumUnit, DsiError> {
    let parsed = parse_dsi_unit(unit_str)?;

    if parsed.offset().is_some_and(|offset| offset != 0.0) {
        return Err(DsiError::DimensionMismatch {
            expected: Q::LABEL.to_owned(),
            actual: unit_str.to_owned(),
        });
    }

    let expected = Dimension::from_exponents(Q::dimension_exponents());

    if !expected.accepts_input(parsed.dimension()) {
        return Err(DsiError::DimensionMismatch {
            expected: Q::LABEL.to_owned(),
            actual: unit_str.to_owned(),
        });
    }

    let linear_kind = if parsed.offset() == Some(0.0) {
        Some(QuantityKind::TemperatureDifference.type_id())
    } else {
        parsed.kind().map(QuantityKind::type_id)
    };

    if expected == parsed.dimension() && !crate::parsing::accepts_kind(Q::wire_kind(), linear_kind)
    {
        return Err(DsiError::DimensionMismatch {
            expected: Q::LABEL.to_owned(),
            actual: unit_str.to_owned(),
        });
    }

    Ok(parsed)
}
