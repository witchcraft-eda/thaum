use alloc::borrow::{Cow, ToOwned};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::dimension::Dimension;
use crate::{DynQuantity, ParseQuantityError, PrefixedUnit, QuantityKind, RealScalar, Temperature};

/// Return the canonical UCUM case-sensitive (`c/s`) coherent SI unit code for a [`QuantityKind`].
pub const fn ucum_code_for_kind(kind: QuantityKind) -> &'static str {
    match kind {
        QuantityKind::Temperature | QuantityKind::TemperatureDifference => "K",
        QuantityKind::AbsolutePressure
        | QuantityKind::GaugePressure
        | QuantityKind::Pressure
        | QuantityKind::PressureDifference => "Pa",
        QuantityKind::Action => "J.s",
        QuantityKind::InverseAmountOfSubstance => "mol-1",
        QuantityKind::GravitationalConstant => "m3/(kg.s2)",
        QuantityKind::ChargePerAmount => "C/mol",
        QuantityKind::LuminousEfficacy => "lm/W",
        QuantityKind::Time => "s",
        QuantityKind::Volume => "m3",
        QuantityKind::AmountOfSubstance => "mol",
        QuantityKind::MolarConcentration => "mol/m3",
        QuantityKind::InverseMolarConcentration => "m3/mol",
        QuantityKind::SecondOrderRateConstant => "m3/(mol.s)",
        QuantityKind::InverseTime => "Hz",
        QuantityKind::MolarConcentrationRate => "mol/(m3.s)",
        QuantityKind::Length => "m",
        QuantityKind::Area => "m2",
        QuantityKind::Energy => "J",
        QuantityKind::Power => "W",
        QuantityKind::HeatCapacity => "J/K",
        QuantityKind::ThermalConductance => "W/K",
        QuantityKind::ThermalDiffusivity | QuantityKind::KinematicViscosity => "m2/s",
        QuantityKind::TemperatureRate => "K/s",
        QuantityKind::Angle => "rad",
        QuantityKind::AngularVelocity => "rad/s",
        QuantityKind::AngularAcceleration => "rad/s2",
        QuantityKind::Velocity => "m/s",
        QuantityKind::VelocitySquared => "m2/s2",
        QuantityKind::SpecificEnthalpy
        | QuantityKind::SpecificInternalEnergy
        | QuantityKind::HeatingValue => "J/kg",
        QuantityKind::Mass => "kg",
        QuantityKind::MassDensity => "kg/m3",
        QuantityKind::LinearMassDensity => "kg/m",
        QuantityKind::GravitationalParameter => "m3/s2",
        QuantityKind::Force => "N",
        QuantityKind::Stiffness => "N/m",
        QuantityKind::Damping => "N.s/m",
        QuantityKind::Momentum => "kg.m/s",
        QuantityKind::MassLength => "kg.m",
        QuantityKind::MomentOfInertia => "kg.m2",
        QuantityKind::ForceLengthProduct | QuantityKind::Torque => "N.m",
        QuantityKind::AngularMomentum => "kg.m2/s",
        QuantityKind::Acceleration => "m/s2",
        QuantityKind::LengthPerAngle => "m/rad",
        QuantityKind::Charge => "C",
        QuantityKind::Current => "A",
        QuantityKind::CurrentRate => "A/s",
        QuantityKind::Voltage => "V",
        QuantityKind::Resistance => "Ohm",
        QuantityKind::Inductance => "H",
        QuantityKind::Capacitance => "F",
        QuantityKind::InverseCapacitance => "F-1",
        QuantityKind::TimeSquared => "s2",
        QuantityKind::InverseTimeSquared => "s-2",
        QuantityKind::Ratio => "1",
        QuantityKind::LuminousIntensity => "cd",
        QuantityKind::SolidAngle => "sr",
        QuantityKind::ElectricalConductance => "S",
        QuantityKind::MagneticFlux => "Wb",
        QuantityKind::MagneticFluxDensity => "T",
        QuantityKind::LuminousFlux => "lm",
        QuantityKind::Illuminance => "lx",
        QuantityKind::Activity => "Bq",
        QuantityKind::AbsorbedDose => "Gy",
        QuantityKind::EquivalentDose => "Sv",
        QuantityKind::CatalyticActivity => "kat",
        QuantityKind::WaveNumber => "m-1",
        QuantityKind::SurfaceMassDensity => "kg/m2",
        QuantityKind::SpecificVolume => "m3/kg",
        QuantityKind::CurrentDensity => "A/m2",
        QuantityKind::MagneticFieldStrength | QuantityKind::CurrentPerLength => "A/m",
        QuantityKind::Luminance => "cd/m2",
        QuantityKind::DynamicViscosity => "Pa.s",
        QuantityKind::Irradiance => "W/m2",
        QuantityKind::SpecificHeatCapacity
        | QuantityKind::SpecificEntropy
        | QuantityKind::SpecificGasConstant => "J/(kg.K)",
        QuantityKind::ThermalConductivity => "W/(m.K)",
        QuantityKind::EnergyDensity => "J/m3",
        QuantityKind::ElectricFieldStrength => "V/m",
        QuantityKind::ChargeDensity => "C/m3",
        QuantityKind::SurfaceChargeDensity => "C/m2",
        QuantityKind::Permittivity | QuantityKind::CapacitancePerLength => "F/m",
        QuantityKind::Permeability | QuantityKind::InductancePerLength => "H/m",
        QuantityKind::MolarEnergy => "J/mol",
        QuantityKind::MolarMass => "kg/mol",
        QuantityKind::MolarHeatCapacity => "J/(mol.K)",
        QuantityKind::Exposure => "C/kg",
        QuantityKind::AbsorbedDoseRate => "Gy/s",
        QuantityKind::RadiantIntensity => "W/sr",
        QuantityKind::Radiance => "W/(m2.sr)",
        QuantityKind::CatalyticActivityConcentration => "kat/m3",
        QuantityKind::MagneticMoment => "J/T",
        QuantityKind::TemperatureSquared => "K2",
        QuantityKind::TemperatureFourthPower => "K4",
        QuantityKind::ThermalRadiationCoefficient => "W/(m2.K4)",
        QuantityKind::WavelengthTemperature => "m.K",
        QuantityKind::FrequencyPerTemperature => "Hz/K",
        QuantityKind::InverseVoltage => "V-1",
        QuantityKind::TransconductanceParameter => "A/V2",
        QuantityKind::CarrierMobility => "m2/(V.s)",
        QuantityKind::LinearChargeDensity => "C/m",
        QuantityKind::SurfaceNumberDensity => "m-2",
        QuantityKind::CapacitancePerVoltage => "F/V",
        QuantityKind::VoltagePerTemperature => "V/K",
        QuantityKind::VolumetricNumberDensity => "m-3",
        QuantityKind::CapacitancePerArea => "F/m2",
        QuantityKind::VoltageRate => "V/s",
        QuantityKind::ResistancePerLength => "Ohm/m",
        QuantityKind::Resistivity => "Ohm.m",
        QuantityKind::Conductivity => "S/m",
        QuantityKind::ThermalResistance => "K/W",
        QuantityKind::InverseTemperature => "K-1",
        QuantityKind::VoltageLength => "V.m",
        QuantityKind::MassFlow => "kg/s",
        QuantityKind::VolumeFlow => "m3/s",
        QuantityKind::MassFlux => "kg/(m2.s)",
        QuantityKind::PressureRate => "Pa/s",
        QuantityKind::Compressibility => "Pa-1",
        QuantityKind::HeatTransferCoefficient => "W/(m2.K)",
        QuantityKind::RotationalStiffness => "N.m/rad",
        QuantityKind::RotationalDamping => "N.m.s/rad",
        QuantityKind::Jerk => "m/s3",
        QuantityKind::Compliance => "m/N",
        QuantityKind::SpecificFuelConsumption => "kg/J",
        QuantityKind::FuelConsumption => "m3/m",
        QuantityKind::VoltageSquared => "V2",
        QuantityKind::CurrentSquared => "A2",
        QuantityKind::ChargeDensityRate => "A/m3",
        QuantityKind::TemperatureGradient => "K/m",
        QuantityKind::VolumetricPowerDensity => "W/m3",
    }
}

/// Format a [`Dimension`] and optional nominal [`QuantityKind`] as a canonical UCUM `c/s` unit
/// string (for example `"Ohm"`, `"m/s2"`, `"kg.m2/s2"`, `"J/(kg.K)"`).
pub fn format_ucum_unit(dimension: Dimension, kind: Option<QuantityKind>) -> String {
    if let Some(k) = kind {
        return ucum_code_for_kind(k).to_owned();
    }

    // Order base units in conventional physics order: kg, m, s, A, K, mol, cd, rad.
    let exp = dimension.to_exponents();
    let ordered: [(&str, i16); 8] = [
        ("kg", exp[3]),
        ("m", exp[0]),
        ("s", exp[2]),
        ("A", exp[5]),
        ("K", exp[4]),
        ("mol", exp[1]),
        ("cd", exp[7]),
        ("rad", exp[6]),
    ];

    let mut pos = Vec::new();
    let mut neg = Vec::new();

    for (sym, power) in ordered {
        if power == 1 {
            pos.push(sym.to_owned());
        } else if power > 1 {
            pos.push(format!("{sym}{power}"));
        } else if power == -1 {
            neg.push(sym.to_owned());
        } else if power < -1 {
            let abs_p = -i32::from(power);
            neg.push(format!("{sym}{abs_p}"));
        }
    }

    if pos.is_empty() && neg.is_empty() {
        return "1".to_owned();
    }

    if neg.is_empty() {
        return pos.join(".");
    }

    if pos.is_empty() {
        let parts: Vec<String> = ordered
            .iter()
            .filter(|(_, p)| *p < 0)
            .map(|(sym, p)| format!("{sym}{p}"))
            .collect();
        return parts.join(".");
    }

    let num = pos.join(".");

    if neg.len() == 1 {
        format!("{num}/{}", neg[0])
    } else {
        format!("{num}/({})", neg.join("."))
    }
}

fn wire_symbol_to_ucum(wire: &str) -> String {
    let mut out = String::with_capacity(wire.len());
    let mut chars = wire.chars().peekable();

    while let Some(c) = chars.next() {
        match c {
            '*' | '·' | '⋅' => out.push('.'),
            '^' => {}
            'Ω' | 'Ω' => out.push_str("Ohm"),
            'µ' | 'μ' => out.push('u'),
            '°' => {
                if chars.peek() == Some(&'C') {
                    chars.next();
                    out.push_str("Cel");
                } else if chars.peek() == Some(&'F') {
                    chars.next();
                    out.push_str("[degF]");
                } else {
                    out.push_str("deg");
                }
            }
            '℃' => out.push_str("Cel"),
            '℉' => out.push_str("[degF]"),
            other => out.push(other),
        }
    }

    out.replace("ohm", "Ohm")
        .replace("degC", "Cel")
        .replace("degF", "[degF]")
}

/// Format a typed linear quantity `Q` as a lossless UCUM `c/s` string that round-trips back
/// through [`parse_ucum_quantity`](super::parse_ucum_quantity).
///
/// Prefixable SI quantities auto-select an exact UCUM ASCII prefix (`uF`, `kOhm`, `MHz`, `ms`);
/// non-prefixable and compound quantities use their canonical UCUM expression (`kg`, `m/s2`,
/// `J/(kg.K)`).
///
/// # Errors
///
/// Returns [`ParseQuantityError`] if `value`'s canonical SI scalar is not finite.
pub fn format_ucum_quantity<Q: PrefixedUnit>(value: Q) -> Result<String, ParseQuantityError> {
    let si = value.to_si_f64();

    if !si.is_finite() {
        return Err(ParseQuantityError::new(
            "cannot format a non-finite quantity as UCUM",
        ));
    }

    let base_ucum: Cow<'static, str> = match QuantityKind::of_linear::<Q>() {
        Some(kind) => Cow::Borrowed(ucum_code_for_kind(kind)),
        None => Cow::Owned(wire_symbol_to_ucum(Q::WIRE_BASE_UNIT)),
    };

    if Q::WIRE_PREFIXABLE {
        let (scaled, prefix, _) = crate::prefixed::select_ascii_prefix_exact(si);
        return Ok(format!("{scaled} {prefix}{base_ucum}"));
    }

    let v = crate::format::normalize_zero(si);
    Ok(format!("{v} {base_ucum}"))
}

/// Format a [`Temperature<F>`] as a lossless UCUM `c/s` string in either Celsius (`Cel`) or
/// kelvin (`K`) that round-trips back through [`parse_ucum_temperature`](super::parse_ucum_temperature).
///
/// # Errors
///
/// Returns [`ParseQuantityError`] if `temp` is not finite.
pub fn format_ucum_temperature<F: RealScalar>(
    temp: Temperature<F>,
    celsius: bool,
) -> Result<String, ParseQuantityError> {
    let k = temp.as_kelvin().to_f64();

    if !k.is_finite() {
        return Err(ParseQuantityError::new(
            "cannot format a non-finite temperature as UCUM",
        ));
    }

    if !celsius {
        let v = crate::format::normalize_zero(k);
        return Ok(format!("{v} K"));
    }

    let approx_c = k - 273.15;
    let c = crate::format::roundtrip_value(k, approx_c, |v| v + 273.15);

    Ok(format!("{c} Cel"))
}

/// Format a [`DynQuantity`] as a lossless UCUM `c/s` string that round-trips back through
/// [`parse_ucum_dyn`](super::parse_ucum_dyn).
///
/// # Errors
///
/// Returns [`ParseQuantityError`] if `qty`'s canonical SI scalar is not finite.
pub fn format_ucum_dyn(qty: &DynQuantity) -> Result<String, ParseQuantityError> {
    let si = qty.si();

    if !si.is_finite() {
        return Err(ParseQuantityError::new(
            "cannot format a non-finite dynamic quantity as UCUM",
        ));
    }

    if let Some(kind) = qty.kind() {
        let base_ucum = ucum_code_for_kind(kind);

        if kind.wire_prefixable() {
            let (scaled, prefix, _) = crate::prefixed::select_ascii_prefix_exact(si);
            return Ok(format!("{scaled} {prefix}{base_ucum}"));
        }

        let v = crate::format::normalize_zero(si);
        return Ok(format!("{v} {base_ucum}"));
    }

    let v = crate::format::normalize_zero(si);
    let unit_code = format_ucum_unit(qty.dimension(), None);

    Ok(format!("{v} {unit_code}"))
}
