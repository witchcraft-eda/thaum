//! Independent SI-definition checks. Expected names, symbols, factors, and base
//! expressions here come from BIPM/NIST tables, not the generated unit catalog.
use std::{fmt::Debug, ops::Mul, str::FromStr};
use thaum::f64::*;
use thaum::{Coordinate, SiPrefix, Unit};

fn close(actual: f64, expected: f64) {
    assert!(
        (actual / expected - 1.0).abs() < 2e-14,
        "{actual:e} != {expected:e}"
    );
}

fn linear<Q, S: thaum::UnitSpec>(
    unit: Unit<Q, S>,
    name: &str,
    symbol: &str,
    coherent: &str,
    prefixable: bool,
) where
    Q: Coordinate<Scalar = f64> + FromStr + Debug + PartialEq,
    Q::Err: Debug,
    f64: Mul<Unit<Q, S>, Output = Q>,
{
    let from_constant = 1.0 * unit;
    let by_symbol: Q = format!("1 {symbol}").parse().unwrap();
    let by_name: Q = format!("1 {name}").parse().unwrap();
    let by_coherent: Q = format!("1 {coherent}").parse().unwrap();
    assert_eq!(from_constant, by_symbol, "{name}");
    assert_eq!(from_constant, by_name, "{name}");
    assert_eq!(from_constant, by_coherent, "{name}: {coherent}");
    let scale = from_constant.into_si();

    if prefixable {
        for prefix in SiPrefix::ALL {
            let short: Q = format!("1 {}{symbol}", prefix.symbol()).parse().unwrap();
            let long: Q = format!("1 {}{name}", prefix.name()).parse().unwrap();
            close(
                short.into_si(),
                <f64 as Mul<f64>>::mul(scale, prefix.factor()),
            );
            assert_eq!(short, long, "{}{name}", prefix.name());
        }
    }
}

#[test]
fn all_seven_base_units_and_all_22_named_derived_units_have_correct_definitions() {
    linear(second, "second", "s", "s", true);
    linear(meter, "meter", "m", "m", true);
    linear(kilogram, "kilogram", "kg", "kg", false);
    linear(ampere, "ampere", "A", "A", true);
    // Kelvin and Celsius points and intervals are checked separately below.
    linear(mole, "mole", "mol", "mol", true);
    linear(candela, "candela", "cd", "cd", true);
    linear(radian, "radian", "rad", "m/m", true);
    linear(steradian, "steradian", "sr", "m^2/m^2", true);
    linear(hertz, "hertz", "Hz", "s^-1", true);
    linear(newton, "newton", "N", "kg*m/s^2", true);
    linear(pascal, "pascal", "Pa", "kg/(m*s^2)", true);
    linear(joule, "joule", "J", "kg*m^2/s^2", true);
    linear(watt, "watt", "W", "kg*m^2/s^3", true);
    linear(coulomb, "coulomb", "C", "s*A", true);
    linear(volt, "volt", "V", "kg*m^2/(s^3*A)", true);
    linear(farad, "farad", "F", "s^4*A^2/(kg*m^2)", true);
    linear(ohm, "ohm", "Ω", "kg*m^2/(s^3*A^2)", true);
    linear(siemens, "siemens", "S", "s^3*A^2/(kg*m^2)", true);
    linear(weber, "weber", "Wb", "kg*m^2/(s^2*A)", true);
    linear(tesla, "tesla", "T", "kg/(s^2*A)", true);
    linear(henry, "henry", "H", "kg*m^2/(s^2*A^2)", true);
    linear(lumen, "lumen", "lm", "cd*sr", true);
    linear(lux, "lux", "lx", "cd*sr/m^2", true);
    linear(becquerel, "becquerel", "Bq", "s^-1", true);
    linear(gray, "gray", "Gy", "m^2/s^2", true);
    linear(sievert, "sievert", "Sv", "m^2/s^2", true);
    linear(katal, "katal", "kat", "mol/s", true);
    assert_eq!("1cd".parse::<LuminousFlux>().unwrap(), 1.0 * lumen);
    assert_eq!("1cd/m^2".parse::<Illuminance>().unwrap(), 1.0 * lux);
}

#[test]
fn prefix_metadata_matches_the_entire_official_table() {
    let expected = [
        ("quetta", "Q", 30),
        ("ronna", "R", 27),
        ("yotta", "Y", 24),
        ("zetta", "Z", 21),
        ("exa", "E", 18),
        ("peta", "P", 15),
        ("tera", "T", 12),
        ("giga", "G", 9),
        ("mega", "M", 6),
        ("kilo", "k", 3),
        ("hecto", "h", 2),
        ("deca", "da", 1),
        ("deci", "d", -1),
        ("centi", "c", -2),
        ("milli", "m", -3),
        ("micro", "µ", -6),
        ("nano", "n", -9),
        ("pico", "p", -12),
        ("femto", "f", -15),
        ("atto", "a", -18),
        ("zepto", "z", -21),
        ("yocto", "y", -24),
        ("ronto", "r", -27),
        ("quecto", "q", -30),
    ];
    assert_eq!(SiPrefix::ALL.len(), expected.len());

    for (prefix, (name, symbol, exponent)) in SiPrefix::ALL.into_iter().zip(expected) {
        assert_eq!(
            (prefix.name(), prefix.symbol(), prefix.exponent()),
            (name, symbol, exponent)
        );
        close(prefix.factor(), 10.0_f64.powi(i32::from(exponent)));
    }
}

#[test]
fn mass_prefixes_attach_to_gram_and_do_not_stack() {
    for prefix in SiPrefix::ALL {
        let short: Mass = format!("1 {}g", prefix.symbol()).parse().unwrap();
        let long: Mass = format!("1 {}gram", prefix.name()).parse().unwrap();
        close(short.in_unit(kilogram), prefix.factor() * 1e-3);
        assert_eq!(short, long);
    }
    assert_eq!(1.0 * milligram, 1e-6 * kilogram);
    close((1.0 * quectogram).in_unit(kilogram), 1e-33);

    for invalid in ["1mkg", "1kkg", "1kilokilogram", "1kilomilligram"] {
        assert!(invalid.parse::<Mass>().is_err(), "accepted {invalid}");
    }
}

#[test]
fn kelvin_celsius_and_prefixed_temperature_differences_keep_offsets_separate() {
    assert_eq!(kelvin.at(1.0), "1K".parse().unwrap());
    assert_eq!(celsius.at(0.0), kelvin.at(273.15));
    assert_eq!("1°C".parse::<Temperature>().unwrap(), kelvin.at(274.15));

    for prefix in SiPrefix::ALL {
        let k: Temperature = format!("1 {}K", prefix.symbol()).parse().unwrap();
        close(k.in_unit(kelvin), prefix.factor());
        let c: Temperature = format!("1 {}°C", prefix.symbol()).parse().unwrap();
        assert_eq!(c, kelvin.at(prefix.factor() + 273.15));
        let difference: TemperatureDifference =
            format!("1 delta_{}degC", prefix.symbol()).parse().unwrap();
        close(difference.in_unit(delta_kelvin), prefix.factor());
    }
    assert_eq!("1000m°C".parse::<Temperature>().unwrap(), celsius.at(1.0));
    assert_eq!(
        "1 degree Celsius".parse::<Temperature>().unwrap(),
        celsius.at(1.0)
    );
    assert_eq!(
        "1000 millidegrees Celsius".parse::<Temperature>().unwrap(),
        celsius.at(1.0)
    );
    assert_eq!(millidegree_celsius.at(1000.0), celsius.at(1.0));
    assert_eq!(1.0 * delta_millikelvin, 0.001 * delta_kelvin);
    assert_eq!(
        "1J/mK".parse::<HeatCapacity>().unwrap(),
        1000.0 * joule_per_kelvin
    );
    assert!("1J/m°C".parse::<HeatCapacity>().is_err());
    assert!("1delta_K".parse::<Temperature>().is_err());
    assert_eq!(
        "1delta_℃".parse::<TemperatureDifference>().unwrap(),
        1.0 * delta_kelvin
    );
}

#[test]
fn symbols_case_unicode_exa_and_prefixed_powers_are_unambiguous() {
    use thaum::f64::symbols as u;
    use thaum::f64::symbols::cm;
    assert_eq!(1.0 * cm, 0.01 * meter);
    assert_eq!(1.0 * u::m2, 1.0 * meter * meter);
    close((1.0 * u::cm3).in_unit(milliliter), 1.0);
    assert_eq!(1.0 * u::r#as, 1e-18 * second);
    assert_eq!(1.0 * u::kPa, 1000.0 * pascal);
    assert_eq!(u::K.at(273.15), u::degC.at(0.0));

    for input in ["1µm", "1μm", "1um", "1micrometer", "1micrometre"] {
        assert_eq!(input.parse::<Length>().unwrap(), 1.0 * micrometer);
    }

    for input in ["1MΩ", "1MΩ", "1Mohm", "1megaohm"] {
        assert_eq!(input.parse::<Resistance>().unwrap(), 1.0 * megaohm);
    }
    assert_eq!("1Em".parse::<Length>().unwrap(), 1.0 * exameter);
    assert_eq!("1e3m".parse::<Length>().unwrap(), 1.0 * kilometer);
    assert_eq!("1dam".parse::<Length>().unwrap(), 1.0 * decameter);
    assert_eq!("1dekametre".parse::<Length>().unwrap(), 1.0 * dekameter);

    for input in ["1cm2", "1cm²", "1cm^2"] {
        assert_eq!(input.parse::<Area>().unwrap(), 1.0 * square_centimeter);
    }
    close("1cm3".parse::<Volume>().unwrap().in_unit(milliliter), 1.0);
    assert!("1MS".parse::<Time>().is_err());
    assert_eq!(
        "1MS".parse::<ElectricalConductance>().unwrap(),
        1e6 * siemens
    );
    assert_eq!("1ms".parse::<Time>().unwrap(), 0.001 * second);

    for input in ["1kkm", "1kilomillimeter", "1kmin", "1KM", "1k m"] {
        assert!(input.parse::<Length>().is_err());
    }
    assert_eq!("1/s".parse::<Frequency>().unwrap(), 1.0 * hertz);
    assert!("1millione".parse::<Ratio>().is_err());
}

#[test]
fn derived_unit_tables_and_new_physical_arithmetic_work() {
    linear(reciprocal_meter, "reciprocal_meter", "m^-1", "m^-1", false);
    linear(
        kilogram_per_mole,
        "kilogram_per_mole",
        "kg/mol",
        "kg*mol^-1",
        false,
    );
    linear(
        kilogram_per_square_meter,
        "kilogram_per_square_meter",
        "kg/m^2",
        "kg*m^-2",
        false,
    );
    linear(
        cubic_meter_per_kilogram,
        "cubic_meter_per_kilogram",
        "m^3/kg",
        "m^3*kg^-1",
        false,
    );
    linear(
        ampere_per_square_meter,
        "ampere_per_square_meter",
        "A/m^2",
        "A*m^-2",
        false,
    );
    linear(ampere_per_meter, "ampere_per_meter", "A/m", "A*m^-1", false);
    linear(
        candela_per_square_meter,
        "candela_per_square_meter",
        "cd/m^2",
        "cd*m^-2",
        false,
    );
    linear(pascal_second, "pascal_second", "Pa*s", "kg/(m*s)", false);
    linear(
        watt_per_square_meter,
        "watt_per_square_meter",
        "W/m^2",
        "kg/s^3",
        false,
    );
    linear(
        joule_per_kilogram_kelvin,
        "joule_per_kilogram_kelvin",
        "J/(kg*K)",
        "m^2/(s^2*K)",
        false,
    );
    linear(
        watt_per_meter_kelvin,
        "watt_per_meter_kelvin",
        "W/(m*K)",
        "kg*m/(s^3*K)",
        false,
    );
    linear(
        joule_per_cubic_meter,
        "joule_per_cubic_meter",
        "J/m^3",
        "kg/(m*s^2)",
        false,
    );
    linear(
        volt_per_meter,
        "volt_per_meter",
        "V/m",
        "kg*m/(s^3*A)",
        false,
    );
    linear(
        coulomb_per_cubic_meter,
        "coulomb_per_cubic_meter",
        "C/m^3",
        "s*A/m^3",
        false,
    );
    linear(
        coulomb_per_square_meter,
        "coulomb_per_square_meter",
        "C/m^2",
        "s*A/m^2",
        false,
    );
    linear(
        farad_per_meter,
        "farad_per_meter",
        "F/m",
        "s^4*A^2/(kg*m^3)",
        false,
    );
    linear(
        henry_per_meter,
        "henry_per_meter",
        "H/m",
        "kg*m/(s^2*A^2)",
        false,
    );
    linear(
        joule_per_mole,
        "joule_per_mole",
        "J/mol",
        "kg*m^2/(s^2*mol)",
        false,
    );
    linear(
        joule_per_mole_kelvin,
        "joule_per_mole_kelvin",
        "J/(mol*K)",
        "kg*m^2/(s^2*mol*K)",
        false,
    );
    linear(
        coulomb_per_kilogram,
        "coulomb_per_kilogram",
        "C/kg",
        "s*A/kg",
        false,
    );
    linear(gray_per_second, "gray_per_second", "Gy/s", "m^2/s^3", false);
    linear(
        watt_per_steradian,
        "watt_per_steradian",
        "W/sr",
        "kg*m^2/(s^3*sr)",
        false,
    );
    linear(
        watt_per_square_meter_steradian,
        "watt_per_square_meter_steradian",
        "W/(m^2*sr)",
        "kg/(s^3*sr)",
        false,
    );
    linear(
        katal_per_cubic_meter,
        "katal_per_cubic_meter",
        "kat/m^3",
        "mol/(s*m^3)",
        false,
    );
    assert_eq!(2.0 * pascal * (3.0 * square_meter), 6.0 * newton);
    assert_eq!(2.0 * volt * (3.0 * second), 6.0 * weber);
    assert_eq!(2.0 * tesla * (3.0 * square_meter), 6.0 * weber);
    assert_eq!(2.0 * siemens * (3.0 * volt), 6.0 * ampere);
    assert_eq!(2.0 * candela * (3.0 * steradian), 6.0 * lumen);
    assert_eq!(2.0 * lux * (3.0 * square_meter), 6.0 * lumen);
    assert_eq!(2.0 * katal * (3.0 * second), 6.0 * mole);
}

#[test]
fn new_units_and_prefixes_work_in_single_precision_without_intermediate_scale_loss() {
    use thaum::f32::*;
    let pressure: Pressure = "2MPa".parse().unwrap();
    assert_eq!(pressure.in_unit(megapascal), 2.0);
    let luminous: LuminousFlux = "3klm".parse().unwrap();
    assert_eq!(luminous.in_unit(lumen), 3000.0);
    let mass: Mass = "1qg".parse().unwrap();
    assert_eq!(mass.in_unit(quectogram), 1.0);
    let area = 1e30_f32 * (quectometer * quectometer);
    assert!((area.in_unit(square_meter) / 1e-30 - 1.0).abs() < 1e-6);
    assert!("1Qm3".parse::<Volume>().is_err());
}

#[cfg(feature = "serde")]
#[test]
fn serde_accepts_prefixed_si_units_without_losing_nominal_kinds() {
    #[derive(Debug, PartialEq, serde::Serialize, serde::Deserialize)]
    struct Config {
        pressure: Pressure,
        light: Illuminance,
        dose: EquivalentDose,
        temperature: Temperature,
    }

    let config: Config = serde_json::from_str(
        r#"{
        "pressure": "100kPa", "light": "500lx", "dose": "0.5µSv", "temperature": "1000m°C"
    }"#,
    )
    .unwrap();
    assert_eq!(config.pressure, 100.0 * kilopascal);
    assert_eq!(config.temperature, celsius.at(1.0));
    let encoded = serde_json::to_string(&config).unwrap();
    assert_eq!(serde_json::from_str::<Config>(&encoded).unwrap(), config);
}

#[test]
fn repeated_temperature_prefixes_are_rejected_without_recursion() {
    for prefix in ["delta_", "Δ"] {
        let input = format!("1 {}K", prefix.repeat(100_000));
        assert!(input.parse::<TemperatureDifference>().is_err());
        assert!(input.parse::<Temperature>().is_err());
    }

    for text in ["1 delta_delta_K", "1 Δdelta_K", "1 delta_ΔK", "1 delta_m"] {
        assert!(text.parse::<TemperatureDifference>().is_err());
    }
    assert_eq!(
        "1 delta_mK".parse::<TemperatureDifference>().unwrap(),
        0.001 * delta_kelvin
    );
    assert_eq!(
        "1 ΔdegC".parse::<TemperatureDifference>().unwrap(),
        1.0 * delta_kelvin
    );
}
