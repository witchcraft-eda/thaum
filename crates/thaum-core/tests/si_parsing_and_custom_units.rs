//! Integration tests for si parsing and custom units.

#![cfg(feature = "alloc")]

use thaum_core::f64::*;
use thaum_core::format::{DisplayStyle, display_with, normalize_ascii_unit_symbol};
use thaum_core::parsing::spice::{SpiceUnitTail, parse_spice, parse_spice_scalar_with_tail};
use thaum_core::parsing::{Dimension, ParsedUnit, parse_si, split_quantity, split_quantity_tokens};
use thaum_core::{
    CatalogError, Coordinate, DynQuantity, RuntimeUnit, SiPrefix, assert_close, define_unit, scales,
};

define_unit! {
    knot as Knot: Velocity {
        symbol: "kn",
        scale: (1852.0 / 3600.0) * meter_per_second,
    }
}

define_unit! {
    torr as Torr: Pressure {
        symbol: "Torr",
        scale: (101_325.0 / 760.0) * pascal,
    }
}

define_unit! {
    calorie as Calorie: Energy {
        symbol: "cal",
        scale: 4.184 * joule,
    }
}

#[test]
fn all_24_si_prefixes_constants_and_parsing() {
    assert_eq!(SiPrefix::ALL.len(), 24);

    let cases: &[(SiPrefix, &str, &str, i8, Length)] = &[
        (SiPrefix::Quetta, "Q", "quetta", 30, 1.0 * quettameter),
        (SiPrefix::Ronna, "R", "ronna", 27, 1.0 * ronnameter),
        (SiPrefix::Yotta, "Y", "yotta", 24, 1.0 * yottameter),
        (SiPrefix::Zetta, "Z", "zetta", 21, 1.0 * zettameter),
        (SiPrefix::Exa, "E", "exa", 18, 1.0 * exameter),
        (SiPrefix::Peta, "P", "peta", 15, 1.0 * petameter),
        (SiPrefix::Tera, "T", "tera", 12, 1.0 * terameter),
        (SiPrefix::Giga, "G", "giga", 9, 1.0 * gigameter),
        (SiPrefix::Mega, "M", "mega", 6, 1.0 * megameter),
        (SiPrefix::Kilo, "k", "kilo", 3, 1.0 * kilometer),
        (SiPrefix::Hecto, "h", "hecto", 2, 1.0 * hectometer),
        (SiPrefix::Deca, "da", "deca", 1, 1.0 * decameter),
        (SiPrefix::Deci, "d", "deci", -1, 1.0 * decimeter),
        (SiPrefix::Centi, "c", "centi", -2, 1.0 * centimeter),
        (SiPrefix::Milli, "m", "milli", -3, 1.0 * millimeter),
        (SiPrefix::Micro, "µ", "micro", -6, 1.0 * micrometer),
        (SiPrefix::Nano, "n", "nano", -9, 1.0 * nanometer),
        (SiPrefix::Pico, "p", "pico", -12, 1.0 * picometer),
        (SiPrefix::Femto, "f", "femto", -15, 1.0 * femtometer),
        (SiPrefix::Atto, "a", "atto", -18, 1.0 * attometer),
        (SiPrefix::Zepto, "z", "zepto", -21, 1.0 * zeptometer),
        (SiPrefix::Yocto, "y", "yocto", -24, 1.0 * yoctometer),
        (SiPrefix::Ronto, "r", "ronto", -27, 1.0 * rontometer),
        (SiPrefix::Quecto, "q", "quecto", -30, 1.0 * quectometer),
    ];

    assert_eq!(cases.len(), 24);
    let rel = Tolerance::<Length>::from_relative(1e-14).unwrap();

    for &(prefix, sym, name, exp, constant_one) in cases {
        assert_eq!(prefix.symbol(), sym);
        assert_eq!(prefix.name(), name);
        assert_eq!(prefix.exponent(), exp);
        assert_eq!(SiPrefix::from_symbol(sym), Some(prefix));

        let by_symbol: Length = format!("1 {sym}m").parse().unwrap();
        let by_name: Length = format!("1 {name}meter").parse().unwrap();
        let by_plural: Length = format!("1 {name}meters").parse().unwrap();
        let by_british: Length = format!("1 {name}metre").parse().unwrap();

        assert_eq!(by_symbol, constant_one, "symbol {sym}m");
        assert_eq!(by_name, constant_one, "name {name}meter");
        assert_eq!(by_plural, constant_one, "plural {name}meters");
        assert_eq!(by_british, constant_one, "british {name}metre");

        let expected = format!("1e{exp}").parse::<f64>().unwrap() * meter;
        assert_close!(by_symbol, expected, rel, "prefix {name}");

        let roundtrip = prefix.from_base(prefix.to_base(2.5));
        assert!(
            (roundtrip - 2.5).abs() <= 1e-13 * 2.5,
            "roundtrip failed for {name}: {roundtrip}"
        );
    }

    assert_eq!(SiPrefix::from_symbol("u"), Some(SiPrefix::Micro));
    assert_eq!(SiPrefix::from_symbol("μ"), Some(SiPrefix::Micro));
    assert_eq!(SiPrefix::Micro.ascii_symbol(), "u");
    assert_eq!("2 dekameter".parse::<Length>().unwrap(), 2.0 * dekameter);
    assert_eq!("2 decameter".parse::<Length>().unwrap(), 2.0 * decameter);
}

#[test]
fn si_2022_prefixes_constants_and_strings() {
    let rm: Length = "1 Rm".parse().unwrap();
    let qj: Energy = "2 QJ".parse().unwrap();
    let rs: Time = "3 rs".parse().unwrap();
    let qf: Capacitance = "4 qF".parse().unwrap();
    let r_ohm: Resistance = "5 ronnaohm".parse().unwrap();
    let r_ohm_sym: Resistance = "5 RΩ".parse().unwrap();
    let r_ohm_sign: Resistance = "5 RΩ".parse().unwrap();
    let q_sec: Time = "6 quectosecond".parse().unwrap();
    let q_watt: Power = "7 quettawatt".parse().unwrap();

    assert_eq!(rm, 1.0 * ronnameter);
    assert_eq!(rm, 1.0 * symbols::Rm);
    assert_eq!(qj, 2.0 * quettajoule);
    assert_eq!(qj, 2.0 * symbols::QJ);
    assert_eq!(rs, 3.0 * rontosecond);
    assert_eq!(rs, 3.0 * symbols::rs);
    assert_eq!(qf, 4.0 * quectofarad);
    assert_eq!(qf, 4.0 * symbols::qF);
    assert_eq!(r_ohm, 5.0 * ronnaohm);
    assert_eq!(r_ohm, 5.0 * symbols::Rohm);
    assert_eq!(r_ohm_sym, r_ohm);
    assert_eq!(r_ohm_sign, r_ohm);
    assert_eq!(q_sec, 6.0 * quectosecond);
    assert_eq!(q_sec, 6.0 * symbols::qs);
    assert_eq!(q_watt, 7.0 * quettawatt);
    assert_eq!(q_watt, 7.0 * symbols::QW);

    assert_eq!(
        RuntimeUnit::parse("Rm").unwrap().parts(),
        (Some(SiPrefix::Ronna), "m")
    );
    assert_eq!(
        RuntimeUnit::parse("QJ").unwrap().parts(),
        (Some(SiPrefix::Quetta), "J")
    );
    assert_eq!(
        RuntimeUnit::parse("rs").unwrap().parts(),
        (Some(SiPrefix::Ronto), "s")
    );
    assert_eq!(
        RuntimeUnit::parse("qF").unwrap().parts(),
        (Some(SiPrefix::Quecto), "F")
    );
    assert_eq!(RuntimeUnit::parse("min").unwrap().parts(), (None, "min"));
}

#[test]
fn sub_unit_decimal_divisor_exactness() {
    let mm: Length = "0.3 mm".parse().unwrap();
    let nm: Length = "300 nm".parse().unwrap();
    let af: Capacitance = "700 aF".parse().unwrap();
    let zm: Length = "3 zm".parse().unwrap();

    assert_eq!(mm.into_si(), 0.3 / 1e3);
    assert_eq!(nm.into_si(), 300.0 / 1e9);
    assert_eq!(af.into_si(), 700.0 / 1e18);
    assert_eq!(zm.into_si(), 3.0 / 1e21);
}

#[test]
fn unicode_micro_and_ohm_variants() {
    let len_micro: Length = "12.5 µm".parse().unwrap();
    let len_greek: Length = "12.5 μm".parse().unwrap();
    let len_ascii: Length = "12.5 um".parse().unwrap();

    assert_eq!(len_micro, 12.5 * micrometer);
    assert_eq!(len_greek, len_micro);
    assert_eq!(len_ascii, len_micro);

    let area_micro: Area = "4 µm²".parse().unwrap();
    let area_greek: Area = "4 μm²".parse().unwrap();
    let area_caret: Area = "4 μm^2".parse().unwrap();

    assert_eq!(area_micro, 4.0 * square_micrometer);
    assert_eq!(area_greek, area_micro);
    assert_eq!(area_caret, area_micro);

    let r_omega: Resistance = "2.2 kΩ".parse().unwrap();
    let r_sign: Resistance = "2.2 kΩ".parse().unwrap();
    let r_ascii: Resistance = "2.2 kohm".parse().unwrap();
    let r_cap: Resistance = "2.2 kOhm".parse().unwrap();

    assert_eq!(r_omega, 2.2 * kiloohm);
    assert_eq!(r_sign, r_omega);
    assert_eq!(r_ascii, r_omega);
    assert_eq!(r_cap, r_omega);

    let u_omega: Resistance = "50 µΩ".parse().unwrap();
    let u_greek_sign: Resistance = "50 μΩ".parse().unwrap();
    let u_ascii: Resistance = "50 uohm".parse().unwrap();

    assert_eq!(u_omega, 50.0 * microohm);
    assert_eq!(u_greek_sign, u_omega);
    assert_eq!(u_ascii, u_omega);

    let rho_sign: Resistivity = "1.7e-8 Ω·m".parse().unwrap();
    let rho_dot: Resistivity = "1.7e-8 Ω⋅m".parse().unwrap();
    let r_per_m: ResistancePerLength = "0.5 Ω/m".parse().unwrap();

    assert_eq!(rho_sign, 1.7e-8 * ohm_meter);
    assert_eq!(rho_dot, rho_sign);
    assert_eq!(r_per_m, 0.5 * ohm_per_meter);

    let db_ohm = RuntimeUnit::parse("dBΩ").unwrap();
    assert!(db_ohm.is_compatible_with(ohm));

    let spice_r: Resistance = parse_spice("24 MΩ").unwrap();
    let spice_c: Capacitance = parse_spice("4.7 μF").unwrap();
    let spice_neg = parse_spice_scalar_with_tail("−2.5 µV").unwrap();

    assert_eq!(spice_r, 24.0 * megaohm);
    assert_eq!(spice_c, 4.7 * microfarad);
    assert_eq!(spice_neg, (-2.5 / 1e6, Some(SpiceUnitTail::Voltage)));
}

#[test]
fn unicode_temperature_points_and_differences() {
    let tol = Tolerance::from_absolute(1e-12 * delta_kelvin).unwrap();

    let c_deg: Temperature = "25 °C".parse().unwrap();
    let c_sym: Temperature = "25 ℃".parse().unwrap();
    let c_neg: Temperature = "−40 °C".parse().unwrap();
    let c_neg_sym: Temperature = "−40 ℃".parse().unwrap();

    assert_eq!(c_deg, celsius.at(25.0));
    assert_eq!(c_sym, c_deg);
    assert_eq!(c_neg, celsius.at(-40.0));
    assert_eq!(c_neg_sym, c_neg);

    let f_deg: Temperature = "32 °F".parse().unwrap();
    let f_sym: Temperature = "32 ℉".parse().unwrap();
    let f_boil: Temperature = "212 ℉".parse().unwrap();
    let f_neg: Temperature = "−40 °F".parse().unwrap();
    let f_neg_sym: Temperature = "−40 ℉".parse().unwrap();

    assert_eq!(f_deg, f_sym);
    assert_close!(f_deg, kelvin.at(273.15), tol);
    assert_close!(f_boil, kelvin.at(373.15), tol);
    assert_eq!(f_neg, f_neg_sym);
    assert_close!(f_neg, c_neg, tol);

    let d_c1: TemperatureDifference = "15 delta_°C".parse().unwrap();
    let d_c2: TemperatureDifference = "15 Δ°C".parse().unwrap();
    let d_c3: TemperatureDifference = "15 ∆°C".parse().unwrap();
    let d_c4: TemperatureDifference = "15 delta_℃".parse().unwrap();
    let d_c5: TemperatureDifference = "15 Δ℃".parse().unwrap();
    let d_k: TemperatureDifference = "15 ΔK".parse().unwrap();

    assert_eq!(d_c1, 15.0 * delta_celsius);
    assert_eq!(d_c2, d_c1);
    assert_eq!(d_c3, d_c1);
    assert_eq!(d_c4, d_c1);
    assert_eq!(d_c5, d_c1);
    assert_eq!(d_k, d_c1);

    let d_f1: TemperatureDifference = "18 delta_°F".parse().unwrap();
    let d_f2: TemperatureDifference = "18 Δ°F".parse().unwrap();
    let d_f3: TemperatureDifference = "18 delta_℉".parse().unwrap();
    let d_f4: TemperatureDifference = "18 Δ℉".parse().unwrap();

    assert_eq!(d_f1, d_f2);
    assert_eq!(d_f1, d_f3);
    assert_eq!(d_f1, d_f4);
    assert_close!(d_f1, 10.0 * delta_kelvin, tol);

    let k_delta: ThermalConductivity = "45 W/(m·Δ°C)".parse().unwrap();
    let k_delta_ascii: ThermalConductivity = "45 W/(m*delta_°C)".parse().unwrap();

    assert_eq!(k_delta, 45.0 * watt_per_meter_kelvin);
    assert_eq!(k_delta_ascii, k_delta);

    assert!("25 °C".parse::<TemperatureDifference>().is_err());
    assert!("25 ℃".parse::<TemperatureDifference>().is_err());
    assert!("45 W/(m*°C)".parse::<ThermalConductivity>().is_err());
    assert!("45 W/(m*℃)".parse::<ThermalConductivity>().is_err());
    assert!("15 delta_°C".parse::<Temperature>().is_err());
}

#[test]
fn unicode_operators_minus_and_superscripts() {
    let (tok, unit) = split_quantity_tokens("−1.5e−3 m").unwrap();
    assert_eq!((tok, unit), ("−1.5e−3", "m"));
    assert_eq!(split_quantity("−1.5e−3 m").unwrap(), (-1.5e-3, "m"));

    let neg_len: Length = "−5 m".parse().unwrap();
    let neg_sci: Length = "−2.5e−3 m".parse().unwrap();
    let pos_sci: Capacitance = "1.5E−6 F".parse().unwrap();

    assert_eq!(neg_len, -5.0 * meter);
    assert_eq!(neg_sci, -2.5e-3 * meter);
    assert_eq!(pos_sci, 1.5e-6 * farad);

    let vel_mid: Velocity = "12 m·s⁻¹".parse().unwrap();
    let vel_dot: Velocity = "12 m⋅s⁻¹".parse().unwrap();
    let vel_caret: Velocity = "12 m·s^−1".parse().unwrap();

    assert_eq!(vel_mid, 12.0 * meter_per_second);
    assert_eq!(vel_dot, vel_mid);
    assert_eq!(vel_caret, vel_mid);

    let acc_mid: Acceleration = "9.81 m·s⁻²".parse().unwrap();
    let acc_dot: Acceleration = "9.81 m⋅s⁻²".parse().unwrap();
    let acc_caret: Acceleration = "9.81 m·s^−2".parse().unwrap();

    assert_eq!(acc_mid, 9.81 * meter_per_second_squared);
    assert_eq!(acc_dot, acc_mid);
    assert_eq!(acc_caret, acc_mid);

    let area: Area = "4 m²".parse().unwrap();
    let area_plus: Area = "4 m⁺²".parse().unwrap();
    let vol: Volume = "8 m³".parse().unwrap();
    let freq: Frequency = "50 s⁻¹".parse().unwrap();
    let num_den: VolumetricNumberDensity = "1e20 m⁻³".parse().unwrap();
    let num_den_caret: VolumetricNumberDensity = "1e20 m^−3".parse().unwrap();
    let power_mid: Power = "100 kg·m²·s⁻³".parse().unwrap();
    let power_dot: Power = "100 kg⋅m²⋅s⁻³".parse().unwrap();
    let power_space: Power = "100 kg m² s⁻³".parse().unwrap();

    assert_eq!(area, 4.0 * square_meter);
    assert_eq!(area_plus, area);
    assert_eq!(vol, 8.0 * cubic_meter);
    assert_eq!(freq, 50.0 * hertz);
    assert_eq!(num_den, 1e20 * reciprocal_cubic_meter);
    assert_eq!(num_den_caret, num_den);
    assert_eq!(power_mid, 100.0 * watt);
    assert_eq!(power_dot, power_mid);
    assert_eq!(power_space, power_mid);

    let (m4_val, m4_dim) = parse_si(16.0, "m⁴").unwrap();
    assert_eq!(m4_val, 16.0);
    assert_eq!(m4_dim, Dimension::from_exponents([4, 0, 0, 0, 0, 0, 0, 0]));

    let (m0_val, m0_dim) = parse_si(3.0, "m⁰").unwrap();
    assert_eq!(m0_val, 3.0);
    assert_eq!(m0_dim, Dimension::DIMENSIONLESS);

    let (paren_val, paren_dim) = parse_si(2.0, "(m·s)⁻¹").unwrap();
    assert_eq!(paren_val, 2.0);
    assert_eq!(
        paren_dim,
        Dimension::from_exponents([-1, 0, -1, 0, 0, 0, 0, 0])
    );

    let (multi_val, multi_dim) = parse_si(1.0, "m⁻¹²").unwrap();
    assert_eq!(multi_val, 1.0);
    assert_eq!(
        multi_dim,
        Dimension::from_exponents([-12, 0, 0, 0, 0, 0, 0, 0])
    );

    let inv_mm_sup: WaveNumber = "1 mm⁻¹".parse().unwrap();
    let inv_mm_div: WaveNumber = "1 1/mm".parse().unwrap();
    assert_eq!(inv_mm_sup, inv_mm_div);
    assert_eq!(inv_mm_sup, 1000.0 * reciprocal_meter);

    let stefan_sup: ThermalRadiationCoefficient = "5.67e−8 W/(m²·K⁴)".parse().unwrap();
    let stefan_dot: ThermalRadiationCoefficient = "5.67e−8 W/(m²⋅K⁴)".parse().unwrap();
    let stefan_ascii: ThermalRadiationCoefficient = "5.67e-8 W/(m^2*K^4)".parse().unwrap();

    assert_eq!(stefan_sup, stefan_ascii);
    assert_eq!(stefan_dot, stefan_ascii);

    assert!(ParsedUnit::parse("m⁻").is_err());
    assert!(ParsedUnit::parse("m⁺").is_err());
    assert!(ParsedUnit::parse("m^−").is_err());
    assert!(ParsedUnit::parse("m^99999").is_err());
    assert!(ParsedUnit::parse("m⁹⁹⁹⁹⁹").is_err());
}

#[test]
fn unicode_angstrom_variants() {
    let a_ring: Length = "1.54 Å".parse().unwrap();
    let a_sign: Length = "1.54 Å".parse().unwrap();
    let a_name: Length = "1.54 angstrom".parse().unwrap();
    let a_plural: Length = "1.54 angstroms".parse().unwrap();
    let a_swedish: Length = "1.54 ångström".parse().unwrap();

    assert_eq!(a_ring, 1.54 * angstrom);
    assert_eq!(a_sign, a_ring);
    assert_eq!(a_name, a_ring);
    assert_eq!(a_plural, a_ring);
    assert_eq!(a_swedish, a_ring);

    let inv_ring: WaveNumber = "1 Å⁻¹".parse().unwrap();
    let inv_sign: WaveNumber = "1 Å⁻¹".parse().unwrap();
    let inv_div: WaveNumber = "1 1/Å".parse().unwrap();

    assert_eq!(inv_ring, 1e10 * reciprocal_meter);
    assert_eq!(inv_sign, inv_ring);
    assert_eq!(inv_div, inv_ring);

    let force_ring: Force = "2 eV/Å".parse().unwrap();
    let force_sign: Force = "2 eV/Å".parse().unwrap();
    assert_eq!(force_ring, force_sign);

    let reading_ring: Reading<Length, scales::Angstrom> = "2.5 Å".parse().unwrap();
    let reading_sign: Reading<Length, scales::Angstrom> = "2.5 Å".parse().unwrap();
    assert_eq!(reading_ring, angstrom.reading(2.5));
    assert_eq!(reading_sign, reading_ring);
}

#[test]
fn normalize_ascii_unit_symbol_covers_unicode_variants() {
    assert_eq!(normalize_ascii_unit_symbol("µV"), "uV");
    assert_eq!(normalize_ascii_unit_symbol("μV"), "uV");
    assert_eq!(normalize_ascii_unit_symbol("kΩ"), "kohm");
    assert_eq!(normalize_ascii_unit_symbol("kΩ"), "kohm");
    assert_eq!(normalize_ascii_unit_symbol("°C"), "degC");
    assert_eq!(normalize_ascii_unit_symbol("℃"), "degC");
    assert_eq!(normalize_ascii_unit_symbol("°F"), "degF");
    assert_eq!(normalize_ascii_unit_symbol("℉"), "degF");
    assert_eq!(normalize_ascii_unit_symbol("Δ°C"), "delta_degC");
    assert_eq!(normalize_ascii_unit_symbol("∆°C"), "delta_degC");
    assert_eq!(normalize_ascii_unit_symbol("W/(m·K)"), "W/(m*K)");
    assert_eq!(normalize_ascii_unit_symbol("W/(m⋅K)"), "W/(m*K)");
    assert_eq!(normalize_ascii_unit_symbol("m·s⁻¹"), "m*s^-1");
    assert_eq!(normalize_ascii_unit_symbol("m⋅s⁻²"), "m*s^-2");
    assert_eq!(normalize_ascii_unit_symbol("kg·m²·s⁻³"), "kg*m^2*s^-3");
    assert_eq!(normalize_ascii_unit_symbol("kg⋅m²⋅s⁻³"), "kg*m^2*s^-3");
    assert_eq!(normalize_ascii_unit_symbol("W/(m²⋅K⁴)"), "W/(m^2*K^4)");
    assert_eq!(normalize_ascii_unit_symbol("m^−3"), "m^-3");
    assert_eq!(normalize_ascii_unit_symbol("m⁻¹²"), "m^-12");
    assert_eq!(normalize_ascii_unit_symbol("m⁺²"), "m^+2");

    assert_eq!(
        display_with(1.0, "kg⋅m²⋅s⁻³", DisplayStyle::ASCII).to_string(),
        "1.00 kg*m^2*s^-3"
    );
}

#[test]
fn parenthesized_compound_denominators() {
    let k1: ThermalConductivity = "45 W/(m*K)".parse().unwrap();
    let k2: ThermalConductivity = "500 W/(m·K)".parse().unwrap();
    let k3: ThermalConductivity = "500 W/(m⋅K)".parse().unwrap();
    let k4: ThermalConductivity = "500 W / (m * K)".parse().unwrap();
    let k5: ThermalConductivity = "500 W/(m K)".parse().unwrap();

    assert_eq!(k1, 45.0 * watt_per_meter_kelvin);
    assert_eq!(k2, 500.0 * watt_per_meter_kelvin);
    assert_eq!(k3, k2);
    assert_eq!(k4, k2);
    assert_eq!(k5, k2);

    let cp1: SpecificHeatCapacity = "4184 J/(kg*K)".parse().unwrap();
    let cp2: SpecificHeatCapacity = "4184 J/(kg·K)".parse().unwrap();
    let cp3: SpecificHeatCapacity = "4184 J/(kg⋅K)".parse().unwrap();
    let s1: SpecificEntropy = "4184 J/(kg*K)".parse().unwrap();
    let r1: SpecificGasConstant = "287 J/(kg·K)".parse().unwrap();

    assert_eq!(cp1, 4184.0 * joule_per_kilogram_kelvin);
    assert_eq!(cp2, cp1);
    assert_eq!(cp3, cp1);
    assert_eq!(s1, 4184.0 * joule_per_kilogram_kelvin.entropy());
    assert_eq!(r1, 287.0 * joule_per_kilogram_kelvin.gas_constant());

    let p1: Pressure = "1.5 kg/(m*s^2)".parse().unwrap();
    let p2: Pressure = "1.5 kg/(m·s²)".parse().unwrap();
    let p3: Pressure = "1.5 kg/(m⋅s²)".parse().unwrap();
    let e_den: EnergyDensity = "1.5 kg/(m*s^2)".parse().unwrap();

    assert_eq!(p1, 1.5 * pascal);
    assert_eq!(p2, p1);
    assert_eq!(p3, p1);
    assert_eq!(e_den, 1.5 * joule_per_cubic_meter);

    let h1: HeatTransferCoefficient = "100 W/(m^2*K)".parse().unwrap();
    let h2: HeatTransferCoefficient = "100 W/(m²·K)".parse().unwrap();
    let h3: HeatTransferCoefficient = "100 W/(m²⋅K)".parse().unwrap();

    assert_eq!(h1, 100.0 * watt_per_square_meter_kelvin);
    assert_eq!(h2, h1);
    assert_eq!(h3, h1);

    let irr1: Irradiance = "10 N/(m*s)".parse().unwrap();
    let irr2: Irradiance = "10 N/(m·s)".parse().unwrap();

    assert_eq!(irr1, 10.0 * watt_per_square_meter);
    assert_eq!(irr2, irr1);

    let (v_mk_val, v_mk_dim) = parse_si(2.5, "V/(m*K)").unwrap();
    let v_mk_dyn = DynQuantity::parse("2.5 V/(m·K)").unwrap();
    let expected_v_mk_dim = Dimension::from_exponents([1, 0, -3, 1, -1, -1, 0, 0]);

    assert_eq!(v_mk_val, 2.5);
    assert_eq!(v_mk_dim, expected_v_mk_dim);
    assert_eq!(v_mk_dyn.si(), 2.5);
    assert_eq!(v_mk_dyn.dimension(), expected_v_mk_dim);

    let nested1: WaveNumber = "1/(s*(m/s))".parse().unwrap();
    let nested2: WaveNumber = "2 1/(s*(m/s))".parse().unwrap();
    let nested3: WaveNumber = "2 /(s*(m/s))".parse().unwrap();
    let nested_freq: Frequency = "4 1/(m*(s/m))".parse().unwrap();
    let nested_ratio: Ratio = "7 m/(s*(m/s))".parse().unwrap();
    let nested_k: ThermalConductivity = "6 ((W/m)/K)".parse().unwrap();

    assert_eq!(nested1, 1.0 * reciprocal_meter);
    assert_eq!(nested2, 2.0 * reciprocal_meter);
    assert_eq!(nested3, nested2);
    assert_eq!(nested_freq, 4.0 * hertz);
    assert_eq!(nested_ratio, 7.0 * one);
    assert_eq!(nested_k, 6.0 * watt_per_meter_kelvin);

    let (sq_val, sq_dim) = parse_si(5.0, "1/((m*s)^2)").unwrap();
    let (sq_sup_val, sq_sup_dim) = parse_si(5.0, "1/((m·s)²)").unwrap();
    assert_eq!(sq_val, 5.0);
    assert_eq!(
        sq_dim,
        Dimension::from_exponents([-2, 0, -2, 0, 0, 0, 0, 0])
    );
    assert_eq!((sq_sup_val, sq_sup_dim), (sq_val, sq_dim));

    let prefixed_k: ThermalConductivity = "2 kW/(mm*K)".parse().unwrap();
    assert_eq!(prefixed_k, 2.0e6 * watt_per_meter_kelvin);

    let prefixed_cp: SpecificHeatCapacity = "4.184 J/(g·K)".parse().unwrap();
    let cp_tol = Tolerance::<SpecificHeatCapacity>::from_relative(1e-12).unwrap();
    assert_close!(prefixed_cp, 4184.0 * joule_per_kilogram_kelvin, cp_tol);
}

#[test]
fn builtin_engineering_non_si_units_in_catalog() {
    let catalog = Catalog::si();

    let p_bar: Pressure = catalog.parse("1 bar").unwrap();
    let p_mbar: Pressure = catalog.parse("1013.25 mbar").unwrap();
    let p_kbar: Pressure = catalog.parse("2.5 kbar").unwrap();
    let p_ubar: Pressure = catalog.parse("10 µbar").unwrap();
    let p_abs: AbsolutePressure = "2 bara".parse().unwrap();
    let p_gauge: GaugePressure = "100 mbar(g)".parse().unwrap();

    assert_eq!(p_bar, 1.0 * bar);
    assert_eq!(p_bar, 100_000.0 * pascal);
    assert_eq!(p_mbar, 101_325.0 * pascal);
    assert_eq!(p_kbar, 2.5 * kilobar);
    assert_eq!(p_ubar, 10.0 * microbar);
    assert_eq!(p_abs.pressure(), 200_000.0 * pascal);
    assert_eq!(p_gauge.pressure(), 10_000.0 * pascal);

    let e_ev: Energy = catalog.parse("1 eV").unwrap();
    let e_kev: Energy = catalog.parse("511 keV").unwrap();
    let e_mev: Energy = catalog.parse("1.022 MeV").unwrap();
    let e_gev: Energy = catalog.parse("125 GeV").unwrap();

    assert_eq!(e_ev, 1.0 * electronvolt);
    assert_eq!(e_kev, 511.0 * kiloelectronvolt);
    assert_eq!(e_mev, 1.022 * megaelectronvolt);
    assert_eq!(e_gev, 125.0 * gigaelectronvolt);

    let w_rpm: AngularVelocity = catalog.parse("3000 rpm").unwrap();
    assert_eq!(w_rpm, 3000.0 * rpm);

    let l_ang: Length = catalog.parse("1.54 Å").unwrap();
    let l_ang_sign: Length = catalog.parse("1.54 Å").unwrap();
    let l_mil: Length = catalog.parse("10 mil").unwrap();
    let l_thou: Length = catalog.parse("10 thou").unwrap();

    assert_eq!(l_ang, 1.54 * angstrom);
    assert_eq!(l_ang_sign, l_ang);
    assert_eq!(l_mil, 10.0 * imperial::mil);
    assert_eq!(l_thou, l_mil);

    // Built-in symbols cannot be shadowed in a custom catalog.
    assert!(matches!(
        catalog.with(UnitDefinition::exact_ratio("bar", "mybar", 100_000, 1, pascal).unwrap()),
        Err(CatalogError::ReservedName(_))
    ));
    assert!(matches!(
        catalog.with(UnitDefinition::scaled("eV", "myev", 1.6e-19, joule).unwrap()),
        Err(CatalogError::ReservedName(_))
    ));
    assert!(matches!(
        catalog.with(UnitDefinition::scaled("rpm", "myrpm", 0.1, radian_per_second).unwrap()),
        Err(CatalogError::ReservedName(_))
    ));
    assert!(matches!(
        catalog.with(UnitDefinition::exact_ratio("Å", "myang", 1, 10_000_000_000, meter).unwrap()),
        Err(CatalogError::ReservedName(_))
    ));
    assert!(matches!(
        catalog
            .with(UnitDefinition::exact_ratio("Å", "myang_alt", 1, 10_000_000_000, meter).unwrap()),
        Err(CatalogError::ReservedName(_))
    ));
    assert!(matches!(
        catalog.with(UnitDefinition::scaled("mil", "mymil", 25.4e-6, meter).unwrap()),
        Err(CatalogError::ReservedName(_))
    ));
}

#[test]
fn custom_units_via_define_unit_and_catalog() {
    let vel_tol = Tolerance::<Velocity>::from_relative(1e-12).unwrap();
    let acc_tol = Tolerance::<Acceleration>::from_relative(1e-12).unwrap();
    let press_tol = Tolerance::<Pressure>::from_relative(1e-12).unwrap();
    let rate_tol = Tolerance::<PressureRate>::from_relative(1e-12).unwrap();
    let cp_tol = Tolerance::<SpecificHeatCapacity>::from_relative(1e-12).unwrap();

    // Compile-time define_unit! units with parenthesized const expressions and Reading parsing.
    let kn_reading: Reading<Velocity, Knot> = "180 kn".parse().unwrap();
    assert_eq!(kn_reading, knot.reading(180.0));
    assert_close!(kn_reading.into_quantity(), 92.6 * meter_per_second, vel_tol);

    let kn_f32 = 180.0_f32 * knot.as_f32();
    assert!((kn_f32.in_unit(thaum_core::f32::meter_per_second) - 92.6_f32).abs() < 1e-4);

    let torr_reading: Reading<Pressure, Torr> = "760 Torr".parse().unwrap();
    assert_eq!(torr_reading, torr.reading(760.0));
    assert_close!(torr_reading.into_quantity(), 101_325.0 * pascal, press_tol);

    let cal_reading: Reading<Energy, Calorie> = "1000 cal".parse().unwrap();
    assert_eq!(cal_reading, calorie.reading(1000.0));
    assert_eq!(cal_reading.into_quantity(), 4184.0 * joule);

    // Register define_unit! constants directly via with_unit and definition().
    let quick_catalog = Catalog::si().with_unit(knot).unwrap();
    let quick_speed: Velocity = quick_catalog.parse("180 kn").unwrap();
    assert_close!(quick_speed, 92.6 * meter_per_second, vel_tol);

    // Register exact-ratio definitions with aliases and SI prefixes in Catalog.
    let knot_def = UnitDefinition::exact_ratio("kn", "knot", 1852, 3600, meter / second)
        .unwrap()
        .alias("kt")
        .unwrap()
        .alias("knots")
        .unwrap();
    let torr_def = UnitDefinition::exact_ratio("Torr", "torr", 101_325, 760, pascal)
        .unwrap()
        .with_prefixes();
    let cal_def = UnitDefinition::exact_ratio("cal", "calorie", 4184, 1000, joule)
        .unwrap()
        .with_prefixes();

    let catalog = Catalog::si()
        .with(knot_def)
        .unwrap()
        .with(torr_def)
        .unwrap()
        .with(cal_def)
        .unwrap();

    let v_kn: Velocity = catalog.parse("180 kn").unwrap();
    let v_kt: Velocity = catalog.parse("180 kt").unwrap();
    let v_knots: Velocity = catalog.parse("180 knots").unwrap();
    let a_kn: Acceleration = catalog.parse("180 kn/s").unwrap();

    assert_eq!(v_kn, v_kt);
    assert_eq!(v_kn, v_knots);
    assert_close!(v_kn, 92.6 * meter_per_second, vel_tol);
    assert_close!(a_kn, 92.6 * meter_per_second_squared, acc_tol);

    let p_mtorr: Pressure = catalog.parse("5 mTorr").unwrap();
    let p_utorr_micro: Pressure = catalog.parse("5 µTorr").unwrap();
    let p_utorr_greek: Pressure = catalog.parse("5 μTorr").unwrap();
    let p_utorr_ascii: Pressure = catalog.parse("5 uTorr").unwrap();
    let p_rate: PressureRate = catalog.parse("10 mTorr/s").unwrap();

    assert_close!(p_mtorr, (5.0e-3 * 101_325.0 / 760.0) * pascal, press_tol);
    assert_eq!(p_utorr_micro, p_utorr_greek);
    assert_eq!(p_utorr_micro, p_utorr_ascii);
    assert_close!(
        p_rate,
        (10.0e-3 * 101_325.0 / 760.0) * pascal_per_second,
        rate_tol
    );

    let e_kcal: Energy = catalog.parse("1 kcal").unwrap();
    let e_kilocal: Energy = catalog.parse("1 kilocalorie").unwrap();
    let cp_water: SpecificHeatCapacity = catalog.parse("1 kcal/(kg·K)").unwrap();

    assert_eq!(e_kcal, 4184.0 * joule);
    assert_eq!(e_kilocal, e_kcal);
    assert_close!(cp_water, 4184.0 * joule_per_kilogram_kelvin, cp_tol);

    let dyn_kn = DynQuantity::parse_with_catalog("180 kn", &catalog).unwrap();
    let dyn_vel: Velocity = dyn_kn.try_as().unwrap();
    assert_eq!(dyn_vel, v_kn);

    let scale = catalog.linear_scale::<Velocity>("kn").unwrap();
    assert!((scale.apply(180.0) - 92.6).abs() < 1e-12);
}

#[test]
fn custom_unicode_catalog_symbols_canonicalize_lookalikes() {
    let ang_star =
        UnitDefinition::exact_ratio("Å_star", "angstrom star", 1, 10_000_000_000, meter).unwrap();
    let ohm_sq = UnitDefinition::exact_ratio("Ω_sq", "ohm per square", 1, 1, ohm).unwrap();

    let catalog = Catalog::si().with(ang_star).unwrap().with(ohm_sq).unwrap();

    // U+212B (Å) resolves custom symbols registered with U+00C5 (Å), and U+2126 (Ω) resolves U+03A9 (Ω).
    let l1: Length = catalog.parse("2 Å_star").unwrap();
    let l2: Length = catalog.parse("2 Å_star").unwrap();
    let r1: Resistance = catalog.parse("50 Ω_sq").unwrap();
    let r2: Resistance = catalog.parse("50 Ω_sq").unwrap();

    assert_eq!(l1, 2.0 * angstrom);
    assert_eq!(l2, l1);
    assert_eq!(r1, 50.0 * ohm);
    assert_eq!(r2, r1);
    assert!(catalog.custom_scale("Å_star").is_some());
    assert!(catalog.custom_scale("Ω_sq").is_some());

    // Canonical lookalikes collide as duplicates rather than silently shadowing.
    let dup = UnitDefinition::exact_ratio("Å_star", "dup angstrom star", 1, 10_000_000_000, meter)
        .unwrap();
    assert!(matches!(
        catalog.with(dup),
        Err(CatalogError::DuplicateName(_))
    ));
}
