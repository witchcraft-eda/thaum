//! Integration tests for ucum and pretty.

#![cfg(feature = "alloc")]

use thaum_core::f64::*;
use thaum_core::format::{
    DisplayLatex, DisplayUnicode, display_latex, display_unicode, format_engineering,
    format_engineering_with, format_unit_latex, format_unit_unicode,
};
use thaum_core::parsing::Dimension;
use thaum_core::ucum::{
    format_ucum_dyn, format_ucum_quantity, format_ucum_temperature, format_ucum_unit,
    parse_ucum_dyn, parse_ucum_quantity, parse_ucum_temperature, parse_ucum_unit,
    ucum_code_for_kind,
};
use thaum_core::{Coordinate, DynQuantity, ParseQuantityError, QuantityKind};

fn assert_rel_close(actual: f64, expected: f64, rel_tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    let scale = actual.abs().max(expected.abs()).max(1.0);
    assert!(
        diff <= rel_tol * scale,
        "{label}: expected {expected}, got {actual} (diff {diff})"
    );
}

#[test]
fn ucum_parses_all_si_base_and_derived_units() {
    let si_cases: &[(&str, Dimension, f64, Option<QuantityKind>)] = &[
        ("m", Dimension::LENGTH, 1.0, Some(QuantityKind::Length)),
        ("s", Dimension::TIME, 1.0, Some(QuantityKind::Time)),
        ("g", Dimension::MASS, 1e-3, Some(QuantityKind::Mass)),
        ("kg", Dimension::MASS, 1.0, Some(QuantityKind::Mass)),
        ("rad", Dimension::ANGLE, 1.0, Some(QuantityKind::Angle)),
        (
            "sr",
            Dimension::SOLID_ANGLE,
            1.0,
            Some(QuantityKind::SolidAngle),
        ),
        (
            "K",
            Dimension::TEMPERATURE,
            1.0,
            Some(QuantityKind::Temperature),
        ),
        ("C", Dimension::CHARGE, 1.0, Some(QuantityKind::Charge)),
        (
            "cd",
            Dimension::LUMINOUS_INTENSITY,
            1.0,
            Some(QuantityKind::LuminousIntensity),
        ),
        (
            "mol",
            Dimension::AMOUNT,
            1.0,
            Some(QuantityKind::AmountOfSubstance),
        ),
        (
            "Hz",
            Dimension::INVERSE_TIME,
            1.0,
            Some(QuantityKind::InverseTime),
        ),
        ("N", Dimension::FORCE, 1.0, Some(QuantityKind::Force)),
        ("Pa", Dimension::PRESSURE, 1.0, Some(QuantityKind::Pressure)),
        ("J", Dimension::ENERGY, 1.0, Some(QuantityKind::Energy)),
        ("W", Dimension::POWER, 1.0, Some(QuantityKind::Power)),
        ("A", Dimension::CURRENT, 1.0, Some(QuantityKind::Current)),
        ("V", Dimension::VOLTAGE, 1.0, Some(QuantityKind::Voltage)),
        (
            "F",
            Dimension::CAPACITANCE,
            1.0,
            Some(QuantityKind::Capacitance),
        ),
        (
            "Ohm",
            Dimension::RESISTANCE,
            1.0,
            Some(QuantityKind::Resistance),
        ),
        (
            "S",
            Dimension::ELECTRICAL_CONDUCTANCE,
            1.0,
            Some(QuantityKind::ElectricalConductance),
        ),
        (
            "Wb",
            Dimension::MAGNETIC_FLUX,
            1.0,
            Some(QuantityKind::MagneticFlux),
        ),
        (
            "T",
            Dimension::MAGNETIC_FLUX_DENSITY,
            1.0,
            Some(QuantityKind::MagneticFluxDensity),
        ),
        (
            "H",
            Dimension::INDUCTANCE,
            1.0,
            Some(QuantityKind::Inductance),
        ),
        (
            "lm",
            Dimension::LUMINOUS_FLUX,
            1.0,
            Some(QuantityKind::LuminousFlux),
        ),
        (
            "lx",
            Dimension::ILLUMINANCE,
            1.0,
            Some(QuantityKind::Illuminance),
        ),
        (
            "Bq",
            Dimension::INVERSE_TIME,
            1.0,
            Some(QuantityKind::Activity),
        ),
        (
            "Gy",
            Dimension::VELOCITY_SQUARED,
            1.0,
            Some(QuantityKind::AbsorbedDose),
        ),
        (
            "Sv",
            Dimension::VELOCITY_SQUARED,
            1.0,
            Some(QuantityKind::EquivalentDose),
        ),
        (
            "kat",
            Dimension::CATALYTIC_ACTIVITY,
            1.0,
            Some(QuantityKind::CatalyticActivity),
        ),
        ("L", Dimension::VOLUME, 1e-3, Some(QuantityKind::Volume)),
        ("l", Dimension::VOLUME, 1e-3, Some(QuantityKind::Volume)),
        (
            "bar",
            Dimension::PRESSURE,
            1e5,
            Some(QuantityKind::Pressure),
        ),
        (
            "eV",
            Dimension::ENERGY,
            1.602_176_634e-19,
            Some(QuantityKind::Energy),
        ),
        ("t", Dimension::MASS, 1e3, Some(QuantityKind::Mass)),
        (
            "u",
            Dimension::MASS,
            1.660_539_068_92e-27,
            Some(QuantityKind::Mass),
        ),
        ("Ao", Dimension::LENGTH, 1e-10, Some(QuantityKind::Length)),
    ];

    for &(code, dim, expected_scale, expected_kind) in si_cases {
        let parsed = parse_ucum_unit(code).unwrap_or_else(|e| panic!("failed '{code}': {e}"));

        assert_eq!(parsed.dimension(), dim, "dimension for '{code}'");
        assert_eq!(parsed.kind(), expected_kind, "kind for '{code}'");
        assert_rel_close(parsed.scale(), expected_scale, 1e-15, code);
        assert_eq!(parsed.canonical_code(), code);
    }
}

#[test]
fn ucum_parses_all_24_si_decimal_prefixes_and_gram_scaling() {
    let prefixes: &[(&str, f64)] = &[
        ("Q", 1e30),
        ("R", 1e27),
        ("Y", 1e24),
        ("Z", 1e21),
        ("E", 1e18),
        ("P", 1e15),
        ("T", 1e12),
        ("G", 1e9),
        ("M", 1e6),
        ("k", 1e3),
        ("h", 1e2),
        ("da", 1e1),
        ("d", 1e-1),
        ("c", 1e-2),
        ("m", 1e-3),
        ("u", 1e-6),
        ("n", 1e-9),
        ("p", 1e-12),
        ("f", 1e-15),
        ("a", 1e-18),
        ("z", 1e-21),
        ("y", 1e-24),
        ("r", 1e-27),
        ("q", 1e-30),
    ];

    assert_eq!(prefixes.len(), 24);

    for &(pfx, factor) in prefixes {
        let code = format!("{pfx}m");
        let parsed = parse_ucum_unit(&code).unwrap_or_else(|e| panic!("failed '{code}': {e}"));

        assert_eq!(parsed.dimension(), Dimension::LENGTH, "{code}");
        assert_rel_close(parsed.scale(), factor, 1e-14, &code);
        assert_rel_close(parsed.to_si(2.5), 2.5 * factor, 1e-14, &code);
        assert_rel_close(parsed.from_si(parsed.to_si(2.5)), 2.5, 1e-14, &code);
    }

    let kg = parse_ucum_unit("kg").unwrap();
    let mg = parse_ucum_unit("mg").unwrap();
    let ug = parse_ucum_unit("ug").unwrap();
    let dag = parse_ucum_unit("dag").unwrap();

    assert_eq!(kg.scale(), 1.0);
    assert_eq!(mg.to_si(500.0), 500e-6);
    assert_eq!(ug.to_si(10.0), 10e-9);
    assert_eq!(dag.to_si(3.0), 0.03);
}

#[test]
fn ucum_parses_binary_prefixes_on_information_atoms_only() {
    let binary_cases = [
        ("Kibit", 1_024.0),
        ("Mibit", 1_024.0_f64.powi(2)),
        ("Gibit", 1_024.0_f64.powi(3)),
        ("Tibit", 1_024.0_f64.powi(4)),
        ("KiBy", 8.0 * 1_024.0),
        ("MiBy", 8.0 * 1_024.0_f64.powi(2)),
        ("GiBy", 8.0 * 1_024.0_f64.powi(3)),
        ("TiBy", 8.0 * 1_024.0_f64.powi(4)),
    ];

    for (code, expected) in binary_cases {
        let parsed = parse_ucum_unit(code).unwrap();

        assert_eq!(parsed.dimension(), Dimension::DIMENSIONLESS, "{code}");
        assert_eq!(parsed.scale(), expected, "{code}");
    }

    assert!(parse_ucum_unit("Kim").is_err());
    assert!(parse_ucum_unit("Mis").is_err());
    assert!(parse_ucum_unit("GiOhm").is_err());
    assert!(parse_ucum_unit("Ki[in_i]").is_err());
}

#[test]
fn ucum_enforces_strict_case_sensitivity_and_non_metric_prefix_rejection() {
    let ms = parse_ucum_unit("ms").unwrap();
    let m_siemens = parse_ucum_unit("mS").unwrap();
    let mega_s = parse_ucum_unit("Ms").unwrap();
    let gram_u = parse_ucum_unit("g").unwrap();
    let gauss_u = parse_ucum_unit("G").unwrap();
    let k_ohm = parse_ucum_unit("kOhm").unwrap();

    assert_eq!(ms.dimension(), Dimension::TIME);
    assert_eq!(ms.scale(), 1e-3);

    assert_eq!(m_siemens.dimension(), Dimension::ELECTRICAL_CONDUCTANCE);
    assert_eq!(m_siemens.scale(), 1e-3);

    assert_eq!(mega_s.dimension(), Dimension::TIME);
    assert_eq!(mega_s.scale(), 1e6);

    assert_eq!(gram_u.dimension(), Dimension::MASS);
    assert_eq!(gram_u.scale(), 1e-3);

    assert_eq!(gauss_u.dimension(), Dimension::MAGNETIC_FLUX_DENSITY);
    assert_eq!(gauss_u.scale(), 1e-4);

    assert_eq!(k_ohm.dimension(), Dimension::RESISTANCE);
    assert_eq!(k_ohm.scale(), 1e3);

    // Wrong case, non-UCUM symbols, or prefixes on non-metric atoms must fail.
    for invalid in [
        "kohm", "ohm", "µF", "kΩ", "m[in_i]", "k[psi]", "mmin", "kh", "kd", "ma", "mdeg", "mAo",
        "matm", "k%", "mCel", "k[degF]", "kg*m", "m^2", "",
    ] {
        assert!(
            parse_ucum_unit(invalid).is_err(),
            "expected strict UCUM parser to reject '{invalid}'"
        );
    }
}

#[test]
fn ucum_handles_annotations_and_rejects_unbalanced_braces() {
    let count_per_s = parse_ucum_unit("{count}/s").unwrap();
    assert_eq!(count_per_s.dimension(), Dimension::INVERSE_TIME);
    assert_eq!(count_per_s.scale(), 1.0);
    assert_eq!(count_per_s.canonical_code(), "1/s");

    let ohm_per_sq = parse_ucum_unit("Ohm/{square}").unwrap();
    assert_eq!(ohm_per_sq.dimension(), Dimension::RESISTANCE);
    assert_eq!(ohm_per_sq.kind(), Some(QuantityKind::Resistance));
    assert_eq!(ohm_per_sq.scale(), 1.0);
    assert_eq!(ohm_per_sq.canonical_code(), "Ohm");

    let cells_per_ml = parse_ucum_unit("{cells}/mL").unwrap();
    assert_eq!(
        cells_per_ml.dimension(),
        Dimension::VOLUMETRIC_NUMBER_DENSITY
    );
    assert_eq!(cells_per_ml.scale(), 1e6);
    assert_eq!(cells_per_ml.canonical_code(), "1/mL");

    let bare_annot = parse_ucum_unit("{count}").unwrap();
    assert_eq!(bare_annot.dimension(), Dimension::DIMENSIONLESS);
    assert_eq!(bare_annot.scale(), 1.0);
    assert_eq!(bare_annot.canonical_code(), "1");

    let hb_conc = parse_ucum_unit("g{Hb}/dL").unwrap();
    assert_eq!(hb_conc.dimension(), Dimension::MASS_DENSITY);
    assert_rel_close(hb_conc.scale(), 10.0, 1e-15, "g{Hb}/dL");

    let ten_pow = parse_ucum_unit("10*3{cells}/uL").unwrap();
    assert_eq!(ten_pow.dimension(), Dimension::VOLUMETRIC_NUMBER_DENSITY);
    assert_rel_close(ten_pow.scale(), 1e12, 1e-15, "10*3{cells}/uL");

    let sheet_r: Resistance = parse_ucum_quantity("50 Ohm/{square}").unwrap();
    assert_eq!(sheet_r, 50.0 * ohm);

    let rate: Frequency = parse_ucum_quantity("120 {count}/s").unwrap();
    assert_eq!(rate, 120.0 * hertz);

    let density: VolumetricNumberDensity = parse_ucum_quantity("5 {cells}/mL").unwrap();
    assert_eq!(density.into_si(), 5e6);

    for bad in [
        "{unclosed",
        "m}",
        "Ohm/{square",
        "{nested{a}}/s",
        "{}/s",
        "{}",
    ] {
        assert!(
            parse_ucum_unit(bad).is_err(),
            "expected unbalanced/empty annotation '{bad}' to be rejected"
        );
    }
}

#[test]
fn ucum_parses_compound_expressions_and_signed_exponents() {
    let energy = parse_ucum_unit("kg.m2/s2").unwrap();
    assert_eq!(energy.dimension(), Dimension::ENERGY);
    assert_eq!(energy.scale(), 1.0);

    let k_th = parse_ucum_unit("W/(m.K)").unwrap();
    assert_eq!(k_th.dimension(), Dimension::THERMAL_CONDUCTIVITY);
    assert_eq!(k_th.scale(), 1.0);

    let cp = parse_ucum_unit("J/(kg.K)").unwrap();
    assert_eq!(cp.dimension(), Dimension::SPECIFIC_HEAT_CAPACITY);
    assert_eq!(cp.scale(), 1.0);

    let accel_dot = parse_ucum_unit("m.s-2").unwrap();
    let accel_div = parse_ucum_unit("m/s2").unwrap();
    let accel_chain = parse_ucum_unit("m/s/s").unwrap();
    assert_eq!(accel_dot.dimension(), Dimension::ACCELERATION);
    assert_eq!(accel_div.dimension(), Dimension::ACCELERATION);
    assert_eq!(accel_chain.dimension(), Dimension::ACCELERATION);

    let inv_s = parse_ucum_unit("/s").unwrap();
    let one_over_s = parse_ucum_unit("1/s").unwrap();
    assert_eq!(inv_s.dimension(), Dimension::INVERSE_TIME);
    assert_eq!(one_over_s.dimension(), Dimension::INVERSE_TIME);

    let inv_cm3 = parse_ucum_unit("cm-3").unwrap();
    assert_eq!(inv_cm3.dimension(), Dimension::VOLUMETRIC_NUMBER_DENSITY);
    assert_eq!(inv_cm3.scale(), 1e6);

    let grouped = parse_ucum_unit("(m.s)-1").unwrap();
    assert_eq!(
        grouped.dimension(),
        Dimension::from_exponents([-1, 0, -1, 0, 0, 0, 0, 0])
    );
    assert_eq!(grouped.scale(), 1.0);

    let plus_exp = parse_ucum_unit("m+2").unwrap();
    assert_eq!(plus_exp.dimension(), Dimension::AREA);
    assert_eq!(plus_exp.scale(), 1.0);

    let parsed_cp: SpecificHeatCapacity = parse_ucum_quantity("4184 J/(kg.K)").unwrap();
    assert_eq!(parsed_cp, 4184.0 * joule_per_kilogram_kelvin);

    let parsed_k: ThermalConductivity = parse_ucum_quantity("15 W/(m.K)").unwrap();
    assert_eq!(parsed_k, 15.0 * watt_per_meter_kelvin);

    let parsed_a: Acceleration = parse_ucum_quantity("9.81 m.s-2").unwrap();
    assert_eq!(parsed_a, 9.81 * meter_per_second_squared);
}

#[test]
fn ucum_parses_imperial_customary_and_cgs_codes() {
    let inch_len: Length = parse_ucum_quantity("1 [in_i]").unwrap();
    assert_rel_close(inch_len.in_unit(meter), 0.0254, 1e-15, "[in_i]");

    let ft_len: Length = parse_ucum_quantity("10 [ft_i]").unwrap();
    assert_rel_close(ft_len.in_unit(meter), 3.048, 1e-15, "[ft_i]");

    let yd_len: Length = parse_ucum_quantity("1 [yd_i]").unwrap();
    assert_rel_close(yd_len.in_unit(meter), 0.9144, 1e-15, "[yd_i]");

    let mi_len: Length = parse_ucum_quantity("1 [mi_i]").unwrap();
    assert_rel_close(mi_len.in_unit(meter), 1609.344, 1e-15, "[mi_i]");

    let nmi_len: Length = parse_ucum_quantity("1 [nmi_i]").unwrap();
    assert_rel_close(nmi_len.in_unit(meter), 1852.0, 1e-15, "[nmi_i]");

    let kn_vel: Velocity = parse_ucum_quantity("1 [kn_i]").unwrap();
    assert_rel_close(
        kn_vel.in_unit(meter_per_second),
        1852.0 / 3600.0,
        1e-15,
        "[kn_i]",
    );

    let mil_len: Length = parse_ucum_quantity("10 [mil_i]").unwrap();
    assert_rel_close(mil_len.in_unit(meter), 254e-6, 1e-15, "[mil_i]");

    let lb_mass: Mass = parse_ucum_quantity("1 [lb_av]").unwrap();
    assert_rel_close(lb_mass.in_unit(kilogram), 0.453_592_37, 1e-15, "[lb_av]");

    let lbf: Force = parse_ucum_quantity("1 [lbf_av]").unwrap();
    assert_rel_close(lbf.in_unit(newton), 4.448_221_615_260_5, 1e-15, "[lbf_av]");

    let psi_p: Pressure = parse_ucum_quantity("1 [psi]").unwrap();
    assert_rel_close(psi_p.in_unit(pascal), 6_894.757_293_168_361, 1e-15, "[psi]");

    let btu_e: Energy = parse_ucum_quantity("1 [Btu_IT]").unwrap();
    assert_rel_close(btu_e.in_unit(joule), 1_055.055_852_62, 1e-15, "[Btu_IT]");

    let hp_p: Power = parse_ucum_quantity("1 [HP]").unwrap();
    assert_rel_close(hp_p.in_unit(watt), 745.699_871_582_270_2, 1e-15, "[HP]");

    let gal_us: Volume = parse_ucum_quantity("1 [gal_us]").unwrap();
    assert_rel_close(
        gal_us.in_unit(cubic_meter),
        0.003_785_411_784,
        1e-15,
        "[gal_us]",
    );

    let gal_br: Volume = parse_ucum_quantity("1 [gal_br]").unwrap();
    assert_rel_close(gal_br.in_unit(cubic_meter), 0.004_546_09, 1e-15, "[gal_br]");

    let std_g: Acceleration = parse_ucum_quantity("1 [g]").unwrap();
    assert_rel_close(
        std_g.in_unit(meter_per_second_squared),
        9.806_65,
        1e-15,
        "[g]",
    );

    let light_c: Velocity = parse_ucum_quantity("1 [c]").unwrap();
    assert_eq!(light_c.in_unit(meter_per_second), 299_792_458.0);

    // Ratios & non-SI time/angle/pressure
    assert_eq!(parse_ucum_quantity::<Ratio>("50 %").unwrap().into_si(), 0.5);
    assert_eq!(
        parse_ucum_quantity::<Ratio>("5 [ppth]").unwrap().into_si(),
        5e-3
    );
    assert_eq!(
        parse_ucum_quantity::<Ratio>("25 [ppm]").unwrap().into_si(),
        25e-6
    );
    assert_eq!(
        parse_ucum_quantity::<Ratio>("10 [ppb]").unwrap().into_si(),
        10e-9
    );
    assert_eq!(
        parse_ucum_quantity::<Ratio>("4 [pptr]").unwrap().into_si(),
        4e-12
    );
    assert_eq!(
        parse_ucum_quantity::<Time>("2 min").unwrap(),
        120.0 * second
    );
    assert_eq!(parse_ucum_quantity::<Time>("1 h").unwrap(), 3600.0 * second);
    assert_eq!(
        parse_ucum_quantity::<Time>("1 d").unwrap(),
        86400.0 * second
    );
    assert_eq!(
        parse_ucum_quantity::<Time>("1 a").unwrap(),
        31_557_600.0 * second
    );
    assert_rel_close(
        parse_ucum_quantity::<Angle>("180 deg")
            .unwrap()
            .in_unit(radian),
        core::f64::consts::PI,
        1e-15,
        "180 deg",
    );
    assert_eq!(
        parse_ucum_quantity::<Pressure>("1 atm").unwrap(),
        101_325.0 * pascal
    );

    // CGS units (including prefixed cP, cSt, mG)
    assert_eq!(
        parse_ucum_quantity::<Force>("100 dyn").unwrap(),
        1e-3 * newton
    );
    assert_eq!(
        parse_ucum_quantity::<Energy>("10 erg").unwrap(),
        1e-6 * joule
    );
    assert_eq!(
        parse_ucum_quantity::<DynamicViscosity>("1 cP")
            .unwrap()
            .in_unit(pascal_second),
        1e-3
    );
    assert_eq!(
        parse_ucum_quantity::<KinematicViscosity>("1 cSt")
            .unwrap()
            .in_unit(square_meter_per_second_kinematic),
        1e-6
    );
    assert_eq!(
        parse_ucum_quantity::<MagneticFluxDensity>("1000 G").unwrap(),
        0.1 * tesla
    );
    assert_eq!(
        parse_ucum_quantity::<MagneticFlux>("100 Mx").unwrap(),
        1e-6 * weber
    );
    assert_rel_close(
        parse_ucum_quantity::<MagneticFieldStrength>("1 Oe")
            .unwrap()
            .in_unit(ampere_per_meter),
        1000.0 / (4.0 * core::f64::consts::PI),
        1e-15,
        "1 Oe",
    );
}

#[test]
fn ucum_temperatures_and_offset_rejection() {
    let cel_unit = parse_ucum_unit("Cel").unwrap();
    let fah_unit = parse_ucum_unit("[degF]").unwrap();
    let k_unit = parse_ucum_unit("K").unwrap();

    assert!(cel_unit.is_temperature_point());
    assert_eq!(cel_unit.offset(), Some(273.15));
    assert_eq!(cel_unit.to_si(25.0), 298.15);
    assert_eq!(cel_unit.from_si(298.15), 25.0);

    assert!(fah_unit.is_temperature_point());
    assert_rel_close(fah_unit.to_si(32.0), 273.15, 1e-15, "32 [degF]");
    assert_rel_close(fah_unit.to_si(212.0), 373.15, 1e-15, "212 [degF]");
    assert_rel_close(fah_unit.from_si(273.15), 32.0, 1e-14, "from_si 273.15");

    assert!(k_unit.is_temperature_point());

    let t_c: Temperature = parse_ucum_temperature("25 Cel").unwrap();
    let t_f: Temperature = parse_ucum_temperature("77 [degF]").unwrap();
    let t_k: Temperature = parse_ucum_temperature("298.15 K").unwrap();
    let t_annotated: Temperature = parse_ucum_temperature("25 Cel{ambient}").unwrap();

    assert_rel_close(t_c.as_kelvin(), 298.15, 1e-15, "25 Cel");
    assert_rel_close(t_f.as_kelvin(), 298.15, 1e-14, "77 [degF]");
    assert_eq!(t_k.as_kelvin(), 298.15);
    assert_eq!(t_annotated, t_c);

    // Offset temperatures cannot be compounded or parsed as linear TemperatureDifference.
    assert!(parse_ucum_unit("Cel/s").is_err());
    assert!(parse_ucum_unit("m.Cel").is_err());
    assert!(parse_ucum_unit("Cel2").is_err());
    assert!(parse_ucum_unit("[degF]/s").is_err());
    assert!(parse_ucum_quantity::<TemperatureDifference>("25 Cel").is_err());
    assert!(parse_ucum_quantity::<TemperatureDifference>("77 [degF]").is_err());

    // Kelvin works as a linear temperature difference.
    let dt: TemperatureDifference = parse_ucum_quantity("10 K").unwrap();
    assert_eq!(dt, 10.0 * delta_kelvin);

    // Temperature formatting round-trips in both Celsius and Kelvin.
    let cel_str = format_ucum_temperature(celsius.at(37.0), true).unwrap();
    let k_str = format_ucum_temperature(kelvin.at(300.0), false).unwrap();

    assert_eq!(cel_str, "37 Cel");
    assert_eq!(k_str, "300 K");
    assert_eq!(
        parse_ucum_temperature::<f64>(&cel_str).unwrap(),
        celsius.at(37.0)
    );
    assert_eq!(
        parse_ucum_temperature::<f64>(&k_str).unwrap(),
        kelvin.at(300.0)
    );
    assert!(format_ucum_temperature(kelvin.at(f64::NAN), true).is_err());
}

#[test]
fn ucum_preserves_nominal_kinds_and_round_trips_quantities_and_dyn() {
    // Gy vs Sv and Hz vs Bq must stay distinct.
    assert_eq!(
        parse_ucum_quantity::<AbsorbedDose>("2 Gy").unwrap(),
        2.0 * gray
    );
    assert!(matches!(
        parse_ucum_quantity::<EquivalentDose>("2 Gy"),
        Err(ParseQuantityError::KindMismatch { .. })
    ));

    assert_eq!(
        parse_ucum_quantity::<EquivalentDose>("2 Sv").unwrap(),
        2.0 * sievert
    );
    assert!(matches!(
        parse_ucum_quantity::<AbsorbedDose>("2 Sv"),
        Err(ParseQuantityError::KindMismatch { .. })
    ));

    assert_eq!(
        parse_ucum_quantity::<Frequency>("100 Hz").unwrap(),
        100.0 * hertz
    );
    assert!(matches!(
        parse_ucum_quantity::<Activity>("100 Hz"),
        Err(ParseQuantityError::KindMismatch { .. })
    ));

    assert_eq!(
        parse_ucum_quantity::<Activity>("100 Bq").unwrap(),
        100.0 * becquerel
    );
    assert!(matches!(
        parse_ucum_quantity::<Frequency>("100 Bq"),
        Err(ParseQuantityError::KindMismatch { .. })
    ));

    // Dimension mismatch check
    assert!(matches!(
        parse_ucum_quantity::<Length>("5 s"),
        Err(ParseQuantityError::DimensionMismatch { .. })
    ));

    // UCUM code & unit formatting checks
    assert_eq!(ucum_code_for_kind(QuantityKind::Resistance), "Ohm");
    assert_eq!(ucum_code_for_kind(QuantityKind::Acceleration), "m/s2");
    assert_eq!(
        ucum_code_for_kind(QuantityKind::SpecificHeatCapacity),
        "J/(kg.K)"
    );
    assert_eq!(
        ucum_code_for_kind(QuantityKind::ThermalConductivity),
        "W/(m.K)"
    );
    assert_eq!(format_ucum_unit(Dimension::ENERGY, None), "kg.m2/s2");
    assert_eq!(format_ucum_unit(Dimension::ACCELERATION, None), "m/s2");
    assert_eq!(format_ucum_unit(Dimension::DIMENSIONLESS, None), "1");

    // Typed quantity round-trips
    let cap = 1.23e-6 * farad;
    let cap_ucum = format_ucum_quantity(cap).unwrap();
    assert_eq!(cap_ucum, "1.23 uF");
    assert_eq!(parse_ucum_quantity::<Capacitance>(&cap_ucum).unwrap(), cap);

    let res = 2200.0 * ohm;
    let res_ucum = format_ucum_quantity(res).unwrap();
    assert_eq!(res_ucum, "2.2 kOhm");
    assert_eq!(parse_ucum_quantity::<Resistance>(&res_ucum).unwrap(), res);

    let freq = 15.5e6 * hertz;
    let freq_ucum = format_ucum_quantity(freq).unwrap();
    assert_eq!(freq_ucum, "15.5 MHz");
    assert_eq!(parse_ucum_quantity::<Frequency>(&freq_ucum).unwrap(), freq);

    let dt = 0.005 * second;
    let dt_ucum = format_ucum_quantity(dt).unwrap();
    assert_eq!(dt_ucum, "5 ms");
    assert_eq!(parse_ucum_quantity::<Time>(&dt_ucum).unwrap(), dt);

    let g = 9.81 * meter_per_second_squared;
    let g_ucum = format_ucum_quantity(g).unwrap();
    assert_eq!(g_ucum, "9.81 m/s2");
    assert_eq!(parse_ucum_quantity::<Acceleration>(&g_ucum).unwrap(), g);

    // Non-finite formatting fails cleanly.
    assert!(format_ucum_quantity(f64::NAN * farad).is_err());

    // DynQuantity UCUM round-trips
    let dyn_cases = [
        DynQuantity::from_quantity(cap),
        DynQuantity::from_quantity(res),
        DynQuantity::from_quantity(5.0 * gray),
        DynQuantity::from_quantity(5.0 * sievert),
        DynQuantity::from_quantity(10.0 * becquerel),
        DynQuantity::from_temperature(kelvin.at(300.0)),
        DynQuantity::from_si(9.81, Dimension::ACCELERATION),
    ];

    for qty in dyn_cases {
        let formatted = format_ucum_dyn(&qty).unwrap();
        let reparsed = parse_ucum_dyn(&formatted).unwrap();

        assert_eq!(reparsed, qty, "round-trip failed for '{formatted}'");
    }

    let dyn_cel = parse_ucum_dyn("25 Cel").unwrap();
    assert_eq!(
        dyn_cel.try_as_temperature::<f64>().unwrap(),
        celsius.at(25.0)
    );
}

#[test]
fn engineering_auto_prefix_formatting_covers_full_range_and_edge_cases() {
    assert_eq!(format_engineering(1.23e-6, "F"), "1.23 µF");
    assert_eq!(format_engineering_with(1.23e-6, "F", None, true), "1.23 uF");
    assert_eq!(format_engineering(2200.0, "Ω"), "2.2 kΩ");
    assert_eq!(
        format_engineering_with(2200.0, "Ω", Some(2), false),
        "2.20 kΩ"
    );
    assert_eq!(format_engineering_with(2200.0, "Ω", None, true), "2.2 kohm");
    assert_eq!(format_engineering(4.7e-12, "F"), "4.7 pF");

    assert_eq!(format_engineering(0.0, "F"), "0 F");
    assert_eq!(format_engineering(-0.0, "F"), "0 F");
    assert_eq!(format_engineering(-2200.0, "Ω"), "-2.2 kΩ");
    assert_eq!(format_engineering(f64::NAN, "F"), "—");
    assert_eq!(format_engineering(f64::INFINITY, "F"), "—");
    assert_eq!(format_engineering(f64::NEG_INFINITY, "F"), "—");

    // Full quecto..quetta 24-prefix engineering range
    assert_eq!(format_engineering(3.5e30, "W"), "3.5 QW");
    assert_eq!(format_engineering(2.5e27, "W"), "2.5 RW");
    assert_eq!(format_engineering(1.5e24, "W"), "1.5 YW");
    assert_eq!(format_engineering(4.2e21, "W"), "4.2 ZW");
    assert_eq!(format_engineering(6.0e18, "Hz"), "6 EHz");
    assert_eq!(format_engineering(1.25e15, "Hz"), "1.25 PHz");
    assert_eq!(format_engineering(1.5e-21, "J"), "1.5 zJ");
    assert_eq!(format_engineering(2.5e-24, "C"), "2.5 yC");
    assert_eq!(format_engineering(3.5e-27, "g"), "3.5 rg");
    assert_eq!(format_engineering(4.5e-30, "s"), "4.5 qs");
}

#[test]
fn unicode_and_latex_unit_pretty_printing() {
    // Unicode typography
    assert_eq!(format_unit_unicode("m/s^2"), "m/s²");
    assert_eq!(format_unit_unicode("m*s^-2"), "m·s⁻²");
    assert_eq!(format_unit_unicode("uF"), "µF");
    assert_eq!(format_unit_unicode("kohm"), "kΩ");
    assert_eq!(format_unit_unicode("kOhm"), "kΩ");
    assert_eq!(format_unit_unicode("uOhm"), "µΩ");
    assert_eq!(format_unit_unicode("degC"), "°C");
    assert_eq!(format_unit_unicode("cm^-3"), "cm⁻³");
    assert_eq!(format_unit_unicode("W/(m*K)"), "W/(m·K)");
    assert_eq!(format_unit_unicode("W/(m.K)"), "W/(m·K)");
    assert_eq!(format_unit_unicode("kg.m2/s2"), "kg·m²/s²");
    assert_eq!(format_unit_unicode("V/rtHz"), "V/√Hz");

    // LaTeX typography
    assert_eq!(format_unit_latex("uF"), r"\mu\mathrm{F}");
    assert_eq!(format_unit_latex("µF"), r"\mu\mathrm{F}");
    assert_eq!(format_unit_latex("kΩ"), r"\mathrm{k}\Omega");
    assert_eq!(format_unit_latex("kOhm"), r"\mathrm{k}\Omega");
    assert_eq!(format_unit_latex("uOhm"), r"\mu\Omega");
    assert_eq!(format_unit_latex("m/s^2"), r"\mathrm{m}/\mathrm{s}^{2}");
    assert_eq!(
        format_unit_latex("W/(m*K)"),
        r"\mathrm{W}/(\mathrm{m}\cdot\mathrm{K})"
    );
    assert_eq!(format_unit_latex("cm^-3"), r"\mathrm{cm}^{-3}");
    assert_eq!(format_unit_latex("°C"), r"^{\circ}\mathrm{C}");
    assert_eq!(format_unit_latex("degC"), r"^{\circ}\mathrm{C}");
    assert_eq!(
        format_unit_latex("V/rtHz"),
        r"\mathrm{V}/\sqrt{\mathrm{Hz}}"
    );
}

#[test]
fn display_unicode_and_display_latex_wrappers_support_precision_and_compounds() {
    let cap = 1.23e-6 * farad;
    let res = 2200.0 * ohm;
    let g = 9.81 * meter_per_second_squared;
    let k_th = 15.0 * watt_per_meter_kelvin;
    let area = 0.001 * square_meter;

    assert_eq!(format!("{:.2}", display_unicode(cap)), "1.23 µF");
    assert_eq!(format!("{:.2}", display_latex(cap)), r"1.23\,\mu\mathrm{F}");

    assert_eq!(format!("{}", display_unicode(res)), "2.2 kΩ");
    assert_eq!(format!("{:.2}", display_unicode(res)), "2.20 kΩ");
    assert_eq!(format!("{}", display_latex(res)), r"2.2\,\mathrm{k}\Omega");
    assert_eq!(
        format!("{:.2}", display_latex(res)),
        r"2.20\,\mathrm{k}\Omega"
    );

    assert_eq!(format!("{:.2}", display_unicode(g)), "9.81 m/s²");
    assert_eq!(
        format!("{:.2}", display_latex(g)),
        r"9.81\,\mathrm{m}/\mathrm{s}^{2}"
    );

    assert_eq!(format!("{}", display_unicode(k_th)), "15 W/(m·K)");
    assert_eq!(
        format!("{:.1}", display_latex(k_th)),
        r"15.0\,\mathrm{W}/(\mathrm{m}\cdot\mathrm{K})"
    );

    assert_eq!(format!("{:+.2}", display_unicode(cap)), "+1.23 µF");
    assert_eq!(
        format!("{:+.2}", display_latex(cap)),
        r"+1.23\,\mu\mathrm{F}"
    );

    // Non-prefixable compound unit below 1 uses scientific notation cleanly.
    assert_eq!(format!("{:.2}", display_unicode(area)), "1.00e-3 m²");
    assert_eq!(
        format!("{:.2}", display_latex(area)),
        r"1.00\times 10^{-3}\,\mathrm{m}^{2}"
    );

    // Direct wrapper construction + zero & non-finite handling.
    assert_eq!(DisplayUnicode::new(0.0, "F").to_string(), "0 F");
    assert_eq!(DisplayLatex::new(0.0, "F").to_string(), r"0\,\mathrm{F}");
    assert_eq!(DisplayUnicode::new(f64::NAN, "F").to_string(), "—");
    assert_eq!(DisplayLatex::new(f64::NAN, "F").to_string(), r"\text{—}");
}
