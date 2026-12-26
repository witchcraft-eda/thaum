//! Integration tests for codata si audit.

use thaum::{ConstantKind, ConstantMetadata, Coordinate, LocalValue, UncertainValue};

const SI_2019_SOURCE: &str = "https://www.bipm.org/en/measurement-units";
const SI_2019_EDITION: &str = "SI 2019";

const CODATA_2022_SOURCE: &str = "https://physics.nist.gov/cuu/Constants/Table/allascii.txt";
const CODATA_2022_EDITION: &str = "CODATA 2022";

const CONVENTIONAL_SOURCE: &str = "https://physics.nist.gov/cuu/Constants/Table/allascii.txt";
const CONVENTIONAL_EDITION: &str = "Conventional values (CODATA 2022 listing)";

const WGS84_SOURCE: &str = "https://earth-info.nga.mil/index.php?action=wgs84&dir=wgs84";
const WGS84_EDITION: &str = "WGS 84 (NGA.STND.0036_1.0.0, 2014)";

const IAU_2015_SOURCE: &str = "https://www.iau.org/common/Uploaded%20files/IAUGA2015-Resolution-B3-recommended-nominal-conversion.pdf";
const IAU_2015_EDITION: &str = "IAU 2015 Resolution B3";

fn assert_metadata_f64<Q, WrongQ, OtherPrecisionQ>(
    info: ConstantMetadata,
    expected_kind: ConstantKind,
    expected_uncertainty_si: f64,
    expected_source: &str,
    expected_edition: &str,
) where
    Q: UncertainValue + LocalValue<Scalar = f64> + 'static,
    WrongQ: UncertainValue + 'static,
    OtherPrecisionQ: UncertainValue + 'static,
{
    assert_eq!(info.kind, expected_kind);
    assert_eq!(
        info.standard_uncertainty_si.to_bits(),
        expected_uncertainty_si.to_bits(),
    );
    assert_eq!(info.source, expected_source);
    assert_eq!(info.edition, expected_edition);

    assert!(info.describes::<Q>());
    assert!(!info.describes::<WrongQ>());
    assert!(!info.describes::<OtherPrecisionQ>());

    let uncertainty = info
        .standard_uncertainty::<Q>()
        .expect("metadata should produce standard uncertainty for matching quantity type");
    assert_eq!(
        uncertainty.into_si().to_bits(),
        expected_uncertainty_si.to_bits(),
    );
    assert!(info.standard_uncertainty::<WrongQ>().is_none());
    assert!(info.standard_uncertainty::<OtherPrecisionQ>().is_none());
}

fn assert_metadata_f32<Q, WrongQ, OtherPrecisionQ>(
    info: ConstantMetadata,
    expected_kind: ConstantKind,
    expected_uncertainty_si: f64,
    expected_source: &str,
    expected_edition: &str,
) where
    Q: UncertainValue + LocalValue<Scalar = f32> + 'static,
    WrongQ: UncertainValue + 'static,
    OtherPrecisionQ: UncertainValue + 'static,
{
    assert_eq!(info.kind, expected_kind);
    assert_eq!(
        info.standard_uncertainty_si.to_bits(),
        expected_uncertainty_si.to_bits(),
    );
    assert_eq!(info.source, expected_source);
    assert_eq!(info.edition, expected_edition);

    assert!(info.describes::<Q>());
    assert!(!info.describes::<WrongQ>());
    assert!(!info.describes::<OtherPrecisionQ>());

    let uncertainty = info
        .standard_uncertainty::<Q>()
        .expect("metadata should produce standard uncertainty for matching quantity type");
    assert_eq!(
        uncertainty.into_si().to_bits(),
        (expected_uncertainty_si as f32).to_bits(),
    );
    assert!(info.standard_uncertainty::<WrongQ>().is_none());
    assert!(info.standard_uncertainty::<OtherPrecisionQ>().is_none());
}

fn assert_rel_close(label: &str, actual: f64, expected: f64, max_rel_err: f64) {
    let rel_err = (actual - expected).abs() / expected.abs();

    assert!(
        rel_err <= max_rel_err,
        "{label}: relative error {rel_err:.3e} exceeded tolerance {max_rel_err:.3e} (actual={actual:.17e}, expected={expected:.17e})",
    );
}

macro_rules! check_literal_constant {
    (
        $col:ident,
        $name:ident,
        $qty:ident,
        $expected:expr,
        $kind:ident,
        $unc:expr,
        $src:expr,
        $ed:expr
    ) => {{
        let expected_f64: f64 = $expected;
        let expected_f32: f32 = expected_f64 as f32;

        assert_eq!(
            thaum::f64::constants::$col::$name.to_bits(),
            expected_f64.to_bits(),
            "f64 {}::{} must be bit-exact",
            stringify!($col),
            stringify!($name),
        );
        assert_eq!(
            thaum::f32::constants::$col::$name.to_bits(),
            expected_f32.to_bits(),
            "f32 {}::{} must be cast-exact",
            stringify!($col),
            stringify!($name),
        );

        assert_metadata_f64::<thaum::f64::$qty, thaum::f64::Time, thaum::f32::$qty>(
            thaum::f64::constants::$col::info::$name,
            ConstantKind::$kind,
            $unc,
            $src,
            $ed,
        );
        assert_metadata_f32::<thaum::f32::$qty, thaum::f32::Time, thaum::f64::$qty>(
            thaum::f32::constants::$col::info::$name,
            ConstantKind::$kind,
            $unc,
            $src,
            $ed,
        );
    }};
}

macro_rules! check_derived_constant {
    ($col:ident, $name:ident, $qty:ident, $exact_bits:expr, $max_ulp:expr, $src:expr, $ed:expr) => {{
        let exact_bits: u64 = $exact_bits;
        let actual_bits = thaum::f64::constants::$col::$name.to_bits();
        let ulp_diff = actual_bits.abs_diff(exact_bits);

        assert!(
            ulp_diff <= $max_ulp,
            "f64 {}::{} differed by {ulp_diff} ULPs (max {}); actual=0x{actual_bits:016x}, exact=0x{exact_bits:016x}",
            stringify!($col),
            stringify!($name),
            $max_ulp,
        );

        let expected_f32 = f64::from_bits(exact_bits) as f32;

        assert_eq!(
            thaum::f32::constants::$col::$name.to_bits(),
            expected_f32.to_bits(),
            "f32 {}::{} must match cast of exact value",
            stringify!($col),
            stringify!($name),
        );

        assert_metadata_f64::<thaum::f64::$qty, thaum::f64::Time, thaum::f32::$qty>(
            thaum::f64::constants::$col::info::$name,
            ConstantKind::DerivedExact,
            0.0,
            $src,
            $ed,
        );
        assert_metadata_f32::<thaum::f32::$qty, thaum::f32::Time, thaum::f64::$qty>(
            thaum::f32::constants::$col::info::$name,
            ConstantKind::DerivedExact,
            0.0,
            $src,
            $ed,
        );
    }};
}

#[test]
fn si2019_defining_constants_are_bit_exact_with_provenance() {
    check_literal_constant!(
        si2019,
        cesium_frequency,
        InverseTime,
        9_192_631_770.0_f64,
        ExactDefinition,
        0.0,
        SI_2019_SOURCE,
        SI_2019_EDITION
    );
    check_literal_constant!(
        si2019,
        speed_of_light,
        Velocity,
        299_792_458.0_f64,
        ExactDefinition,
        0.0,
        SI_2019_SOURCE,
        SI_2019_EDITION
    );
    check_literal_constant!(
        si2019,
        planck_constant,
        Action,
        6.626_070_15e-34_f64,
        ExactDefinition,
        0.0,
        SI_2019_SOURCE,
        SI_2019_EDITION
    );
    check_literal_constant!(
        si2019,
        elementary_charge,
        Charge,
        1.602_176_634e-19_f64,
        ExactDefinition,
        0.0,
        SI_2019_SOURCE,
        SI_2019_EDITION
    );
    check_literal_constant!(
        si2019,
        boltzmann_constant,
        HeatCapacity,
        1.380_649e-23_f64,
        ExactDefinition,
        0.0,
        SI_2019_SOURCE,
        SI_2019_EDITION
    );
    check_literal_constant!(
        si2019,
        avogadro_constant,
        InverseAmountOfSubstance,
        6.022_140_76e23_f64,
        ExactDefinition,
        0.0,
        SI_2019_SOURCE,
        SI_2019_EDITION
    );
    check_literal_constant!(
        si2019,
        luminous_efficacy_540_thz,
        LuminousEfficacy,
        683.0_f64,
        ExactDefinition,
        0.0,
        SI_2019_SOURCE,
        SI_2019_EDITION
    );
}

#[test]
fn codata2022_measured_constants_match_nist_values_and_uncertainties() {
    check_literal_constant!(
        codata2022,
        gravitational_constant,
        GravitationalConstant,
        6.674_30e-11_f64,
        Measured,
        1.5e-15,
        CODATA_2022_SOURCE,
        CODATA_2022_EDITION
    );
    check_literal_constant!(
        codata2022,
        electron_mass,
        Mass,
        9.109_383_713_9e-31_f64,
        Measured,
        2.8e-40,
        CODATA_2022_SOURCE,
        CODATA_2022_EDITION
    );
    check_literal_constant!(
        codata2022,
        proton_mass,
        Mass,
        1.672_621_925_95e-27_f64,
        Measured,
        5.2e-37,
        CODATA_2022_SOURCE,
        CODATA_2022_EDITION
    );
    check_literal_constant!(
        codata2022,
        neutron_mass,
        Mass,
        1.674_927_500_56e-27_f64,
        Measured,
        8.5e-37,
        CODATA_2022_SOURCE,
        CODATA_2022_EDITION
    );
    check_literal_constant!(
        codata2022,
        atomic_mass_constant,
        Mass,
        1.660_539_068_92e-27_f64,
        Measured,
        5.2e-37,
        CODATA_2022_SOURCE,
        CODATA_2022_EDITION
    );
    check_literal_constant!(
        codata2022,
        bohr_radius,
        Length,
        5.291_772_105_44e-11_f64,
        Measured,
        8.2e-21,
        CODATA_2022_SOURCE,
        CODATA_2022_EDITION
    );
    check_literal_constant!(
        codata2022,
        rydberg_constant,
        WaveNumber,
        10_973_731.568_157_f64,
        Measured,
        1.2e-5,
        CODATA_2022_SOURCE,
        CODATA_2022_EDITION
    );
    check_literal_constant!(
        codata2022,
        hartree_energy,
        Energy,
        4.359_744_722_206_0e-18_f64,
        Measured,
        4.8e-30,
        CODATA_2022_SOURCE,
        CODATA_2022_EDITION
    );
    check_literal_constant!(
        codata2022,
        vacuum_impedance,
        Resistance,
        376.730_313_412_f64,
        Measured,
        5.9e-8,
        CODATA_2022_SOURCE,
        CODATA_2022_EDITION
    );
    check_literal_constant!(
        codata2022,
        bohr_magneton,
        MagneticMoment,
        9.274_010_065_7e-24_f64,
        Measured,
        2.9e-33,
        CODATA_2022_SOURCE,
        CODATA_2022_EDITION
    );
    check_literal_constant!(
        codata2022,
        nuclear_magneton,
        MagneticMoment,
        5.050_783_739_3e-27_f64,
        Measured,
        1.6e-36,
        CODATA_2022_SOURCE,
        CODATA_2022_EDITION
    );
    check_literal_constant!(
        codata2022,
        fine_structure_constant,
        Ratio,
        7.297_352_564_3e-3_f64,
        Measured,
        1.1e-12,
        CODATA_2022_SOURCE,
        CODATA_2022_EDITION
    );
    check_literal_constant!(
        codata2022,
        vacuum_permittivity,
        Permittivity,
        8.854_187_818_8e-12_f64,
        Measured,
        1.4e-21,
        CODATA_2022_SOURCE,
        CODATA_2022_EDITION
    );
    check_literal_constant!(
        codata2022,
        vacuum_permeability,
        Permeability,
        1.256_637_061_27e-6_f64,
        Measured,
        2.0e-16,
        CODATA_2022_SOURCE,
        CODATA_2022_EDITION
    );
}

#[test]
fn codata2022_derived_exact_constants_match_high_precision_references() {
    // Reference IEEE-754 bit patterns come from 80-digit exact Decimal evaluation of SI 2019.
    check_derived_constant!(
        codata2022,
        reduced_planck_constant,
        Action,
        0x38e1_85a7_057c_690d_u64,
        1,
        CODATA_2022_SOURCE,
        CODATA_2022_EDITION
    );
    check_derived_constant!(
        codata2022,
        molar_gas_constant,
        MolarHeatCapacity,
        0x4020_a101_3e89_90be_u64,
        1,
        CODATA_2022_SOURCE,
        CODATA_2022_EDITION
    );
    check_derived_constant!(
        codata2022,
        faraday_constant,
        ChargePerAmount,
        0x40f7_8e55_5060_882c_u64,
        1,
        CODATA_2022_SOURCE,
        CODATA_2022_EDITION
    );
    check_derived_constant!(
        codata2022,
        conductance_quantum,
        ElectricalConductance,
        0x3f14_4fa8_0600_9dab_u64,
        1,
        CODATA_2022_SOURCE,
        CODATA_2022_EDITION
    );
    check_derived_constant!(
        codata2022,
        magnetic_flux_quantum,
        MagneticFlux,
        0x3ce2_a019_a842_84cd_u64,
        1,
        CODATA_2022_SOURCE,
        CODATA_2022_EDITION
    );
    // 12-operation f64 chain for 2*pi^5*k^4/(15*h^3*c^2) rounds 2 ULPs above exact f64.
    check_derived_constant!(
        codata2022,
        stefan_boltzmann_constant,
        ThermalRadiationCoefficient,
        0x3e6e_714d_a26d_017a_u64,
        2,
        CODATA_2022_SOURCE,
        CODATA_2022_EDITION
    );
    check_derived_constant!(
        codata2022,
        wien_wavelength_displacement,
        WavelengthTemperature,
        0x3f67_bd11_78eb_d13c_u64,
        1,
        CODATA_2022_SOURCE,
        CODATA_2022_EDITION
    );
    check_derived_constant!(
        codata2022,
        wien_frequency_displacement,
        FrequencyPerTemperature,
        0x422b_6039_c2d0_efbe_u64,
        1,
        CODATA_2022_SOURCE,
        CODATA_2022_EDITION
    );
}

#[test]
fn conventional_constants_match_exact_reference_values() {
    check_literal_constant!(
        conventional,
        standard_gravity,
        Acceleration,
        9.806_65_f64,
        Conventional,
        0.0,
        CONVENTIONAL_SOURCE,
        CONVENTIONAL_EDITION
    );
    check_literal_constant!(
        conventional,
        standard_atmosphere,
        Pressure,
        101_325.0_f64,
        Conventional,
        0.0,
        CONVENTIONAL_SOURCE,
        CONVENTIONAL_EDITION
    );
}

#[test]
fn wgs84_defining_and_derived_constants_match_nga_standard() {
    check_literal_constant!(
        wgs84,
        equatorial_radius,
        Length,
        6_378_137.0_f64,
        ExactDefinition,
        0.0,
        WGS84_SOURCE,
        WGS84_EDITION
    );
    check_literal_constant!(
        wgs84,
        inverse_flattening,
        Ratio,
        298.257_223_563_f64,
        ExactDefinition,
        0.0,
        WGS84_SOURCE,
        WGS84_EDITION
    );
    check_derived_constant!(
        wgs84,
        flattening,
        Ratio,
        0x3f6b_775a_84f3_e129_u64,
        1,
        WGS84_SOURCE,
        WGS84_EDITION
    );
    check_derived_constant!(
        wgs84,
        polar_radius,
        Length,
        0x4158_3fc4_141c_97d0_u64,
        1,
        WGS84_SOURCE,
        WGS84_EDITION
    );
    check_literal_constant!(
        wgs84,
        angular_velocity,
        AngularVelocity,
        7.292_115e-5_f64,
        ExactDefinition,
        0.0,
        WGS84_SOURCE,
        WGS84_EDITION
    );
    check_literal_constant!(
        wgs84,
        gravitational_parameter,
        GravitationalParameter,
        3.986_004_418e14_f64,
        ExactDefinition,
        0.0,
        WGS84_SOURCE,
        WGS84_EDITION
    );
}

#[test]
fn iau2015_nominal_constants_match_resolution_b3() {
    check_literal_constant!(
        iau2015,
        solar_radius,
        Length,
        6.957e8_f64,
        Nominal,
        0.0,
        IAU_2015_SOURCE,
        IAU_2015_EDITION
    );
    check_literal_constant!(
        iau2015,
        solar_irradiance,
        Irradiance,
        1361.0_f64,
        Nominal,
        0.0,
        IAU_2015_SOURCE,
        IAU_2015_EDITION
    );
    check_literal_constant!(
        iau2015,
        solar_luminosity,
        Power,
        3.828e26_f64,
        Nominal,
        0.0,
        IAU_2015_SOURCE,
        IAU_2015_EDITION
    );
    check_literal_constant!(
        iau2015,
        solar_effective_temperature,
        Temperature,
        5772.0_f64,
        Nominal,
        0.0,
        IAU_2015_SOURCE,
        IAU_2015_EDITION
    );
    check_literal_constant!(
        iau2015,
        solar_gravitational_parameter,
        GravitationalParameter,
        1.327_124_4e20_f64,
        Nominal,
        0.0,
        IAU_2015_SOURCE,
        IAU_2015_EDITION
    );
    check_literal_constant!(
        iau2015,
        earth_equatorial_radius,
        Length,
        6.3781e6_f64,
        Nominal,
        0.0,
        IAU_2015_SOURCE,
        IAU_2015_EDITION
    );
    check_literal_constant!(
        iau2015,
        earth_polar_radius,
        Length,
        6.3568e6_f64,
        Nominal,
        0.0,
        IAU_2015_SOURCE,
        IAU_2015_EDITION
    );
    check_literal_constant!(
        iau2015,
        earth_gravitational_parameter,
        GravitationalParameter,
        3.986_004e14_f64,
        Nominal,
        0.0,
        IAU_2015_SOURCE,
        IAU_2015_EDITION
    );
    check_literal_constant!(
        iau2015,
        jupiter_equatorial_radius,
        Length,
        7.1492e7_f64,
        Nominal,
        0.0,
        IAU_2015_SOURCE,
        IAU_2015_EDITION
    );
    check_literal_constant!(
        iau2015,
        jupiter_polar_radius,
        Length,
        6.6854e7_f64,
        Nominal,
        0.0,
        IAU_2015_SOURCE,
        IAU_2015_EDITION
    );
    check_literal_constant!(
        iau2015,
        jupiter_gravitational_parameter,
        GravitationalParameter,
        1.266_865_3e17_f64,
        Nominal,
        0.0,
        IAU_2015_SOURCE,
        IAU_2015_EDITION
    );

    let temp_unc: Option<thaum::f64::TemperatureDifference> =
        thaum::f64::constants::iau2015::info::solar_effective_temperature
            .standard_uncertainty::<thaum::f64::Temperature>();
    assert_eq!(temp_unc, Some(thaum::f64::TemperatureDifference::ZERO));
}

#[test]
fn typed_electromagnetic_vacuum_identities_hold_within_codata_uncertainty() {
    use thaum::f64::constants::{codata2022 as codata, si2019 as si};
    use thaum::f64::*;

    let unit_len: Length = 1.0 * meter;

    let cap: Capacitance = codata::vacuum_permittivity * unit_len;
    let ind: Inductance = codata::vacuum_permeability * unit_len;
    let lc_sq: TimeSquared = ind * cap;
    let lc_time: Time = lc_sq.sqrt();
    let c_from_em: Velocity = unit_len / lc_time;

    let light_time: Time = unit_len / si::speed_of_light;
    let z0_from_eps: Resistance = light_time / cap;
    let z0_from_mu: Resistance = codata::vacuum_permeability * si::speed_of_light;
    let eps0_mu0_c2: Number = z0_from_mu / z0_from_eps;

    let rel_u_eps = codata::info::vacuum_permittivity.standard_uncertainty_si
        / codata::vacuum_permittivity.into_si();
    let rel_u_mu = codata::info::vacuum_permeability.standard_uncertainty_si
        / codata::vacuum_permeability.into_si();
    let rel_u_z0 =
        codata::info::vacuum_impedance.standard_uncertainty_si / codata::vacuum_impedance.into_si();

    assert_rel_close(
        "eps0 * mu0 * c^2 == 1",
        eps0_mu0_c2.into_inner(),
        1.0,
        rel_u_eps + rel_u_mu,
    );
    assert_rel_close(
        "c == 1 / sqrt(eps0 * mu0)",
        (c_from_em / si::speed_of_light).into_inner(),
        1.0,
        f64::midpoint(rel_u_eps, rel_u_mu),
    );
    assert_rel_close(
        "Z0 == mu0 * c",
        (z0_from_mu / codata::vacuum_impedance).into_inner(),
        1.0,
        rel_u_z0 + rel_u_mu,
    );
    assert_rel_close(
        "Z0 == 1 / (eps0 * c)",
        (z0_from_eps / codata::vacuum_impedance).into_inner(),
        1.0,
        rel_u_z0 + rel_u_eps,
    );
}

#[test]
fn typed_exact_derived_si_identities_hold() {
    use thaum::f64::constants::{codata2022 as codata, si2019 as si};
    use thaum::f64::*;

    let molar_gas: MolarHeatCapacity = si::avogadro_constant * si::boltzmann_constant;
    let faraday: ChargePerAmount = si::avogadro_constant * si::elementary_charge;

    assert_rel_close(
        "R == N_A * k_B",
        (molar_gas / codata::molar_gas_constant).into_inner(),
        1.0,
        1e-14,
    );
    assert_rel_close(
        "F == N_A * e",
        (faraday / codata::faraday_constant).into_inner(),
        1.0,
        1e-14,
    );

    let unit_volt: Voltage = 1.0 * volt;
    let unit_sec: Time = 1.0 * second;

    let electron_energy: Energy = unit_volt * si::elementary_charge;
    let josephson_freq: InverseTime = electron_energy / si::planck_constant;
    let channel_current: Current = josephson_freq * (2.0 * si::elementary_charge);
    let g0_derived: ElectricalConductance = channel_current / unit_volt;

    let quantum_energy: Energy = si::planck_constant / unit_sec;
    let pair_voltage: Voltage = quantum_energy / (2.0 * si::elementary_charge);
    let phi0_derived: MagneticFlux = pair_voltage * unit_sec;

    let g0_times_phi0: Charge =
        (codata::conductance_quantum * unit_volt) * (codata::magnetic_flux_quantum / unit_volt);

    assert_rel_close(
        "G_0 == 2 e^2 / h",
        (g0_derived / codata::conductance_quantum).into_inner(),
        1.0,
        1e-14,
    );
    assert_rel_close(
        "Phi_0 == h / (2 e)",
        (phi0_derived / codata::magnetic_flux_quantum).into_inner(),
        1.0,
        1e-14,
    );
    assert_rel_close(
        "G_0 * Phi_0 == e",
        (g0_times_phi0 / si::elementary_charge).into_inner(),
        1.0,
        1e-14,
    );

    let hbar_derived: Action = si::planck_constant / core::f64::consts::TAU;
    let unit_freq: InverseTime = 1.0 * hertz;
    let angular_freq: AngularVelocity = unit_freq * (core::f64::consts::TAU * radian);
    let photon_h: Energy = si::planck_constant * unit_freq;
    let photon_hbar: Energy = codata::reduced_planck_constant * angular_freq;

    assert_eq!(
        hbar_derived.to_bits(),
        codata::reduced_planck_constant.to_bits(),
    );
    assert_rel_close(
        "hbar * (2 pi f) == h * f",
        (photon_hbar / photon_h).into_inner(),
        1.0,
        1e-14,
    );
}

#[test]
fn typed_atomic_and_quantum_identities_hold_within_codata_uncertainty() {
    use thaum::f64::constants::{codata2022 as codata, si2019 as si};
    use thaum::f64::*;

    let rel_u_alpha = codata::info::fine_structure_constant.standard_uncertainty_si
        / codata::fine_structure_constant.into_si();
    let rel_u_eps = codata::info::vacuum_permittivity.standard_uncertainty_si
        / codata::vacuum_permittivity.into_si();
    let rel_u_z0 =
        codata::info::vacuum_impedance.standard_uncertainty_si / codata::vacuum_impedance.into_si();
    let rel_u_me =
        codata::info::electron_mass.standard_uncertainty_si / codata::electron_mass.into_si();
    let rel_u_mp =
        codata::info::proton_mass.standard_uncertainty_si / codata::proton_mass.into_si();
    let rel_u_a0 =
        codata::info::bohr_radius.standard_uncertainty_si / codata::bohr_radius.into_si();
    let rel_u_rinf =
        codata::info::rydberg_constant.standard_uncertainty_si / codata::rydberg_constant.into_si();
    let rel_u_eh =
        codata::info::hartree_energy.standard_uncertainty_si / codata::hartree_energy.into_si();
    let rel_u_mub =
        codata::info::bohr_magneton.standard_uncertainty_si / codata::bohr_magneton.into_si();
    let rel_u_mun =
        codata::info::nuclear_magneton.standard_uncertainty_si / codata::nuclear_magneton.into_si();

    // Fine-structure constant: alpha == e^2 / (4 pi eps0 hbar c) == Z0 * G_0 / 4.
    let ref_len: Length = 1.0 * meter;
    let sphere_cap: Capacitance =
        (4.0 * core::f64::consts::PI) * (codata::vacuum_permittivity * ref_len);
    let coulomb_voltage: Voltage = si::elementary_charge / sphere_cap;
    let coulomb_energy: Energy = coulomb_voltage * si::elementary_charge;
    let omega_ref: AngularVelocity = (si::speed_of_light / ref_len) * (1.0 * radian);
    let quantum_energy: Energy = codata::reduced_planck_constant * omega_ref;
    let alpha_coulomb: Number = coulomb_energy / quantum_energy;
    let alpha_impedance: Number = (codata::vacuum_impedance * codata::conductance_quantum) / 4.0;
    let alpha_val = codata::fine_structure_constant.in_unit(one);

    assert_rel_close(
        "alpha == e^2 / (4 pi eps0 hbar c)",
        alpha_coulomb.into_inner(),
        alpha_val,
        rel_u_alpha + rel_u_eps,
    );
    assert_rel_close(
        "alpha == Z0 * G_0 / 4",
        alpha_impedance.into_inner(),
        alpha_val,
        rel_u_alpha + rel_u_z0,
    );

    // Bohr radius, Rydberg constant, and Hartree energy.
    let electron_momentum: Momentum = codata::electron_mass * si::speed_of_light;
    let electron_rest_energy: Energy = electron_momentum * si::speed_of_light;
    let compton_rate: InverseTime = electron_rest_energy / codata::reduced_planck_constant;
    let reduced_compton: Length = si::speed_of_light / compton_rate;
    let a0_derived: Length = reduced_compton / codata::fine_structure_constant;

    let alpha_sq: Ratio = codata::fine_structure_constant * codata::fine_structure_constant;
    let rydberg_freq: InverseTime = (alpha_sq * electron_rest_energy) / (2.0 * si::planck_constant);
    let r_inf_derived: WaveNumber = rydberg_freq / si::speed_of_light;
    let inv_a0: WaveNumber = 1.0 / codata::bohr_radius;
    let r_inf_from_a0: WaveNumber =
        (codata::fine_structure_constant / (4.0 * core::f64::consts::PI)) * inv_a0;

    let eh_from_rydberg: Energy =
        2.0 * (si::planck_constant * (si::speed_of_light * codata::rydberg_constant));
    let eh_from_alpha: Energy = alpha_sq * electron_rest_energy;

    assert_rel_close(
        "a_0 == hbar / (alpha m_e c)",
        (a0_derived / codata::bohr_radius).into_inner(),
        1.0,
        rel_u_a0 + rel_u_alpha + rel_u_me,
    );
    assert_rel_close(
        "R_inf == alpha^2 m_e c / (2 h)",
        (r_inf_derived / codata::rydberg_constant).into_inner(),
        1.0,
        rel_u_rinf + 2.0 * rel_u_alpha + rel_u_me,
    );
    assert_rel_close(
        "R_inf == alpha / (4 pi a_0)",
        (r_inf_from_a0 / codata::rydberg_constant).into_inner(),
        1.0,
        rel_u_rinf + rel_u_alpha + rel_u_a0,
    );
    assert_rel_close(
        "E_h == 2 R_inf h c",
        (eh_from_rydberg / codata::hartree_energy).into_inner(),
        1.0,
        rel_u_eh + rel_u_rinf,
    );
    assert_rel_close(
        "E_h == alpha^2 m_e c^2",
        (eh_from_alpha / codata::hartree_energy).into_inner(),
        1.0,
        rel_u_eh + 2.0 * rel_u_alpha + rel_u_me,
    );

    // Bohr and nuclear magnetons via typed cyclotron frequency.
    let unit_field: MagneticFluxDensity = 1.0 * tesla;
    let unit_speed: Velocity = 1.0 * meter_per_second;
    let e_lorentz: ElectricFieldStrength = unit_field * unit_speed;
    let f_lorentz: Force = e_lorentz * si::elementary_charge;

    let electron_accel: Acceleration = f_lorentz / codata::electron_mass;
    let electron_cyclotron: InverseTime = electron_accel / unit_speed;
    let mu_b_derived: MagneticMoment =
        (0.5 * (codata::reduced_planck_constant * electron_cyclotron)) / unit_field;

    let proton_accel: Acceleration = f_lorentz / codata::proton_mass;
    let proton_cyclotron: InverseTime = proton_accel / unit_speed;
    let mu_n_derived: MagneticMoment =
        (0.5 * (codata::reduced_planck_constant * proton_cyclotron)) / unit_field;

    assert_rel_close(
        "mu_B == e hbar / (2 m_e)",
        (mu_b_derived / codata::bohr_magneton).into_inner(),
        1.0,
        rel_u_mub + rel_u_me,
    );
    assert_rel_close(
        "mu_N == e hbar / (2 m_p)",
        (mu_n_derived / codata::nuclear_magneton).into_inner(),
        1.0,
        rel_u_mun + rel_u_mp,
    );
}

#[test]
fn typed_blackbody_radiation_and_wien_root_identities_hold() {
    use thaum::f64::constants::{codata2022 as codata, iau2015, si2019 as si};
    use thaum::f64::*;

    // Stefan-Boltzmann: sigma == 2 pi^5 k_B^4 / (15 h^3 c^2).
    let t_unit: Temperature = kelvin.at(1.0);
    let thermal_energy: Energy = si::boltzmann_constant * t_unit;
    let thermal_freq: InverseTime = thermal_energy / si::planck_constant;
    let thermal_len: Length = si::speed_of_light / thermal_freq;
    let thermal_area: Area = thermal_len * thermal_len;
    let thermal_power: Power = thermal_freq * thermal_energy;
    let base_irradiance: Irradiance = thermal_power / thermal_area;
    let pi = core::f64::consts::PI;
    let sigma_derived: ThermalRadiationCoefficient =
        (2.0 * pi.powi(5) / 15.0) * (base_irradiance / t_unit.fourth_power());

    assert_rel_close(
        "sigma == 2 pi^5 k_B^4 / (15 h^3 c^2)",
        (sigma_derived / codata::stefan_boltzmann_constant).into_inner(),
        1.0,
        1e-14,
    );

    // Wien displacement roots evaluated at the IAU 2015 nominal solar temperature.
    let t_solar: Temperature = iau2015::solar_effective_temperature;
    let lambda_peak: Length = codata::wien_wavelength_displacement / t_solar;
    let x_wavelength: f64 = ((si::planck_constant * (si::speed_of_light / lambda_peak))
        / (si::boltzmann_constant * t_solar))
        .into_inner();

    let nu_peak: InverseTime = codata::wien_frequency_displacement * t_solar;
    let x_frequency: f64 =
        ((si::planck_constant * nu_peak) / (si::boltzmann_constant * t_solar)).into_inner();

    assert_rel_close(
        "Wien wavelength root x == 5(1 - exp(-x))",
        x_wavelength,
        5.0 * (1.0 - (-x_wavelength).exp()),
        1e-14,
    );
    assert_rel_close(
        "Wien frequency root x' == 3(1 - exp(-x'))",
        x_frequency,
        3.0 * (1.0 - (-x_frequency).exp()),
        1e-14,
    );
}

#[test]
fn typed_wgs84_ellipsoid_identities_hold() {
    use thaum::f64::constants::wgs84;
    use thaum::f64::*;

    let unit_product: Ratio = wgs84::flattening * wgs84::inverse_flattening;
    let b_derived: Length = wgs84::equatorial_radius * (1.0 * one - wgs84::flattening);
    let f_from_axes: Number =
        (wgs84::equatorial_radius - wgs84::polar_radius) / wgs84::equatorial_radius;

    let a_sq: Area = wgs84::equatorial_radius * wgs84::equatorial_radius;
    let b_sq: Area = wgs84::polar_radius * wgs84::polar_radius;
    let e2_from_axes: Number = (a_sq - b_sq) / a_sq;
    let f_scalar = wgs84::flattening.in_unit(one);
    let e2_from_f = 2.0 * f_scalar - f_scalar * f_scalar;

    assert_rel_close("f * (1/f) == 1", unit_product.in_unit(one), 1.0, 1e-14);
    assert_rel_close(
        "b == a(1 - f)",
        (b_derived / wgs84::polar_radius).into_inner(),
        1.0,
        1e-14,
    );
    assert_rel_close(
        "(a - b) / a == f",
        f_from_axes.into_inner(),
        f_scalar,
        1e-13,
    );
    assert_rel_close(
        "(a^2 - b^2) / a^2 == 2f - f^2",
        e2_from_axes.into_inner(),
        e2_from_f,
        1e-13,
    );
}

#[cfg(feature = "model")]
mod model_family_audit {
    macro_rules! check_family_collection {
        ($col:ident, [$($name:ident),+ $(,)?]) => {{
            let f64_vals =
                thaum::f64::constants::$col::for_family::<thaum::family::f64::Values>();
            let f64_via_f32_mod =
                thaum::f32::constants::$col::for_family::<thaum::family::f64::Values>();
            let f32_vals =
                thaum::f64::constants::$col::for_family::<thaum::family::f32::Values>();

            $(
                assert_eq!(
                    f64_vals.$name.to_bits(),
                    thaum::f64::constants::$col::$name.to_bits(),
                    "for_family::<f64::Values>() {}::{} mismatch",
                    stringify!($col),
                    stringify!($name),
                );
                assert_eq!(
                    f64_via_f32_mod.$name.to_bits(),
                    thaum::f64::constants::$col::$name.to_bits(),
                    "f32::constants::{}::for_family::<f64::Values>() {} must avoid f32 rounding",
                    stringify!($col),
                    stringify!($name),
                );
                assert_eq!(
                    f32_vals.$name.to_bits(),
                    thaum::f32::constants::$col::$name.to_bits(),
                    "for_family::<f32::Values>() {}::{} mismatch",
                    stringify!($col),
                    stringify!($name),
                );
            )+
        }};
    }

    #[test]
    fn for_family_preserves_canonical_precision_across_all_collections() {
        check_family_collection!(
            si2019,
            [
                cesium_frequency,
                speed_of_light,
                planck_constant,
                elementary_charge,
                boltzmann_constant,
                avogadro_constant,
                luminous_efficacy_540_thz,
            ]
        );
        check_family_collection!(
            codata2022,
            [
                reduced_planck_constant,
                molar_gas_constant,
                faraday_constant,
                gravitational_constant,
                electron_mass,
                proton_mass,
                neutron_mass,
                atomic_mass_constant,
                bohr_radius,
                rydberg_constant,
                hartree_energy,
                vacuum_impedance,
                conductance_quantum,
                magnetic_flux_quantum,
                bohr_magneton,
                nuclear_magneton,
                stefan_boltzmann_constant,
                wien_wavelength_displacement,
                wien_frequency_displacement,
                fine_structure_constant,
                vacuum_permittivity,
                vacuum_permeability,
            ]
        );
        check_family_collection!(conventional, [standard_gravity, standard_atmosphere]);
        check_family_collection!(
            wgs84,
            [
                equatorial_radius,
                inverse_flattening,
                flattening,
                polar_radius,
                angular_velocity,
                gravitational_parameter,
            ]
        );
        check_family_collection!(
            iau2015,
            [
                solar_radius,
                solar_irradiance,
                solar_luminosity,
                solar_effective_temperature,
                solar_gravitational_parameter,
                earth_equatorial_radius,
                earth_polar_radius,
                earth_gravitational_parameter,
                jupiter_equatorial_radius,
                jupiter_polar_radius,
                jupiter_gravitational_parameter,
            ]
        );
    }
}
