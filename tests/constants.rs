//! Integration tests for constants.

macro_rules! suite {
    ($module:ident, $scalar:ty) => {
        mod $module {
            use constants::{
                codata2022 as codata, conventional, iau2015 as iau, si2019 as si, wgs84,
            };
            use thaum::ConstantKind;
            use thaum::$module::*;
            #[test]
            fn formulas_stay_typed_and_agree_with_independent_expected_values() {
                let photon: Energy = si::planck_constant * (5e14 * hertz);
                assert!(
                    (photon.in_unit(joule) / (3.313035075e-19_f64 as $scalar) - 1.0).abs() < 2e-6
                );
                let angular_photon: Energy = codata::reduced_planck_constant
                    * ((std::f64::consts::TAU as $scalar * radian) * (5e14 * hertz));
                assert!((angular_photon / photon - 1.0).abs() < 2e-6);
                let thermal: Energy = si::boltzmann_constant * kelvin.at(300.0);
                assert!(
                    (thermal.in_unit(joule) / (4.141947e-21_f64 as $scalar) - 1.0).abs() < 2e-6
                );
                assert_eq!(
                    si::boltzmann_constant * Temperature::ABSOLUTE_ZERO,
                    Energy::ZERO
                );
                let molar: MolarEnergy = codata::molar_gas_constant * kelvin.at(300.0);
                assert!(
                    (molar.in_unit(joule / mole) / (2494.338785445972_f64 as $scalar) - 1.0).abs()
                        < 2e-6
                );
                let count = (si::avogadro_constant * (2.0 * mole)).into_inner();
                assert!((count / (1.204428152e24_f64 as $scalar) - 1.0).abs() < 2e-6);
                let charge: Charge = codata::faraday_constant * (2.0 * mole);
                assert!(
                    (charge.in_unit(coulomb) / (192970.66424662004_f64 as $scalar) - 1.0).abs()
                        < 2e-6
                );
                let mu: GravitationalParameter = codata::gravitational_constant * (2.0 * kilogram);
                assert!(
                    (mu.in_unit(meter * meter * meter / (second * second))
                        / (1.33486e-10_f64 as $scalar)
                        - 1.0)
                        .abs()
                        < 2e-6
                );
                let light: LuminousFlux = si::luminous_efficacy_540_thz * (2.0 * watt);
                assert_eq!(light.in_unit(lumen), 1366.0);
                let rest: Energy = codata::electron_mass * si::speed_of_light * si::speed_of_light;
                assert!(
                    (rest.in_unit(joule) / (8.187105788e-14_f64 as $scalar) - 1.0).abs() < 2e-6
                );
            }

            #[test]
            fn metadata_distinguishes_definitions_measurements_and_nominal_values() {
                assert_eq!(
                    si::info::planck_constant.kind,
                    ConstantKind::ExactDefinition
                );
                assert_eq!(
                    codata::info::reduced_planck_constant.kind,
                    ConstantKind::DerivedExact
                );
                assert_eq!(
                    codata::info::gravitational_constant.kind,
                    ConstantKind::Measured
                );
                assert_eq!(
                    codata::info::gravitational_constant.standard_uncertainty_si,
                    1.5e-15
                );
                assert_eq!(codata::info::electron_mass.standard_uncertainty_si, 2.8e-40);
                assert_eq!(
                    conventional::info::standard_gravity.kind,
                    ConstantKind::Conventional
                );
                assert_eq!(
                    iau::info::earth_gravitational_parameter.kind,
                    ConstantKind::Nominal
                );
                assert_eq!(
                    iau::earth_gravitational_parameter
                        .in_unit(meter * meter * meter / (second * second)),
                    3.986004e14 as $scalar
                );
                assert_eq!(iau::solar_effective_temperature.in_unit(kelvin), 5772.0);
                assert_eq!(conventional::standard_atmosphere.in_unit(pascal), 101325.0);
            }

            fn close(actual: impl Into<$scalar>, expected: f64, relative_tolerance: f64) {
                let actual: $scalar = actual.into();
                let tolerance = relative_tolerance.max(16.0 * <$scalar>::EPSILON as f64);
                assert!(
                    ((actual as f64 - expected) / expected).abs() <= tolerance,
                    "{actual} differs from {expected} by more than {tolerance} relatively"
                );
            }

            #[test]
            fn atomic_and_electromagnetic_constants_match_codata_2022() {
                // Values and standard uncertainties transcribed independently from
                // the NIST 2022 table, in the stated SI units.
                let measured = [
                    (
                        codata::proton_mass.in_unit(kilogram),
                        1.67262192595e-27,
                        codata::info::proton_mass,
                        5.2e-37,
                    ),
                    (
                        codata::neutron_mass.in_unit(kilogram),
                        1.67492750056e-27,
                        codata::info::neutron_mass,
                        8.5e-37,
                    ),
                    (
                        codata::atomic_mass_constant.in_unit(kilogram),
                        1.66053906892e-27,
                        codata::info::atomic_mass_constant,
                        5.2e-37,
                    ),
                    (
                        codata::bohr_radius.in_unit(meter),
                        5.29177210544e-11,
                        codata::info::bohr_radius,
                        8.2e-21,
                    ),
                    (
                        (codata::rydberg_constant * meter).into_inner(),
                        10973731.568157,
                        codata::info::rydberg_constant,
                        1.2e-5,
                    ),
                    (
                        codata::hartree_energy.in_unit(joule),
                        4.3597447222060e-18,
                        codata::info::hartree_energy,
                        4.8e-30,
                    ),
                    (
                        codata::vacuum_impedance.in_unit(ohm),
                        376.730313412,
                        codata::info::vacuum_impedance,
                        5.9e-8,
                    ),
                    (
                        codata::bohr_magneton.in_unit(joule / tesla),
                        9.2740100657e-24,
                        codata::info::bohr_magneton,
                        2.9e-33,
                    ),
                    (
                        codata::nuclear_magneton.in_unit(joule / tesla),
                        5.0507837393e-27,
                        codata::info::nuclear_magneton,
                        1.6e-36,
                    ),
                ];

                for (actual, expected, info, uncertainty) in measured {
                    close(actual, expected, 1e-14);
                    assert_eq!(info.kind, ConstantKind::Measured);
                    assert_eq!(info.standard_uncertainty_si, uncertainty);
                    assert_eq!(info.edition, "CODATA 2022");
                    assert_eq!(info.source, codata::info::electron_mass.source);
                }

                let proton_rest_energy =
                    codata::proton_mass * si::speed_of_light * si::speed_of_light;
                close(proton_rest_energy.in_unit(joule), 1.50327761802e-10, 1e-11);

                // E_h = 2hcR_inf, evaluated in an order that also works in f32.
                let hartree =
                    si::planck_constant * (si::speed_of_light * codata::rydberg_constant) * 2.0;
                close(hartree / codata::hartree_energy, 1.0, 1e-11);

                let current: Current = codata::conductance_quantum * (1.0 * volt);
                close(current.in_unit(ampere), 7.74809172986365e-5, 1e-14);

                let flux_voltage: Voltage = codata::magnetic_flux_quantum / (1.0 * second);
                close(flux_voltage.in_unit(volt), 2.0678338484619295e-15, 1e-14);

                let impedance: Resistance = codata::vacuum_permeability * si::speed_of_light;
                close(impedance / codata::vacuum_impedance, 1.0, 1e-11);

                let magnetic_field = 2.0 * ampere / meter;
                let electric_field: ElectricFieldStrength =
                    codata::vacuum_impedance * magnetic_field;
                close(electric_field.in_unit(volt / meter), 753.460626824, 1e-14);
            }

            #[test]
            fn magnetic_moments_support_scalar_energy_vector_energy_and_torque() {
                let moment: MagneticMoment = 2.0 * ampere * (3.0 * meter * meter);
                let energy: Energy = moment * (4.0 * tesla);
                assert_eq!(energy.in_unit(joule), 24.0);
                assert_eq!(energy / moment, 4.0 * tesla);
                assert_eq!(energy / (4.0 * tesla), moment);

                #[cfg(feature = "linear")]
                {
                    let moment = Vector3::new(
                        codata::bohr_magneton,
                        MagneticMoment::ZERO,
                        MagneticMoment::ZERO,
                    );
                    let field = Vector3::new(2.0 * tesla, 3.0 * tesla, MagneticFluxDensity::ZERO);
                    let energy: Energy = -moment.dot(field);
                    let torque: Vector3<Torque> = moment.cross(field);
                    close(energy.in_unit(joule), -1.85480201314e-23, 1e-14);
                    close(torque[2].in_unit(newton_meter), 2.78220301971e-23, 1e-14);
                }

                let nuclear_energy: Energy = codata::nuclear_magneton * (2.0 * tesla);
                close(nuclear_energy.in_unit(joule), 1.01015674786e-26, 1e-14);
            }

            #[test]
            fn radiation_laws_use_kelvin_even_for_celsius_inputs() {
                let temperature = celsius.at(26.85);
                let t2 = temperature * temperature;
                close((t2 * t2) / temperature.fourth_power(), 1.0, 1e-14);

                let emission: Irradiance =
                    codata::stefan_boltzmann_constant * temperature.fourth_power();
                close(
                    emission.in_unit(watt / (meter * meter)),
                    459.3003279539389,
                    1e-14,
                );

                let net_power: Power = codata::stefan_boltzmann_constant
                    * (temperature.fourth_power() - kelvin.at(250.0).fourth_power())
                    * (2.0 * meter * meter);
                close(net_power.in_unit(watt), 475.6026544090941, 1e-14);

                let wavelength: Length = codata::wien_wavelength_displacement / temperature;
                close(wavelength.in_unit(meter), 9.659239850617242e-6, 1e-14);

                let frequency: InverseTime = codata::wien_frequency_displacement * temperature;
                close(frequency.in_unit(hertz), 1.7636777272940477e13, 1e-14);

                // The two peaks belong to different spectral densities.
                assert!(((si::speed_of_light / frequency) / wavelength - 1.0).abs() > 0.5);

                let root_wavelength = (si::planck_constant * (si::speed_of_light / wavelength))
                    / (si::boltzmann_constant * temperature);
                close(
                    root_wavelength,
                    5.0 * (1.0 - (-(root_wavelength.into_inner() as f64)).exp()),
                    1e-14,
                );

                let root_frequency =
                    (si::planck_constant * frequency) / (si::boltzmann_constant * temperature);
                close(
                    root_frequency,
                    3.0 * (1.0 - (-(root_frequency.into_inner() as f64)).exp()),
                    1e-14,
                );

                assert_eq!(
                    codata::stefan_boltzmann_constant * Temperature::ABSOLUTE_ZERO.fourth_power(),
                    Irradiance::ZERO
                );

                for info in [
                    codata::info::conductance_quantum,
                    codata::info::magnetic_flux_quantum,
                    codata::info::stefan_boltzmann_constant,
                    codata::info::wien_wavelength_displacement,
                    codata::info::wien_frequency_displacement,
                ] {
                    assert_eq!(info.kind, ConstantKind::DerivedExact);
                    assert_eq!(info.standard_uncertainty_si, 0.0);
                    assert_eq!(info.edition, "CODATA 2022");
                    assert_eq!(info.source, codata::info::electron_mass.source);
                }
            }

            #[test]
            fn wgs84_defines_a_consistent_ellipsoid_and_orbit_model() {
                assert_eq!(
                    wgs84::equatorial_radius.in_unit(meter),
                    6_378_137.0 as $scalar
                );
                close(wgs84::inverse_flattening.in_unit(one), 298.257223563, 1e-14);
                close(
                    (wgs84::flattening * wgs84::inverse_flattening).in_unit(one),
                    1.0,
                    1e-14,
                );
                close(
                    wgs84::polar_radius.in_unit(meter),
                    6_356_752.314245179,
                    1e-14,
                );

                let polar_radius = wgs84::equatorial_radius * (1.0 * one - wgs84::flattening);
                close(polar_radius / wgs84::polar_radius, 1.0, 1e-14);
                close(
                    wgs84::angular_velocity.in_unit(radian / second),
                    7.292115e-5,
                    1e-14,
                );
                close(
                    wgs84::gravitational_parameter
                        .in_unit(meter * meter * meter / (second * second)),
                    3.986004418e14,
                    1e-14,
                );

                let orbit_radius = wgs84::equatorial_radius + 400.0 * kilometer;
                let orbital_speed: Velocity =
                    (wgs84::gravitational_parameter / orbit_radius).sqrt();
                close(
                    orbital_speed.in_unit(meter / second),
                    7668.558175407055,
                    1e-14,
                );

                let rotation_period: Time =
                    (std::f64::consts::TAU as $scalar * radian) / wgs84::angular_velocity;
                close(rotation_period.in_unit(second), 86164.10063718943, 1e-14);

                // Do not confuse the model's GM with the IAU nominal conversion value.
                assert_ne!(
                    wgs84::gravitational_parameter,
                    iau::earth_gravitational_parameter
                );

                for (info, kind) in [
                    (
                        wgs84::info::equatorial_radius,
                        ConstantKind::ExactDefinition,
                    ),
                    (
                        wgs84::info::inverse_flattening,
                        ConstantKind::ExactDefinition,
                    ),
                    (wgs84::info::angular_velocity, ConstantKind::ExactDefinition),
                    (
                        wgs84::info::gravitational_parameter,
                        ConstantKind::ExactDefinition,
                    ),
                    (wgs84::info::flattening, ConstantKind::DerivedExact),
                    (wgs84::info::polar_radius, ConstantKind::DerivedExact),
                ] {
                    assert_eq!(info.kind, kind);
                    assert_eq!(info.standard_uncertainty_si, 0.0);
                    assert_eq!(info.edition, "WGS 84 (NGA.STND.0036_1.0.0, 2014)");
                    assert!(info.source.starts_with("https://earth-info.nga.mil/"));
                }
            }

            #[test]
            fn radiation_and_magnetic_kinds_parse_convert_and_roundtrip() {
                let coefficient: ThermalRadiationCoefficient = "2 W/(m^2*K^4)".parse().unwrap();
                let t4: TemperatureFourthPower = "16 K^4".parse().unwrap();
                let t2: TemperatureSquared = "4 K^2".parse().unwrap();
                assert_eq!(t2 * t2, t4);
                assert_eq!(t2.sqrt(), 2.0 * delta_kelvin);
                assert_eq!(t4.sqrt(), t2);
                assert_eq!(coefficient * t4, 32.0 * watt / (meter * meter));
                assert_eq!(
                    coefficient
                        .to_string()
                        .parse::<ThermalRadiationCoefficient>()
                        .unwrap(),
                    coefficient
                );
                assert_eq!(
                    "6 m*K".parse::<WavelengthTemperature>().unwrap() / kelvin.at(2.0),
                    3.0 * meter
                );
                assert_eq!(
                    "6 Hz/K".parse::<FrequencyPerTemperature>().unwrap() * kelvin.at(2.0),
                    12.0 * hertz
                );
                assert_eq!(
                    "6 J/T".parse::<MagneticMoment>().unwrap(),
                    6.0 * ampere * (meter * meter)
                );
                assert_eq!(
                    "6 A*m^2".parse::<MagneticMoment>().unwrap(),
                    6.0 * joule / tesla
                );
                assert!("6 J".parse::<MagneticMoment>().is_err());
                assert!("6 m/K".parse::<WavelengthTemperature>().is_err());
                assert!(
                    "6 W/(m^2*K^2)"
                        .parse::<ThermalRadiationCoefficient>()
                        .is_err()
                );
                assert!(
                    "6 W/(m^2*°C^4)"
                        .parse::<ThermalRadiationCoefficient>()
                        .is_err()
                );
            }

            #[test]
            fn added_kinds_parse_and_roundtrip() {
                assert_eq!("1 J*s".parse::<Action>().unwrap(), 1.0 * joule * second);
                assert_eq!(
                    "1 mol^-1".parse::<InverseAmountOfSubstance>().unwrap(),
                    1.0 / mole
                );
                assert_eq!(
                    "1 C/mol".parse::<ChargePerAmount>().unwrap(),
                    1.0 * coulomb / mole
                );
                assert_eq!(
                    "1 lm/W".parse::<LuminousEfficacy>().unwrap(),
                    1.0 * lumen / watt
                );
                let parsed: GravitationalConstant = "6.67430e-11m^3/(kg*s^2)".parse().unwrap();
                assert_eq!(parsed, codata::gravitational_constant);
            }
        }
    };
}
suite!(f32, f32);
suite!(f64, f64);
