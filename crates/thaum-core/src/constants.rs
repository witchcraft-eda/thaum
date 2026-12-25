// Shared SI defining values keep derived constants in f64 until the final cast.
pub(crate) const PLANCK_CONSTANT: f64 = 6.626_070_15e-34_f64;
pub(crate) const BOLTZMANN_CONSTANT: f64 = 1.380_649e-23_f64;
pub(crate) const SPEED_OF_LIGHT: f64 = 299_792_458.0_f64;
pub(crate) const ELEMENTARY_CHARGE: f64 = 1.602_176_634e-19_f64;

/// Provenance of a physical constant; independent of floating-point rounding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConstantKind {
    /// Exact defining constant fixed by a measurement standard.
    ExactDefinition,
    /// Exact constant derived algebraically from defining constants.
    DerivedExact,
    /// Experimentally determined constant with nonzero standard uncertainty.
    Measured,
    /// Exact conventional reference value adopted by agreement.
    Conventional,
    /// Nominal conversion value fixed by resolution rather than a current estimate.
    Nominal,
}

/// Metadata for a versioned constant. Uncertainties are standard uncertainties
/// in canonical SI, kept as f64 even in the f32 namespace. They describe the
/// source measurement, not float rounding or propagated uncertainty. Correlations
/// are not propagated; consult the source when combining measured constants.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConstantMetadata {
    pub(crate) quantity: core::any::TypeId,
    /// Provenance category of the constant.
    pub kind: ConstantKind,
    /// Standard uncertainty of the source value in canonical SI units (`0.0` for exact values).
    pub standard_uncertainty_si: f64,
    /// Reference URL or publication identifying the constant's source.
    pub source: &'static str,
    /// Standard or adjustment edition from which the value is drawn.
    pub edition: &'static str,
}

// Keep each value, quantity kind, and provenance together. The collection
// supplies the common source and edition to its matching `info` namespace.
macro_rules! constant_collection {
    (
        $scalar:ty,
        $(#[$doc:meta])*
        $collection:ident,
        $source:literal,
        $edition:literal;
        $(
            $(#[$entry_doc:meta])*
            $name:ident: $quantity:ident = $value:expr,
            $kind:ident,
            $uncertainty:expr;
        )*
    ) => {
        $(#[$doc])*
        pub mod $collection {
            use super::super::*;

            $(
                $(#[$entry_doc])*
                pub const $name: $quantity = <$quantity>::from_repr(($value) as $scalar);
            )*

            /// Fixed constants represented in the selected model family.
            #[cfg(feature = "model")]
            pub struct FamilyConstants<Q: crate::QuantityFamily> {
                $(
                    $(#[$entry_doc])*
                    pub $name: Q::$quantity,
                )*
            }

            #[cfg(feature = "model")]
            impl<Q: crate::QuantityFamily> core::fmt::Debug for FamilyConstants<Q>
            where $(Q::$quantity: core::fmt::Debug,)*
            {
                fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                    f.debug_struct("FamilyConstants")$(.field(stringify!($name), &self.$name))*.finish()
                }
            }

            #[cfg(feature = "model")]
            impl<Q: crate::QuantityFamily> Copy for FamilyConstants<Q> {}
            #[cfg(feature = "model")]
            impl<Q: crate::QuantityFamily> Clone for FamilyConstants<Q> {
                fn clone(&self) -> Self { *self }
            }

            /// Construct constants directly from their canonical definitions.
            /// This avoids rounding through this module's ordinary precision.
            /// Provenance remains available in the matching `info` module.
            #[cfg(feature = "model")]
            pub fn for_family<Q: crate::QuantityFamily>() -> FamilyConstants<Q> {
                use crate::family::ConstantRepresentation;
                FamilyConstants {
                    $($name: Q::$quantity::constant_from_si($value),)*
                }
            }

            /// Provenance and standard uncertainty metadata for each constant in this collection.
            pub mod info {
                use crate::{ConstantKind, ConstantMetadata};

                $(
                    #[doc = concat!("Provenance and uncertainty metadata for `", stringify!($name), "`.")]
                    pub const $name: ConstantMetadata = ConstantMetadata {
                        quantity: core::any::TypeId::of::<super::$quantity>(),
                        kind: ConstantKind::$kind,
                        standard_uncertainty_si: $uncertainty,
                        source: $source,
                        edition: $edition,
                    };
                )*
            }
        }
    };
}

macro_rules! physical_constants {
    ($scalar:ty) => {
        /// Typed, versioned physical constants. No unversioned "latest" aliases.
        /// Values are rounded to the selected backing float; exact metadata does
        /// not mean exactly representable in that float. Each collection's info
        /// submodule exposes matching provenance and uncertainty metadata.
        #[allow(non_upper_case_globals)]
        pub mod constants {
            crate::constants::constant_collection! {
                $scalar,
                /// The seven defining constants of the SI effective in 2019.
                si2019,
                "https://www.bipm.org/en/measurement-units",
                "SI 2019";

                /// cesium frequency; provenance in `info::cesium_frequency`.
                cesium_frequency: InverseTime = 9_192_631_770.0_f64,
                    ExactDefinition,
                    0.0;

                /// speed of light; provenance in `info::speed_of_light`.
                speed_of_light: Velocity = crate::constants::SPEED_OF_LIGHT,
                    ExactDefinition,
                    0.0;

                /// planck constant; provenance in `info::planck_constant`.
                planck_constant: Action = crate::constants::PLANCK_CONSTANT,
                    ExactDefinition,
                    0.0;

                /// elementary charge; provenance in `info::elementary_charge`.
                elementary_charge: Charge = crate::constants::ELEMENTARY_CHARGE,
                    ExactDefinition,
                    0.0;

                /// boltzmann constant; provenance in `info::boltzmann_constant`.
                boltzmann_constant: HeatCapacity = crate::constants::BOLTZMANN_CONSTANT,
                    ExactDefinition,
                    0.0;

                /// avogadro constant; provenance in `info::avogadro_constant`.
                avogadro_constant: InverseAmountOfSubstance = 6.022_140_76e23_f64,
                    ExactDefinition,
                    0.0;

                /// luminous efficacy 540 thz; provenance in `info::luminous_efficacy_540_thz`.
                luminous_efficacy_540_thz: LuminousEfficacy = 683.0_f64,
                    ExactDefinition,
                    0.0;
            }

            crate::constants::constant_collection! {
                $scalar,
                /// Selected measured and derived constants from the 2022 CODATA adjustment.
                ///
                /// ```
                /// # extern crate thaum_core as thaum;
                /// use thaum::f64::*;
                /// use constants::codata2022 as codata;
                ///
                /// let temperature = celsius.at(26.85);
                /// let emission = codata::stefan_boltzmann_constant * temperature.fourth_power();
                /// let wavelength = codata::wien_wavelength_displacement / temperature;
                /// let frequency = codata::wien_frequency_displacement * temperature;
                /// assert!((emission.in_unit(watt / (meter * meter)) - 459.3).abs() < 0.01);
                /// assert!((wavelength.in_unit(micrometer) - 9.65924).abs() < 0.00001);
                /// assert!(frequency > 1e13 * hertz);
                /// ```
                codata2022,
                "https://physics.nist.gov/cuu/Constants/Table/allascii.txt",
                "CODATA 2022";

                /// reduced planck constant; provenance in `info::reduced_planck_constant`.
                reduced_planck_constant: Action = crate::constants::PLANCK_CONSTANT / core::f64::consts::TAU,
                    DerivedExact,
                    0.0;

                /// molar gas constant; provenance in `info::molar_gas_constant`.
                molar_gas_constant: MolarHeatCapacity = crate::constants::BOLTZMANN_CONSTANT * 6.022_140_76e23,
                    DerivedExact,
                    0.0;

                /// faraday constant; provenance in `info::faraday_constant`.
                faraday_constant: ChargePerAmount = crate::constants::ELEMENTARY_CHARGE * 6.022_140_76e23,
                    DerivedExact,
                    0.0;

                /// gravitational constant; provenance in `info::gravitational_constant`.
                gravitational_constant: GravitationalConstant = 6.674_30e-11_f64,
                    Measured,
                    1.5e-15;

                /// electron mass; provenance in `info::electron_mass`.
                electron_mass: Mass = 9.109_383_7139e-31_f64,
                    Measured,
                    2.8e-40;

                /// Proton mass.
                proton_mass: Mass = 1.672_621_925_95e-27_f64,
                    Measured,
                    5.2e-37;

                /// Neutron mass.
                neutron_mass: Mass = 1.674_927_500_56e-27_f64,
                    Measured,
                    8.5e-37;

                /// One twelfth of the mass of a free carbon-12 atom at rest in its ground state.
                atomic_mass_constant: Mass = 1.660_539_068_92e-27_f64,
                    Measured,
                    5.2e-37;

                /// Bohr radius.
                bohr_radius: Length = 5.291_772_105_44e-11_f64,
                    Measured,
                    8.2e-21;

                /// Rydberg wavenumber for an infinitely massive nucleus.
                rydberg_constant: WaveNumber = 10_973_731.568_157_f64,
                    Measured,
                    1.2e-5;

                /// Hartree energy.
                hartree_energy: Energy = 4.359_744_722_2060e-18_f64,
                    Measured,
                    4.8e-30;

                /// Characteristic impedance of vacuum.
                vacuum_impedance: Resistance = 376.730_313_412_f64,
                    Measured,
                    5.9e-8;

                /// Conductance quantum, 2e²/h; evaluated in f64 before conversion.
                conductance_quantum: ElectricalConductance = {
                    let e = crate::constants::ELEMENTARY_CHARGE;
                    let h = crate::constants::PLANCK_CONSTANT;

                    2.0 * e * e / h
                },
                    DerivedExact,
                    0.0;

                /// Magnetic flux quantum, h/(2e).
                magnetic_flux_quantum: MagneticFlux = {
                    let h = crate::constants::PLANCK_CONSTANT;
                    let e = crate::constants::ELEMENTARY_CHARGE;

                    h / (2.0 * e)
                },
                    DerivedExact,
                    0.0;

                /// Bohr magneton.
                bohr_magneton: MagneticMoment = 9.274_010_0657e-24_f64,
                    Measured,
                    2.9e-33;

                /// Nuclear magneton.
                nuclear_magneton: MagneticMoment = 5.050_783_7393e-27_f64,
                    Measured,
                    1.6e-36;

                /// Stefan–Boltzmann coefficient for total blackbody emission, σT⁴.
                /// Derived from 2π⁵k⁴/(15h³c²) in f64 before conversion.
                stefan_boltzmann_constant: ThermalRadiationCoefficient = {
                    let pi = core::f64::consts::PI;
                    let k = crate::constants::BOLTZMANN_CONSTANT;
                    let h = crate::constants::PLANCK_CONSTANT;
                    let c = crate::constants::SPEED_OF_LIGHT;
                    let k_over_h = k / h;

                    2.0 * pi * pi * pi * pi * pi / 15.0
                        * k * k_over_h * k_over_h * k_over_h / (c * c)
                },
                    DerivedExact,
                    0.0;

                /// Wavelength-spectrum peak: λ_max = b/T.
                /// Uses the positive root x = 4.965114231744276… of x = 5(1 − exp(−x)).
                wien_wavelength_displacement: WavelengthTemperature = {
                    let h = crate::constants::PLANCK_CONSTANT;
                    let c = crate::constants::SPEED_OF_LIGHT;
                    let k = crate::constants::BOLTZMANN_CONSTANT;
                    let x = 4.965_114_231_744_276_f64;

                    h * c / (k * x)
                },
                    DerivedExact,
                    0.0;

                /// Frequency-spectrum peak: ν_max = b′T.
                /// Uses the positive root x = 2.821439372122079… of x = 3(1 − exp(−x)).
                /// This peak is not c/λ_max of the wavelength spectrum.
                wien_frequency_displacement: FrequencyPerTemperature = {
                    let k = crate::constants::BOLTZMANN_CONSTANT;
                    let h = crate::constants::PLANCK_CONSTANT;
                    let x = 2.821_439_372_122_078_7_f64;

                    x * k / h
                },
                    DerivedExact,
                    0.0;

                /// fine structure constant; provenance in `info::fine_structure_constant`.
                fine_structure_constant: Ratio = 7.297_352_5643e-3_f64,
                    Measured,
                    1.1e-12;

                /// vacuum permittivity; provenance in `info::vacuum_permittivity`.
                vacuum_permittivity: Permittivity = 8.854_187_8188e-12_f64,
                    Measured,
                    1.4e-21;

                /// vacuum permeability; provenance in `info::vacuum_permeability`.
                vacuum_permeability: Permeability = 1.256_637_061_27e-6_f64,
                    Measured,
                    2.0e-16;
            }

            crate::constants::constant_collection! {
                $scalar,
                /// Exact conventional reference values, not local environmental measurements.
                conventional,
                "https://physics.nist.gov/cuu/Constants/Table/allascii.txt",
                "Conventional values (CODATA 2022 listing)";

                /// standard gravity; provenance in `info::standard_gravity`.
                standard_gravity: Acceleration = 9.806_65_f64,
                    Conventional,
                    0.0;

                /// standard atmosphere; provenance in `info::standard_atmosphere`.
                standard_atmosphere: Pressure = 101_325.0_f64,
                    Conventional,
                    0.0;
            }

            crate::constants::constant_collection! {
                $scalar,
                /// WGS 84 reference ellipsoid and defining Earth parameters.
                /// These define the model, not instantaneous measurements of Earth.
                /// Zero uncertainty describes the definition, not model accuracy.
                ///
                /// ```
                /// # extern crate thaum_core as thaum;
                /// use thaum::f64::*;
                /// use constants::wgs84;
                ///
                /// let radius = wgs84::equatorial_radius + 400.0 * kilometer;
                /// let speed = (wgs84::gravitational_parameter / radius).sqrt();
                /// assert!((speed.in_unit(kilometer / second) - 7.66856).abs() < 0.00001);
                /// ```
                wgs84,
                "https://earth-info.nga.mil/index.php?action=wgs84&dir=wgs84",
                "WGS 84 (NGA.STND.0036_1.0.0, 2014)";

                /// Equatorial semi-major axis of the reference ellipsoid.
                equatorial_radius: Length = 6_378_137.0_f64,
                    ExactDefinition,
                    0.0;

                /// Reciprocal of the ellipsoid flattening, 1/f.
                inverse_flattening: Ratio = 298.257_223_563_f64,
                    ExactDefinition,
                    0.0;

                /// Ellipsoid flattening, f = (a − b)/a.
                flattening: Ratio = 1.0_f64 / 298.257_223_563,
                    DerivedExact,
                    0.0;

                /// Polar semi-minor axis, b = a(1 − f).
                polar_radius: Length = 6_378_137.0_f64 * (1.0 - 1.0 / 298.257_223_563),
                    DerivedExact,
                    0.0;

                /// Nominal mean angular velocity of Earth in the reference model.
                angular_velocity: AngularVelocity = 7.292_115e-5_f64,
                    ExactDefinition,
                    0.0;

                /// Geocentric GM including the atmosphere. This is the WGS 84 model
                /// value, not the distinct value used in GPS broadcast orbit equations.
                gravitational_parameter: GravitationalParameter = 3.986_004_418e14_f64,
                    ExactDefinition,
                    0.0;
            }

            crate::constants::constant_collection! {
                $scalar,
                /// Nominal conversion values, not current estimates of physical bodies.
                iau2015,
                "https://www.iau.org/common/Uploaded%20files/IAUGA2015-Resolution-B3-recommended-nominal-conversion.pdf",
                "IAU 2015 Resolution B3";

                /// solar radius; provenance in `info::solar_radius`.
                solar_radius: Length = 6.957e8_f64,
                    Nominal,
                    0.0;

                /// solar irradiance; provenance in `info::solar_irradiance`.
                solar_irradiance: Irradiance = 1361.0_f64,
                    Nominal,
                    0.0;

                /// solar luminosity; provenance in `info::solar_luminosity`.
                solar_luminosity: Power = 3.828e26_f64,
                    Nominal,
                    0.0;

                /// solar effective temperature; provenance in `info::solar_effective_temperature`.
                solar_effective_temperature: Temperature = 5772.0_f64,
                    Nominal,
                    0.0;

                /// solar gravitational parameter; provenance in `info::solar_gravitational_parameter`.
                solar_gravitational_parameter: GravitationalParameter = 1.327_124_4e20_f64,
                    Nominal,
                    0.0;

                /// earth equatorial radius; provenance in `info::earth_equatorial_radius`.
                earth_equatorial_radius: Length = 6.3781e6_f64,
                    Nominal,
                    0.0;

                /// earth polar radius; provenance in `info::earth_polar_radius`.
                earth_polar_radius: Length = 6.3568e6_f64,
                    Nominal,
                    0.0;

                /// earth gravitational parameter; provenance in `info::earth_gravitational_parameter`.
                earth_gravitational_parameter: GravitationalParameter = 3.986_004e14_f64,
                    Nominal,
                    0.0;

                /// jupiter equatorial radius; provenance in `info::jupiter_equatorial_radius`.
                jupiter_equatorial_radius: Length = 7.1492e7_f64,
                    Nominal,
                    0.0;

                /// jupiter polar radius; provenance in `info::jupiter_polar_radius`.
                jupiter_polar_radius: Length = 6.6854e7_f64,
                    Nominal,
                    0.0;

                /// jupiter gravitational parameter; provenance in `info::jupiter_gravitational_parameter`.
                jupiter_gravitational_parameter: GravitationalParameter = 1.266_865_3e17_f64,
                    Nominal,
                    0.0;
            }
        }
    };
}

pub(crate) use {constant_collection, physical_constants};
