//! Domain-specific engineering unit packs (`#![no_std]`, zero-allocation).
//!
//! Each submodule groups typed `f64` units and exact domain conversions commonly used
//! in a specific engineering discipline:
//! - [`aerospace`] — aviation, propulsion, and structural units (`knot`, `nautical_mile`, `ksi`, `feet_per_minute`, …)
//! - [`optics_semiconductor`] — photonics, photometry, and semiconductor device units (`eV`, `Å`, `nit`, `Ω·cm`, `cm²/(V·s)`, …)
//! - [`cgs`] — CGS mechanical units (`dyne`, `erg`, `barye`, `poise`, `stokes`), Gaussian magnetic units (`gauss`, `maxwell`, `oersted`), and exact SI-2019 ESU/EMU electromagnetic conversion helpers
//! - [`chemistry`] — solution concentration, molar mass/energy, atomic mass, and fractional composition units (`M`, `Da`, `g/mol`, `kcal/mol`, `ppm`, `ppb`, `%`)
//! - [`information`] — zero-overhead [`information::DataSize`] and [`information::DataRate`] types with SI decimal and IEC binary prefixes

macro_rules! pack_unit {
    (
        $(#[$doc:meta])*
        $name:ident / $marker:ident: $quantity:ident,
        symbol: $symbol:literal,
        scale: $scale:expr,
        exact: $exact:expr $(,)?
    ) => {
        #[doc = concat!("Scale marker for `", $symbol, "`.")]
        pub enum $marker {}

        impl crate::unit::Entry for $marker {
            const LOCAL: bool = true;
            type Single = crate::f32::$quantity;
            type Double = crate::f64::$quantity;
            const SYMBOL: &'static str = $symbol;
            const SCALE: crate::unit::RuntimeScale =
                crate::unit::RuntimeScale::new($scale).with_definition($exact);
        }

        $(#[$doc])*
        #[allow(non_upper_case_globals)]
        pub const $name: crate::Unit<crate::f64::$quantity, crate::unit::Named<$marker>> =
            crate::Unit::named();
    };
    (
        $(#[$doc:meta])*
        $name:ident / $marker:ident: $quantity:ident,
        symbol: $symbol:literal,
        scale: $scale:expr $(,)?
    ) => {
        #[doc = concat!("Scale marker for `", $symbol, "`.")]
        pub enum $marker {}

        impl crate::unit::Entry for $marker {
            const LOCAL: bool = true;
            type Single = crate::f32::$quantity;
            type Double = crate::f64::$quantity;
            const SYMBOL: &'static str = $symbol;
            const SCALE: crate::unit::RuntimeScale = crate::unit::RuntimeScale::new($scale);
        }

        $(#[$doc])*
        #[allow(non_upper_case_globals)]
        pub const $name: crate::Unit<crate::f64::$quantity, crate::unit::Named<$marker>> =
            crate::Unit::named();
    };
}

/// Aerospace, aviation, propulsion, and structural engineering units (`f64`).
pub mod aerospace {
    /// International Table British thermal unit (`1055.055_852_62 J`).
    pub use crate::f64::imperial::british_thermal_unit_it as btu;
    /// International foot (`0.3048 m`).
    pub use crate::f64::imperial::foot;
    /// Mechanical horsepower (`745.699_871_582_270_22 W`).
    pub use crate::f64::imperial::horsepower;
    /// International inch (`0.0254 m`).
    pub use crate::f64::imperial::inch;
    /// Pound-force (`4.448_221_615_260_5 N`).
    pub use crate::f64::imperial::pound_force;
    /// Pounds per square inch (`6894.757_293_168_361 Pa`).
    pub use crate::f64::imperial::psi;
    /// Standard atmosphere (`101_325 Pa`).
    pub use crate::f64::standard_atmosphere;

    pack_unit! {
        /// Kilopound-force per square inch (`1000 psi = 6_894_757.293_168_361 Pa`).
        ksi / Ksi: Pressure,
        symbol: "ksi",
        scale: 8_896_443_230_521.0 / 1_290_320.0,
        exact: (8_896_443_230_521, 1_290_320, 0, 0),
    }

    pack_unit! {
        /// International nautical mile (`1852 m`).
        nautical_mile / NauticalMile: Length,
        symbol: "nmi",
        scale: 1852.0,
        exact: (1852, 1, 0, 0),
    }

    pack_unit! {
        /// International knot (`1852 / 3600 m/s = 1 nmi/h`).
        knot / Knot: Velocity,
        symbol: "kn",
        scale: 1852.0 / 3600.0,
        exact: (463, 900, 0, 0),
    }

    pack_unit! {
        /// Climb / descent rate in feet per minute (`0.3048 / 60 m/s`).
        feet_per_minute / FeetPerMinute: Velocity,
        symbol: "ft/min",
        scale: 0.3048 / 60.0,
        exact: (127, 25_000, 0, 0),
    }
}

/// Optics, photometry, and semiconductor device units (`f64`).
pub mod optics_semiconductor {
    /// Ångström (`1e-10 m`).
    pub use crate::f64::angstrom;
    /// Luminance in candelas per square meter (`1 cd/m²`).
    pub use crate::f64::candela_per_square_meter;
    /// Nit, alias for candela per square meter (`1 cd/m²`).
    pub use crate::f64::candela_per_square_meter as nit;
    /// Electronvolt (`1.602_176_634e-19 J`).
    pub use crate::f64::electronvolt;
    /// Thousandth of an inch (`25.4e-6 m`).
    pub use crate::f64::imperial::mil;

    pack_unit! {
        /// Volumetric carrier or dopant concentration per cubic centimeter (`1e6 m⁻³`).
        per_cubic_centimeter / PerCubicCentimeter: VolumetricNumberDensity,
        symbol: "cm^-3",
        scale: 1e6,
        exact: (1, 1, 6, 0),
    }

    pack_unit! {
        /// Luminous efficacy in lumens per watt (`1 lm/W`).
        lumen_per_watt / LumenPerWatt: LuminousEfficacy,
        symbol: "lm/W",
        scale: 1.0,
        exact: (1, 1, 0, 0),
    }

    pack_unit! {
        /// Bulk semiconductor electrical resistivity in ohm-centimeters (`1e-2 Ω·m`).
        ohm_centimeter / OhmCentimeter: Resistivity,
        symbol: "Ω·cm",
        scale: 1e-2,
        exact: (1, 1, -2, 0),
    }

    pack_unit! {
        /// Charge-carrier mobility in square centimeters per volt-second (`1e-4 m²/(V·s)`).
        cm2_per_volt_second / Cm2PerVoltSecond: CarrierMobility,
        symbol: "cm^2/(V*s)",
        scale: 1e-4,
        exact: (1, 1, -4, 0),
    }
}

/// CGS mechanical units, Gaussian magnetic units, and exact SI-2019 ESU/EMU conversions (`f64`).
///
/// ESU (electrostatic) and EMU (electromagnetic) helper functions use the exact SI 2019
/// defining speed of light `c = 299_792_458 m/s`.
pub mod cgs {
    use crate::f64::{Capacitance, Charge, Current, Resistance, Voltage};

    /// Exact SI 2019 defining speed of light in meters per second.
    const C: f64 = crate::constants::SPEED_OF_LIGHT;
    /// Exact ESU charge factor `10 * c = 2_997_924_580 statC / C`.
    const STATCOULOMBS_PER_COULOMB: f64 = 10.0 * C;
    /// Exact ESU voltage factor `c / 1e6 = 299.792_458 V / statV`.
    const STATVOLT_IN_VOLT: f64 = C / 1e6;
    /// Exact ESU resistance factor `c² / 1e5 = 898_755_178_736.817_64 Ω / statΩ` (and `statF / F`).
    const STATOHM_IN_OHM: f64 = 898_755_178_736.817_6_f64;

    pack_unit! {
        /// CGS unit of force (`1 dyn = 1e-5 N`).
        dyne / Dyne: Force,
        symbol: "dyn",
        scale: 1e-5,
        exact: (1, 1, -5, 0),
    }

    pack_unit! {
        /// CGS unit of energy (`1 erg = 1e-7 J`).
        erg / Erg: Energy,
        symbol: "erg",
        scale: 1e-7,
        exact: (1, 1, -7, 0),
    }

    pack_unit! {
        /// CGS unit of pressure (`1 Ba = 1 dyn/cm² = 0.1 Pa`).
        barye / Barye: Pressure,
        symbol: "Ba",
        scale: 0.1,
        exact: (1, 1, -1, 0),
    }

    pack_unit! {
        /// CGS unit of dynamic viscosity (`1 P = 0.1 Pa·s`).
        poise / Poise: DynamicViscosity,
        symbol: "P",
        scale: 0.1,
        exact: (1, 1, -1, 0),
    }

    pack_unit! {
        /// CGS unit of kinematic viscosity (`1 St = 1 cm²/s = 1e-4 m²/s`).
        stokes / Stokes: KinematicViscosity,
        symbol: "St",
        scale: 1e-4,
        exact: (1, 1, -4, 0),
    }

    pack_unit! {
        /// Gaussian / CGS-EMU unit of magnetic flux density (`1 G = 1e-4 T`).
        gauss / Gauss: MagneticFluxDensity,
        symbol: "G",
        scale: 1e-4,
        exact: (1, 1, -4, 0),
    }

    pack_unit! {
        /// Gaussian / CGS-EMU unit of magnetic flux (`1 Mx = 1e-8 Wb`).
        maxwell / Maxwell: MagneticFlux,
        symbol: "Mx",
        scale: 1e-8,
        exact: (1, 1, -8, 0),
    }

    pack_unit! {
        /// Gaussian / CGS-EMU unit of magnetic field strength (`1 Oe = 1000 / (4π) A/m`).
        oersted / Oersted: MagneticFieldStrength,
        symbol: "Oe",
        scale: 1000.0 / (4.0 * core::f64::consts::PI),
        exact: (250, 1, 0, -1),
    }

    /// Convert electrostatic CGS charge in statcoulombs (`statC` / `Fr`) to SI [`Charge`] (`1 statC = 1 / (10c) C`).
    #[must_use]
    #[inline]
    pub const fn statcoulomb_to_coulomb(statcoulomb: f64) -> Charge {
        Charge::from_repr(statcoulomb / STATCOULOMBS_PER_COULOMB)
    }

    /// Convert SI [`Charge`] to electrostatic CGS statcoulombs (`1 C = 10c statC`).
    #[must_use]
    #[inline]
    pub const fn coulomb_to_statcoulomb(charge: Charge) -> f64 {
        charge.0 * STATCOULOMBS_PER_COULOMB
    }

    /// Convert electrostatic CGS potential in statvolts (`statV`) to SI [`Voltage`] (`1 statV = 10⁻⁶c V`).
    #[must_use]
    #[inline]
    pub const fn statvolt_to_volt(statvolt: f64) -> Voltage {
        Voltage::from_repr(statvolt * STATVOLT_IN_VOLT)
    }

    /// Convert SI [`Voltage`] to electrostatic CGS statvolts (`1 V = 10⁶ / c statV`).
    #[must_use]
    #[inline]
    pub const fn volt_to_statvolt(voltage: Voltage) -> f64 {
        voltage.0 / STATVOLT_IN_VOLT
    }

    /// Convert electrostatic CGS resistance in statohms (`statΩ`) to SI [`Resistance`] (`1 statΩ = 10⁻⁵c² Ω`).
    #[must_use]
    #[inline]
    pub const fn statohm_to_ohm(statohm: f64) -> Resistance {
        Resistance::from_repr(statohm * STATOHM_IN_OHM)
    }

    /// Convert SI [`Resistance`] to electrostatic CGS statohms (`1 Ω = 10⁵ / c² statΩ`).
    #[must_use]
    #[inline]
    pub const fn ohm_to_statohm(resistance: Resistance) -> f64 {
        resistance.0 / STATOHM_IN_OHM
    }

    /// Convert electrostatic CGS capacitance in statfarads (`statF` / `cm`) to SI [`Capacitance`] (`1 statF = 10⁵ / c² F`).
    #[must_use]
    #[inline]
    pub const fn statfarad_to_farad(statfarad: f64) -> Capacitance {
        Capacitance::from_repr(statfarad / STATOHM_IN_OHM)
    }

    /// Convert SI [`Capacitance`] to electrostatic CGS statfarads (`1 F = 10⁻⁵c² statF`).
    #[must_use]
    #[inline]
    pub const fn farad_to_statfarad(capacitance: Capacitance) -> f64 {
        capacitance.0 * STATOHM_IN_OHM
    }

    /// Convert electromagnetic CGS charge in abcoulombs (`abC`) to SI [`Charge`] (`1 abC = 10 C`).
    #[must_use]
    #[inline]
    pub const fn abcoulomb_to_coulomb(abcoulomb: f64) -> Charge {
        Charge::from_repr(abcoulomb * 10.0)
    }

    /// Convert SI [`Charge`] to electromagnetic CGS abcoulombs (`1 C = 0.1 abC`).
    #[must_use]
    #[inline]
    pub const fn coulomb_to_abcoulomb(charge: Charge) -> f64 {
        charge.0 / 10.0
    }

    /// Convert electromagnetic CGS current in abamperes (`abA` / biot) to SI [`Current`] (`1 abA = 10 A`).
    #[must_use]
    #[inline]
    pub const fn abampere_to_ampere(abampere: f64) -> Current {
        Current::from_repr(abampere * 10.0)
    }

    /// Convert SI [`Current`] to electromagnetic CGS abamperes (`1 A = 0.1 abA`).
    #[must_use]
    #[inline]
    pub const fn ampere_to_abampere(current: Current) -> f64 {
        current.0 / 10.0
    }

    /// Convert electromagnetic CGS potential in abvolts (`abV`) to SI [`Voltage`] (`1 abV = 10⁻⁸ V`).
    #[must_use]
    #[inline]
    pub const fn abvolt_to_volt(abvolt: f64) -> Voltage {
        Voltage::from_repr(abvolt / 1e8)
    }

    /// Convert SI [`Voltage`] to electromagnetic CGS abvolts (`1 V = 10⁸ abV`).
    #[must_use]
    #[inline]
    pub const fn volt_to_abvolt(voltage: Voltage) -> f64 {
        voltage.0 * 1e8
    }

    /// Convert electromagnetic CGS resistance in abohms (`abΩ`) to SI [`Resistance`] (`1 abΩ = 10⁻⁹ Ω`).
    #[must_use]
    #[inline]
    pub const fn abohm_to_ohm(abohm: f64) -> Resistance {
        Resistance::from_repr(abohm / 1e9)
    }

    /// Convert SI [`Resistance`] to electromagnetic CGS abohms (`1 Ω = 10⁹ abΩ`).
    #[must_use]
    #[inline]
    pub const fn ohm_to_abohm(resistance: Resistance) -> f64 {
        resistance.0 * 1e9
    }
}

/// Chemistry and biochemistry units (`f64`).
pub mod chemistry {
    pack_unit! {
        /// Molar concentration (`1 M = 1 mol/L = 1000 mol/m³`).
        molar / Molar: MolarConcentration,
        symbol: "M",
        scale: 1000.0,
        exact: (1, 1, 3, 0),
    }

    pack_unit! {
        /// Millimolar concentration (`1 mM = 1 mol/m³`).
        millimolar / Millimolar: MolarConcentration,
        symbol: "mM",
        scale: 1.0,
        exact: (1, 1, 0, 0),
    }

    pack_unit! {
        /// Micromolar concentration (`1 µM = 1e-3 mol/m³`).
        micromolar / Micromolar: MolarConcentration,
        symbol: "µM",
        scale: 1e-3,
        exact: (1, 1, -3, 0),
    }

    pack_unit! {
        /// Unified atomic mass unit / dalton (`1 Da = 1.660_539_068_92e-27 kg`, CODATA 2022).
        dalton / Dalton: Mass,
        symbol: "Da",
        scale: 1.660_539_068_92e-27,
    }

    pack_unit! {
        /// Kilodalton (`1 kDa = 1.660_539_068_92e-24 kg`, CODATA 2022).
        kilodalton / Kilodalton: Mass,
        symbol: "kDa",
        scale: 1.660_539_068_92e-24,
    }

    pack_unit! {
        /// Molar mass in grams per mole (`1 g/mol = 1e-3 kg/mol`).
        gram_per_mole / GramPerMole: MolarMass,
        symbol: "g/mol",
        scale: 1e-3,
        exact: (1, 1, -3, 0),
    }

    pack_unit! {
        /// Thermochemical kilocalorie per mole (`1 kcal/mol = 4184 J/mol`).
        kilocalorie_per_mole / KilocaloriePerMole: MolarEnergy,
        symbol: "kcal/mol",
        scale: 4184.0,
        exact: (4184, 1, 0, 0),
    }

    pack_unit! {
        /// Parts per million (`1e-6`, dimensionless [`crate::f64::Ratio`]).
        ppm / Ppm: Ratio,
        symbol: "ppm",
        scale: 1e-6,
        exact: (1, 1, -6, 0),
    }

    pack_unit! {
        /// Parts per billion (`1e-9`, dimensionless [`crate::f64::Ratio`]).
        ppb / Ppb: Ratio,
        symbol: "ppb",
        scale: 1e-9,
        exact: (1, 1, -9, 0),
    }

    pack_unit! {
        /// Percent (`1e-2`, dimensionless [`crate::f64::Ratio`]).
        percent / Percent: Ratio,
        symbol: "%",
        scale: 1e-2,
        exact: (1, 1, -2, 0),
    }
}

/// Information storage ([`information::DataSize`]) and transfer bandwidth ([`information::DataRate`]) types (`#![no_std]`).
pub mod information {
    use core::fmt;
    use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

    use broomstick_core::Magnitude;

    use crate::f64::Time;
    use crate::format::normalize_zero;
    use crate::{Accumulable, DisplayIn, FloatClassification, SumAlgorithm, Unit, UnitSpec, Zero};

    /// Amount of digital information, stored in bits as an `f64`.
    #[repr(transparent)]
    #[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
    pub struct DataSize(f64);

    /// Digital information transfer rate, stored in bits per second (`bit/s`) as an `f64`.
    #[repr(transparent)]
    #[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
    pub struct DataRate(f64);

    /// One bit (`1 bit`).
    #[allow(non_upper_case_globals)]
    pub const bit: DataSize = DataSize(1.0);
    /// One byte (`8 bits`).
    #[allow(non_upper_case_globals)]
    pub const byte: DataSize = DataSize(8.0);
    /// One decimal kilobit (`1e3 bits`).
    #[allow(non_upper_case_globals)]
    pub const kilobit: DataSize = DataSize(1e3);
    /// One decimal kilobyte (`8e3 bits`).
    #[allow(non_upper_case_globals)]
    pub const kilobyte: DataSize = DataSize(8e3);
    /// One binary kibibyte (`8 * 1024 bits = 8192 bits`).
    #[allow(non_upper_case_globals)]
    pub const kibibyte: DataSize = DataSize(8.0 * 1024.0);
    /// One decimal megabit (`1e6 bits`).
    #[allow(non_upper_case_globals)]
    pub const megabit: DataSize = DataSize(1e6);
    /// One decimal megabyte (`8e6 bits`).
    #[allow(non_upper_case_globals)]
    pub const megabyte: DataSize = DataSize(8e6);
    /// One binary mebibyte (`8 * 1024² bits`).
    #[allow(non_upper_case_globals)]
    pub const mebibyte: DataSize = DataSize(8.0 * 1024.0 * 1024.0);
    /// One decimal gigabit (`1e9 bits`).
    #[allow(non_upper_case_globals)]
    pub const gigabit: DataSize = DataSize(1e9);
    /// One decimal gigabyte (`8e9 bits`).
    #[allow(non_upper_case_globals)]
    pub const gigabyte: DataSize = DataSize(8e9);
    /// One binary gibibyte (`8 * 1024³ bits`).
    #[allow(non_upper_case_globals)]
    pub const gibibyte: DataSize = DataSize(8.0 * 1024.0 * 1024.0 * 1024.0);
    /// One decimal terabyte (`8e12 bits`).
    #[allow(non_upper_case_globals)]
    pub const terabyte: DataSize = DataSize(8e12);
    /// One binary tebibyte (`8 * 1024⁴ bits`).
    #[allow(non_upper_case_globals)]
    pub const tebibyte: DataSize = DataSize(8.0 * 1024.0 * 1024.0 * 1024.0 * 1024.0);

    /// One bit per second (`1 bit/s`).
    #[allow(non_upper_case_globals)]
    pub const bps: DataRate = DataRate(1.0);
    /// One decimal kilobit per second (`1e3 bit/s`).
    #[allow(non_upper_case_globals)]
    pub const kbps: DataRate = DataRate(1e3);
    /// One decimal megabit per second (`1e6 bit/s`).
    #[allow(non_upper_case_globals)]
    pub const mbps: DataRate = DataRate(1e6);
    /// One decimal gigabit per second (`1e9 bit/s`).
    #[allow(non_upper_case_globals)]
    pub const gbps: DataRate = DataRate(1e9);
    /// One byte per second (`8 bit/s`).
    #[allow(non_upper_case_globals)]
    pub const bytes_per_second: DataRate = DataRate(8.0);
    /// One decimal kilobyte per second (`8e3 bit/s`).
    #[allow(non_upper_case_globals)]
    pub const kilobytes_per_second: DataRate = DataRate(8e3);
    /// One decimal megabyte per second (`8e6 bit/s`).
    #[allow(non_upper_case_globals)]
    pub const megabytes_per_second: DataRate = DataRate(8e6);
    /// One decimal gigabyte per second (`8e9 bit/s`).
    #[allow(non_upper_case_globals)]
    pub const gigabytes_per_second: DataRate = DataRate(8e9);

    impl DataSize {
        /// Zero data size (`0 bit`).
        pub const ZERO: Self = Self(0.0);

        /// Construct from a quantity of bits.
        #[must_use]
        #[inline]
        pub const fn from_bits(bits: f64) -> Self {
            Self(bits)
        }

        /// Construct from a quantity of bytes (`8 bits` each).
        #[must_use]
        #[inline]
        pub const fn from_bytes(bytes: f64) -> Self {
            Self(bytes * byte.0)
        }

        /// Construct from decimal kilobits (`1e3 bits` each).
        #[must_use]
        #[inline]
        pub const fn from_kilobits(value: f64) -> Self {
            Self(value * kilobit.0)
        }

        /// Construct from decimal kilobytes (`8e3 bits` each).
        #[must_use]
        #[inline]
        pub const fn from_kilobytes(value: f64) -> Self {
            Self(value * kilobyte.0)
        }

        /// Construct from binary kibibytes (`8 * 1024 bits` each).
        #[must_use]
        #[inline]
        pub const fn from_kibibytes(value: f64) -> Self {
            Self(value * kibibyte.0)
        }

        /// Construct from decimal megabits (`1e6 bits` each).
        #[must_use]
        #[inline]
        pub const fn from_megabits(value: f64) -> Self {
            Self(value * megabit.0)
        }

        /// Construct from decimal megabytes (`8e6 bits` each).
        #[must_use]
        #[inline]
        pub const fn from_megabytes(value: f64) -> Self {
            Self(value * megabyte.0)
        }

        /// Construct from binary mebibytes (`8 * 1024² bits` each).
        #[must_use]
        #[inline]
        pub const fn from_mebibytes(value: f64) -> Self {
            Self(value * mebibyte.0)
        }

        /// Construct from decimal gigabits (`1e9 bits` each).
        #[must_use]
        #[inline]
        pub const fn from_gigabits(value: f64) -> Self {
            Self(value * gigabit.0)
        }

        /// Construct from decimal gigabytes (`8e9 bits` each).
        #[must_use]
        #[inline]
        pub const fn from_gigabytes(value: f64) -> Self {
            Self(value * gigabyte.0)
        }

        /// Construct from binary gibibytes (`8 * 1024³ bits` each).
        #[must_use]
        #[inline]
        pub const fn from_gibibytes(value: f64) -> Self {
            Self(value * gibibyte.0)
        }

        /// Construct from decimal terabytes (`8e12 bits` each).
        #[must_use]
        #[inline]
        pub const fn from_terabytes(value: f64) -> Self {
            Self(value * terabyte.0)
        }

        /// Construct from binary tebibytes (`8 * 1024⁴ bits` each).
        #[must_use]
        #[inline]
        pub const fn from_tebibytes(value: f64) -> Self {
            Self(value * tebibyte.0)
        }

        /// Express this size in bits.
        #[must_use]
        #[inline]
        pub const fn as_bits(self) -> f64 {
            self.0
        }

        /// Express this size in bytes.
        #[must_use]
        #[inline]
        pub const fn as_bytes(self) -> f64 {
            self.0 / 8.0
        }

        /// Express this size as a multiple of `unit` (e.g. `size.in_unit(mebibyte)`).
        #[must_use]
        #[inline]
        pub const fn in_unit(self, unit: Self) -> f64 {
            self.0 / unit.0
        }

        /// Format this size in `unit` with an explicit label `symbol`.
        #[must_use]
        #[inline]
        pub fn display_in(self, unit: Self, symbol: &'static str) -> DisplayIn<&'static str> {
            DisplayIn::new(self.in_unit(unit), symbol)
        }

        /// Whether the stored bit count is finite.
        #[must_use]
        #[inline]
        pub fn is_finite(self) -> bool {
            self.0.is_finite()
        }

        /// Whether the stored bit count is `NaN`.
        #[must_use]
        #[inline]
        pub fn is_nan(self) -> bool {
            self.0.is_nan()
        }

        /// Whether the stored bit count is infinite.
        #[must_use]
        #[inline]
        pub fn is_infinite(self) -> bool {
            self.0.is_infinite()
        }

        /// Absolute magnitude.
        #[must_use]
        #[inline]
        pub fn abs(self) -> Self {
            Self(Magnitude::abs(self.0))
        }

        /// Return the smaller of `self` and `other`.
        #[must_use]
        #[inline]
        pub fn min(self, other: Self) -> Self {
            Self(self.0.min(other.0))
        }

        /// Return the larger of `self` and `other`.
        #[must_use]
        #[inline]
        pub fn max(self, other: Self) -> Self {
            Self(self.0.max(other.0))
        }
    }

    impl DataRate {
        /// Zero data rate (`0 bit/s`).
        pub const ZERO: Self = Self(0.0);

        /// Construct from bits per second (`bit/s`).
        #[must_use]
        #[inline]
        pub const fn from_bps(bits_per_second: f64) -> Self {
            Self(bits_per_second)
        }

        /// Construct from decimal kilobits per second (`1e3 bit/s`).
        #[must_use]
        #[inline]
        pub const fn from_kbps(value: f64) -> Self {
            Self(value * kbps.0)
        }

        /// Construct from decimal megabits per second (`1e6 bit/s`).
        #[must_use]
        #[inline]
        pub const fn from_mbps(value: f64) -> Self {
            Self(value * mbps.0)
        }

        /// Construct from decimal gigabits per second (`1e9 bit/s`).
        #[must_use]
        #[inline]
        pub const fn from_gbps(value: f64) -> Self {
            Self(value * gbps.0)
        }

        /// Construct from bytes per second (`8 bit/s`).
        #[must_use]
        #[inline]
        pub const fn from_bytes_per_second(value: f64) -> Self {
            Self(value * bytes_per_second.0)
        }

        /// Construct from decimal kilobytes per second (`8e3 bit/s`).
        #[must_use]
        #[inline]
        pub const fn from_kilobytes_per_second(value: f64) -> Self {
            Self(value * kilobytes_per_second.0)
        }

        /// Construct from decimal megabytes per second (`8e6 bit/s`).
        #[must_use]
        #[inline]
        pub const fn from_megabytes_per_second(value: f64) -> Self {
            Self(value * megabytes_per_second.0)
        }

        /// Construct from decimal gigabytes per second (`8e9 bit/s`).
        #[must_use]
        #[inline]
        pub const fn from_gigabytes_per_second(value: f64) -> Self {
            Self(value * gigabytes_per_second.0)
        }

        /// Express this rate in bits per second (`bit/s`).
        #[must_use]
        #[inline]
        pub const fn as_bps(self) -> f64 {
            self.0
        }

        /// Express this rate in bytes per second (`B/s`).
        #[must_use]
        #[inline]
        pub const fn as_bytes_per_second(self) -> f64 {
            self.0 / 8.0
        }

        /// Express this rate as a multiple of `unit` (e.g. `rate.in_unit(mbps)`).
        #[must_use]
        #[inline]
        pub const fn in_unit(self, unit: Self) -> f64 {
            self.0 / unit.0
        }

        /// Format this rate in `unit` with an explicit label `symbol`.
        #[must_use]
        #[inline]
        pub fn display_in(self, unit: Self, symbol: &'static str) -> DisplayIn<&'static str> {
            DisplayIn::new(self.in_unit(unit), symbol)
        }

        /// Whether the stored bit rate is finite.
        #[must_use]
        #[inline]
        pub fn is_finite(self) -> bool {
            self.0.is_finite()
        }

        /// Whether the stored bit rate is `NaN`.
        #[must_use]
        #[inline]
        pub fn is_nan(self) -> bool {
            self.0.is_nan()
        }

        /// Whether the stored bit rate is infinite.
        #[must_use]
        #[inline]
        pub fn is_infinite(self) -> bool {
            self.0.is_infinite()
        }

        /// Absolute magnitude.
        #[must_use]
        #[inline]
        pub fn abs(self) -> Self {
            Self(Magnitude::abs(self.0))
        }

        /// Return the smaller of `self` and `other`.
        #[must_use]
        #[inline]
        pub fn min(self, other: Self) -> Self {
            Self(self.0.min(other.0))
        }

        /// Return the larger of `self` and `other`.
        #[must_use]
        #[inline]
        pub fn max(self, other: Self) -> Self {
            Self(self.0.max(other.0))
        }
    }

    macro_rules! impl_info_scalar_ops {
        ($ty:ident, $unit_label:literal) => {
            impl Zero for $ty {
                const ZERO: Self = Self(0.0);

                #[inline]
                fn is_zero(&self) -> bool {
                    self.0 == 0.0
                }
            }

            impl FloatClassification for $ty {
                #[inline]
                fn is_finite(&self) -> bool {
                    self.0.is_finite()
                }

                #[inline]
                fn is_nan(&self) -> bool {
                    self.0.is_nan()
                }

                #[inline]
                fn is_infinite(&self) -> bool {
                    self.0.is_infinite()
                }
            }

            impl Add for $ty {
                type Output = Self;

                #[inline]
                fn add(self, rhs: Self) -> Self {
                    Self(self.0 + rhs.0)
                }
            }

            impl Sub for $ty {
                type Output = Self;

                #[inline]
                fn sub(self, rhs: Self) -> Self {
                    Self(self.0 - rhs.0)
                }
            }

            impl AddAssign for $ty {
                #[inline]
                fn add_assign(&mut self, rhs: Self) {
                    self.0 += rhs.0;
                }
            }

            impl SubAssign for $ty {
                #[inline]
                fn sub_assign(&mut self, rhs: Self) {
                    self.0 -= rhs.0;
                }
            }

            impl Neg for $ty {
                type Output = Self;

                #[inline]
                fn neg(self) -> Self {
                    Self(-self.0)
                }
            }

            impl Mul<f64> for $ty {
                type Output = Self;

                #[inline]
                fn mul(self, rhs: f64) -> Self {
                    Self(self.0 * rhs)
                }
            }

            impl Mul<$ty> for f64 {
                type Output = $ty;

                #[inline]
                fn mul(self, rhs: $ty) -> $ty {
                    $ty(self * rhs.0)
                }
            }

            impl MulAssign<f64> for $ty {
                #[inline]
                fn mul_assign(&mut self, rhs: f64) {
                    self.0 *= rhs;
                }
            }

            impl Div<f64> for $ty {
                type Output = Self;

                #[inline]
                fn div(self, rhs: f64) -> Self {
                    Self(self.0 / rhs)
                }
            }

            impl DivAssign<f64> for $ty {
                #[inline]
                fn div_assign(&mut self, rhs: f64) {
                    self.0 /= rhs;
                }
            }

            impl Div for $ty {
                type Output = f64;

                #[inline]
                fn div(self, rhs: Self) -> f64 {
                    self.0 / rhs.0
                }
            }

            impl Accumulable for $ty {
                type Total = Self;
                type State<A: SumAlgorithm> = A::State<f64>;

                fn start<A: SumAlgorithm>() -> Self::State<A> {
                    A::start::<f64>()
                }

                fn accumulate<A: SumAlgorithm>(&self, state: &mut Self::State<A>) {
                    A::add::<f64>(state, self.0);
                }

                fn merge<A: SumAlgorithm>(state: &mut Self::State<A>, other: Self::State<A>) {
                    A::merge::<f64>(state, other);
                }

                fn finish<A: SumAlgorithm>(state: Self::State<A>) -> Self {
                    Self(A::total::<f64>(state))
                }
            }

            crate::accumulation::default_sum!([] $ty);

            impl fmt::Display for $ty {
                fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    fmt::Display::fmt(&normalize_zero(self.0), f)?;
                    f.write_str(" ")?;
                    f.write_str($unit_label)
                }
            }
        };
    }

    impl_info_scalar_ops!(DataSize, "bit");
    impl_info_scalar_ops!(DataRate, "bit/s");

    impl Div<Time> for DataSize {
        type Output = DataRate;

        #[inline]
        fn div(self, rhs: Time) -> Self::Output {
            DataRate(self.0 / rhs.0)
        }
    }

    impl<S: UnitSpec> Div<Unit<Time, S>> for DataSize {
        type Output = DataRate;

        #[inline]
        fn div(self, unit: Unit<Time, S>) -> Self::Output {
            DataRate(unit.scale_from_si(self.0))
        }
    }

    impl Div<DataRate> for DataSize {
        type Output = Time;

        #[inline]
        fn div(self, rhs: DataRate) -> Self::Output {
            Time::from_repr(self.0 / rhs.0)
        }
    }

    impl Mul<Time> for DataRate {
        type Output = DataSize;

        #[inline]
        fn mul(self, rhs: Time) -> Self::Output {
            DataSize(self.0 * rhs.0)
        }
    }

    impl Mul<DataRate> for Time {
        type Output = DataSize;

        #[inline]
        fn mul(self, rhs: DataRate) -> Self::Output {
            DataSize(self.0 * rhs.0)
        }
    }
}
