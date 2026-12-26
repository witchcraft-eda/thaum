//! Runtime dimensions shared by built-in units, custom catalogs, and parsing.

#[cfg(feature = "alloc")]
use crate::ParseQuantityError;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// Physical dimension of a runtime unit expression.
pub struct Dimension {
    length: i16,
    amount: i16,
    time: i16,
    mass: i16,
    temperature: i16,
    current: i16,
    angle: i16,
    luminous_intensity: i16,
}

impl Dimension {
    /// Mass flow rate (mass per time).
    pub const MASS_FLOW: Self = Self {
        time: -1,
        ..Self::MASS
    };
    /// Volumetric flow rate (volume per time).
    pub const VOLUME_FLOW: Self = Self::new(3, 0, -1);
    /// Mass flux (mass per area per time).
    pub const MASS_FLUX: Self = Self {
        length: -2,
        ..Self::MASS_FLOW
    };
    /// Compressibility (inverse pressure).
    pub const COMPRESSIBILITY: Self = Self {
        mass: -1,
        ..Self::new(1, 0, 2)
    };
    /// Heat transfer coefficient (power per area per temperature).
    pub const HEAT_TRANSFER_COEFFICIENT: Self = Self {
        length: 0,
        ..Self::THERMAL_CONDUCTANCE
    };
    /// Rotational stiffness (torque per angle).
    pub const ROTATIONAL_STIFFNESS: Self = Self {
        angle: -1,
        ..Self::ENERGY
    };
    /// Rotational damping (torque per angular velocity).
    pub const ROTATIONAL_DAMPING: Self = Self {
        time: -1,
        ..Self::ROTATIONAL_STIFFNESS
    };
    /// Jerk (rate of change of acceleration).
    pub const JERK: Self = Self::new(1, 0, -3);
    /// Mechanical compliance (inverse stiffness, displacement per force).
    pub const COMPLIANCE: Self = Self {
        mass: -1,
        ..Self::new(0, 0, 2)
    };
    /// Specific fuel consumption (mass per unit energy, or mass flow per power).
    pub const SPECIFIC_FUEL_CONSUMPTION: Self = Self::new(-2, 0, 2);

    /// Magnetic dipole moment (current times area).
    pub const MAGNETIC_MOMENT: Self = Self {
        length: 2,
        ..Self::CURRENT
    };

    /// Temperature squared.
    pub const TEMPERATURE_SQUARED: Self = Self {
        temperature: 2,
        ..Self::DIMENSIONLESS
    };

    /// Temperature raised to the fourth power.
    pub const TEMPERATURE_FOURTH_POWER: Self = Self {
        temperature: 4,
        ..Self::DIMENSIONLESS
    };

    /// Thermal radiation coefficient (irradiance per fourth power of temperature).
    pub const THERMAL_RADIATION_COEFFICIENT: Self = Self {
        temperature: -4,
        ..Self::IRRADIANCE
    };

    /// Product of length and temperature (Wien wavelength displacement dimension).
    pub const WAVELENGTH_TEMPERATURE: Self = Self {
        temperature: 1,
        ..Self::LENGTH
    };

    /// Frequency per unit temperature (Wien frequency displacement dimension).
    pub const FREQUENCY_PER_TEMPERATURE: Self = Self {
        temperature: -1,
        ..Self::INVERSE_TIME
    };

    /// Inverse amount of substance (reciprocal mole).
    pub const INVERSE_AMOUNT: Self = Self::new(0, -1, 0);
    /// Gravitational constant (`L^3 M^-1 T^-2`).
    pub const GRAVITATIONAL_CONSTANT: Self = Self {
        mass: -1,
        ..Self::GRAVITATIONAL_PARAMETER
    };

    /// Electric charge per amount of substance (Faraday constant dimension).
    pub const CHARGE_PER_AMOUNT: Self = Self {
        amount: -1,
        ..Self::CHARGE
    };

    /// Luminous efficacy (luminous flux per radiant power).
    pub const LUMINOUS_EFFICACY: Self = Self {
        length: -2,
        mass: -1,
        time: 3,
        luminous_intensity: 1,
        angle: 2,
        ..Self::DIMENSIONLESS
    };

    /// Dimensionless quantity (all exponents zero).
    pub const DIMENSIONLESS: Self = Self::new(0, 0, 0);
    /// Luminous intensity (base dimension, candela).
    pub const LUMINOUS_INTENSITY: Self = Self {
        luminous_intensity: 1,
        ..Self::DIMENSIONLESS
    };

    /// Solid angle (angle squared, steradian).
    pub const SOLID_ANGLE: Self = Self {
        angle: 2,
        ..Self::DIMENSIONLESS
    };

    /// Pressure or mechanical stress (force per area).
    pub const PRESSURE: Self = Self {
        length: -1,
        ..Self::FORCE
    };

    /// Electrical conductance (inverse resistance, siemens).
    pub const ELECTRICAL_CONDUCTANCE: Self = Self {
        time: 3,
        ..Self::CAPACITANCE
    };

    /// Magnetic flux (voltage times time, weber).
    pub const MAGNETIC_FLUX: Self = Self {
        time: -2,
        ..Self::VOLTAGE
    };

    /// Magnetic flux density (magnetic flux per area, tesla).
    pub const MAGNETIC_FLUX_DENSITY: Self = Self {
        length: 0,
        ..Self::MAGNETIC_FLUX
    };

    /// Luminous flux (luminous intensity times solid angle, lumen).
    pub const LUMINOUS_FLUX: Self = Self {
        angle: 2,
        ..Self::LUMINOUS_INTENSITY
    };

    /// Illuminance (luminous flux per area, lux).
    pub const ILLUMINANCE: Self = Self {
        length: -2,
        ..Self::LUMINOUS_FLUX
    };

    /// Catalytic activity (amount of substance per time, katal).
    pub const CATALYTIC_ACTIVITY: Self = Self::new(0, 1, -1);
    /// Reciprocal length or wavenumber (inverse length).
    pub const RECIPROCAL_LENGTH: Self = Self::new(-1, 0, 0);
    /// Surface mass density (mass per area).
    pub const SURFACE_MASS_DENSITY: Self = Self {
        length: -2,
        ..Self::MASS
    };

    /// Specific volume (volume per mass).
    pub const SPECIFIC_VOLUME: Self = Self {
        mass: -1,
        ..Self::new(3, 0, 0)
    };

    /// Electric current density (current per area).
    pub const CURRENT_DENSITY: Self = Self {
        length: -2,
        ..Self::CURRENT
    };

    /// Magnetic field strength (current per length).
    pub const MAGNETIC_FIELD_STRENGTH: Self = Self {
        length: -1,
        ..Self::CURRENT
    };

    /// Luminance (luminous intensity per area).
    pub const LUMINANCE: Self = Self {
        length: -2,
        ..Self::LUMINOUS_INTENSITY
    };

    /// Dynamic viscosity (mass per length per time, `Pa·s`).
    pub const DYNAMIC_VISCOSITY: Self = Self {
        length: -1,
        ..Self::DAMPING
    };

    /// Irradiance or heat flux density (power per area).
    pub const IRRADIANCE: Self = Self {
        length: 0,
        ..Self::POWER
    };

    /// Specific heat capacity or specific entropy (energy per mass per temperature).
    pub const SPECIFIC_HEAT_CAPACITY: Self = Self {
        temperature: -1,
        ..Self::VELOCITY_SQUARED
    };

    /// Thermal conductivity (power per length per temperature).
    pub const THERMAL_CONDUCTIVITY: Self = Self {
        length: 1,
        temperature: -1,
        ..Self::POWER
    };

    /// Electric field strength (voltage per length).
    pub const ELECTRIC_FIELD_STRENGTH: Self = Self {
        length: 1,
        ..Self::VOLTAGE
    };

    /// Volumetric electric charge density (charge per volume).
    pub const CHARGE_DENSITY: Self = Self {
        length: -3,
        ..Self::CHARGE
    };

    /// Surface electric charge density (charge per area).
    pub const SURFACE_CHARGE_DENSITY: Self = Self {
        length: -2,
        ..Self::CHARGE
    };

    /// Electric permittivity (capacitance per length).
    pub const PERMITTIVITY: Self = Self {
        length: -3,
        ..Self::CAPACITANCE
    };

    /// Magnetic permeability (inductance per length).
    pub const PERMEABILITY: Self = Self {
        length: 1,
        ..Self::INDUCTANCE
    };

    /// Molar energy (energy per amount of substance).
    pub const MOLAR_ENERGY: Self = Self {
        amount: -1,
        ..Self::ENERGY
    };

    /// Molar mass (mass per amount of substance).
    pub const MOLAR_MASS: Self = Self {
        amount: -1,
        ..Self::MASS
    };

    /// Molar heat capacity (heat capacity per amount of substance).
    pub const MOLAR_HEAT_CAPACITY: Self = Self {
        amount: -1,
        ..Self::HEAT_CAPACITY
    };

    /// Radiation exposure (electric charge per mass).
    pub const EXPOSURE: Self = Self {
        mass: -1,
        ..Self::CHARGE
    };

    /// Absorbed dose rate (energy per mass per time).
    pub const ABSORBED_DOSE_RATE: Self = Self {
        time: -3,
        ..Self::VELOCITY_SQUARED
    };

    /// Radiant intensity (power per solid angle).
    pub const RADIANT_INTENSITY: Self = Self {
        angle: -2,
        ..Self::POWER
    };

    /// Radiance (irradiance per solid angle).
    pub const RADIANCE: Self = Self {
        angle: -2,
        ..Self::IRRADIANCE
    };

    /// Catalytic activity concentration (catalytic activity per volume).
    pub const CATALYTIC_ACTIVITY_CONCENTRATION: Self = Self::new(-3, 1, -1);
    /// Time (base dimension, second).
    pub const TIME: Self = Self::new(0, 0, 1);
    /// Volume (length cubed).
    pub const VOLUME: Self = Self::new(3, 0, 0);
    /// Amount of substance (base dimension, mole).
    pub const AMOUNT: Self = Self::new(0, 1, 0);
    /// Molar concentration (amount of substance per volume).
    pub const CONCENTRATION: Self = Self::new(-3, 1, 0);
    /// Inverse molar concentration (volume per amount of substance).
    pub const INVERSE_CONCENTRATION: Self = Self::new(3, -1, 0);
    /// Second-order reaction rate constant (volume per amount per time).
    pub const SECOND_ORDER_RATE: Self = Self::new(3, -1, -1);
    /// Inverse time (frequency or decay rate).
    pub const INVERSE_TIME: Self = Self::new(0, 0, -1);
    /// Rate of change of molar concentration (amount per volume per time).
    pub const CONCENTRATION_RATE: Self = Self::new(-3, 1, -1);
    /// Length (base dimension, meter).
    pub const LENGTH: Self = Self::new(1, 0, 0);
    /// Area (length squared).
    pub const AREA: Self = Self::new(2, 0, 0);
    /// Thermodynamic temperature (base dimension, kelvin).
    pub const TEMPERATURE: Self = Self {
        temperature: 1,
        ..Self::new(0, 0, 0)
    };

    /// Energy, work, or heat (joule).
    pub const ENERGY: Self = Self {
        mass: 1,
        ..Self::new(2, 0, -2)
    };

    /// Power (energy per time, watt).
    pub const POWER: Self = Self {
        mass: 1,
        ..Self::new(2, 0, -3)
    };

    /// Heat capacity or entropy (energy per temperature).
    pub const HEAT_CAPACITY: Self = Self {
        temperature: -1,
        ..Self::ENERGY
    };

    /// Thermal conductance (power per temperature).
    pub const THERMAL_CONDUCTANCE: Self = Self {
        temperature: -1,
        ..Self::POWER
    };

    /// Thermal diffusivity or kinematic viscosity (area per time).
    pub const THERMAL_DIFFUSIVITY: Self = Self::new(2, 0, -1);
    /// Plane angle (radian).
    pub const ANGLE: Self = Self {
        angle: 1,
        ..Self::new(0, 0, 0)
    };

    /// Angular velocity (angle per time).
    pub const ANGULAR_VELOCITY: Self = Self {
        angle: 1,
        ..Self::new(0, 0, -1)
    };

    /// Angular acceleration (angle per time squared).
    pub const ANGULAR_ACCELERATION: Self = Self {
        time: -2,
        ..Self::ANGLE
    };

    /// Linear acceleration (length per time squared).
    pub const ACCELERATION: Self = Self::new(1, 0, -2);
    /// Linear velocity or speed (length per time).
    pub const VELOCITY: Self = Self::new(1, 0, -1);
    /// Squared velocity or specific energy (area per time squared).
    pub const VELOCITY_SQUARED: Self = Self::new(2, 0, -2);
    /// Mass (base dimension, kilogram).
    pub const MASS: Self = Self {
        mass: 1,
        ..Self::new(0, 0, 0)
    };

    /// Volumetric mass density (mass per volume).
    pub const MASS_DENSITY: Self = Self {
        length: -3,
        ..Self::MASS
    };

    /// Linear mass density (mass per length).
    pub const LINEAR_MASS_DENSITY: Self = Self {
        length: -1,
        ..Self::MASS
    };

    /// Standard gravitational parameter (`L^3 T^-2`, GM).
    pub const GRAVITATIONAL_PARAMETER: Self = Self::new(3, 0, -2);
    /// Force (mass times acceleration, newton).
    pub const FORCE: Self = Self {
        mass: 1,
        ..Self::new(1, 0, -2)
    };

    /// Mechanical stiffness or surface tension (force per length).
    pub const STIFFNESS: Self = Self {
        length: 0,
        ..Self::FORCE
    };

    /// Mechanical damping (force per velocity, mass per time).
    pub const DAMPING: Self = Self {
        time: -1,
        ..Self::MASS
    };

    /// Linear momentum or impulse (mass times velocity).
    pub const MOMENTUM: Self = Self {
        mass: 1,
        ..Self::new(1, 0, -1)
    };

    /// First moment of mass (mass times length).
    pub const MASS_LENGTH: Self = Self {
        length: 1,
        ..Self::MASS
    };

    /// Moment of inertia (mass times area).
    pub const MOMENT_OF_INERTIA: Self = Self {
        length: 2,
        ..Self::MASS
    };

    /// Angular momentum or action (mass times area per time).
    pub const ANGULAR_MOMENTUM: Self = Self {
        mass: 1,
        ..Self::new(2, 0, -1)
    };

    /// Arc length per angle (length per radian).
    pub const LENGTH_PER_ANGLE: Self = Self {
        angle: -1,
        ..Self::LENGTH
    };

    /// Electric current (base dimension, ampere).
    pub const CURRENT: Self = Self {
        current: 1,
        ..Self::new(0, 0, 0)
    };

    /// Electric charge (current times time, coulomb).
    pub const CHARGE: Self = Self {
        time: 1,
        ..Self::CURRENT
    };

    /// Rate of change of electric current (current per time).
    pub const CURRENT_RATE: Self = Self {
        time: -1,
        ..Self::CURRENT
    };

    /// Electric potential or voltage (power per current, volt).
    pub const VOLTAGE: Self = Self {
        current: -1,
        ..Self::POWER
    };

    /// Electrical resistance or impedance (voltage per current, ohm).
    pub const RESISTANCE: Self = Self {
        current: -2,
        ..Self::POWER
    };

    /// Electrical inductance (magnetic flux per current, henry).
    pub const INDUCTANCE: Self = Self {
        current: -2,
        ..Self::ENERGY
    };

    /// Electrical capacitance (charge per voltage, farad).
    pub const CAPACITANCE: Self = Self {
        length: -2,
        mass: -1,
        current: 2,
        ..Self::new(0, 0, 4)
    };

    /// Inverse electrical capacitance (elastance, inverse farad).
    pub const INVERSE_CAPACITANCE: Self = Self {
        length: 2,
        mass: 1,
        current: -2,
        ..Self::new(0, 0, -4)
    };

    /// Inverse voltage (reciprocal volt).
    pub const INVERSE_VOLTAGE: Self = Self {
        length: -2,
        mass: -1,
        current: 1,
        ..Self::new(0, 0, 3)
    };

    /// MOSFET transconductance parameter (current per voltage squared, `A/V^2`).
    pub const TRANSCONDUCTANCE_PARAMETER: Self = Self {
        length: -4,
        mass: -2,
        current: 3,
        ..Self::new(0, 0, 6)
    };

    /// Charge-carrier mobility (drift velocity per electric field, `m^2/(V·s)`).
    pub const CARRIER_MOBILITY: Self = Self {
        mass: -1,
        current: 1,
        ..Self::new(0, 0, 2)
    };

    /// Linear electric charge density (charge per length).
    pub const LINEAR_CHARGE_DENSITY: Self = Self {
        length: -1,
        ..Self::CHARGE
    };

    /// Surface number density (count per area).
    pub const SURFACE_NUMBER_DENSITY: Self = Self::new(-2, 0, 0);

    /// Capacitance per unit voltage (`F/V`).
    pub const CAPACITANCE_PER_VOLTAGE: Self = Self {
        length: -4,
        mass: -2,
        current: 3,
        ..Self::new(0, 0, 7)
    };

    /// Voltage per unit temperature (Seebeck coefficient, `V/K`).
    pub const VOLTAGE_PER_TEMPERATURE: Self = Self {
        temperature: -1,
        ..Self::VOLTAGE
    };

    /// Product of voltage and length (`V·m`).
    pub const VOLTAGE_LENGTH: Self = Self {
        length: 3,
        ..Self::VOLTAGE
    };

    /// Volumetric number density (count per volume).
    pub const VOLUMETRIC_NUMBER_DENSITY: Self = Self::new(-3, 0, 0);

    /// Capacitance per unit area (`F/m^2`).
    pub const CAPACITANCE_PER_AREA: Self = Self {
        length: -4,
        ..Self::CAPACITANCE
    };

    /// Rate of change of temperature (temperature per time).
    pub const TEMPERATURE_RATE: Self = Self {
        time: -1,
        ..Self::TEMPERATURE
    };

    /// Rate of change of pressure (pressure per time).
    pub const PRESSURE_RATE: Self = Self {
        time: -3,
        ..Self::PRESSURE
    };

    /// Rate of change of voltage (slew rate, voltage per time).
    pub const VOLTAGE_RATE: Self = Self {
        time: -4,
        ..Self::VOLTAGE
    };

    /// Electrical resistance per unit length (`ohm/m`).
    pub const RESISTANCE_PER_LENGTH: Self = Self {
        length: 1,
        ..Self::RESISTANCE
    };

    /// Electrical resistivity (resistance times length, `ohm·m`).
    pub const RESISTIVITY: Self = Self {
        length: 3,
        ..Self::RESISTANCE
    };

    /// Electrical conductivity (conductance per length, `S/m`).
    pub const CONDUCTIVITY: Self = Self {
        length: -3,
        ..Self::ELECTRICAL_CONDUCTANCE
    };

    /// Thermal resistance (temperature per power, `K/W`).
    pub const THERMAL_RESISTANCE: Self = Self {
        length: -2,
        mass: -1,
        time: 3,
        temperature: 1,
        ..Self::DIMENSIONLESS
    };

    /// Inverse temperature (reciprocal kelvin).
    pub const INVERSE_TEMPERATURE: Self = Self {
        temperature: -1,
        ..Self::DIMENSIONLESS
    };

    /// Time squared.
    pub const TIME_SQUARED: Self = Self::new(0, 0, 2);
    /// Inverse time squared.
    pub const INVERSE_TIME_SQUARED: Self = Self::new(0, 0, -2);
    /// Voltage squared (e.g., voltage spectral power).
    pub const VOLTAGE_SQUARED: Self = Self {
        length: 4,
        mass: 2,
        time: -6,
        current: -2,
        ..Self::DIMENSIONLESS
    };
    /// Electric current squared (e.g., current spectral power).
    pub const CURRENT_SQUARED: Self = Self {
        current: 2,
        ..Self::DIMENSIONLESS
    };

    /// Volumetric current divergence / charge density rate (`A/m^3` = `C/(m^3·s)`).
    pub const CHARGE_DENSITY_RATE: Self = Self {
        length: -3,
        current: 1,
        ..Self::DIMENSIONLESS
    };

    /// Spatial temperature gradient (`K/m`).
    pub const TEMPERATURE_GRADIENT: Self = Self {
        length: -1,
        temperature: 1,
        ..Self::DIMENSIONLESS
    };

    /// Volumetric heat or power density (`W/m^3`).
    pub const VOLUMETRIC_POWER_DENSITY: Self = Self {
        length: -1,
        mass: 1,
        time: -3,
        ..Self::DIMENSIONLESS
    };

    const fn new(length: i16, amount: i16, time: i16) -> Self {
        Self {
            length,
            amount,
            time,
            mass: 0,
            temperature: 0,
            current: 0,
            angle: 0,
            luminous_intensity: 0,
        }
    }

    /// Powers of length, amount, time, mass, temperature, current, angle and luminous intensity.
    pub const fn to_exponents(self) -> [i16; 8] {
        [
            self.length,
            self.amount,
            self.time,
            self.mass,
            self.temperature,
            self.current,
            self.angle,
            self.luminous_intensity,
        ]
    }

    /// Construct from the powers in [`Self::to_exponents`] order.
    pub const fn from_exponents(e: [i16; 8]) -> Self {
        Self {
            length: e[0],
            amount: e[1],
            time: e[2],
            mass: e[3],
            temperature: e[4],
            current: e[5],
            angle: e[6],
            luminous_intensity: e[7],
        }
    }

    /// Compute the dimension of a product, rejecting exponent overflow.
    ///
    /// # Errors
    /// Returns [`ParseQuantityError`] if adding any base dimension exponent overflows `i16`.
    #[cfg(feature = "alloc")]
    pub fn product(self, rhs: Self) -> Result<Self, ParseQuantityError> {
        self.combine(rhs, 1)
    }

    #[cfg(feature = "alloc")]
    pub(crate) fn combine(self, other: Self, sign: i16) -> Result<Self, ParseQuantityError> {
        let combine = |a: i16, b: i16| {
            b.checked_mul(sign)
                .and_then(|b| a.checked_add(b))
                .ok_or_else(|| ParseQuantityError::new("unit exponent is too large"))
        };

        Ok(Self {
            length: combine(self.length, other.length)?,
            amount: combine(self.amount, other.amount)?,
            time: combine(self.time, other.time)?,
            mass: combine(self.mass, other.mass)?,
            temperature: combine(self.temperature, other.temperature)?,
            current: combine(self.current, other.current)?,
            angle: combine(self.angle, other.angle)?,
            luminous_intensity: combine(self.luminous_intensity, other.luminous_intensity)?,
        })
    }

    #[cfg(feature = "alloc")]
    pub(crate) fn power(self, exponent: i16) -> Result<Self, ParseQuantityError> {
        Self::new(0, 0, 0).combine(self, exponent)
    }

    /// Whether the parser accepts the supplied dimension for this quantity.
    pub fn accepts_input(self, actual: Self) -> bool {
        if self == actual {
            return true;
        }

        // SI writes rad and sr as one, and photometric/radiometric coherent
        // base expressions omit sr. Keep the quantity markers in Rust types,
        // while allowing those equivalent input expressions at these boundaries.
        let may_omit_angle = [
            Self::ANGLE,
            Self::SOLID_ANGLE,
            Self::LUMINOUS_FLUX,
            Self::ILLUMINANCE,
            Self::RADIANT_INTENSITY,
            Self::RADIANCE,
        ]
        .contains(&self);
        may_omit_angle && actual == Self { angle: 0, ..self }
    }
}
