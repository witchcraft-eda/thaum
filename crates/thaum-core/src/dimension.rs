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
    pub const MASS_FLOW: Self = Self {
        time: -1,
        ..Self::MASS
    };
    pub const VOLUME_FLOW: Self = Self::new(3, 0, -1);
    pub const MASS_FLUX: Self = Self {
        length: -2,
        ..Self::MASS_FLOW
    };
    pub const COMPRESSIBILITY: Self = Self {
        mass: -1,
        ..Self::new(1, 0, 2)
    };
    pub const HEAT_TRANSFER_COEFFICIENT: Self = Self {
        length: 0,
        ..Self::THERMAL_CONDUCTANCE
    };
    pub const ROTATIONAL_STIFFNESS: Self = Self {
        angle: -1,
        ..Self::ENERGY
    };
    pub const ROTATIONAL_DAMPING: Self = Self {
        time: -1,
        ..Self::ROTATIONAL_STIFFNESS
    };
    pub const JERK: Self = Self::new(1, 0, -3);
    pub const COMPLIANCE: Self = Self {
        mass: -1,
        ..Self::new(0, 0, 2)
    };
    pub const SPECIFIC_FUEL_CONSUMPTION: Self = Self::new(-2, 0, 2);

    pub const MAGNETIC_MOMENT: Self = Self {
        length: 2,
        ..Self::CURRENT
    };

    pub const TEMPERATURE_SQUARED: Self = Self {
        temperature: 2,
        ..Self::DIMENSIONLESS
    };

    pub const TEMPERATURE_FOURTH_POWER: Self = Self {
        temperature: 4,
        ..Self::DIMENSIONLESS
    };

    pub const THERMAL_RADIATION_COEFFICIENT: Self = Self {
        temperature: -4,
        ..Self::IRRADIANCE
    };

    pub const WAVELENGTH_TEMPERATURE: Self = Self {
        temperature: 1,
        ..Self::LENGTH
    };

    pub const FREQUENCY_PER_TEMPERATURE: Self = Self {
        temperature: -1,
        ..Self::INVERSE_TIME
    };

    pub const INVERSE_AMOUNT: Self = Self::new(0, -1, 0);
    pub const GRAVITATIONAL_CONSTANT: Self = Self {
        mass: -1,
        ..Self::GRAVITATIONAL_PARAMETER
    };

    pub const CHARGE_PER_AMOUNT: Self = Self {
        amount: -1,
        ..Self::CHARGE
    };

    pub const LUMINOUS_EFFICACY: Self = Self {
        length: -2,
        mass: -1,
        time: 3,
        luminous_intensity: 1,
        angle: 2,
        ..Self::DIMENSIONLESS
    };

    pub const DIMENSIONLESS: Self = Self::new(0, 0, 0);
    pub const LUMINOUS_INTENSITY: Self = Self {
        luminous_intensity: 1,
        ..Self::DIMENSIONLESS
    };

    pub const SOLID_ANGLE: Self = Self {
        angle: 2,
        ..Self::DIMENSIONLESS
    };

    pub const PRESSURE: Self = Self {
        length: -1,
        ..Self::FORCE
    };

    pub const ELECTRICAL_CONDUCTANCE: Self = Self {
        time: 3,
        ..Self::CAPACITANCE
    };

    pub const MAGNETIC_FLUX: Self = Self {
        time: -2,
        ..Self::VOLTAGE
    };

    pub const MAGNETIC_FLUX_DENSITY: Self = Self {
        length: 0,
        ..Self::MAGNETIC_FLUX
    };

    pub const LUMINOUS_FLUX: Self = Self {
        angle: 2,
        ..Self::LUMINOUS_INTENSITY
    };

    pub const ILLUMINANCE: Self = Self {
        length: -2,
        ..Self::LUMINOUS_FLUX
    };

    pub const CATALYTIC_ACTIVITY: Self = Self::new(0, 1, -1);
    pub const RECIPROCAL_LENGTH: Self = Self::new(-1, 0, 0);
    pub const SURFACE_MASS_DENSITY: Self = Self {
        length: -2,
        ..Self::MASS
    };

    pub const SPECIFIC_VOLUME: Self = Self {
        mass: -1,
        ..Self::new(3, 0, 0)
    };

    pub const CURRENT_DENSITY: Self = Self {
        length: -2,
        ..Self::CURRENT
    };

    pub const MAGNETIC_FIELD_STRENGTH: Self = Self {
        length: -1,
        ..Self::CURRENT
    };

    pub const LUMINANCE: Self = Self {
        length: -2,
        ..Self::LUMINOUS_INTENSITY
    };

    pub const DYNAMIC_VISCOSITY: Self = Self {
        length: -1,
        ..Self::DAMPING
    };

    pub const IRRADIANCE: Self = Self {
        length: 0,
        ..Self::POWER
    };

    pub const SPECIFIC_HEAT_CAPACITY: Self = Self {
        temperature: -1,
        ..Self::VELOCITY_SQUARED
    };

    pub const THERMAL_CONDUCTIVITY: Self = Self {
        length: 1,
        temperature: -1,
        ..Self::POWER
    };

    pub const ELECTRIC_FIELD_STRENGTH: Self = Self {
        length: 1,
        ..Self::VOLTAGE
    };

    pub const CHARGE_DENSITY: Self = Self {
        length: -3,
        ..Self::CHARGE
    };

    pub const SURFACE_CHARGE_DENSITY: Self = Self {
        length: -2,
        ..Self::CHARGE
    };

    pub const PERMITTIVITY: Self = Self {
        length: -3,
        ..Self::CAPACITANCE
    };

    pub const PERMEABILITY: Self = Self {
        length: 1,
        ..Self::INDUCTANCE
    };

    pub const MOLAR_ENERGY: Self = Self {
        amount: -1,
        ..Self::ENERGY
    };

    pub const MOLAR_MASS: Self = Self {
        amount: -1,
        ..Self::MASS
    };

    pub const MOLAR_HEAT_CAPACITY: Self = Self {
        amount: -1,
        ..Self::HEAT_CAPACITY
    };

    pub const EXPOSURE: Self = Self {
        mass: -1,
        ..Self::CHARGE
    };

    pub const ABSORBED_DOSE_RATE: Self = Self {
        time: -3,
        ..Self::VELOCITY_SQUARED
    };

    pub const RADIANT_INTENSITY: Self = Self {
        angle: -2,
        ..Self::POWER
    };

    pub const RADIANCE: Self = Self {
        angle: -2,
        ..Self::IRRADIANCE
    };

    pub const CATALYTIC_ACTIVITY_CONCENTRATION: Self = Self::new(-3, 1, -1);
    pub const TIME: Self = Self::new(0, 0, 1);
    pub const VOLUME: Self = Self::new(3, 0, 0);
    pub const AMOUNT: Self = Self::new(0, 1, 0);
    pub const CONCENTRATION: Self = Self::new(-3, 1, 0);
    pub const INVERSE_CONCENTRATION: Self = Self::new(3, -1, 0);
    pub const SECOND_ORDER_RATE: Self = Self::new(3, -1, -1);
    pub const INVERSE_TIME: Self = Self::new(0, 0, -1);
    pub const CONCENTRATION_RATE: Self = Self::new(-3, 1, -1);
    pub const LENGTH: Self = Self::new(1, 0, 0);
    pub const AREA: Self = Self::new(2, 0, 0);
    pub const TEMPERATURE: Self = Self {
        temperature: 1,
        ..Self::new(0, 0, 0)
    };

    pub const ENERGY: Self = Self {
        mass: 1,
        ..Self::new(2, 0, -2)
    };

    pub const POWER: Self = Self {
        mass: 1,
        ..Self::new(2, 0, -3)
    };

    pub const HEAT_CAPACITY: Self = Self {
        temperature: -1,
        ..Self::ENERGY
    };

    pub const THERMAL_CONDUCTANCE: Self = Self {
        temperature: -1,
        ..Self::POWER
    };

    pub const THERMAL_DIFFUSIVITY: Self = Self::new(2, 0, -1);
    pub const ANGLE: Self = Self {
        angle: 1,
        ..Self::new(0, 0, 0)
    };

    pub const ANGULAR_VELOCITY: Self = Self {
        angle: 1,
        ..Self::new(0, 0, -1)
    };

    pub const ANGULAR_ACCELERATION: Self = Self {
        time: -2,
        ..Self::ANGLE
    };

    pub const ACCELERATION: Self = Self::new(1, 0, -2);
    pub const VELOCITY: Self = Self::new(1, 0, -1);
    pub const VELOCITY_SQUARED: Self = Self::new(2, 0, -2);
    pub const MASS: Self = Self {
        mass: 1,
        ..Self::new(0, 0, 0)
    };

    pub const MASS_DENSITY: Self = Self {
        length: -3,
        ..Self::MASS
    };

    pub const LINEAR_MASS_DENSITY: Self = Self {
        length: -1,
        ..Self::MASS
    };

    pub const GRAVITATIONAL_PARAMETER: Self = Self::new(3, 0, -2);
    pub const FORCE: Self = Self {
        mass: 1,
        ..Self::new(1, 0, -2)
    };

    pub const STIFFNESS: Self = Self {
        length: 0,
        ..Self::FORCE
    };

    pub const DAMPING: Self = Self {
        time: -1,
        ..Self::MASS
    };

    pub const MOMENTUM: Self = Self {
        mass: 1,
        ..Self::new(1, 0, -1)
    };

    pub const MASS_LENGTH: Self = Self {
        length: 1,
        ..Self::MASS
    };

    pub const MOMENT_OF_INERTIA: Self = Self {
        length: 2,
        ..Self::MASS
    };

    pub const ANGULAR_MOMENTUM: Self = Self {
        mass: 1,
        ..Self::new(2, 0, -1)
    };

    pub const LENGTH_PER_ANGLE: Self = Self {
        angle: -1,
        ..Self::LENGTH
    };

    pub const CURRENT: Self = Self {
        current: 1,
        ..Self::new(0, 0, 0)
    };

    pub const CHARGE: Self = Self {
        time: 1,
        ..Self::CURRENT
    };

    pub const CURRENT_RATE: Self = Self {
        time: -1,
        ..Self::CURRENT
    };

    pub const VOLTAGE: Self = Self {
        current: -1,
        ..Self::POWER
    };

    pub const RESISTANCE: Self = Self {
        current: -2,
        ..Self::POWER
    };

    pub const INDUCTANCE: Self = Self {
        current: -2,
        ..Self::ENERGY
    };

    pub const CAPACITANCE: Self = Self {
        length: -2,
        mass: -1,
        current: 2,
        ..Self::new(0, 0, 4)
    };

    pub const INVERSE_CAPACITANCE: Self = Self {
        length: 2,
        mass: 1,
        current: -2,
        ..Self::new(0, 0, -4)
    };

    pub const INVERSE_VOLTAGE: Self = Self {
        length: -2,
        mass: -1,
        current: 1,
        ..Self::new(0, 0, 3)
    };

    pub const TRANSCONDUCTANCE_PARAMETER: Self = Self {
        length: -4,
        mass: -2,
        current: 3,
        ..Self::new(0, 0, 6)
    };

    pub const CARRIER_MOBILITY: Self = Self {
        mass: -1,
        current: 1,
        ..Self::new(0, 0, 2)
    };

    pub const LINEAR_CHARGE_DENSITY: Self = Self {
        length: -1,
        ..Self::CHARGE
    };

    pub const SURFACE_NUMBER_DENSITY: Self = Self::new(-2, 0, 0);

    pub const CAPACITANCE_PER_VOLTAGE: Self = Self {
        length: -4,
        mass: -2,
        current: 3,
        ..Self::new(0, 0, 7)
    };

    pub const VOLTAGE_PER_TEMPERATURE: Self = Self {
        temperature: -1,
        ..Self::VOLTAGE
    };

    pub const VOLTAGE_LENGTH: Self = Self {
        length: 3,
        ..Self::VOLTAGE
    };

    pub const VOLUMETRIC_NUMBER_DENSITY: Self = Self::new(-3, 0, 0);

    pub const CAPACITANCE_PER_AREA: Self = Self {
        length: -4,
        ..Self::CAPACITANCE
    };

    pub const TEMPERATURE_RATE: Self = Self {
        time: -1,
        ..Self::TEMPERATURE
    };

    pub const PRESSURE_RATE: Self = Self {
        time: -3,
        ..Self::PRESSURE
    };

    pub const VOLTAGE_RATE: Self = Self {
        time: -4,
        ..Self::VOLTAGE
    };

    pub const RESISTANCE_PER_LENGTH: Self = Self {
        length: 1,
        ..Self::RESISTANCE
    };

    pub const RESISTIVITY: Self = Self {
        length: 3,
        ..Self::RESISTANCE
    };

    pub const CONDUCTIVITY: Self = Self {
        length: -3,
        ..Self::ELECTRICAL_CONDUCTANCE
    };

    pub const THERMAL_RESISTANCE: Self = Self {
        length: -2,
        mass: -1,
        time: 3,
        temperature: 1,
        ..Self::DIMENSIONLESS
    };

    pub const INVERSE_TEMPERATURE: Self = Self {
        temperature: -1,
        ..Self::DIMENSIONLESS
    };

    pub const TIME_SQUARED: Self = Self::new(0, 0, 2);
    pub const INVERSE_TIME_SQUARED: Self = Self::new(0, 0, -2);
    pub const VOLTAGE_SQUARED: Self = Self {
        length: 4,
        mass: 2,
        time: -6,
        current: -2,
        ..Self::DIMENSIONLESS
    };
    pub const CURRENT_SQUARED: Self = Self {
        current: 2,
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
