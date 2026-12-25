//! Resolve input chosen at runtime once and reuse it across samples.
use crate::{
    Coordinate, LocalValue, ParseQuantityError, RealScalar, SiPrefix, TemperatureUnit, Unit,
    UnitSpec, conversion::LinearScale, parsing::Dimension, si,
};
use alloc::{
    borrow::{Cow, ToOwned},
    format,
    string::{String, ToString},
};
use broomstick_core::Elementary;
use core::{any::TypeId, str::FromStr};

/// A gauge measurement requires an explicit reference to become absolute.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PressureReference {
    Absolute,
    Gauge,
}

impl PressureReference {
    fn split(symbol: &str) -> Option<(&str, Self)> {
        match symbol {
            "bara" => Some(("bar", Self::Absolute)),
            "barg" => Some(("bar", Self::Gauge)),
            "psia" => Some(("psi", Self::Absolute)),
            "psig" => Some(("psi", Self::Gauge)),
            _ => symbol
                .strip_suffix("(a)")
                .map(|s| (s.trim(), Self::Absolute))
                .or_else(|| symbol.strip_suffix("(g)").map(|s| (s.trim(), Self::Gauge))),
        }
    }

    fn kind(self) -> TypeId {
        match self {
            Self::Absolute => TypeId::of::<crate::f64::AbsolutePressure>(),
            Self::Gauge => TypeId::of::<crate::f64::GaugePressure>(),
        }
    }
}

/// Conversion shared by scalar readings and measurement columns.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum UnitConversion {
    Linear(LinearScale),
    Temperature(crate::conversion::AffineScale),
    Pressure(PressureReference, LinearScale),
    /// Absolute power in dBm or voltage in dBV.
    Logarithmic(LogScale),
    /// The caller must supply a reference or choose a ratio convention.
    ReferenceRequired,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LogScale {
    Dbm,
    Dbw,
    Dbv,
    Dbuv,
    Dbu,
    DbOhm,
}

impl LogScale {
    /// Reference RMS voltage for `0 dBu` (`1 mW` into `600 Ω`, `√0.6 V`).
    const DBU_REF_VOLT: f64 = 0.774_596_669_241_483_4;

    pub fn to_si(self, raw: f64) -> Result<f64, ParseQuantityError> {
        let value = match self {
            Self::Dbm => Elementary::powf(10.0_f64, (raw - 30.0) / 10.0),
            Self::Dbw => Elementary::powf(10.0_f64, raw / 10.0),
            Self::Dbv => Elementary::powf(10.0_f64, raw / 20.0),
            Self::Dbuv => Elementary::powf(10.0_f64, (raw - 120.0) / 20.0),
            Self::Dbu => Elementary::powf(10.0_f64, raw / 20.0) * Self::DBU_REF_VOLT,
            Self::DbOhm => Elementary::powf(10.0_f64, raw / 20.0),
        };
        if !value.is_finite() || value == 0. {
            return Err(ParseQuantityError::new(
                "logarithmic reading outside representable range",
            ));
        }
        Ok(value)
    }

    pub fn encode(self, value: f64) -> Result<f64, ParseQuantityError> {
        if !value.is_finite() || value <= 0.0 {
            return Err(ParseQuantityError::new(
                "logarithmic conversion requires a positive value",
            ));
        }
        Ok(match self {
            Self::Dbm => 10.0 * Elementary::log10(value) + 30.0,
            Self::Dbw => 10.0 * Elementary::log10(value),
            Self::Dbv => 20.0 * Elementary::log10(value),
            Self::Dbuv => 20.0 * Elementary::log10(value) + 120.0,
            Self::Dbu => 20.0 * Elementary::log10(value / Self::DBU_REF_VOLT),
            Self::DbOhm => 20.0 * Elementary::log10(value),
        })
    }
}

/// A unit resolved from a header. Named quantities retain their kind, even
/// when two kinds have the same dimension. Compound expressions use dimensions.
///
/// ```
/// # extern crate thaum_core as thaum;
/// use thaum::{RuntimeUnit, f64::*};
/// let unit = RuntimeUnit::parse("mV")?;
/// assert!(unit.is_compatible_with(volt));
/// let value: Voltage = unit.read(125.0)?.try_into()?;
/// assert_eq!(value, 0.125 * volt);
/// # Ok::<(), thaum::ParseQuantityError>(())
/// ```
#[derive(Clone, Debug)]
pub struct RuntimeUnit {
    symbol: String,
    dimension: Dimension,
    kind: Option<TypeId>,
    scale: LinearScale,
    offset: Option<f64>,
    reference: Option<PressureReference>,
    logarithmic: Option<LogScale>,
}

/// A finite number paired with a previously validated unit.
#[derive(Clone, Copy, Debug)]
pub struct RuntimeReading<'u> {
    raw: f64,
    unit: &'u RuntimeUnit,
}

/// Quantities that can be recovered from a runtime reading.
pub trait RuntimeQuantity: LocalValue {
    #[doc(hidden)]
    fn runtime_kind() -> TypeId;
    #[doc(hidden)]
    fn runtime_dimension() -> Dimension;
}

/// A typed unit accepted by [`RuntimeUnit::is_compatible_with`].
pub trait RuntimeTarget {
    type Quantity: RuntimeQuantity;
}

impl<Q: RuntimeQuantity + Coordinate, S: UnitSpec> RuntimeTarget for Unit<Q, S> {
    type Quantity = Q;
}

impl<Q: RuntimeQuantity, S> RuntimeTarget for TemperatureUnit<Q, S> {
    type Quantity = Q;
}

impl RuntimeUnit {
    pub fn parse(symbol: &str) -> Result<Self, ParseQuantityError> {
        Self::resolve(symbol, &crate::parsing::named_unit)
    }

    fn resolve(
        symbol: &str,
        lookup: &dyn Fn(&str) -> Option<crate::parsing::ParsedUnit>,
    ) -> Result<Self, ParseQuantityError> {
        let symbol = symbol.trim();
        if symbol.is_empty() {
            return Err(ParseQuantityError::new("expected a unit"));
        }

        let log = match symbol {
            "dBm" => Some((LogScale::Dbm, "W")),
            "dBW" => Some((LogScale::Dbw, "W")),
            "dBV" => Some((LogScale::Dbv, "V")),
            "dBuV" | "dBµV" | "dBμV" => Some((LogScale::Dbuv, "V")),
            "dBu" => Some((LogScale::Dbu, "V")),
            "dBohm" | "dBΩ" | "dBΩ" => Some((LogScale::DbOhm, "ohm")),
            _ => None,
        };
        if let Some((scale, base)) = log {
            let mut unit = Self::parse(base)?;
            unit.symbol = symbol.to_owned();
            unit.logarithmic = Some(scale);
            return Ok(unit);
        }

        let (reference, spelling) = match PressureReference::split(symbol) {
            Some((spelling, reference)) => (Some(reference), spelling),
            None => (None, symbol),
        };
        let (dimension, mut kind, scale, offset) = if let Some(u) = si::resolve(spelling) {
            (
                u.dimension,
                crate::parsing::nominal_kind(spelling, u.kind),
                LinearScale::from_factors((u.scale, u.inv_scale)),
                u.offset,
            )
        } else {
            let parsed = crate::parsing::expression::parse(spelling, lookup)?;
            (parsed.dimension, parsed.kind, parsed.conversion(), None)
        };

        if let Some(reference) = reference {
            if dimension != Dimension::PRESSURE
                || !crate::parsing::accepts_kind(TypeId::of::<crate::f64::Pressure>(), kind)
            {
                return Err(ParseQuantityError::KindMismatch {
                    expected: "pressure",
                    unit: symbol.to_owned(),
                });
            }
            kind = Some(reference.kind());
        }

        let factor = scale.apply(1.0);
        if !factor.is_finite() || factor <= 0.0 {
            return Err(ParseQuantityError::new(
                "unit scale is outside the representable range",
            ));
        }

        Ok(Self {
            symbol: symbol.to_owned(),
            dimension,
            kind,
            scale,
            offset,
            reference,
            logarithmic: None,
        })
    }

    pub fn conversion(&self) -> UnitConversion {
        if let Some(log) = self.logarithmic {
            UnitConversion::Logarithmic(log)
        } else if let Some(reference) = self.reference {
            UnitConversion::Pressure(reference, self.scale)
        } else if let Some(offset) = self.offset {
            UnitConversion::Temperature(crate::conversion::AffineScale {
                linear: self.scale,
                offset,
            })
        } else {
            UnitConversion::Linear(self.scale)
        }
    }

    pub fn symbol(&self) -> &str {
        &self.symbol
    }

    /// Split a prefixed catalog symbol. Leave products and quotients intact.
    pub fn parts(&self) -> (Option<SiPrefix>, &str) {
        si::split_symbol(&self.symbol)
    }

    pub fn dimension(&self) -> Dimension {
        self.dimension
    }

    pub(crate) fn kind_id(&self) -> Option<TypeId> {
        self.kind
    }

    pub fn is_point(&self) -> bool {
        self.offset.is_some() || self.reference.is_some()
    }

    pub fn pressure_reference(&self) -> Option<PressureReference> {
        self.reference
    }

    /// Linear unit of a change in this coordinate, suitable for labels on derivatives.
    pub fn difference_symbol(&self) -> Cow<'_, str> {
        if let Some((base, _)) = PressureReference::split(&self.symbol) {
            return base.into();
        }
        if self.offset.is_some() {
            return format!("delta_{}", self.symbol).into();
        }
        self.symbol.as_str().into()
    }

    /// The multiplicative component in pascals for referenced pressures.
    pub fn pressure_scale(&self) -> Option<LinearScale> {
        self.reference.map(|_| self.scale)
    }

    pub fn is_compatible_with<U: RuntimeTarget>(&self, _: U) -> bool {
        self.accepts::<U::Quantity>()
    }

    pub fn accepts<Q: RuntimeQuantity>(&self) -> bool {
        let expected = Q::runtime_kind();
        if self.reference.is_some()
            || expected == PressureReference::Absolute.kind()
            || expected == PressureReference::Gauge.kind()
        {
            return self.reference.is_some_and(|r| r.kind() == expected);
        }
        self.is_point() == (expected == TypeId::of::<crate::f64::Temperature>())
            && (Q::runtime_dimension() != self.dimension
                || crate::parsing::accepts_kind(expected, self.kind))
            && Q::runtime_dimension().accepts_input(self.dimension)
    }

    pub fn read(&self, raw: f64) -> Result<RuntimeReading<'_>, ParseQuantityError> {
        if !raw.is_finite() {
            return Err(ParseQuantityError::new("reading must be finite"));
        }

        if self.reference == Some(PressureReference::Absolute) && raw < 0.0 {
            return Err(ParseQuantityError::new(
                "absolute pressure cannot be negative",
            ));
        }
        Ok(RuntimeReading { raw, unit: self })
    }
}

impl FromStr for RuntimeUnit {
    type Err = ParseQuantityError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        Self::parse(text)
    }
}

impl crate::Catalog {
    /// Resolve a label with this catalog's additional linear definitions.
    pub fn runtime_unit(&self, symbol: &str) -> Result<RuntimeUnit, ParseQuantityError> {
        RuntimeUnit::resolve(symbol, &|name| self.resolve(name))
    }
}

impl<'u> RuntimeReading<'u> {
    pub fn raw(self) -> f64 {
        self.raw
    }

    pub fn unit(self) -> &'u RuntimeUnit {
        self.unit
    }

    pub fn try_quantity<Q: RuntimeQuantity>(self) -> Result<Q, ParseQuantityError> {
        if !self.unit.accepts::<Q>() {
            return Err(ParseQuantityError::KindMismatch {
                expected: core::any::type_name::<Q>(),
                unit: self.unit.symbol.clone(),
            });
        }

        let scaled = match self.unit.logarithmic {
            Some(log) => log.to_si(self.raw)?,
            None => self.unit.scale.apply(self.raw),
        };
        let si = self.unit.offset.map_or(scaled, |offset| scaled + offset);
        let value = Q::try_from_nominal_si_f64(si);
        value
            .filter(|v| {
                (self.raw == 0.0 || scaled != 0.0) && (si == 0.0 || v.nominal_si_f64() != 0.0)
            })
            .ok_or_else(|| ParseQuantityError::new("quantity is outside the representable range"))
    }

    /// Convert between two checked headers, retaining named kinds and point references.
    pub fn in_runtime_unit(self, target: &RuntimeUnit) -> Result<f64, ParseQuantityError> {
        let source = self.unit;
        if source.dimension != target.dimension
            || source.reference != target.reference
            || source.is_point() != target.is_point()
            || matches!((source.kind, target.kind), (Some(a), Some(b)) if a != b)
        {
            return Err(ParseQuantityError::new(format!(
                "cannot convert '{}' to '{}'",
                source.symbol(),
                target.symbol()
            )));
        }
        if source.logarithmic != target.logarithmic {
            let value = match source.logarithmic {
                Some(log) => log.to_si(self.raw)?,
                None => source.scale.apply(self.raw),
            };
            return match target.logarithmic {
                Some(log) => log.encode(value),
                None => LinearScale::Multiply(1.)
                    .try_convert_to(value, target.scale)
                    .map_err(|e| ParseQuantityError::new(e.to_string())),
            };
        }
        if source.offset == target.offset {
            return source
                .scale
                .try_convert_to(self.raw, target.scale)
                .map_err(|e| ParseQuantityError::new(e.to_string()));
        }

        let value = source.scale.apply(self.raw) + source.offset.unwrap_or_default();
        let converted = target
            .scale
            .inverse()
            .apply(value - target.offset.unwrap_or_default());
        target.read(converted).map(|reading| reading.raw())
    }

    /// Convert a temperature point without first narrowing it to the target precision.
    pub fn in_temperature_unit<Q: RuntimeQuantity, S: Copy>(
        self,
        target: TemperatureUnit<Q, S>,
    ) -> Result<Q::Scalar, ParseQuantityError> {
        let Some(offset) = self.unit.offset else {
            return Err(ParseQuantityError::new("expected a temperature point"));
        };
        let source = crate::conversion::AffineScale {
            linear: self.unit.scale,
            offset,
        };
        let value = source.convert_to(self.raw, target.conversion());
        let narrowed = Q::Scalar::from_f64(value);
        if !narrowed.to_f64().is_finite()
            || (narrowed.to_f64() == 0.0
                && (value != 0.0 || (offset == target.offset && self.raw != 0.0)))
        {
            return Err(ParseQuantityError::new(
                "temperature reading is outside the representable range",
            ));
        }
        Ok(narrowed)
    }

    /// Convert linear readings without storing an intermediate SI value.
    pub fn in_unit<Q: RuntimeQuantity + Coordinate>(
        self,
        target: Unit<Q, impl UnitSpec>,
    ) -> Result<<Q as Coordinate>::Scalar, ParseQuantityError> {
        if !self.unit.accepts::<Q>() {
            return Err(ParseQuantityError::KindMismatch {
                expected: core::any::type_name::<Q>(),
                unit: self.unit.symbol.clone(),
            });
        }
        if let Some(log) = self.unit.logarithmic {
            return LinearScale::Multiply(1.)
                .try_convert_to(log.to_si(self.raw)?, target.conversion())
                .map_err(|e| ParseQuantityError::new(e.to_string()));
        }
        let value = <Q as Coordinate>::Scalar::from_f64(
            self.unit.scale.convert_to(self.raw, target.conversion()),
        );
        if !value.to_f64().is_finite() || (self.raw != 0.0 && value.to_f64() == 0.0) {
            return Err(ParseQuantityError::new(
                "reading is outside the representable range",
            ));
        }
        Ok(value)
    }
}
