//! Runtime-typed physical quantities with dynamic dimension and optional nominal kind checks.

use alloc::{
    borrow::ToOwned,
    format,
    string::{String, ToString},
    vec::Vec,
};
use core::{any::TypeId, fmt, str::FromStr};

use crate::dimension::Dimension;
use crate::parsing::spice::SpiceDialect;
use crate::{
    AbsolutePressure, Catalog, Coordinate, DisplaySi, GaugePressure, LinearKind,
    ParseQuantityError, PrefixedUnit, PressureReference, Quantity, QuantityKind, RealScalar,
    RuntimeUnit, Temperature, Unit, UnitConversion, UnitSpec,
};

/// An owned physical quantity stored in canonical SI (`f64`) alongside its [`Dimension`]
/// and optional nominal [`QuantityKind`].
///
/// Suitable for runtime configuration files, specs, interactive UIs, and dynamic evaluators
/// where the quantity kind is determined at runtime and checked at typed boundaries via
/// [`Self::try_as`].
#[derive(Clone, Debug)]
pub struct DynQuantity {
    si: f64,
    dimension: Dimension,
    kind: Option<QuantityKind>,
    unit_hint: Option<String>,
}

impl PartialEq for DynQuantity {
    fn eq(&self, other: &Self) -> bool {
        self.si == other.si && self.dimension == other.dimension && self.kind == other.kind
    }
}

impl DynQuantity {
    /// Construct from a canonical SI value and physical dimension (no nominal kind restriction).
    #[inline]
    pub const fn from_si(si: f64, dimension: Dimension) -> Self {
        Self {
            si,
            dimension,
            kind: None,
            unit_hint: None,
        }
    }

    /// Construct from a canonical SI value and a known nominal [`QuantityKind`].
    #[inline]
    pub fn from_kind(si: f64, kind: QuantityKind) -> Self {
        Self {
            si,
            dimension: kind.dimension(),
            kind: Some(kind),
            unit_hint: None,
        }
    }

    /// Capture any compile-time linear quantity `Q` as a [`DynQuantity`].
    #[inline]
    pub fn from_quantity<Q: PrefixedUnit>(value: Q) -> Self {
        Self {
            si: value.to_si_f64(),
            dimension: Dimension::from_exponents(Q::dimension_exponents()),
            kind: QuantityKind::of_linear::<Q>(),
            unit_hint: Some(Q::WIRE_BASE_UNIT.to_owned()),
        }
    }

    /// Capture an absolute temperature point as a [`DynQuantity`] stored in kelvin.
    #[inline]
    pub fn from_temperature<F: RealScalar>(value: Temperature<F>) -> Self {
        Self::from_kind(value.as_kelvin().to_f64(), QuantityKind::Temperature)
    }

    /// Capture an absolute pressure as a [`DynQuantity`] stored in pascals.
    #[inline]
    pub fn from_absolute_pressure<F: RealScalar>(value: AbsolutePressure<F>) -> Self {
        Self::from_kind(
            value.pressure().into_si().to_f64(),
            QuantityKind::AbsolutePressure,
        )
    }

    /// Capture a gauge pressure as a [`DynQuantity`] stored in pascals.
    #[inline]
    pub fn from_gauge_pressure<F: RealScalar>(value: GaugePressure<F>) -> Self {
        Self::from_kind(
            value.pressure().into_si().to_f64(),
            QuantityKind::GaugePressure,
        )
    }

    /// Parse a quantity string (linear, compound, temperature point, referenced pressure, or `dBm`/`dBV`).
    ///
    /// # Errors
    /// Returns [`ParseQuantityError`] if `text` cannot be split into a finite number and unit,
    /// the unit cannot be parsed or requires a reference, or the converted SI value is outside
    /// the representable range.
    pub fn parse(text: &str) -> Result<Self, ParseQuantityError> {
        let (number, unit_text) = crate::parsing::split_quantity(text)?;
        let unit = RuntimeUnit::parse(unit_text)?;
        Self::from_runtime_reading(number, &unit)
    }

    /// Parse a quantity string using additional definitions from `catalog`.
    ///
    /// # Errors
    /// Returns [`ParseQuantityError`] if `text` cannot be split into a finite number and unit,
    /// the unit is unknown in both SI and `catalog` or requires a reference, or the converted SI
    /// value is outside the representable range.
    pub fn parse_with_catalog(text: &str, catalog: &Catalog) -> Result<Self, ParseQuantityError> {
        let (number, unit_text) = crate::parsing::split_quantity(text)?;
        let unit = catalog.runtime_unit(unit_text)?;
        Self::from_runtime_reading(number, &unit)
    }

    /// Parse a SPICE literal (`"10k"`, `"4.7pF"`, `"15.5 MHz"`, `"24 MΩ"`, `"10mil"`) into a [`DynQuantity`]
    /// using [`SpiceDialect::hybrid`].
    ///
    /// Bare scaled numbers without a unit tail (e.g. `"10k"`) carry [`Dimension::DIMENSIONLESS`] and `kind() == None`.
    /// Temperature tails (`"25 degC"`, `"25°C"`) are converted to kelvin with `QuantityKind::Temperature`.
    ///
    /// # Errors
    /// Returns [`ParseQuantityError`] if `text` is not a valid SPICE literal or a temperature
    /// conversion overflows `f64`.
    pub fn parse_spice(text: &str) -> Result<Self, ParseQuantityError> {
        Self::parse_spice_with(SpiceDialect::hybrid(), text)
    }

    /// Parse a SPICE literal into a [`DynQuantity`] using an explicit [`SpiceDialect`].
    ///
    /// Bare scaled numbers without a unit tail carry [`Dimension::DIMENSIONLESS`] and `kind() == None`.
    /// Temperature tails (`"25 degC"`, `"25°C"`) are converted to kelvin with `QuantityKind::Temperature`.
    ///
    /// # Errors
    /// Returns [`ParseQuantityError`] if `text` is not a valid SPICE literal under `dialect`
    /// or a temperature conversion overflows `f64`.
    pub fn parse_spice_with(dialect: SpiceDialect, text: &str) -> Result<Self, ParseQuantityError> {
        let (value, tail) = dialect
            .parse_scalar_with_tail(text)
            .ok_or_else(|| ParseQuantityError::new(format!("invalid SPICE quantity '{text}'")))?;

        match tail {
            None => Ok(Self::from_si(value, Dimension::DIMENSIONLESS)),
            Some(crate::parsing::spice::SpiceUnitTail::Temperature) => {
                let kelvin = value + 273.15;
                if !kelvin.is_finite() {
                    return Err(ParseQuantityError::new(
                        "quantity is outside the representable range",
                    ));
                }

                Ok(Self::from_kind(kelvin, QuantityKind::Temperature))
            }
            Some(tail) => Ok(Self {
                si: value,
                dimension: tail.dimension(),
                kind: tail.quantity_kind(),
                unit_hint: None,
            }),
        }
    }

    fn from_runtime_reading(number: f64, unit: &RuntimeUnit) -> Result<Self, ParseQuantityError> {
        let reading = unit.read(number)?;
        let si = match unit.conversion() {
            UnitConversion::Linear(scale) => {
                let v = scale.apply(reading.raw());
                if !v.is_finite() || (number != 0.0 && v == 0.0) {
                    return Err(ParseQuantityError::new(
                        "quantity is outside the representable range",
                    ));
                }
                v
            }
            UnitConversion::Temperature(affine) => {
                let scaled = affine.linear.apply(reading.raw());
                let v = scaled + affine.offset;
                if !v.is_finite() || (number != 0.0 && scaled == 0.0) {
                    return Err(ParseQuantityError::new(
                        "quantity is outside the representable range",
                    ));
                }
                v
            }
            UnitConversion::Pressure(_, scale) => {
                let v = scale.apply(reading.raw());
                if !v.is_finite() || (number != 0.0 && v == 0.0) {
                    return Err(ParseQuantityError::new(
                        "quantity is outside the representable range",
                    ));
                }
                v
            }
            UnitConversion::Logarithmic(log) => log.to_si(reading.raw())?,
            UnitConversion::ReferenceRequired => {
                return Err(ParseQuantityError::new("unit requires a reference"));
            }
        };
        let kind = unit.kind_id().and_then(QuantityKind::lookup);
        Ok(Self {
            si,
            dimension: unit.dimension(),
            kind,
            unit_hint: Some(unit.symbol().to_owned()),
        })
    }

    /// Canonical SI value in `f64` (kelvin for temperature points, pascals for referenced pressures).
    #[inline]
    pub const fn si(&self) -> f64 {
        self.si
    }

    /// Physical dimension of this quantity.
    #[inline]
    pub const fn dimension(&self) -> Dimension {
        self.dimension
    }

    /// Nominal [`QuantityKind`], when preserved from a named unit or typed constructor.
    #[inline]
    pub const fn kind(&self) -> Option<QuantityKind> {
        self.kind
    }

    /// Whether the underlying SI value is finite.
    #[inline]
    pub fn is_finite(&self) -> bool {
        self.si.is_finite()
    }

    fn is_point(&self) -> bool {
        matches!(
            self.kind,
            Some(
                QuantityKind::Temperature
                    | QuantityKind::AbsolutePressure
                    | QuantityKind::GaugePressure
            )
        )
    }

    /// Convert to a compile-time linear quantity `Q`, verifying dimension and nominal kind compatibility.
    ///
    /// # Errors
    /// Returns [`ParseQuantityError`] if this quantity is a point value, its dimension or nominal
    /// kind is incompatible with `Q`, or the SI value overflows or underflows to zero in `Q`.
    pub fn try_as<Q: PrefixedUnit>(&self) -> Result<Q, ParseQuantityError> {
        if self.is_point() {
            return Err(ParseQuantityError::KindMismatch {
                expected: Q::LABEL,
                unit: self.unit_label(),
            });
        }
        let expected = Dimension::from_exponents(Q::dimension_exponents());
        if !expected.accepts_input(self.dimension) {
            return Err(ParseQuantityError::DimensionMismatch {
                quantity: Q::LABEL,
                si_unit: Q::WIRE_BASE_UNIT,
                units: self.unit_label(),
            });
        }
        if expected == self.dimension
            && let Some(kind) = self.kind
            && !crate::parsing::accepts_kind(Q::wire_kind(), Some(kind.type_id()))
        {
            return Err(ParseQuantityError::KindMismatch {
                expected: Q::LABEL,
                unit: self.unit_label(),
            });
        }
        let out = Q::from_si_f64(self.si);
        let stored = out.to_si_f64();
        if !stored.is_finite() || (self.si != 0.0 && stored == 0.0) {
            return Err(ParseQuantityError::new(
                "quantity is outside the representable range",
            ));
        }
        Ok(out)
    }

    /// Convert to a typed [`Temperature<F>`], requiring a temperature point value.
    ///
    /// # Errors
    /// Returns [`ParseQuantityError`] if this quantity is not a temperature point or its kelvin
    /// value is outside the representable range of `F`.
    pub fn try_as_temperature<F: RealScalar>(&self) -> Result<Temperature<F>, ParseQuantityError> {
        if self.kind != Some(QuantityKind::Temperature) {
            return Err(ParseQuantityError::KindMismatch {
                expected: "temperature",
                unit: self.unit_label(),
            });
        }
        let stored = F::from_f64(self.si);
        if !broomstick_core::Arithmetic::is_finite(stored)
            || (self.si != 0.0 && stored.to_f64() == 0.0)
        {
            return Err(ParseQuantityError::new(
                "quantity is outside the representable range",
            ));
        }
        Ok(Temperature::from_kelvin(stored))
    }

    /// Convert to a typed [`AbsolutePressure<F>`], requiring an absolute pressure value.
    ///
    /// # Errors
    /// Returns [`ParseQuantityError`] if this quantity is not an absolute pressure, its value is
    /// outside the representable range of `F`, or it fails absolute pressure validation.
    pub fn try_as_absolute_pressure<F: RealScalar>(
        &self,
    ) -> Result<AbsolutePressure<F>, ParseQuantityError> {
        if self.kind != Some(QuantityKind::AbsolutePressure) {
            return Err(ParseQuantityError::KindMismatch {
                expected: "absolute pressure",
                unit: self.unit_label(),
            });
        }
        let stored = F::from_f64(self.si);
        if !broomstick_core::Arithmetic::is_finite(stored)
            || (self.si != 0.0 && stored.to_f64() == 0.0)
        {
            return Err(ParseQuantityError::new(
                "quantity is outside the representable range",
            ));
        }
        AbsolutePressure::new(crate::Quantity::from_repr(stored))
            .map_err(|e| ParseQuantityError::new(e.to_string()))
    }

    /// Convert to a typed [`GaugePressure<F>`], requiring a gauge pressure value.
    ///
    /// # Errors
    /// Returns [`ParseQuantityError`] if this quantity is not a gauge pressure, its value is
    /// outside the representable range of `F`, or it fails gauge pressure validation.
    pub fn try_as_gauge_pressure<F: RealScalar>(
        &self,
    ) -> Result<GaugePressure<F>, ParseQuantityError> {
        if self.kind != Some(QuantityKind::GaugePressure) {
            return Err(ParseQuantityError::KindMismatch {
                expected: "gauge pressure",
                unit: self.unit_label(),
            });
        }
        let stored = F::from_f64(self.si);
        if !broomstick_core::Arithmetic::is_finite(stored)
            || (self.si != 0.0 && stored.to_f64() == 0.0)
        {
            return Err(ParseQuantityError::new(
                "quantity is outside the representable range",
            ));
        }
        GaugePressure::new(crate::Quantity::from_repr(stored))
            .map_err(|e| ParseQuantityError::new(e.to_string()))
    }

    /// Extract the numeric value in a compile-time linear unit after checking compatibility.
    ///
    /// # Errors
    /// Returns [`ParseQuantityError`] if this quantity is incompatible with `Q` or the scaled
    /// reading overflows or underflows to zero in `Q::Scalar`.
    pub fn in_unit<Q: PrefixedUnit + Coordinate>(
        &self,
        unit: Unit<Q, impl UnitSpec>,
    ) -> Result<Q::Scalar, ParseQuantityError> {
        let q: Q = self.try_as()?;
        let value = Q::Scalar::from_f64(unit.scale_from_si(q.into_si().to_f64()));
        if !value.to_f64().is_finite() || (self.si != 0.0 && value.to_f64() == 0.0) {
            return Err(ParseQuantityError::new(
                "quantity is outside the representable range",
            ));
        }
        Ok(value)
    }

    /// Express this quantity in a target [`RuntimeUnit`], checking dimension, kind, and point references.
    ///
    /// # Errors
    /// Returns [`ParseQuantityError`] if `target` has an incompatible dimension, nominal kind,
    /// point kind, or pressure reference, requires a reference, or the converted value is outside
    /// the representable range (including non-positive values for logarithmic units).
    pub fn in_runtime_unit(&self, target: &RuntimeUnit) -> Result<f64, ParseQuantityError> {
        if !target.dimension().accepts_input(self.dimension) || self.dimension != target.dimension()
        {
            return Err(ParseQuantityError::new(format!(
                "cannot convert '{}' to '{}'",
                self.unit_label(),
                target.symbol()
            )));
        }
        let self_ref = match self.kind {
            Some(QuantityKind::AbsolutePressure) => Some(PressureReference::Absolute),
            Some(QuantityKind::GaugePressure) => Some(PressureReference::Gauge),
            _ => None,
        };
        if self_ref != target.pressure_reference() || self.is_point() != target.is_point() {
            return Err(ParseQuantityError::new(format!(
                "cannot convert '{}' to '{}'",
                self.unit_label(),
                target.symbol()
            )));
        }
        if let (Some(sk), Some(tk)) = (self.kind.map(QuantityKind::type_id), target.kind_id())
            && sk != tk
            && !crate::parsing::accepts_kind(tk, Some(sk))
        {
            return Err(ParseQuantityError::new(format!(
                "cannot convert '{}' to '{}'",
                self.unit_label(),
                target.symbol()
            )));
        }
        match target.conversion() {
            UnitConversion::Linear(scale) | UnitConversion::Pressure(_, scale) => {
                crate::conversion::LinearScale::Multiply(1.0)
                    .try_convert_to(self.si, scale)
                    .map_err(|e| ParseQuantityError::new(e.to_string()))
            }
            UnitConversion::Temperature(affine) => {
                let value = affine.from_si(self.si);
                if !value.is_finite() {
                    return Err(ParseQuantityError::new(
                        "temperature is outside the representable range",
                    ));
                }
                Ok(value)
            }
            UnitConversion::Logarithmic(log) => log.encode(self.si),
            UnitConversion::ReferenceRequired => {
                Err(ParseQuantityError::new("unit requires a reference"))
            }
        }
    }

    /// Add two dimensionally compatible linear quantities.
    ///
    /// # Errors
    /// Returns [`ParseQuantityError`] if either operand is a point quantity, the dimensions
    /// differ, or both operands carry distinct nominal kinds.
    pub fn try_add(&self, rhs: &Self) -> Result<Self, ParseQuantityError> {
        if self.is_point() || rhs.is_point() {
            return Err(ParseQuantityError::new(
                "cannot add point quantities directly",
            ));
        }
        if self.dimension != rhs.dimension {
            return Err(ParseQuantityError::new(
                "cannot add quantities with different dimensions",
            ));
        }
        let kind = match (self.kind, rhs.kind) {
            (Some(a), Some(b)) if a != b => {
                return Err(ParseQuantityError::KindMismatch {
                    expected: a.as_str(),
                    unit: b.as_str().to_owned(),
                });
            }
            (Some(a), _) | (_, Some(a)) => Some(a),
            (None, None) => None,
        };
        Ok(Self {
            si: self.si + rhs.si,
            dimension: self.dimension,
            kind,
            unit_hint: None,
        })
    }

    /// Subtract two compatible quantities (subtracting two temperatures yields a temperature difference).
    ///
    /// # Errors
    /// Returns [`ParseQuantityError`] if the dimensions differ, either operand is an incompatible
    /// point quantity, or both operands carry distinct nominal kinds.
    pub fn try_sub(&self, rhs: &Self) -> Result<Self, ParseQuantityError> {
        if self.dimension != rhs.dimension {
            return Err(ParseQuantityError::new(
                "cannot subtract quantities with different dimensions",
            ));
        }
        if self.kind == Some(QuantityKind::Temperature)
            && rhs.kind == Some(QuantityKind::Temperature)
        {
            return Ok(Self::from_kind(
                self.si - rhs.si,
                QuantityKind::TemperatureDifference,
            ));
        }
        if matches!(
            (self.kind, rhs.kind),
            (
                Some(QuantityKind::AbsolutePressure),
                Some(QuantityKind::AbsolutePressure)
            ) | (
                Some(QuantityKind::GaugePressure),
                Some(QuantityKind::GaugePressure)
            )
        ) {
            return Ok(Self::from_kind(
                self.si - rhs.si,
                QuantityKind::PressureDifference,
            ));
        }
        if self.is_point() || rhs.is_point() {
            return Err(ParseQuantityError::new(
                "cannot subtract incompatible point quantities",
            ));
        }
        let kind = match (self.kind, rhs.kind) {
            (Some(a), Some(b)) if a != b => {
                return Err(ParseQuantityError::KindMismatch {
                    expected: a.as_str(),
                    unit: b.as_str().to_owned(),
                });
            }
            (Some(a), _) | (_, Some(a)) => Some(a),
            (None, None) => None,
        };
        Ok(Self {
            si: self.si - rhs.si,
            dimension: self.dimension,
            kind,
            unit_hint: None,
        })
    }

    /// Multiply two linear dynamic quantities, combining their physical dimensions.
    ///
    /// # Errors
    /// Returns [`ParseQuantityError`] if either operand is a point quantity or combining
    /// dimension exponents overflows `i16`.
    pub fn try_mul(&self, rhs: &Self) -> Result<Self, ParseQuantityError> {
        if self.is_point() || rhs.is_point() {
            return Err(ParseQuantityError::new(
                "cannot multiply point quantities dynamically",
            ));
        }
        let dimension = self.dimension.combine(rhs.dimension, 1)?;
        Ok(Self::from_si(self.si * rhs.si, dimension))
    }

    /// Divide two linear dynamic quantities, combining their physical dimensions.
    ///
    /// # Errors
    /// Returns [`ParseQuantityError`] if either operand is a point quantity or combining
    /// dimension exponents overflows `i16`.
    pub fn try_div(&self, rhs: &Self) -> Result<Self, ParseQuantityError> {
        if self.is_point() || rhs.is_point() {
            return Err(ParseQuantityError::new(
                "cannot divide point quantities dynamically",
            ));
        }
        let dimension = self.dimension.combine(rhs.dimension, -1)?;
        Ok(Self::from_si(self.si / rhs.si, dimension))
    }

    /// Raise a linear dynamic quantity to an integer power, scaling its dimension exponents.
    ///
    /// # Errors
    /// Returns [`ParseQuantityError`] if `self` is a point quantity, `self.si` or the powered
    /// result is non-finite (including negative powers of zero), or scaling any dimension
    /// exponent overflows `i16`.
    pub fn try_powi(&self, exponent: i32) -> Result<Self, ParseQuantityError> {
        if self.is_point() {
            return Err(ParseQuantityError::new(
                "cannot raise a point quantity to a power dynamically",
            ));
        }

        if !self.si.is_finite() {
            return Err(ParseQuantityError::new(
                "quantity is outside the representable range",
            ));
        }

        let exp_i16 = i16::try_from(exponent)
            .map_err(|_| ParseQuantityError::new("unit exponent is too large"))?;
        let dimension = self.dimension.power(exp_i16)?;
        let si = broomstick_core::Elementary::powi(self.si, exponent);

        if !si.is_finite() {
            return Err(ParseQuantityError::new(
                "quantity is outside the representable range",
            ));
        }

        if exponent == 1 {
            return Ok(Self {
                si,
                dimension,
                kind: self.kind,
                unit_hint: None,
            });
        }

        Ok(Self::from_si(si, dimension))
    }

    /// Take the principal square root of a non-negative linear dynamic quantity, requiring
    /// every dimension exponent to be even.
    ///
    /// # Errors
    /// Returns [`ParseQuantityError`] if `self` is a point quantity, its SI value is negative
    /// or non-finite, or any base dimension exponent is odd.
    pub fn try_sqrt(&self) -> Result<Self, ParseQuantityError> {
        if self.is_point() {
            return Err(ParseQuantityError::new(
                "cannot take square root of a point quantity dynamically",
            ));
        }

        if !self.si.is_finite() || self.si < 0.0 {
            return Err(ParseQuantityError::new(
                "cannot take square root of a negative or non-finite quantity",
            ));
        }

        let mut exponents = self.dimension.to_exponents();
        for exp in &mut exponents {
            if *exp % 2 != 0 {
                return Err(ParseQuantityError::new(
                    "cannot take square root of a quantity with odd dimension exponents",
                ));
            }
            *exp /= 2;
        }

        let si = if self.si == 0.0 {
            0.0
        } else {
            broomstick_core::Elementary::sqrt(self.si)
        };

        Ok(Self::from_si(si, Dimension::from_exponents(exponents)))
    }

    /// Take the multiplicative reciprocal `1 / self` of a non-zero linear dynamic quantity.
    ///
    /// # Errors
    /// Returns [`ParseQuantityError`] if `self` is a point quantity, its SI value is zero or
    /// non-finite, the reciprocal overflows `f64`, or negating any dimension exponent overflows `i16`.
    pub fn try_recip(&self) -> Result<Self, ParseQuantityError> {
        if self.is_point() {
            return Err(ParseQuantityError::new(
                "cannot take reciprocal of a point quantity dynamically",
            ));
        }

        if !self.si.is_finite() || self.si == 0.0 {
            return Err(ParseQuantityError::new(
                "cannot take reciprocal of zero or a non-finite quantity",
            ));
        }

        let si = 1.0 / self.si;
        if !si.is_finite() {
            return Err(ParseQuantityError::new(
                "quantity is outside the representable range",
            ));
        }

        let dimension = self.dimension.power(-1)?;

        Ok(Self::from_si(si, dimension))
    }

    /// Scale by a dimensionless scalar factor.
    #[inline]
    pub fn scale(&self, factor: f64) -> Self {
        Self {
            si: self.si * factor,
            dimension: self.dimension,
            kind: self.kind,
            unit_hint: self.unit_hint.clone(),
        }
    }

    /// Engineering display wrapper using the canonical symbol for this kind (or empty string if unknown).
    pub fn display_si(&self) -> DisplaySi {
        let symbol = self.kind.map(QuantityKind::display_symbol).unwrap_or("");
        DisplaySi::new(self.si, symbol)
    }

    /// Parse a UCUM (`c/s`) quantity string (linear or offset temperature) into a [`DynQuantity`].
    ///
    /// # Errors
    /// Returns [`ParseQuantityError`] if `text` is not a valid UCUM quantity literal or falls
    /// outside the representable range.
    pub fn parse_ucum(text: &str) -> Result<Self, ParseQuantityError> {
        crate::ucum::parse_ucum_dyn(text)
    }

    /// Format this dynamic quantity as a round-trippable UCUM (`c/s`) string.
    ///
    /// # Errors
    /// Returns [`ParseQuantityError`] if the underlying SI value is not finite.
    pub fn to_ucum_string(&self) -> Result<String, ParseQuantityError> {
        crate::ucum::format_ucum_dyn(self)
    }

    /// Format as a lossless ASCII wire string suitable for persistence and re-parsing.
    ///
    /// # Errors
    /// Returns an error message if the underlying SI value is not finite.
    pub fn to_wire_string(&self) -> Result<String, &'static str> {
        if !self.si.is_finite() {
            return Err("cannot format a non-finite dynamic quantity");
        }
        if let Some(kind) = self.kind {
            if kind.wire_prefixable() {
                return crate::format_ascii_prefixed(self.si, kind.wire_base_unit());
            }
            let v = crate::format::normalize_zero(self.si);
            return Ok(format!("{v} {}", kind.wire_base_unit()));
        }
        let v = crate::format::normalize_zero(self.si);
        Ok(format!("{v} {}", canonical_si_expr(self.dimension)))
    }

    fn unit_label(&self) -> String {
        if let Some(kind) = self.kind {
            kind.wire_base_unit().to_owned()
        } else if let Some(hint) = &self.unit_hint {
            hint.clone()
        } else {
            canonical_si_expr(self.dimension)
        }
    }
}

fn canonical_si_expr(dimension: Dimension) -> String {
    const SYMBOLS: [&str; 8] = ["m", "mol", "s", "kg", "K", "A", "rad", "cd"];
    let exp = dimension.to_exponents();
    let mut parts = Vec::new();
    for (sym, &p) in SYMBOLS.iter().zip(&exp) {
        if p == 1 {
            parts.push((*sym).to_owned());
        } else if p != 0 {
            parts.push(format!("{sym}^{p}"));
        }
    }
    if parts.is_empty() {
        "1".to_owned()
    } else {
        parts.join("*")
    }
}

impl fmt::Display for DynQuantity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.to_wire_string() {
            Ok(text) => f.write_str(&text),
            Err(_) => f.write_str("—"),
        }
    }
}

impl FromStr for DynQuantity {
    type Err = ParseQuantityError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        Self::parse(text)
    }
}

impl<K: LinearKind> From<Quantity<K, f64>> for DynQuantity
where
    Quantity<K, f64>: PrefixedUnit,
{
    #[inline]
    fn from(value: Quantity<K, f64>) -> Self {
        Self::from_quantity(value)
    }
}

impl<K: LinearKind> From<Quantity<K, f32>> for DynQuantity
where
    Quantity<K, f32>: PrefixedUnit,
{
    #[inline]
    fn from(value: Quantity<K, f32>) -> Self {
        Self::from_quantity(value)
    }
}

impl<K: LinearKind> TryFrom<DynQuantity> for Quantity<K, f64>
where
    Quantity<K, f64>: PrefixedUnit,
{
    type Error = ParseQuantityError;

    #[inline]
    fn try_from(value: DynQuantity) -> Result<Self, Self::Error> {
        value.try_as()
    }
}

impl<K: LinearKind> TryFrom<&DynQuantity> for Quantity<K, f64>
where
    Quantity<K, f64>: PrefixedUnit,
{
    type Error = ParseQuantityError;

    #[inline]
    fn try_from(value: &DynQuantity) -> Result<Self, Self::Error> {
        value.try_as()
    }
}

impl<K: LinearKind> TryFrom<DynQuantity> for Quantity<K, f32>
where
    Quantity<K, f32>: PrefixedUnit,
{
    type Error = ParseQuantityError;

    #[inline]
    fn try_from(value: DynQuantity) -> Result<Self, Self::Error> {
        value.try_as()
    }
}

impl<K: LinearKind> TryFrom<&DynQuantity> for Quantity<K, f32>
where
    Quantity<K, f32>: PrefixedUnit,
{
    type Error = ParseQuantityError;

    #[inline]
    fn try_from(value: &DynQuantity) -> Result<Self, Self::Error> {
        value.try_as()
    }
}

macro_rules! impl_point_dyn_conversions {
    ($ty:ident, $from_fn:ident, $try_as_fn:ident) => {
        impl From<$ty<f64>> for DynQuantity {
            #[inline]
            fn from(value: $ty<f64>) -> Self {
                Self::$from_fn(value)
            }
        }

        impl From<$ty<f32>> for DynQuantity {
            #[inline]
            fn from(value: $ty<f32>) -> Self {
                Self::$from_fn(value)
            }
        }

        impl TryFrom<DynQuantity> for $ty<f64> {
            type Error = ParseQuantityError;

            #[inline]
            fn try_from(value: DynQuantity) -> Result<Self, Self::Error> {
                value.$try_as_fn()
            }
        }

        impl TryFrom<&DynQuantity> for $ty<f64> {
            type Error = ParseQuantityError;

            #[inline]
            fn try_from(value: &DynQuantity) -> Result<Self, Self::Error> {
                value.$try_as_fn()
            }
        }

        impl TryFrom<DynQuantity> for $ty<f32> {
            type Error = ParseQuantityError;

            #[inline]
            fn try_from(value: DynQuantity) -> Result<Self, Self::Error> {
                value.$try_as_fn()
            }
        }

        impl TryFrom<&DynQuantity> for $ty<f32> {
            type Error = ParseQuantityError;

            #[inline]
            fn try_from(value: &DynQuantity) -> Result<Self, Self::Error> {
                value.$try_as_fn()
            }
        }
    };
}

impl_point_dyn_conversions!(Temperature, from_temperature, try_as_temperature);
impl_point_dyn_conversions!(
    AbsolutePressure,
    from_absolute_pressure,
    try_as_absolute_pressure
);
impl_point_dyn_conversions!(GaugePressure, from_gauge_pressure, try_as_gauge_pressure);

#[cfg(feature = "serde")]
impl serde::Serialize for DynQuantity {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let wire = self.to_wire_string().map_err(serde::ser::Error::custom)?;
        serializer.serialize_str(&wire)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for DynQuantity {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        crate::serde_support::deserialize(deserializer, "dynamic physical quantity")
    }
}

// Compile-time witness that TypeId lookup aligns with QuantityKind::type_id.
const _: fn() -> TypeId = TypeId::of::<crate::f64::Voltage>;
