//! Unified Code for Units of Measure (UCUM) case-sensitive (`c/s`) parser and formatter.
//!
//! Implements strict case-sensitive UCUM unit parsing, curly-brace `{...}` annotation handling,
//! decimal SI and binary prefixes restricted to prefixable atoms, compound `.` / `/` / signed
//! exponent expressions, typed quantity and temperature parsing, dynamic quantity interop, and
//! lossless UCUM formatting.

#![cfg(feature = "alloc")]

use alloc::borrow::{Cow, ToOwned};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use broomstick_core::Elementary;

use crate::conversion::LinearScale;
use crate::dimension::Dimension;
use crate::{DynQuantity, ParseQuantityError, PrefixedUnit, QuantityKind, RealScalar, Temperature};

/// A parsed UCUM case-sensitive (`c/s`) unit expression with its SI conversion metadata.
#[derive(Clone, Debug, PartialEq)]
pub struct ParsedUcumUnit {
    dimension: Dimension,
    scale: f64,
    inv_scale: Option<f64>,
    offset: Option<f64>,
    kind: Option<QuantityKind>,
    canonical_code: String,
}

impl ParsedUcumUnit {
    /// Physical dimension of this UCUM unit expression.
    #[inline]
    pub const fn dimension(&self) -> Dimension {
        self.dimension
    }

    /// Multiplicative conversion factor converting readings in this unit to coherent SI.
    #[inline]
    pub const fn scale(&self) -> f64 {
        self.scale
    }

    /// Exact decimal divisor for sub-unit power-of-ten scales, when representable exactly in `f64`.
    #[inline]
    pub const fn inv_scale(&self) -> Option<f64> {
        self.inv_scale
    }

    /// Additive SI offset (in kelvin) for temperature point units (`K`, `Cel`, `[degF]`).
    #[inline]
    pub const fn offset(&self) -> Option<f64> {
        self.offset
    }

    /// Nominal [`QuantityKind`] preserved from a single named UCUM unit, if any.
    #[inline]
    pub const fn kind(&self) -> Option<QuantityKind> {
        self.kind
    }

    /// Normalized annotation-free UCUM `c/s` code string for this unit expression.
    #[inline]
    pub fn canonical_code(&self) -> &str {
        &self.canonical_code
    }

    /// Return `true` if this unit denotes an absolute temperature point (`K`, `Cel`, or `[degF]`).
    #[inline]
    pub const fn is_temperature_point(&self) -> bool {
        self.offset.is_some()
    }

    /// Convert a numeric reading in this UCUM unit into its coherent SI value.
    #[inline]
    pub fn to_si(&self, value: f64) -> f64 {
        let linear = LinearScale::from_factors((self.scale, self.inv_scale));
        let scaled = linear.apply(value);

        match self.offset {
            Some(offset) if offset != 0.0 => scaled + offset,
            _ => scaled,
        }
    }

    /// Convert a coherent SI value into a reading expressed in this UCUM unit.
    #[inline]
    pub fn from_si(&self, si: f64) -> f64 {
        let linear = LinearScale::from_factors((self.scale, self.inv_scale));
        let shifted = match self.offset {
            Some(offset) if offset != 0.0 => si - offset,
            _ => si,
        };

        linear.inverse().apply(shifted)
    }
}

/// Inline stack buffer avoiding intermediate heap allocations when assembling UCUM
/// `canonical_code` expressions up to 48 bytes.
#[derive(Clone, Debug)]
enum SmallCanonicalBuf {
    Inline { buf: [u8; 48], len: u8 },
    Heap(String),
}

impl SmallCanonicalBuf {
    #[inline]
    const fn empty() -> Self {
        Self::Inline {
            buf: [0; 48],
            len: 0,
        }
    }

    #[inline]
    fn from_str_inline(s: &str) -> Self {
        let bytes = s.as_bytes();
        if bytes.len() <= 48 {
            let mut buf = [0_u8; 48];
            buf[..bytes.len()].copy_from_slice(bytes);
            Self::Inline {
                buf,
                len: bytes.len() as u8,
            }
        } else {
            Self::Heap(s.to_owned())
        }
    }

    #[inline]
    fn as_str(&self) -> &str {
        match self {
            Self::Inline { buf, len } => {
                core::str::from_utf8(&buf[..usize::from(*len)]).unwrap_or("")
            }
            Self::Heap(s) => s.as_str(),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Inline { len, .. } => usize::from(*len),
            Self::Heap(s) => s.len(),
        }
    }

    #[inline]
    fn clear(&mut self) {
        match self {
            Self::Inline { len, .. } => *len = 0,
            Self::Heap(s) => s.clear(),
        }
    }

    #[inline]
    fn push_byte(&mut self, b: u8) {
        match self {
            Self::Inline { buf, len } => {
                let n = usize::from(*len);
                if n < 48 {
                    buf[n] = b;
                    *len = (n + 1) as u8;
                } else {
                    let mut s = String::with_capacity(64);
                    if let Ok(prefix) = core::str::from_utf8(&buf[..n]) {
                        s.push_str(prefix);
                    }
                    s.push(b as char);
                    *self = Self::Heap(s);
                }
            }
            Self::Heap(s) => s.push(b as char),
        }
    }

    #[inline]
    fn push_str(&mut self, text: &str) {
        let bytes = text.as_bytes();
        match self {
            Self::Inline { buf, len } => {
                let n = usize::from(*len);
                if n + bytes.len() <= 48 {
                    buf[n..n + bytes.len()].copy_from_slice(bytes);
                    *len = (n + bytes.len()) as u8;
                } else {
                    let mut s = String::with_capacity((n + bytes.len()).max(64));
                    if let Ok(prefix) = core::str::from_utf8(&buf[..n]) {
                        s.push_str(prefix);
                    }
                    s.push_str(text);
                    *self = Self::Heap(s);
                }
            }
            Self::Heap(s) => s.push_str(text),
        }
    }

    #[inline]
    fn push_i16(&mut self, value: i16) {
        let mut digits = [0_u8; 6];
        let mut mag = value.unsigned_abs();
        let mut idx = digits.len();

        if mag == 0 {
            self.push_byte(b'0');
            return;
        }

        while mag > 0 {
            idx -= 1;
            digits[idx] = b'0' + (mag % 10) as u8;
            mag /= 10;
        }

        if value < 0 {
            idx -= 1;
            digits[idx] = b'-';
        }

        if let Ok(s) = core::str::from_utf8(&digits[idx..]) {
            self.push_str(s);
        }
    }

    #[inline]
    fn into_string(self) -> String {
        match self {
            Self::Inline { buf, len } => {
                if len == 0 {
                    String::new()
                } else {
                    core::str::from_utf8(&buf[..usize::from(len)])
                        .unwrap_or("")
                        .to_owned()
                }
            }
            Self::Heap(s) => s,
        }
    }
}

/// Internal parser representation carrying annotation/grouping flags alongside unit metadata.
#[derive(Clone, Debug)]
struct UcumTerm {
    dimension: Dimension,
    scale: f64,
    inv_scale: Option<f64>,
    offset: Option<f64>,
    kind: Option<QuantityKind>,
    canonical_code: SmallCanonicalBuf,
    is_annotation: bool,
    is_compound: bool,
}

impl UcumTerm {
    #[inline]
    fn unity<const BUILD_CANONICAL: bool>(is_annotation: bool) -> Self {
        Self {
            dimension: Dimension::DIMENSIONLESS,
            scale: 1.0,
            inv_scale: None,
            offset: None,
            kind: None,
            canonical_code: if BUILD_CANONICAL {
                SmallCanonicalBuf::from_str_inline("1")
            } else {
                SmallCanonicalBuf::empty()
            },
            is_annotation,
            is_compound: false,
        }
    }

    #[inline]
    fn into_parsed(self) -> ParsedUcumUnit {
        ParsedUcumUnit {
            dimension: self.dimension,
            scale: self.scale,
            inv_scale: self.inv_scale,
            offset: self.offset,
            kind: self.kind,
            canonical_code: self.canonical_code.into_string(),
        }
    }

    fn combine<const BUILD_CANONICAL: bool>(
        mut self,
        other: Self,
        divide: bool,
    ) -> Result<Self, ParseQuantityError> {
        if self.offset.is_some_and(|o| o != 0.0) || other.offset.is_some_and(|o| o != 0.0) {
            return Err(ParseQuantityError::new(
                "offset temperature unit cannot be used in a compound UCUM expression",
            ));
        }

        let (scale, inv_scale) = crate::unit::combine_scales(
            (self.scale, self.inv_scale),
            (other.scale, other.inv_scale),
            divide,
        );

        if !scale.is_finite() || scale <= 0.0 {
            return Err(ParseQuantityError::new(
                "UCUM unit scale is outside the representable range",
            ));
        }

        let dimension = self
            .dimension
            .combine(other.dimension, if divide { -1 } else { 1 })?;

        let kind = if other.dimension == Dimension::DIMENSIONLESS && other.kind.is_none() {
            if self.offset == Some(0.0) {
                None
            } else {
                self.kind
            }
        } else if !divide && self.dimension == Dimension::DIMENSIONLESS && self.kind.is_none() {
            if other.offset == Some(0.0) {
                None
            } else {
                other.kind
            }
        } else {
            None
        };

        let (canonical_code, is_compound) = if BUILD_CANONICAL {
            if other.is_annotation {
                (self.canonical_code, self.is_compound)
            } else if !divide && self.is_annotation {
                (other.canonical_code, other.is_compound)
            } else if divide {
                if other.is_compound {
                    self.canonical_code.push_str("/(");
                    self.canonical_code.push_str(other.canonical_code.as_str());
                    self.canonical_code.push_byte(b')');
                } else {
                    self.canonical_code.push_byte(b'/');
                    self.canonical_code.push_str(other.canonical_code.as_str());
                }
                (self.canonical_code, true)
            } else {
                self.canonical_code.push_byte(b'.');
                self.canonical_code.push_str(other.canonical_code.as_str());
                (self.canonical_code, true)
            }
        } else {
            (SmallCanonicalBuf::empty(), !other.is_annotation)
        };

        Ok(Self {
            dimension,
            scale,
            inv_scale,
            offset: None,
            kind,
            canonical_code,
            is_annotation: false,
            is_compound,
        })
    }

    fn power<const BUILD_CANONICAL: bool>(
        mut self,
        exponent: i16,
    ) -> Result<Self, ParseQuantityError> {
        if self.offset.is_some_and(|o| o != 0.0) {
            return Err(ParseQuantityError::new(
                "offset temperature unit cannot be raised to a power in UCUM",
            ));
        }

        let (scale, inv_scale) = if exponent == 0 {
            (1.0, None)
        } else if exponent == 1 {
            (self.scale, self.inv_scale)
        } else if exponent > 0 {
            if let Some(inv) = self.inv_scale {
                let p = Elementary::powi(inv, i32::from(exponent));
                if p <= 1e22 && crate::unit::is_exact_pow10_f64(p) {
                    (1.0 / p, Some(p))
                } else {
                    (Elementary::powi(self.scale, i32::from(exponent)), None)
                }
            } else {
                (Elementary::powi(self.scale, i32::from(exponent)), None)
            }
        } else if let Some(inv) = self.inv_scale {
            (Elementary::powi(inv, -i32::from(exponent)), None)
        } else if crate::unit::is_exact_pow10_f64(self.scale) {
            let p = Elementary::powi(self.scale, -i32::from(exponent));
            if p <= 1e22 && crate::unit::is_exact_pow10_f64(p) {
                (1.0 / p, Some(p))
            } else {
                (Elementary::powi(self.scale, i32::from(exponent)), None)
            }
        } else {
            (Elementary::powi(self.scale, i32::from(exponent)), None)
        };

        if !scale.is_finite() || scale <= 0.0 {
            return Err(ParseQuantityError::new(
                "UCUM unit scale is outside the representable range",
            ));
        }

        let dimension = self.dimension.power(exponent)?;

        let (kind, offset) = if exponent == 1 {
            (self.kind, self.offset)
        } else {
            (None, None)
        };

        let canonical_code = if BUILD_CANONICAL {
            if exponent == 0 {
                self.canonical_code.clear();
                self.canonical_code.push_byte(b'1');
                self.canonical_code
            } else if exponent == 1 {
                self.canonical_code
            } else if self.is_compound {
                let mut buf = if self.canonical_code.len() + 8 <= 48 {
                    SmallCanonicalBuf::empty()
                } else {
                    SmallCanonicalBuf::Heap(String::with_capacity(self.canonical_code.len() + 8))
                };
                buf.push_byte(b'(');
                buf.push_str(self.canonical_code.as_str());
                buf.push_byte(b')');
                buf.push_i16(exponent);
                buf
            } else {
                self.canonical_code.push_i16(exponent);
                self.canonical_code
            }
        } else {
            SmallCanonicalBuf::empty()
        };

        Ok(Self {
            dimension,
            scale,
            inv_scale,
            offset,
            kind,
            canonical_code,
            is_annotation: false,
            is_compound: false,
        })
    }
}

/// Case-sensitive UCUM SI decimal prefix entry (`da` precedes `d` for longest-match splitting).
struct DecimalPrefix {
    code: &'static str,
    exponent: i16,
    factor: f64,
}

const DECIMAL_PREFIXES: &[DecimalPrefix] = &[
    DecimalPrefix {
        code: "da",
        exponent: 1,
        factor: 1e1,
    },
    DecimalPrefix {
        code: "Q",
        exponent: 30,
        factor: 1e30,
    },
    DecimalPrefix {
        code: "R",
        exponent: 27,
        factor: 1e27,
    },
    DecimalPrefix {
        code: "Y",
        exponent: 24,
        factor: 1e24,
    },
    DecimalPrefix {
        code: "Z",
        exponent: 21,
        factor: 1e21,
    },
    DecimalPrefix {
        code: "E",
        exponent: 18,
        factor: 1e18,
    },
    DecimalPrefix {
        code: "P",
        exponent: 15,
        factor: 1e15,
    },
    DecimalPrefix {
        code: "T",
        exponent: 12,
        factor: 1e12,
    },
    DecimalPrefix {
        code: "G",
        exponent: 9,
        factor: 1e9,
    },
    DecimalPrefix {
        code: "M",
        exponent: 6,
        factor: 1e6,
    },
    DecimalPrefix {
        code: "k",
        exponent: 3,
        factor: 1e3,
    },
    DecimalPrefix {
        code: "h",
        exponent: 2,
        factor: 1e2,
    },
    DecimalPrefix {
        code: "d",
        exponent: -1,
        factor: 1e-1,
    },
    DecimalPrefix {
        code: "c",
        exponent: -2,
        factor: 1e-2,
    },
    DecimalPrefix {
        code: "m",
        exponent: -3,
        factor: 1e-3,
    },
    DecimalPrefix {
        code: "u",
        exponent: -6,
        factor: 1e-6,
    },
    DecimalPrefix {
        code: "n",
        exponent: -9,
        factor: 1e-9,
    },
    DecimalPrefix {
        code: "p",
        exponent: -12,
        factor: 1e-12,
    },
    DecimalPrefix {
        code: "f",
        exponent: -15,
        factor: 1e-15,
    },
    DecimalPrefix {
        code: "a",
        exponent: -18,
        factor: 1e-18,
    },
    DecimalPrefix {
        code: "z",
        exponent: -21,
        factor: 1e-21,
    },
    DecimalPrefix {
        code: "y",
        exponent: -24,
        factor: 1e-24,
    },
    DecimalPrefix {
        code: "r",
        exponent: -27,
        factor: 1e-27,
    },
    DecimalPrefix {
        code: "q",
        exponent: -30,
        factor: 1e-30,
    },
];

/// Binary IEC/UCUM prefix entry restricted to information atoms (`bit`, `By`).
struct BinaryPrefix {
    code: &'static str,
    factor: f64,
}

const BINARY_PREFIXES: &[BinaryPrefix] = &[
    BinaryPrefix {
        code: "Ki",
        factor: 1_024.0,
    },
    BinaryPrefix {
        code: "Mi",
        factor: 1_048_576.0,
    },
    BinaryPrefix {
        code: "Gi",
        factor: 1_073_741_824.0,
    },
    BinaryPrefix {
        code: "Ti",
        factor: 1_099_511_627_776.0,
    },
];

struct UcumAtom {
    code: &'static str,
    dimension: Dimension,
    scale: f64,
    exact_pow10: Option<i16>,
    offset: Option<f64>,
    metric: bool,
    binary_prefixable: bool,
    kind: Option<QuantityKind>,
}

const fn metric_si(code: &'static str, dimension: Dimension, kind: QuantityKind) -> UcumAtom {
    UcumAtom {
        code,
        dimension,
        scale: 1.0,
        exact_pow10: Some(0),
        offset: None,
        metric: true,
        binary_prefixable: false,
        kind: Some(kind),
    }
}

const fn metric_pow10(
    code: &'static str,
    dimension: Dimension,
    scale: f64,
    pow10: i16,
    kind: QuantityKind,
) -> UcumAtom {
    UcumAtom {
        code,
        dimension,
        scale,
        exact_pow10: Some(pow10),
        offset: None,
        metric: true,
        binary_prefixable: false,
        kind: Some(kind),
    }
}

const fn non_metric(
    code: &'static str,
    dimension: Dimension,
    scale: f64,
    exact_pow10: Option<i16>,
    kind: Option<QuantityKind>,
) -> UcumAtom {
    UcumAtom {
        code,
        dimension,
        scale,
        exact_pow10,
        offset: None,
        metric: false,
        binary_prefixable: false,
        kind,
    }
}

/// Comprehensive UCUM case-sensitive (`c/s`) atom table.
const ATOMS: &[UcumAtom] = &[
    // Base & SI coherent derived units (metric)
    metric_si("m", Dimension::LENGTH, QuantityKind::Length),
    metric_si("s", Dimension::TIME, QuantityKind::Time),
    metric_pow10("g", Dimension::MASS, 1e-3, -3, QuantityKind::Mass),
    metric_si("rad", Dimension::ANGLE, QuantityKind::Angle),
    metric_si("sr", Dimension::SOLID_ANGLE, QuantityKind::SolidAngle),
    UcumAtom {
        code: "K",
        dimension: Dimension::TEMPERATURE,
        scale: 1.0,
        exact_pow10: Some(0),
        offset: Some(0.0),
        metric: true,
        binary_prefixable: false,
        kind: Some(QuantityKind::Temperature),
    },
    metric_si("C", Dimension::CHARGE, QuantityKind::Charge),
    metric_si(
        "cd",
        Dimension::LUMINOUS_INTENSITY,
        QuantityKind::LuminousIntensity,
    ),
    metric_si("mol", Dimension::AMOUNT, QuantityKind::AmountOfSubstance),
    metric_si("Hz", Dimension::INVERSE_TIME, QuantityKind::InverseTime),
    metric_si("N", Dimension::FORCE, QuantityKind::Force),
    metric_si("Pa", Dimension::PRESSURE, QuantityKind::Pressure),
    metric_si("J", Dimension::ENERGY, QuantityKind::Energy),
    metric_si("W", Dimension::POWER, QuantityKind::Power),
    metric_si("A", Dimension::CURRENT, QuantityKind::Current),
    metric_si("V", Dimension::VOLTAGE, QuantityKind::Voltage),
    metric_si("F", Dimension::CAPACITANCE, QuantityKind::Capacitance),
    metric_si("Ohm", Dimension::RESISTANCE, QuantityKind::Resistance),
    metric_si(
        "S",
        Dimension::ELECTRICAL_CONDUCTANCE,
        QuantityKind::ElectricalConductance,
    ),
    metric_si("Wb", Dimension::MAGNETIC_FLUX, QuantityKind::MagneticFlux),
    metric_si(
        "T",
        Dimension::MAGNETIC_FLUX_DENSITY,
        QuantityKind::MagneticFluxDensity,
    ),
    metric_si("H", Dimension::INDUCTANCE, QuantityKind::Inductance),
    metric_si("lm", Dimension::LUMINOUS_FLUX, QuantityKind::LuminousFlux),
    metric_si("lx", Dimension::ILLUMINANCE, QuantityKind::Illuminance),
    metric_si("Bq", Dimension::INVERSE_TIME, QuantityKind::Activity),
    metric_si(
        "Gy",
        Dimension::VELOCITY_SQUARED,
        QuantityKind::AbsorbedDose,
    ),
    metric_si(
        "Sv",
        Dimension::VELOCITY_SQUARED,
        QuantityKind::EquivalentDose,
    ),
    metric_si(
        "kat",
        Dimension::CATALYTIC_ACTIVITY,
        QuantityKind::CatalyticActivity,
    ),
    // Metric non-coherent SI-accepted & CGS units
    metric_pow10("L", Dimension::VOLUME, 1e-3, -3, QuantityKind::Volume),
    metric_pow10("l", Dimension::VOLUME, 1e-3, -3, QuantityKind::Volume),
    metric_pow10("bar", Dimension::PRESSURE, 1e5, 5, QuantityKind::Pressure),
    UcumAtom {
        code: "eV",
        dimension: Dimension::ENERGY,
        scale: 1.602_176_634e-19,
        exact_pow10: None,
        offset: None,
        metric: true,
        binary_prefixable: false,
        kind: Some(QuantityKind::Energy),
    },
    metric_pow10("t", Dimension::MASS, 1e3, 3, QuantityKind::Mass),
    UcumAtom {
        code: "u",
        dimension: Dimension::MASS,
        scale: 1.660_539_068_92e-27,
        exact_pow10: None,
        offset: None,
        metric: true,
        binary_prefixable: false,
        kind: Some(QuantityKind::Mass),
    },
    metric_pow10("dyn", Dimension::FORCE, 1e-5, -5, QuantityKind::Force),
    metric_pow10("erg", Dimension::ENERGY, 1e-7, -7, QuantityKind::Energy),
    metric_pow10(
        "P",
        Dimension::DYNAMIC_VISCOSITY,
        0.1,
        -1,
        QuantityKind::DynamicViscosity,
    ),
    metric_pow10(
        "St",
        Dimension::THERMAL_DIFFUSIVITY,
        1e-4,
        -4,
        QuantityKind::KinematicViscosity,
    ),
    metric_pow10(
        "G",
        Dimension::MAGNETIC_FLUX_DENSITY,
        1e-4,
        -4,
        QuantityKind::MagneticFluxDensity,
    ),
    metric_pow10(
        "Mx",
        Dimension::MAGNETIC_FLUX,
        1e-8,
        -8,
        QuantityKind::MagneticFlux,
    ),
    UcumAtom {
        code: "Oe",
        dimension: Dimension::MAGNETIC_FIELD_STRENGTH,
        scale: 1_000.0 / (4.0 * core::f64::consts::PI),
        exact_pow10: None,
        offset: None,
        metric: true,
        binary_prefixable: false,
        kind: Some(QuantityKind::MagneticFieldStrength),
    },
    non_metric(
        "Ao",
        Dimension::LENGTH,
        1e-10,
        Some(-10),
        Some(QuantityKind::Length),
    ),
    // Information units accepting both decimal SI and binary (Ki, Mi, Gi, Ti) prefixes
    UcumAtom {
        code: "bit",
        dimension: Dimension::DIMENSIONLESS,
        scale: 1.0,
        exact_pow10: Some(0),
        offset: None,
        metric: true,
        binary_prefixable: true,
        kind: None,
    },
    UcumAtom {
        code: "By",
        dimension: Dimension::DIMENSIONLESS,
        scale: 8.0,
        exact_pow10: None,
        offset: None,
        metric: true,
        binary_prefixable: true,
        kind: None,
    },
    // Offset temperature units (non-compoundable)
    UcumAtom {
        code: "Cel",
        dimension: Dimension::TEMPERATURE,
        scale: 1.0,
        exact_pow10: Some(0),
        offset: Some(273.15),
        metric: false,
        binary_prefixable: false,
        kind: Some(QuantityKind::Temperature),
    },
    UcumAtom {
        code: "[degF]",
        dimension: Dimension::TEMPERATURE,
        scale: 5.0 / 9.0,
        exact_pow10: None,
        offset: Some(45_967.0 / 180.0),
        metric: false,
        binary_prefixable: false,
        kind: Some(QuantityKind::Temperature),
    },
    // Non-metric & bracketed UCUM codes
    non_metric("1", Dimension::DIMENSIONLESS, 1.0, Some(0), None),
    non_metric(
        "%",
        Dimension::DIMENSIONLESS,
        1e-2,
        Some(-2),
        Some(QuantityKind::Ratio),
    ),
    non_metric(
        "[ppth]",
        Dimension::DIMENSIONLESS,
        1e-3,
        Some(-3),
        Some(QuantityKind::Ratio),
    ),
    non_metric(
        "[ppm]",
        Dimension::DIMENSIONLESS,
        1e-6,
        Some(-6),
        Some(QuantityKind::Ratio),
    ),
    non_metric(
        "[ppb]",
        Dimension::DIMENSIONLESS,
        1e-9,
        Some(-9),
        Some(QuantityKind::Ratio),
    ),
    non_metric(
        "[pptr]",
        Dimension::DIMENSIONLESS,
        1e-12,
        Some(-12),
        Some(QuantityKind::Ratio),
    ),
    non_metric("min", Dimension::TIME, 60.0, None, Some(QuantityKind::Time)),
    non_metric(
        "h",
        Dimension::TIME,
        3_600.0,
        None,
        Some(QuantityKind::Time),
    ),
    non_metric(
        "d",
        Dimension::TIME,
        86_400.0,
        None,
        Some(QuantityKind::Time),
    ),
    non_metric(
        "a",
        Dimension::TIME,
        31_557_600.0,
        None,
        Some(QuantityKind::Time),
    ),
    non_metric(
        "deg",
        Dimension::ANGLE,
        core::f64::consts::PI / 180.0,
        None,
        Some(QuantityKind::Angle),
    ),
    non_metric(
        "'",
        Dimension::ANGLE,
        core::f64::consts::PI / 10_800.0,
        None,
        Some(QuantityKind::Angle),
    ),
    non_metric(
        "''",
        Dimension::ANGLE,
        core::f64::consts::PI / 648_000.0,
        None,
        Some(QuantityKind::Angle),
    ),
    non_metric(
        "gon",
        Dimension::ANGLE,
        core::f64::consts::PI / 200.0,
        None,
        Some(QuantityKind::Angle),
    ),
    non_metric(
        "[pi]",
        Dimension::DIMENSIONLESS,
        core::f64::consts::PI,
        None,
        None,
    ),
    non_metric(
        "atm",
        Dimension::PRESSURE,
        101_325.0,
        None,
        Some(QuantityKind::Pressure),
    ),
    non_metric(
        "[in_i]",
        Dimension::LENGTH,
        0.0254,
        None,
        Some(QuantityKind::Length),
    ),
    non_metric(
        "[ft_i]",
        Dimension::LENGTH,
        0.3048,
        None,
        Some(QuantityKind::Length),
    ),
    non_metric(
        "[yd_i]",
        Dimension::LENGTH,
        0.9144,
        None,
        Some(QuantityKind::Length),
    ),
    non_metric(
        "[mi_i]",
        Dimension::LENGTH,
        1_609.344,
        None,
        Some(QuantityKind::Length),
    ),
    non_metric(
        "[nmi_i]",
        Dimension::LENGTH,
        1_852.0,
        None,
        Some(QuantityKind::Length),
    ),
    non_metric(
        "[kn_i]",
        Dimension::VELOCITY,
        1_852.0 / 3_600.0,
        None,
        Some(QuantityKind::Velocity),
    ),
    non_metric(
        "[mil_i]",
        Dimension::LENGTH,
        25.4e-6,
        None,
        Some(QuantityKind::Length),
    ),
    non_metric(
        "[lb_av]",
        Dimension::MASS,
        0.453_592_37,
        None,
        Some(QuantityKind::Mass),
    ),
    non_metric(
        "[lbf_av]",
        Dimension::FORCE,
        4.448_221_615_260_5,
        None,
        Some(QuantityKind::Force),
    ),
    non_metric(
        "[psi]",
        Dimension::PRESSURE,
        8_896_443_230_521.0 / 1_290_320_000.0,
        None,
        Some(QuantityKind::Pressure),
    ),
    non_metric(
        "[Btu_IT]",
        Dimension::ENERGY,
        1_055.055_852_62,
        None,
        Some(QuantityKind::Energy),
    ),
    non_metric(
        "[HP]",
        Dimension::POWER,
        37_284_993_579_113_511.0 / 50_000_000_000_000.0,
        None,
        Some(QuantityKind::Power),
    ),
    non_metric(
        "[gal_us]",
        Dimension::VOLUME,
        0.003_785_411_784,
        None,
        Some(QuantityKind::Volume),
    ),
    non_metric(
        "[gal_br]",
        Dimension::VOLUME,
        0.004_546_09,
        None,
        Some(QuantityKind::Volume),
    ),
    non_metric(
        "[g]",
        Dimension::ACCELERATION,
        9.806_65,
        None,
        Some(QuantityKind::Acceleration),
    ),
    non_metric(
        "[c]",
        Dimension::VELOCITY,
        299_792_458.0,
        None,
        Some(QuantityKind::Velocity),
    ),
];

fn pow10_scale(exp: i16) -> (f64, Option<f64>) {
    if exp == 0 {
        return (1.0, None);
    }

    if let Some(inv) = crate::unit::inv_scale_for_exact_pow10(exp) {
        return (1.0 / inv, Some(inv));
    }

    if exp > 0
        && exp <= 22
        && let Some(mul) = crate::unit::pow10_exact(exp as u8)
    {
        return (mul, None);
    }

    let value = match exp {
        33 => 1e33,
        32 => 1e32,
        31 => 1e31,
        30 => 1e30,
        29 => 1e29,
        28 => 1e28,
        27 => 1e27,
        26 => 1e26,
        25 => 1e25,
        24 => 1e24,
        23 => 1e23,
        -23 => 1e-23,
        -24 => 1e-24,
        -25 => 1e-25,
        -26 => 1e-26,
        -27 => 1e-27,
        -28 => 1e-28,
        -29 => 1e-29,
        -30 => 1e-30,
        -31 => 1e-31,
        -32 => 1e-32,
        -33 => 1e-33,
        other => Elementary::powi(10.0_f64, i32::from(other)),
    };

    (value, None)
}

/// Compile-time lookup index of an atom code inside `ATOMS`.
const fn atom_index(code: &str) -> usize {
    let target = code.as_bytes();
    let mut i = 0;
    while i < ATOMS.len() {
        let cand = ATOMS[i].code.as_bytes();
        if cand.len() == target.len() {
            let mut j = 0;
            let mut eq = true;
            while j < cand.len() {
                if cand[j] != target[j] {
                    eq = false;
                    break;
                }
                j += 1;
            }
            if eq {
                return i;
            }
        }
        i += 1;
    }
    panic!("unknown UCUM atom code in compile-time table")
}

/// O(1) 1-byte ASCII atom index table (`0xFF` = not a single-byte atom).
const SINGLE_BYTE_ATOM_LUT: [u8; 128] = {
    let mut lut = [0xFFu8; 128];
    let mut i = 0;
    while i < ATOMS.len() {
        let bytes = ATOMS[i].code.as_bytes();
        if bytes.len() == 1 && bytes[0] < 128 {
            lut[bytes[0] as usize] = i as u8;
        }
        i += 1;
    }
    lut
};

/// O(1) 1-byte SI decimal prefix index table into `DECIMAL_PREFIXES` (`0xFF` = none).
const DECIMAL_PREFIX_LUT: [u8; 128] = {
    let mut lut = [0xFFu8; 128];
    let mut i = 0;
    while i < DECIMAL_PREFIXES.len() {
        let bytes = DECIMAL_PREFIXES[i].code.as_bytes();
        if bytes.len() == 1 && bytes[0] < 128 {
            lut[bytes[0] as usize] = i as u8;
        }
        i += 1;
    }
    lut
};

/// O(1) 256-byte LUT for unbracketed UCUM atom symbol bytes.
const UCUM_ATOM_BYTE_LUT: [bool; 256] = {
    let mut lut = [false; 256];
    let mut b = 0usize;
    while b < 256 {
        let c = b as u8;
        lut[b] = c.is_ascii_alphabetic() || matches!(c, b'%' | b'\'' | b'_');
        b += 1;
    }
    lut
};

#[inline]
fn find_atom(code: &str) -> Option<&'static UcumAtom> {
    let b = code.as_bytes();
    let idx = match b.len() {
        1 => {
            let ch = b[0];
            if ch < 128 {
                let slot = SINGLE_BYTE_ATOM_LUT[ch as usize];
                if slot != 0xFF {
                    return Some(&ATOMS[slot as usize]);
                }
            }
            return None;
        }
        2 => match b {
            b"sr" => const { atom_index("sr") },
            b"cd" => const { atom_index("cd") },
            b"Hz" => const { atom_index("Hz") },
            b"Pa" => const { atom_index("Pa") },
            b"Wb" => const { atom_index("Wb") },
            b"lm" => const { atom_index("lm") },
            b"lx" => const { atom_index("lx") },
            b"Bq" => const { atom_index("Bq") },
            b"Gy" => const { atom_index("Gy") },
            b"Sv" => const { atom_index("Sv") },
            b"eV" => const { atom_index("eV") },
            b"St" => const { atom_index("St") },
            b"Mx" => const { atom_index("Mx") },
            b"Oe" => const { atom_index("Oe") },
            b"Ao" => const { atom_index("Ao") },
            b"By" => const { atom_index("By") },
            b"''" => const { atom_index("''") },
            _ => return None,
        },
        3 => match b {
            b"rad" => const { atom_index("rad") },
            b"mol" => const { atom_index("mol") },
            b"Ohm" => const { atom_index("Ohm") },
            b"kat" => const { atom_index("kat") },
            b"bar" => const { atom_index("bar") },
            b"dyn" => const { atom_index("dyn") },
            b"erg" => const { atom_index("erg") },
            b"bit" => const { atom_index("bit") },
            b"Cel" => const { atom_index("Cel") },
            b"min" => const { atom_index("min") },
            b"deg" => const { atom_index("deg") },
            b"gon" => const { atom_index("gon") },
            b"atm" => const { atom_index("atm") },
            b"[g]" => const { atom_index("[g]") },
            b"[c]" => const { atom_index("[c]") },
            _ => return None,
        },
        4..=8 if b[0] == b'[' && b[b.len() - 1] == b']' => match b {
            b"[pi]" => const { atom_index("[pi]") },
            b"[HP]" => const { atom_index("[HP]") },
            b"[ppm]" => const { atom_index("[ppm]") },
            b"[ppb]" => const { atom_index("[ppb]") },
            b"[psi]" => const { atom_index("[psi]") },
            b"[degF]" => const { atom_index("[degF]") },
            b"[ppth]" => const { atom_index("[ppth]") },
            b"[pptr]" => const { atom_index("[pptr]") },
            b"[in_i]" => const { atom_index("[in_i]") },
            b"[ft_i]" => const { atom_index("[ft_i]") },
            b"[yd_i]" => const { atom_index("[yd_i]") },
            b"[mi_i]" => const { atom_index("[mi_i]") },
            b"[mil_i]" => const { atom_index("[mil_i]") },
            b"[nmi_i]" => const { atom_index("[nmi_i]") },
            b"[kn_i]" => const { atom_index("[kn_i]") },
            b"[lb_av]" => const { atom_index("[lb_av]") },
            b"[lbf_av]" => const { atom_index("[lbf_av]") },
            b"[Btu_IT]" => const { atom_index("[Btu_IT]") },
            b"[gal_us]" => const { atom_index("[gal_us]") },
            b"[gal_br]" => const { atom_index("[gal_br]") },
            _ => return None,
        },
        _ => return None,
    };
    Some(&ATOMS[idx])
}

#[inline]
fn resolve_atom_token<const BUILD_CANONICAL: bool>(
    token: &str,
) -> Result<UcumTerm, ParseQuantityError> {
    // 1. Exact atom match always takes precedence (e.g. `cd` != `c`+`d`, `min` != `m`+`in`, `u` = Dalton).
    if let Some(atom) = find_atom(token) {
        let (scale, inv_scale) = match atom.exact_pow10 {
            Some(pow) => pow10_scale(pow),
            None => (atom.scale, None),
        };

        return Ok(UcumTerm {
            dimension: atom.dimension,
            scale,
            inv_scale,
            offset: atom.offset,
            kind: atom.kind,
            canonical_code: if BUILD_CANONICAL {
                SmallCanonicalBuf::from_str_inline(token)
            } else {
                SmallCanonicalBuf::empty()
            },
            is_annotation: false,
            is_compound: false,
        });
    }

    let bytes = token.as_bytes();

    // 2. Binary prefixes (`Ki`, `Mi`, `Gi`, `Ti`) apply strictly to binary-prefixable information atoms.
    if bytes.len() >= 3 && bytes[1] == b'i' {
        let bin_idx = match bytes[0] {
            b'K' => Some(0usize),
            b'M' => Some(1usize),
            b'G' => Some(2usize),
            b'T' => Some(3usize),
            _ => None,
        };
        if let Some(idx) = bin_idx {
            let prefix = &BINARY_PREFIXES[idx];
            let tail = &token[2..];
            if let Some(atom) = find_atom(tail) {
                if !atom.binary_prefixable {
                    return Err(ParseQuantityError::new(format!(
                        "binary prefix '{}' cannot be applied to UCUM unit '{tail}'",
                        prefix.code
                    )));
                }

                return Ok(UcumTerm {
                    dimension: atom.dimension,
                    scale: atom.scale * prefix.factor,
                    inv_scale: None,
                    offset: atom.offset,
                    kind: atom.kind,
                    canonical_code: if BUILD_CANONICAL {
                        SmallCanonicalBuf::from_str_inline(token)
                    } else {
                        SmallCanonicalBuf::empty()
                    },
                    is_annotation: false,
                    is_compound: false,
                });
            }
        }
    }

    // 3. SI decimal prefixes apply strictly to metric atoms (`da` checked before 1-byte `d`).
    if bytes.len() >= 3 && bytes[0] == b'd' && bytes[1] == b'a' {
        let tail = &token[2..];
        if let Some(atom) = find_atom(tail) {
            return apply_decimal_prefix::<BUILD_CANONICAL>(
                token,
                tail,
                &DECIMAL_PREFIXES[0],
                atom,
            );
        }
    }

    if bytes.len() >= 2 && bytes[0] < 128 {
        let p_slot = DECIMAL_PREFIX_LUT[bytes[0] as usize];
        if p_slot != 0xFF {
            let tail = &token[1..];
            if let Some(atom) = find_atom(tail) {
                return apply_decimal_prefix::<BUILD_CANONICAL>(
                    token,
                    tail,
                    &DECIMAL_PREFIXES[p_slot as usize],
                    atom,
                );
            }
        }
    }

    Err(ParseQuantityError::new(format!(
        "unknown UCUM c/s unit '{token}'"
    )))
}

#[inline]
fn apply_decimal_prefix<const BUILD_CANONICAL: bool>(
    token: &str,
    tail: &str,
    prefix: &DecimalPrefix,
    atom: &UcumAtom,
) -> Result<UcumTerm, ParseQuantityError> {
    if !atom.metric {
        return Err(ParseQuantityError::new(format!(
            "SI prefix '{}' cannot be applied to non-metric UCUM unit '{tail}'",
            prefix.code
        )));
    }

    let (scale, inv_scale) = match atom
        .exact_pow10
        .and_then(|p| p.checked_add(prefix.exponent))
    {
        Some(total_exp) => pow10_scale(total_exp),
        None => {
            if let Some(inv) = crate::unit::inv_scale_for_exact_pow10(prefix.exponent) {
                (atom.scale / inv, None)
            } else {
                (atom.scale * prefix.factor, None)
            }
        }
    };

    Ok(UcumTerm {
        dimension: atom.dimension,
        scale,
        inv_scale,
        offset: atom.offset,
        kind: atom.kind,
        canonical_code: if BUILD_CANONICAL {
            SmallCanonicalBuf::from_str_inline(token)
        } else {
            SmallCanonicalBuf::empty()
        },
        is_annotation: false,
        is_compound: false,
    })
}

struct UcumParser<'a> {
    text: &'a str,
    bytes: &'a [u8],
    position: usize,
    depth: usize,
}

impl<'a> UcumParser<'a> {
    const MAX_DEPTH: usize = 32;

    #[inline]
    fn new(text: &'a str) -> Self {
        Self {
            text,
            bytes: text.as_bytes(),
            position: 0,
            depth: 0,
        }
    }

    #[inline(always)]
    fn peek_byte(&self) -> Option<u8> {
        self.bytes.get(self.position).copied()
    }

    #[inline]
    fn remaining(&self) -> &'a str {
        &self.text[self.position..]
    }

    fn expected(&self, what: &str) -> ParseQuantityError {
        ParseQuantityError::new(format!(
            "expected {what} at byte {} in UCUM expression '{}'",
            self.position, self.text
        ))
    }

    fn parse_annotation(&mut self) -> Result<(), ParseQuantityError> {
        if self.peek_byte() != Some(b'{') {
            return Err(self.expected("'{'"));
        }

        self.position += 1;
        let content_start = self.position;
        let stop = crate::parsing::swar_find_byte2(self.bytes, self.position, b'{', b'}');
        self.position = stop;

        if self.position >= self.bytes.len() {
            return Err(ParseQuantityError::new(format!(
                "unclosed '{{' in UCUM annotation in '{}'",
                self.text
            )));
        }

        if self.bytes[self.position] == b'{' {
            return Err(ParseQuantityError::new(format!(
                "nested '{{' in UCUM annotation at byte {} in '{}'",
                self.position, self.text
            )));
        }

        if self.position == content_start {
            return Err(ParseQuantityError::new(format!(
                "empty UCUM annotation '{{}}' in '{}'",
                self.text
            )));
        }

        self.position += 1;
        Ok(())
    }

    fn parse_signed_int(&mut self) -> Result<i16, ParseQuantityError> {
        let negative = match self.peek_byte() {
            Some(b'+') => {
                self.position += 1;
                false
            }
            Some(b'-') => {
                self.position += 1;
                true
            }
            _ => false,
        };

        let digits_start = self.position;
        let mut magnitude: i32 = 0;
        let mut overflowed = false;

        while let Some(&b) = self.bytes.get(self.position) {
            let d = b.wrapping_sub(b'0');
            if d > 9 {
                break;
            }
            self.position += 1;

            match magnitude
                .checked_mul(10)
                .and_then(|value| value.checked_add(i32::from(d)))
            {
                Some(next) => magnitude = next,
                None => overflowed = true,
            }
        }

        if self.position == digits_start {
            return Err(self.expected("a signed integer UCUM exponent"));
        }

        if overflowed {
            return Err(ParseQuantityError::new("UCUM unit exponent is too large"));
        }

        let signed = if negative { -magnitude } else { magnitude };

        i16::try_from(signed)
            .map_err(|_| ParseQuantityError::new("UCUM unit exponent is too large"))
    }

    #[inline]
    fn maybe_parse_exponent(&mut self) -> Result<Option<i16>, ParseQuantityError> {
        match self.peek_byte() {
            Some(b'+' | b'-' | b'0'..=b'9') => self.parse_signed_int().map(Some),
            _ => Ok(None),
        }
    }

    #[inline]
    fn scan_atom(&mut self) -> Result<&'a str, ParseQuantityError> {
        let start = self.position;
        let bytes = self.bytes;

        while self.position < bytes.len() {
            let b = bytes[self.position];
            if b == b'[' {
                self.position += 1;
                let mut closed = false;

                while self.position < bytes.len() {
                    let ib = bytes[self.position];
                    if ib == b']' {
                        self.position += 1;
                        closed = true;
                        break;
                    }
                    if ib < 0x80 {
                        if matches!(ib, b'[' | b'{' | b'}') || ib.is_ascii_whitespace() {
                            return Err(ParseQuantityError::new(format!(
                                "invalid character '{}' inside bracketed UCUM code in '{}'",
                                ib as char, self.text
                            )));
                        }
                        self.position += 1;
                    } else {
                        let inner = self.text[self.position..].chars().next().unwrap();
                        if inner.is_whitespace() {
                            return Err(ParseQuantityError::new(format!(
                                "invalid character '{inner}' inside bracketed UCUM code in '{}'",
                                self.text
                            )));
                        }
                        self.position += inner.len_utf8();
                    }
                }

                if !closed {
                    return Err(ParseQuantityError::new(format!(
                        "unclosed '[' in UCUM expression '{}'",
                        self.text
                    )));
                }

                break;
            }

            if UCUM_ATOM_BYTE_LUT[b as usize] {
                self.position += 1;
            } else {
                break;
            }
        }

        if self.position == start {
            return Err(self.expected("a UCUM unit symbol"));
        }

        Ok(&self.text[start..self.position])
    }

    fn expression<const BUILD_CANONICAL: bool>(&mut self) -> Result<UcumTerm, ParseQuantityError> {
        let mut result = if self.peek_byte() == Some(b'/') {
            UcumTerm::unity::<BUILD_CANONICAL>(false)
        } else {
            self.component::<BUILD_CANONICAL>()?
        };

        loop {
            let divide = match self.peek_byte() {
                Some(b'/') => {
                    self.position += 1;
                    true
                }
                Some(b'.') => {
                    self.position += 1;
                    false
                }
                _ => break,
            };

            let rhs = self.component::<BUILD_CANONICAL>()?;
            result = result.combine::<BUILD_CANONICAL>(rhs, divide)?;
        }

        Ok(result)
    }

    fn component<const BUILD_CANONICAL: bool>(&mut self) -> Result<UcumTerm, ParseQuantityError> {
        match self.peek_byte() {
            // Standalone curly-brace annotation acts as dimensionless unity `1`.
            Some(b'{') => {
                self.parse_annotation()?;
                return Ok(UcumTerm::unity::<BUILD_CANONICAL>(true));
            }
            // Parenthesized sub-expression `(term)` with optional exponent and annotation.
            Some(b'(') => {
                if self.depth >= Self::MAX_DEPTH {
                    return Err(ParseQuantityError::new(
                        "UCUM parentheses are nested too deeply",
                    ));
                }

                self.depth += 1;
                self.position += 1;
                let mut inner = self.expression::<BUILD_CANONICAL>()?;
                self.depth -= 1;

                if self.peek_byte() != Some(b')') {
                    return Err(self.expected("')'"));
                }
                self.position += 1;

                if let Some(exp) = self.maybe_parse_exponent()? {
                    inner = inner.power::<BUILD_CANONICAL>(exp)?;
                }

                if self.peek_byte() == Some(b'{') {
                    self.parse_annotation()?;
                }

                return Ok(inner);
            }
            Some(b'1') => {
                // Special UCUM base-10 power atoms: `10*n` and `10^n`.
                let rem_b = &self.bytes[self.position..];
                if rem_b.len() >= 3 && rem_b[1] == b'0' && (rem_b[2] == b'*' || rem_b[2] == b'^') {
                    let op = &self.remaining()[..3];
                    self.position += 3;
                    let exp = self.parse_signed_int()?;
                    let (scale, inv_scale) = pow10_scale(exp);

                    if !scale.is_finite() || scale <= 0.0 {
                        return Err(ParseQuantityError::new(
                            "UCUM base-10 factor is outside the representable range",
                        ));
                    }

                    if self.peek_byte() == Some(b'{') {
                        self.parse_annotation()?;
                    }

                    return Ok(UcumTerm {
                        dimension: Dimension::DIMENSIONLESS,
                        scale,
                        inv_scale,
                        offset: None,
                        kind: None,
                        canonical_code: if BUILD_CANONICAL {
                            let mut buf = SmallCanonicalBuf::from_str_inline(op);
                            buf.push_i16(exp);
                            buf
                        } else {
                            SmallCanonicalBuf::empty()
                        },
                        is_annotation: false,
                        is_compound: false,
                    });
                }

                // Dimensionless unity `1` when not followed by digits/letters/brackets.
                let next = self.bytes.get(self.position + 1).copied();
                let standalone = !next.is_some_and(|b| {
                    b.is_ascii_alphanumeric() || matches!(b, b'[' | b'_' | b'+' | b'-')
                });

                if standalone {
                    self.position += 1;

                    if self.peek_byte() == Some(b'{') {
                        self.parse_annotation()?;
                    }

                    return Ok(UcumTerm::unity::<BUILD_CANONICAL>(false));
                }
            }
            _ => {}
        }

        // Standard atom (optionally prefixed), followed by optional signed exponent and annotation.
        let token = self.scan_atom()?;
        let mut term = resolve_atom_token::<BUILD_CANONICAL>(token)?;

        if let Some(exp) = self.maybe_parse_exponent()? {
            term = term.power::<BUILD_CANONICAL>(exp)?;
        }

        if self.peek_byte() == Some(b'{') {
            self.parse_annotation()?;
        }

        Ok(term)
    }
}

#[inline]
pub(crate) fn parse_ucum_unit_impl<const BUILD_CANONICAL: bool>(
    expr: &str,
) -> Result<ParsedUcumUnit, ParseQuantityError> {
    let trimmed = expr.trim();

    if trimmed.is_empty() {
        return Err(ParseQuantityError::new("expected a UCUM unit expression"));
    }

    let mut parser = UcumParser::new(trimmed);
    let term = parser.expression::<BUILD_CANONICAL>()?;

    if parser.position != trimmed.len() {
        return Err(parser.expected("'.', '/', or the end of the UCUM unit expression"));
    }

    Ok(term.into_parsed())
}

/// Parse a case-sensitive UCUM (`c/s`) unit expression into a [`ParsedUcumUnit`].
///
/// Supports UCUM `.` multiplication, `/` division (including leading `/`), parentheses,
/// attached signed integer exponents (`m2`, `s-2`, `cm-3`, `(m.s)-1`, `m+2`), curly-brace
/// annotations (`{count}/s`, `Ohm/{square}`, `{cells}/mL`), all 24 case-sensitive SI decimal
/// prefixes on metric atoms, binary prefixes (`Ki`, `Mi`, `Gi`, `Ti`) on information atoms,
/// offset temperature units (`Cel`, `[degF]`), CGS units, and bracketed customary codes.
///
/// # Errors
///
/// Returns [`ParseQuantityError`] if `expr` is empty, has unbalanced braces, brackets, or
/// parentheses, uses unknown or wrongly cased UCUM codes, attaches a prefix to a non-metric
/// atom, uses an offset temperature unit inside a compound expression, or overflows exponent
/// or scale bounds.
pub fn parse_ucum_unit(expr: &str) -> Result<ParsedUcumUnit, ParseQuantityError> {
    parse_ucum_unit_impl::<true>(expr)
}

/// Parse a numeric literal paired with a UCUM `c/s` unit expression into a typed linear
/// quantity `Q`, verifying both physical dimension and nominal quantity kind.
///
/// # Errors
///
/// Returns [`ParseQuantityError`] if `text` cannot be split into a finite number and UCUM unit,
/// the UCUM expression is invalid, the unit is an offset temperature (`Cel`, `[degF]`), the
/// dimension or nominal kind does not match `Q` (for example `Gy` vs `Sv` or `Hz` vs `Bq`),
/// or the converted SI value overflows or underflows to zero in `Q`.
pub fn parse_ucum_quantity<Q: PrefixedUnit>(text: &str) -> Result<Q, ParseQuantityError> {
    let (number, unit_text) = crate::parsing::split_quantity(text)?;

    if unit_text.is_empty() {
        return Err(ParseQuantityError::new(format!(
            "expected a UCUM unit for {} ({})",
            Q::LABEL,
            Q::WIRE_BASE_UNIT
        )));
    }

    let unit = parse_ucum_unit_impl::<false>(unit_text)?;

    if unit.offset.is_some_and(|o| o != 0.0) {
        return Err(ParseQuantityError::new(format!(
            "'{unit_text}' is an offset temperature point unit and cannot be parsed as linear {}",
            Q::LABEL
        )));
    }

    let expected = Dimension::from_exponents(Q::dimension_exponents());

    if !expected.accepts_input(unit.dimension) {
        return Err(ParseQuantityError::DimensionMismatch {
            quantity: Q::LABEL,
            si_unit: Q::WIRE_BASE_UNIT,
            units: unit_text.to_owned(),
        });
    }

    let linear_kind = if unit.offset == Some(0.0) {
        Some(QuantityKind::TemperatureDifference.type_id())
    } else {
        unit.kind.map(QuantityKind::type_id)
    };

    if expected == unit.dimension && !crate::parsing::accepts_kind(Q::wire_kind(), linear_kind) {
        return Err(ParseQuantityError::KindMismatch {
            expected: Q::LABEL,
            unit: unit_text.to_owned(),
        });
    }

    let si = unit.to_si(number);

    if !unit.scale.is_finite()
        || unit.scale <= 0.0
        || !si.is_finite()
        || (number != 0.0 && si == 0.0)
    {
        return Err(ParseQuantityError::new(
            "quantity is outside the representable range",
        ));
    }

    let out = Q::from_si_f64(si);
    let stored = out.to_si_f64();

    if !stored.is_finite() || (si != 0.0 && stored == 0.0) {
        return Err(ParseQuantityError::new(
            "quantity is outside the representable range",
        ));
    }

    Ok(out)
}

/// Parse a UCUM temperature point (`K`, prefixed kelvin such as `mK`, `Cel`, or `[degF]`)
/// into a typed [`Temperature<F>`].
///
/// # Errors
///
/// Returns [`ParseQuantityError`] if `text` lacks a finite numeric value or valid UCUM
/// temperature unit (`K`, `Cel`, `[degF]`), or if the kelvin result is outside the
/// representable range of `F`.
pub fn parse_ucum_temperature<F: RealScalar>(
    text: &str,
) -> Result<Temperature<F>, ParseQuantityError> {
    let (number, unit_text) = crate::parsing::split_quantity(text)?;

    if unit_text.is_empty() {
        return Err(ParseQuantityError::new(
            "expected a UCUM temperature unit (K, Cel, or [degF])",
        ));
    }

    let unit = parse_ucum_unit_impl::<false>(unit_text)?;

    if unit.dimension != Dimension::TEMPERATURE || !unit.is_temperature_point() {
        return Err(ParseQuantityError::new(format!(
            "expected a UCUM temperature point unit (K, Cel, or [degF]), found '{unit_text}'"
        )));
    }

    let linear = LinearScale::from_factors((unit.scale, unit.inv_scale));
    let scaled = linear.apply(number);
    let si = scaled + unit.offset.unwrap_or(0.0);

    if !si.is_finite() || (number != 0.0 && scaled == 0.0) {
        return Err(ParseQuantityError::new(
            "quantity is outside the representable range",
        ));
    }

    let stored = F::from_f64(si);

    if !broomstick_core::Arithmetic::is_finite(stored) || (si != 0.0 && stored.to_f64() == 0.0) {
        return Err(ParseQuantityError::new(
            "quantity is outside the representable range",
        ));
    }

    Ok(Temperature::from_kelvin(stored))
}

/// Parse any UCUM linear or temperature-point quantity string into a [`DynQuantity`].
///
/// # Errors
///
/// Returns [`ParseQuantityError`] if `text` cannot be split into a finite number and valid
/// UCUM unit expression, or if the converted SI value is outside the representable `f64` range.
pub fn parse_ucum_dyn(text: &str) -> Result<DynQuantity, ParseQuantityError> {
    let (number, unit_text) = crate::parsing::split_quantity(text)?;

    if unit_text.is_empty() {
        return Err(ParseQuantityError::new("expected a UCUM unit"));
    }

    let unit = parse_ucum_unit_impl::<false>(unit_text)?;
    let linear = LinearScale::from_factors((unit.scale, unit.inv_scale));
    let scaled = linear.apply(number);
    let si = match unit.offset {
        Some(offset) if offset != 0.0 => scaled + offset,
        _ => scaled,
    };

    if !unit.scale.is_finite()
        || unit.scale <= 0.0
        || !si.is_finite()
        || (number != 0.0 && scaled == 0.0)
    {
        return Err(ParseQuantityError::new(
            "quantity is outside the representable range",
        ));
    }

    if let Some(kind) = unit.kind {
        Ok(DynQuantity::from_kind(si, kind))
    } else {
        Ok(DynQuantity::from_si(si, unit.dimension))
    }
}

/// Return the canonical UCUM case-sensitive (`c/s`) coherent SI unit code for a [`QuantityKind`].
pub const fn ucum_code_for_kind(kind: QuantityKind) -> &'static str {
    match kind {
        QuantityKind::Temperature | QuantityKind::TemperatureDifference => "K",
        QuantityKind::AbsolutePressure
        | QuantityKind::GaugePressure
        | QuantityKind::Pressure
        | QuantityKind::PressureDifference => "Pa",
        QuantityKind::Action => "J.s",
        QuantityKind::InverseAmountOfSubstance => "mol-1",
        QuantityKind::GravitationalConstant => "m3/(kg.s2)",
        QuantityKind::ChargePerAmount => "C/mol",
        QuantityKind::LuminousEfficacy => "lm/W",
        QuantityKind::Time => "s",
        QuantityKind::Volume => "m3",
        QuantityKind::AmountOfSubstance => "mol",
        QuantityKind::MolarConcentration => "mol/m3",
        QuantityKind::InverseMolarConcentration => "m3/mol",
        QuantityKind::SecondOrderRateConstant => "m3/(mol.s)",
        QuantityKind::InverseTime => "Hz",
        QuantityKind::MolarConcentrationRate => "mol/(m3.s)",
        QuantityKind::Length => "m",
        QuantityKind::Area => "m2",
        QuantityKind::Energy => "J",
        QuantityKind::Power => "W",
        QuantityKind::HeatCapacity => "J/K",
        QuantityKind::ThermalConductance => "W/K",
        QuantityKind::ThermalDiffusivity | QuantityKind::KinematicViscosity => "m2/s",
        QuantityKind::TemperatureRate => "K/s",
        QuantityKind::Angle => "rad",
        QuantityKind::AngularVelocity => "rad/s",
        QuantityKind::AngularAcceleration => "rad/s2",
        QuantityKind::Velocity => "m/s",
        QuantityKind::VelocitySquared => "m2/s2",
        QuantityKind::SpecificEnthalpy
        | QuantityKind::SpecificInternalEnergy
        | QuantityKind::HeatingValue => "J/kg",
        QuantityKind::Mass => "kg",
        QuantityKind::MassDensity => "kg/m3",
        QuantityKind::LinearMassDensity => "kg/m",
        QuantityKind::GravitationalParameter => "m3/s2",
        QuantityKind::Force => "N",
        QuantityKind::Stiffness => "N/m",
        QuantityKind::Damping => "N.s/m",
        QuantityKind::Momentum => "kg.m/s",
        QuantityKind::MassLength => "kg.m",
        QuantityKind::MomentOfInertia => "kg.m2",
        QuantityKind::ForceLengthProduct | QuantityKind::Torque => "N.m",
        QuantityKind::AngularMomentum => "kg.m2/s",
        QuantityKind::Acceleration => "m/s2",
        QuantityKind::LengthPerAngle => "m/rad",
        QuantityKind::Charge => "C",
        QuantityKind::Current => "A",
        QuantityKind::CurrentRate => "A/s",
        QuantityKind::Voltage => "V",
        QuantityKind::Resistance => "Ohm",
        QuantityKind::Inductance => "H",
        QuantityKind::Capacitance => "F",
        QuantityKind::InverseCapacitance => "F-1",
        QuantityKind::TimeSquared => "s2",
        QuantityKind::InverseTimeSquared => "s-2",
        QuantityKind::Ratio => "1",
        QuantityKind::LuminousIntensity => "cd",
        QuantityKind::SolidAngle => "sr",
        QuantityKind::ElectricalConductance => "S",
        QuantityKind::MagneticFlux => "Wb",
        QuantityKind::MagneticFluxDensity => "T",
        QuantityKind::LuminousFlux => "lm",
        QuantityKind::Illuminance => "lx",
        QuantityKind::Activity => "Bq",
        QuantityKind::AbsorbedDose => "Gy",
        QuantityKind::EquivalentDose => "Sv",
        QuantityKind::CatalyticActivity => "kat",
        QuantityKind::WaveNumber => "m-1",
        QuantityKind::SurfaceMassDensity => "kg/m2",
        QuantityKind::SpecificVolume => "m3/kg",
        QuantityKind::CurrentDensity => "A/m2",
        QuantityKind::MagneticFieldStrength | QuantityKind::CurrentPerLength => "A/m",
        QuantityKind::Luminance => "cd/m2",
        QuantityKind::DynamicViscosity => "Pa.s",
        QuantityKind::Irradiance => "W/m2",
        QuantityKind::SpecificHeatCapacity
        | QuantityKind::SpecificEntropy
        | QuantityKind::SpecificGasConstant => "J/(kg.K)",
        QuantityKind::ThermalConductivity => "W/(m.K)",
        QuantityKind::EnergyDensity => "J/m3",
        QuantityKind::ElectricFieldStrength => "V/m",
        QuantityKind::ChargeDensity => "C/m3",
        QuantityKind::SurfaceChargeDensity => "C/m2",
        QuantityKind::Permittivity | QuantityKind::CapacitancePerLength => "F/m",
        QuantityKind::Permeability | QuantityKind::InductancePerLength => "H/m",
        QuantityKind::MolarEnergy => "J/mol",
        QuantityKind::MolarMass => "kg/mol",
        QuantityKind::MolarHeatCapacity => "J/(mol.K)",
        QuantityKind::Exposure => "C/kg",
        QuantityKind::AbsorbedDoseRate => "Gy/s",
        QuantityKind::RadiantIntensity => "W/sr",
        QuantityKind::Radiance => "W/(m2.sr)",
        QuantityKind::CatalyticActivityConcentration => "kat/m3",
        QuantityKind::MagneticMoment => "J/T",
        QuantityKind::TemperatureSquared => "K2",
        QuantityKind::TemperatureFourthPower => "K4",
        QuantityKind::ThermalRadiationCoefficient => "W/(m2.K4)",
        QuantityKind::WavelengthTemperature => "m.K",
        QuantityKind::FrequencyPerTemperature => "Hz/K",
        QuantityKind::InverseVoltage => "V-1",
        QuantityKind::TransconductanceParameter => "A/V2",
        QuantityKind::CarrierMobility => "m2/(V.s)",
        QuantityKind::LinearChargeDensity => "C/m",
        QuantityKind::SurfaceNumberDensity => "m-2",
        QuantityKind::CapacitancePerVoltage => "F/V",
        QuantityKind::VoltagePerTemperature => "V/K",
        QuantityKind::VolumetricNumberDensity => "m-3",
        QuantityKind::CapacitancePerArea => "F/m2",
        QuantityKind::VoltageRate => "V/s",
        QuantityKind::ResistancePerLength => "Ohm/m",
        QuantityKind::Resistivity => "Ohm.m",
        QuantityKind::Conductivity => "S/m",
        QuantityKind::ThermalResistance => "K/W",
        QuantityKind::InverseTemperature => "K-1",
        QuantityKind::VoltageLength => "V.m",
        QuantityKind::MassFlow => "kg/s",
        QuantityKind::VolumeFlow => "m3/s",
        QuantityKind::MassFlux => "kg/(m2.s)",
        QuantityKind::PressureRate => "Pa/s",
        QuantityKind::Compressibility => "Pa-1",
        QuantityKind::HeatTransferCoefficient => "W/(m2.K)",
        QuantityKind::RotationalStiffness => "N.m/rad",
        QuantityKind::RotationalDamping => "N.m.s/rad",
        QuantityKind::Jerk => "m/s3",
        QuantityKind::Compliance => "m/N",
        QuantityKind::SpecificFuelConsumption => "kg/J",
        QuantityKind::FuelConsumption => "m3/m",
        QuantityKind::VoltageSquared => "V2",
        QuantityKind::CurrentSquared => "A2",
        QuantityKind::ChargeDensityRate => "A/m3",
        QuantityKind::TemperatureGradient => "K/m",
        QuantityKind::VolumetricPowerDensity => "W/m3",
    }
}

/// Format a [`Dimension`] and optional nominal [`QuantityKind`] as a canonical UCUM `c/s` unit
/// string (for example `"Ohm"`, `"m/s2"`, `"kg.m2/s2"`, `"J/(kg.K)"`).
pub fn format_ucum_unit(dimension: Dimension, kind: Option<QuantityKind>) -> String {
    if let Some(k) = kind {
        return ucum_code_for_kind(k).to_owned();
    }

    // Order base units in conventional physics order: kg, m, s, A, K, mol, cd, rad.
    let exp = dimension.to_exponents();
    let ordered: [(&str, i16); 8] = [
        ("kg", exp[3]),
        ("m", exp[0]),
        ("s", exp[2]),
        ("A", exp[5]),
        ("K", exp[4]),
        ("mol", exp[1]),
        ("cd", exp[7]),
        ("rad", exp[6]),
    ];

    let mut pos = Vec::new();
    let mut neg = Vec::new();

    for (sym, power) in ordered {
        if power == 1 {
            pos.push(sym.to_owned());
        } else if power > 1 {
            pos.push(format!("{sym}{power}"));
        } else if power == -1 {
            neg.push(sym.to_owned());
        } else if power < -1 {
            let abs_p = -i32::from(power);
            neg.push(format!("{sym}{abs_p}"));
        }
    }

    if pos.is_empty() && neg.is_empty() {
        return "1".to_owned();
    }

    if neg.is_empty() {
        return pos.join(".");
    }

    if pos.is_empty() {
        let parts: Vec<String> = ordered
            .iter()
            .filter(|(_, p)| *p < 0)
            .map(|(sym, p)| format!("{sym}{p}"))
            .collect();
        return parts.join(".");
    }

    let num = pos.join(".");

    if neg.len() == 1 {
        format!("{num}/{}", neg[0])
    } else {
        format!("{num}/({})", neg.join("."))
    }
}

fn wire_symbol_to_ucum(wire: &str) -> String {
    let mut out = String::with_capacity(wire.len());
    let mut chars = wire.chars().peekable();

    while let Some(c) = chars.next() {
        match c {
            '*' | '·' | '⋅' => out.push('.'),
            '^' => {}
            'Ω' | 'Ω' => out.push_str("Ohm"),
            'µ' | 'μ' => out.push('u'),
            '°' => {
                if chars.peek() == Some(&'C') {
                    chars.next();
                    out.push_str("Cel");
                } else if chars.peek() == Some(&'F') {
                    chars.next();
                    out.push_str("[degF]");
                } else {
                    out.push_str("deg");
                }
            }
            '℃' => out.push_str("Cel"),
            '℉' => out.push_str("[degF]"),
            other => out.push(other),
        }
    }

    out.replace("ohm", "Ohm")
        .replace("degC", "Cel")
        .replace("degF", "[degF]")
}

/// Format a typed linear quantity `Q` as a lossless UCUM `c/s` string that round-trips back
/// through [`parse_ucum_quantity`].
///
/// Prefixable SI quantities auto-select an exact UCUM ASCII prefix (`uF`, `kOhm`, `MHz`, `ms`);
/// non-prefixable and compound quantities use their canonical UCUM expression (`kg`, `m/s2`,
/// `J/(kg.K)`).
///
/// # Errors
///
/// Returns [`ParseQuantityError`] if `value`'s canonical SI scalar is not finite.
pub fn format_ucum_quantity<Q: PrefixedUnit>(value: Q) -> Result<String, ParseQuantityError> {
    let si = value.to_si_f64();

    if !si.is_finite() {
        return Err(ParseQuantityError::new(
            "cannot format a non-finite quantity as UCUM",
        ));
    }

    let base_ucum: Cow<'static, str> = match QuantityKind::of_linear::<Q>() {
        Some(kind) => Cow::Borrowed(ucum_code_for_kind(kind)),
        None => Cow::Owned(wire_symbol_to_ucum(Q::WIRE_BASE_UNIT)),
    };

    if Q::WIRE_PREFIXABLE {
        let (scaled, prefix, _) = crate::prefixed::select_ascii_prefix_exact(si);
        return Ok(format!("{scaled} {prefix}{base_ucum}"));
    }

    let v = crate::format::normalize_zero(si);
    Ok(format!("{v} {base_ucum}"))
}

/// Format a [`Temperature<F>`] as a lossless UCUM `c/s` string in either Celsius (`Cel`) or
/// kelvin (`K`) that round-trips back through [`parse_ucum_temperature`].
///
/// # Errors
///
/// Returns [`ParseQuantityError`] if `temp` is not finite.
pub fn format_ucum_temperature<F: RealScalar>(
    temp: Temperature<F>,
    celsius: bool,
) -> Result<String, ParseQuantityError> {
    let k = temp.as_kelvin().to_f64();

    if !k.is_finite() {
        return Err(ParseQuantityError::new(
            "cannot format a non-finite temperature as UCUM",
        ));
    }

    if !celsius {
        let v = crate::format::normalize_zero(k);
        return Ok(format!("{v} K"));
    }

    let approx_c = k - 273.15;
    let c = crate::format::roundtrip_value(k, approx_c, |v| v + 273.15);

    Ok(format!("{c} Cel"))
}

/// Format a [`DynQuantity`] as a lossless UCUM `c/s` string that round-trips back through
/// [`parse_ucum_dyn`].
///
/// # Errors
///
/// Returns [`ParseQuantityError`] if `qty`'s canonical SI scalar is not finite.
pub fn format_ucum_dyn(qty: &DynQuantity) -> Result<String, ParseQuantityError> {
    let si = qty.si();

    if !si.is_finite() {
        return Err(ParseQuantityError::new(
            "cannot format a non-finite dynamic quantity as UCUM",
        ));
    }

    if let Some(kind) = qty.kind() {
        let base_ucum = ucum_code_for_kind(kind);

        if kind.wire_prefixable() {
            let (scaled, prefix, _) = crate::prefixed::select_ascii_prefix_exact(si);
            return Ok(format!("{scaled} {prefix}{base_ucum}"));
        }

        let v = crate::format::normalize_zero(si);
        return Ok(format!("{v} {base_ucum}"));
    }

    let v = crate::format::normalize_zero(si);
    let unit_code = format_ucum_unit(qty.dimension(), None);

    Ok(format!("{v} {unit_code}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn find_atom_lut_covers_every_catalog_entry() {
        for atom in ATOMS {
            let found = find_atom(atom.code)
                .unwrap_or_else(|| panic!("find_atom missed catalog entry '{}'", atom.code));
            assert_eq!(found.code, atom.code);
            assert_eq!(found.dimension, atom.dimension);
            assert_eq!(found.scale.to_bits(), atom.scale.to_bits());
        }
    }
}
