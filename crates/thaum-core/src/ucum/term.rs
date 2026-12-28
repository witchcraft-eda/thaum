use alloc::borrow::ToOwned;
use alloc::string::String;

use broomstick_core::Elementary;

use crate::conversion::LinearScale;
use crate::dimension::Dimension;
use crate::{ParseQuantityError, QuantityKind};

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
pub(super) enum SmallCanonicalBuf {
    Inline { buf: [u8; 48], len: u8 },
    Heap(String),
}

impl SmallCanonicalBuf {
    #[inline]
    pub(super) const fn empty() -> Self {
        Self::Inline {
            buf: [0; 48],
            len: 0,
        }
    }

    #[inline]
    pub(super) fn from_str_inline(s: &str) -> Self {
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
    pub(super) fn as_str(&self) -> &str {
        match self {
            Self::Inline { buf, len } => {
                core::str::from_utf8(&buf[..usize::from(*len)]).unwrap_or("")
            }
            Self::Heap(s) => s.as_str(),
        }
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        match self {
            Self::Inline { len, .. } => usize::from(*len),
            Self::Heap(s) => s.len(),
        }
    }

    #[inline]
    pub(super) fn clear(&mut self) {
        match self {
            Self::Inline { len, .. } => *len = 0,
            Self::Heap(s) => s.clear(),
        }
    }

    #[inline]
    pub(super) fn push_byte(&mut self, b: u8) {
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
    pub(super) fn push_str(&mut self, text: &str) {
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
    pub(super) fn push_i16(&mut self, value: i16) {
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
    pub(super) fn into_string(self) -> String {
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
pub(super) struct UcumTerm {
    pub(super) dimension: Dimension,
    pub(super) scale: f64,
    pub(super) inv_scale: Option<f64>,
    pub(super) offset: Option<f64>,
    pub(super) kind: Option<QuantityKind>,
    pub(super) canonical_code: SmallCanonicalBuf,
    pub(super) is_annotation: bool,
    pub(super) is_compound: bool,
}

impl UcumTerm {
    #[inline]
    pub(super) fn unity<const BUILD_CANONICAL: bool>(is_annotation: bool) -> Self {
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
    pub(super) fn into_parsed(self) -> ParsedUcumUnit {
        ParsedUcumUnit {
            dimension: self.dimension,
            scale: self.scale,
            inv_scale: self.inv_scale,
            offset: self.offset,
            kind: self.kind,
            canonical_code: self.canonical_code.into_string(),
        }
    }

    pub(super) fn combine<const BUILD_CANONICAL: bool>(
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

    pub(super) fn power<const BUILD_CANONICAL: bool>(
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
