//! Exact `i64` database-unit (`DBU`) bridge for mask geometry and physical EDA reporting.
//!
//! Provides lossless signed integer coordinates, lengths, areas, axis-aligned bounding boxes,
//! exact `i128` orientation and polygon-area predicates, and exact decimal unit parsing in
//! pure `#![no_std]` Rust without heap allocation or `unsafe` code.
//!
//! Every [`DbuScale`] stores an exact strictly positive integer number of femtometers
//! (`10^-15 m`) per database unit, avoiding floating-point representation drift across
//! standard semiconductor grids (`1 pm`, `0.1 nm`, `1 nm`, `5 nm`, `1 µm`).

use core::cmp::Ordering;
use core::fmt;
use core::num::NonZeroU64;

use broomstick_core::{Float, Magnitude};

use crate::{Coordinate, Rounding};

/// Femtometers per picometer (`10^3`).
const FM_PER_PM: u64 = 1_000;
/// Femtometers per angstrom / tenth-nanometer (`10^5`).
const FM_PER_ANGSTROM: u64 = 100_000;
/// Femtometers per nanometer (`10^6`).
const FM_PER_NM: u64 = 1_000_000;
/// Femtometers per micrometer (`10^9`).
const FM_PER_UM: u64 = 1_000_000_000;
/// Femtometers per meter (`10^15`).
const FM_PER_METER: u128 = 1_000_000_000_000_000;
/// Femtometers per meter as `f64` (exact: `10^15 < 2^53`).
const FM_PER_METER_F64: f64 = 1.0e15;
/// Squared femtometers per square meter as `f64` (`10^30`).
const FM2_PER_M2_F64: f64 = 1.0e30;

/// Exact magnitude of `i64::MIN` (`2^63`).
const I64_MIN_ABS: u128 = 1_u128 << 63;
/// Exact lower bound of `i64` in `f64` (`-2^63`).
const MIN_I64_F64: f64 = -9_223_372_036_854_775_808.0;
/// Exact exclusive upper bound of `i64` in `f64` (`+2^63`).
const MAX_I64_EXCL_F64: f64 = 9_223_372_036_854_775_808.0;
/// Exact `2^127` in `f64` for `i128` conversion bounds.
const POW2_127_F64: f64 = (1_u128 << 127) as f64;
/// Exact lower bound of `i128` in `f64` (`-2^127`).
const MIN_I128_F64: f64 = -POW2_127_F64;
/// Exact exclusive upper bound of `i128` in `f64` (`+2^127`).
const MAX_I128_EXCL_F64: f64 = POW2_127_F64;
/// Threshold below which every integer is represented exactly in `f64` (`2^53`).
const EXACT_F64_INT_LIMIT: f64 = 9_007_199_254_740_992.0;

const fn nonzero_u64(value: u64) -> NonZeroU64 {
    match NonZeroU64::new(value) {
        Some(nz) => nz,
        None => panic!("DbuScale requires fm_per_dbu >= 1"),
    }
}

#[inline]
const fn ensure_same_scale(expected: DbuScale, actual: DbuScale) -> Result<(), DbuError> {
    if expected.fm_per_dbu.get() == actual.fm_per_dbu.get() {
        Ok(())
    } else {
        Err(DbuError::ScaleMismatch { expected, actual })
    }
}

#[inline]
const fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }

    a
}

#[inline]
fn signed_u128_to_i64(neg: bool, magnitude: u128) -> Result<i64, DbuError> {
    if neg {
        if magnitude == 0 {
            Ok(0)
        } else if magnitude == I64_MIN_ABS {
            Ok(i64::MIN)
        } else if magnitude < I64_MIN_ABS {
            Ok(-(magnitude as i64))
        } else {
            Err(DbuError::Overflow)
        }
    } else if magnitude <= i64::MAX as u128 {
        Ok(magnitude as i64)
    } else {
        Err(DbuError::Overflow)
    }
}

/// Compare the exact remainder `r + 0.<tail>` against `den / 2` without overflow,
/// assuming `0 <= r < den`, `den >= 1`, and `tail` has trailing ASCII `'0'`s stripped.
fn compare_remainder_to_half(r: u128, tail: &[u8], den: u128) -> Ordering {
    let other = den - r;

    match r.cmp(&other) {
        Ordering::Greater => Ordering::Greater,
        Ordering::Equal => {
            if tail.is_empty() {
                Ordering::Equal
            } else {
                Ordering::Greater
            }
        }
        Ordering::Less if other - r == 1 => match tail.split_first() {
            None => Ordering::Less,
            Some((&first, rest)) => match first.cmp(&b'5') {
                Ordering::Less => Ordering::Less,
                Ordering::Greater => Ordering::Greater,
                Ordering::Equal if rest.is_empty() => Ordering::Equal,
                Ordering::Equal => Ordering::Greater,
            },
        },
        Ordering::Less => Ordering::Less,
    }
}

/// Exact integer division `(-1)^neg * (acc + 0.<tail>) / den` rounded into `i64` with zero
/// floating-point intermediates. Assumes `den >= 1` and `tail` has trailing ASCII `'0'`s stripped.
fn round_unsigned_div_to_i64(
    neg: bool,
    acc: u128,
    tail: &[u8],
    den: u128,
    rounding: Rounding,
) -> Result<i64, DbuError> {
    let q = acc / den;
    let r = acc % den;

    if r == 0 && tail.is_empty() {
        return signed_u128_to_i64(neg, q);
    }

    let bump = match rounding {
        Rounding::TowardZero => false,
        Rounding::Floor => neg,
        Rounding::Ceil => !neg,
        Rounding::Nearest => compare_remainder_to_half(r, tail, den) != Ordering::Less,
        Rounding::NearestEven => match compare_remainder_to_half(r, tail, den) {
            Ordering::Greater => true,
            Ordering::Less => false,
            Ordering::Equal => (q & 1) != 0,
        },
    };

    let final_q = if bump {
        q.checked_add(1).ok_or(DbuError::Overflow)?
    } else {
        q
    };

    signed_u128_to_i64(neg, final_q)
}

#[inline]
fn strip_leading_zeros(mut digits: &[u8]) -> &[u8] {
    while let Some((&b'0', rest)) = digits.split_first() {
        digits = rest;
    }

    digits
}

#[inline]
fn strip_trailing_zeros(mut digits: &[u8]) -> &[u8] {
    while let Some((&b'0', rest)) = digits.split_last() {
        digits = rest;
    }

    digits
}

/// Parsed decimal unit specification for `parse_dbu`.
#[derive(Clone, Copy)]
enum ParsedUnit {
    /// Raw database-unit ticks (no SI scaling).
    Dbu,
    /// Decimal power-of-ten shift into femtometers (`10^shift fm`).
    SiFemtometerShift(usize),
}

fn parse_unit_token(token: &str) -> Result<ParsedUnit, DbuError> {
    if token.is_empty() || token.eq_ignore_ascii_case("dbu") {
        return Ok(ParsedUnit::Dbu);
    }

    match token {
        "m" => Ok(ParsedUnit::SiFemtometerShift(15)),
        "mm" => Ok(ParsedUnit::SiFemtometerShift(12)),
        "um" | "µm" | "μm" => Ok(ParsedUnit::SiFemtometerShift(9)),
        "nm" => Ok(ParsedUnit::SiFemtometerShift(6)),
        "A" | "Å" | "Å" => Ok(ParsedUnit::SiFemtometerShift(5)),
        "pm" => Ok(ParsedUnit::SiFemtometerShift(3)),
        "fm" => Ok(ParsedUnit::SiFemtometerShift(0)),
        _ => Err(DbuError::InvalidFormat),
    }
}

/// Parsed exact unsigned representation `(neg, int_units, frac_tail, den)` for `parse_dbu`.
struct ParsedDecimal<'a> {
    neg: bool,
    acc: u128,
    tail: &'a [u8],
    den: u128,
}

fn parse_decimal_to_ratio<'a>(
    text: &'a str,
    scale: DbuScale,
) -> Result<ParsedDecimal<'a>, DbuError> {
    let trimmed = text.trim();

    if trimmed.is_empty() {
        return Err(DbuError::InvalidFormat);
    }

    let (neg, rest) = if let Some(after) = trimmed.strip_prefix('-') {
        (true, after)
    } else if let Some(after) = trimmed.strip_prefix('+') {
        (false, after)
    } else {
        (false, trimmed)
    };

    let bytes = rest.as_bytes();
    let mut i = 0;

    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }

    let int_digits = &bytes[..i];
    let frac_digits = if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        let frac_start = i;

        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }

        &bytes[frac_start..i]
    } else {
        &[]
    };

    if int_digits.is_empty() && frac_digits.is_empty() {
        return Err(DbuError::InvalidFormat);
    }

    let unit_token = rest[i..].trim();
    let unit = parse_unit_token(unit_token)?;

    let int_clean = strip_leading_zeros(int_digits);
    let frac_clean = strip_trailing_zeros(frac_digits);

    let (shift, den) = match unit {
        ParsedUnit::Dbu => (0, 1_u128),
        ParsedUnit::SiFemtometerShift(shift) => (shift, u128::from(scale.fm_per_dbu())),
    };

    let mut acc: u128 = 0;

    for &b in int_clean {
        acc = acc
            .checked_mul(10)
            .and_then(|v| v.checked_add(u128::from(b - b'0')))
            .ok_or(DbuError::Overflow)?;
    }

    let take = frac_clean.len().min(shift);

    for &b in &frac_clean[..take] {
        acc = acc
            .checked_mul(10)
            .and_then(|v| v.checked_add(u128::from(b - b'0')))
            .ok_or(DbuError::Overflow)?;
    }

    for _ in take..shift {
        acc = acc.checked_mul(10).ok_or(DbuError::Overflow)?;
    }

    let tail = &frac_clean[take..];

    Ok(ParsedDecimal {
        neg,
        acc,
        tail,
        den,
    })
}

/// Errors arising from exact integer database-unit (`DBU`) conversions, parsing, and geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum DbuError {
    /// A database-unit scale was constructed with zero femtometers per DBU.
    #[error("DBU scale must be strictly positive (at least 1 fm/dbu)")]
    InvalidScale,
    /// Two DBU values carried incompatible database-unit scales.
    #[error("DBU scale mismatch: expected {expected}, got {actual}")]
    ScaleMismatch {
        /// Expected database-unit scale.
        expected: DbuScale,
        /// Actual database-unit scale encountered.
        actual: DbuScale,
    },
    /// Signed integer arithmetic or floating-point quantization overflowed `i64` or `i128`.
    #[error("DBU integer arithmetic or conversion overflowed")]
    Overflow,
    /// A floating-point quantity input was `NaN` or infinite.
    #[error("DBU conversion requires a finite floating-point quantity")]
    NonFinite,
    /// A strict exact conversion rejected a value that does not land on an integer DBU tick.
    #[error("value does not lie on an exact integer DBU tick")]
    OffGrid,
    /// Bounding box bounds were inverted (`min > max`) or a polygon had fewer than three vertices.
    #[error("invalid DBU geometry bounds")]
    InvalidBounds,
    /// A decimal or unit string passed to `parse_dbu` was malformed or used an unknown unit.
    #[error("invalid DBU length format")]
    InvalidFormat,
}

/// Exact integer database-unit scale storing a strictly positive femtometer step (`fm/dbu`).
///
/// Every database unit represents an exact integer multiple of `1 fm = 10^-15 m`.
/// Standard GDSII (`1 nm`), SKY130 manufacturing (`5 nm`), picometer (`1 pm`),
/// angstrom (`0.1 nm`), and micrometer (`1 µm`) grids are all represented without
/// floating-point error.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DbuScale {
    fm_per_dbu: NonZeroU64,
}

impl DbuScale {
    /// `1 fm` per DBU (`10^-15 m`).
    pub const FEMTOMETER: Self = Self {
        fm_per_dbu: nonzero_u64(1),
    };

    /// `1 pm` per DBU (`1_000 fm = 10^-12 m`).
    pub const PICOMETER: Self = Self {
        fm_per_dbu: nonzero_u64(FM_PER_PM),
    };

    /// `1 Å` (`0.1 nm`) per DBU (`100_000 fm = 10^-10 m`).
    pub const ANGSTROM: Self = Self {
        fm_per_dbu: nonzero_u64(FM_PER_ANGSTROM),
    };

    /// `0.1 nm` (`1 Å`) per DBU (`100_000 fm = 10^-10 m`).
    pub const TENTH_NANOMETER: Self = Self {
        fm_per_dbu: nonzero_u64(FM_PER_ANGSTROM),
    };

    /// `1 nm` per DBU (`1_000_000 fm = 10^-9 m`), standard GDSII `1e-9 m` database unit.
    pub const NANOMETER: Self = Self {
        fm_per_dbu: nonzero_u64(FM_PER_NM),
    };

    /// `5 nm` per DBU (`5_000_000 fm = 5e-9 m`), standard SKY130 manufacturing grid.
    pub const FIVE_NANOMETER: Self = Self {
        fm_per_dbu: nonzero_u64(5 * FM_PER_NM),
    };

    /// `1 µm` per DBU (`1_000_000_000 fm = 10^-6 m`).
    pub const MICROMETER: Self = Self {
        fm_per_dbu: nonzero_u64(FM_PER_UM),
    };

    /// Construct a database-unit scale from an exact positive femtometer step (`fm/dbu`).
    ///
    /// # Errors
    ///
    /// Returns [`DbuError::InvalidScale`] if `fm_per_dbu == 0`.
    #[inline]
    pub const fn from_femtometers(fm_per_dbu: u64) -> Result<Self, DbuError> {
        match NonZeroU64::new(fm_per_dbu) {
            Some(fm_per_dbu) => Ok(Self { fm_per_dbu }),
            None => Err(DbuError::InvalidScale),
        }
    }

    /// Construct a database-unit scale from an exact positive picometer step (`pm/dbu`).
    ///
    /// # Errors
    ///
    /// Returns [`DbuError::InvalidScale`] if `pm_per_dbu == 0`, or [`DbuError::Overflow`]
    /// if `pm_per_dbu * 1_000` overflows `u64`.
    #[inline]
    pub const fn from_picometers(pm_per_dbu: u64) -> Result<Self, DbuError> {
        if pm_per_dbu == 0 {
            return Err(DbuError::InvalidScale);
        }

        match pm_per_dbu.checked_mul(FM_PER_PM) {
            Some(fm) => Self::from_femtometers(fm),
            None => Err(DbuError::Overflow),
        }
    }

    /// Construct a database-unit scale from an exact positive nanometer step (`nm/dbu`).
    ///
    /// # Errors
    ///
    /// Returns [`DbuError::InvalidScale`] if `nm_per_dbu == 0`, or [`DbuError::Overflow`]
    /// if `nm_per_dbu * 1_000_000` overflows `u64`.
    #[inline]
    pub const fn from_nanometers(nm_per_dbu: u64) -> Result<Self, DbuError> {
        if nm_per_dbu == 0 {
            return Err(DbuError::InvalidScale);
        }

        match nm_per_dbu.checked_mul(FM_PER_NM) {
            Some(fm) => Self::from_femtometers(fm),
            None => Err(DbuError::Overflow),
        }
    }

    /// Exact integer femtometers represented by one database unit (`>= 1`).
    #[must_use]
    #[inline]
    pub const fn fm_per_dbu(self) -> u64 {
        self.fm_per_dbu.get()
    }

    /// Exact integer picometers per DBU if `fm_per_dbu` is an exact multiple of `1_000 fm`.
    #[must_use]
    #[inline]
    pub const fn pm_per_dbu_exact(self) -> Option<u64> {
        let fm = self.fm_per_dbu.get();

        if fm.is_multiple_of(FM_PER_PM) {
            Some(fm / FM_PER_PM)
        } else {
            None
        }
    }

    /// Exact integer nanometers per DBU if `fm_per_dbu` is an exact multiple of `1_000_000 fm`.
    #[must_use]
    #[inline]
    pub const fn nm_per_dbu_exact(self) -> Option<u64> {
        let fm = self.fm_per_dbu.get();

        if fm.is_multiple_of(FM_PER_NM) {
            Some(fm / FM_PER_NM)
        } else {
            None
        }
    }

    /// Exact integer database units per meter (`10^15 / fm_per_dbu`) when `fm_per_dbu` divides `10^15`.
    #[must_use]
    #[inline]
    pub const fn dbu_per_meter_exact(self) -> Option<u128> {
        let fm = self.fm_per_dbu.get() as u128;

        if FM_PER_METER.is_multiple_of(fm) {
            Some(FM_PER_METER / fm)
        } else {
            None
        }
    }

    /// Physical meters per single DBU tick as `f64`.
    ///
    /// Uses exact IEEE-754 division `1.0 / (dbu_per_m as f64)` whenever `10^15` is divisible by
    /// `fm_per_dbu`, matching `thaum`'s decimal divisor convention.
    #[must_use]
    #[inline]
    pub fn meters_per_dbu(self) -> f64 {
        if let Some(dbu_per_m) = self.dbu_per_meter_exact() {
            1.0 / (dbu_per_m as f64)
        } else {
            (self.fm_per_dbu.get() as f64) / FM_PER_METER_F64
        }
    }

    /// Typed physical [`crate::f64::Length`] represented by one database unit.
    #[must_use]
    #[inline]
    pub fn length_per_dbu(self) -> crate::f64::Length {
        crate::f64::Length::from_si(self.meters_per_dbu())
    }

    /// Typed physical [`crate::f64::Area`] represented by one square database unit (`1 dbu^2`).
    #[must_use]
    #[inline]
    pub fn area_per_dbu2(self) -> crate::f64::Area {
        let si = if let Some(dbu_per_m) = self.dbu_per_meter_exact() {
            let dbu2_per_m2 = dbu_per_m * dbu_per_m;
            1.0 / (dbu2_per_m2 as f64)
        } else {
            let fm = self.fm_per_dbu.get() as f64;
            (fm * fm) / FM2_PER_M2_F64
        };

        crate::f64::Area::from_si(si)
    }

    /// Bridge this exact integer scale into the floating-point [`crate::DbuScale`] used by
    /// `thaum-geometry::planar`.
    #[must_use]
    #[inline]
    pub fn to_grid_scale(self) -> crate::DbuScale {
        crate::DbuScale::new(self.length_per_dbu()).expect("positive finite DBU scale")
    }

    /// Convert `ticks` from `self` to `target` without rounding.
    ///
    /// Performs exact `u128` arithmetic after canceling `gcd(self.fm_per_dbu(), target.fm_per_dbu())`.
    ///
    /// # Errors
    ///
    /// Returns [`DbuError::OffGrid`] if the physical length is not an exact integer multiple of
    /// `target`, or [`DbuError::Overflow`] if the converted tick count overflows `i64`.
    pub fn convert_ticks_exact(self, ticks: i64, target: Self) -> Result<i64, DbuError> {
        if self == target {
            return Ok(ticks);
        }

        let g = gcd_u64(self.fm_per_dbu(), target.fm_per_dbu());
        let num_scale = u128::from(self.fm_per_dbu() / g);
        let den_scale = u128::from(target.fm_per_dbu() / g);

        let neg = ticks < 0;
        let scaled_abs = u128::from(ticks.unsigned_abs()) * num_scale;

        if !scaled_abs.is_multiple_of(den_scale) {
            return Err(DbuError::OffGrid);
        }

        signed_u128_to_i64(neg, scaled_abs / den_scale)
    }

    /// Convert `ticks` from `self` to `target` using exact integer division and tie-breaking
    /// across all five [`Rounding`] modes, with zero floating-point intermediates.
    ///
    /// # Errors
    ///
    /// Returns [`DbuError::Overflow`] if the rounded tick count overflows `i64`.
    pub fn convert_ticks_rounded(
        self,
        ticks: i64,
        target: Self,
        rounding: Rounding,
    ) -> Result<i64, DbuError> {
        if self == target {
            return Ok(ticks);
        }

        let g = gcd_u64(self.fm_per_dbu(), target.fm_per_dbu());
        let num_scale = u128::from(self.fm_per_dbu() / g);
        let den_scale = u128::from(target.fm_per_dbu() / g);

        let neg = ticks < 0;
        let scaled_abs = u128::from(ticks.unsigned_abs()) * num_scale;

        round_unsigned_div_to_i64(neg, scaled_abs, &[], den_scale, rounding)
    }

    #[inline]
    fn si_to_scaled_ticks(self, si: f64) -> f64 {
        if let Some(dbu_per_m) = self.dbu_per_meter_exact() {
            si * (dbu_per_m as f64)
        } else {
            (si * FM_PER_METER_F64) / (self.fm_per_dbu.get() as f64)
        }
    }
}

impl fmt::Display for DbuScale {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let fm = self.fm_per_dbu.get();

        if fm.is_multiple_of(FM_PER_UM) {
            write!(f, "{} um/dbu", fm / FM_PER_UM)
        } else if fm.is_multiple_of(FM_PER_NM) {
            write!(f, "{} nm/dbu", fm / FM_PER_NM)
        } else if fm.is_multiple_of(FM_PER_PM) {
            write!(f, "{} pm/dbu", fm / FM_PER_PM)
        } else {
            write!(f, "{fm} fm/dbu")
        }
    }
}

/// Exact signed integer length tagged with its [`DbuScale`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DbuLength {
    ticks: i64,
    scale: DbuScale,
}

impl DbuLength {
    /// Construct an exact length from a signed tick count and [`DbuScale`].
    #[must_use]
    #[inline]
    pub const fn new(ticks: i64, scale: DbuScale) -> Self {
        Self { ticks, scale }
    }

    /// Construct a zero length in the given `scale`.
    #[must_use]
    #[inline]
    pub const fn zero(scale: DbuScale) -> Self {
        Self { ticks: 0, scale }
    }

    /// Construct an exact nanometer length (`DbuScale::NANOMETER`).
    #[must_use]
    #[inline]
    pub const fn from_nm(nm: i64) -> Self {
        Self {
            ticks: nm,
            scale: DbuScale::NANOMETER,
        }
    }

    /// Construct an exact picometer length (`DbuScale::PICOMETER`).
    #[must_use]
    #[inline]
    pub const fn from_pm(pm: i64) -> Self {
        Self {
            ticks: pm,
            scale: DbuScale::PICOMETER,
        }
    }

    /// Parse a decimal length string with an optional unit directly into exact integer DBU ticks
    /// without any floating-point intermediates.
    ///
    /// Supported units are case-sensitive SI length units (`m`, `mm`, `um`/`µm`/`μm`, `nm`,
    /// `pm`, `fm`, `A`/`Å`/`Å`) and case-insensitive `dbu` (or omitted unit, defaulting to `dbu`).
    ///
    /// # Errors
    ///
    /// Returns [`DbuError::InvalidFormat`] if `text` is malformed or has an unknown unit,
    /// [`DbuError::OffGrid`] if the exact value does not land on an integer tick of `scale`, or
    /// [`DbuError::Overflow`] if the parsed value overflows `i64` or intermediate `u128` femtometers.
    pub fn parse_dbu(text: &str, scale: DbuScale) -> Result<Self, DbuError> {
        let parsed = parse_decimal_to_ratio(text, scale)?;

        if !parsed.tail.is_empty() || !parsed.acc.is_multiple_of(parsed.den) {
            return Err(DbuError::OffGrid);
        }

        let ticks = signed_u128_to_i64(parsed.neg, parsed.acc / parsed.den)?;

        Ok(Self::new(ticks, scale))
    }

    /// Parse a decimal length string with an optional unit directly into `scale`, rounding any
    /// sub-grid remainder exactly according to `rounding` with zero floating-point intermediates.
    ///
    /// Supported units match [`Self::parse_dbu`].
    ///
    /// # Errors
    ///
    /// Returns [`DbuError::InvalidFormat`] if `text` is malformed or has an unknown unit, or
    /// [`DbuError::Overflow`] if the parsed value overflows `i64` or intermediate `u128` femtometers.
    pub fn parse_dbu_rounded(
        text: &str,
        scale: DbuScale,
        rounding: Rounding,
    ) -> Result<Self, DbuError> {
        let parsed = parse_decimal_to_ratio(text, scale)?;
        let ticks =
            round_unsigned_div_to_i64(parsed.neg, parsed.acc, parsed.tail, parsed.den, rounding)?;

        Ok(Self::new(ticks, scale))
    }

    /// Signed integer tick count in [`Self::scale`].
    #[must_use]
    #[inline]
    pub const fn ticks(self) -> i64 {
        self.ticks
    }

    /// Database-unit scale attached to this length.
    #[must_use]
    #[inline]
    pub const fn scale(self) -> DbuScale {
        self.scale
    }

    /// True if `self.ticks() == 0`.
    #[must_use]
    #[inline]
    pub const fn is_zero(self) -> bool {
        self.ticks == 0
    }

    /// True if `self.ticks() < 0`.
    #[must_use]
    #[inline]
    pub const fn is_negative(self) -> bool {
        self.ticks < 0
    }

    /// Convert this exact integer length to a typed physical [`crate::f64::Length`].
    ///
    /// When `scale.dbu_per_meter_exact()` is `Some(d)`, computes `(ticks as f64) / (d as f64)`
    /// for bit-exact IEEE-754 consistency with `thaum`'s decimal units.
    #[must_use]
    #[inline]
    pub fn to_length(self) -> crate::f64::Length {
        let si = if let Some(dbu_per_m) = self.scale.dbu_per_meter_exact() {
            (self.ticks as f64) / (dbu_per_m as f64)
        } else {
            ((self.ticks as f64) * (self.scale.fm_per_dbu() as f64)) / FM_PER_METER_F64
        };

        crate::f64::Length::from_si(si)
    }

    /// Convert this exact integer length to a typed physical [`crate::f32::Length`].
    #[must_use]
    #[inline]
    pub fn to_length_f32(self) -> crate::f32::Length {
        crate::f32::Length::from_si(self.to_length().into_si() as f32)
    }

    /// Quantize a typed [`crate::f64::Length`] into `scale` using `rounding`.
    ///
    /// # Errors
    ///
    /// Returns [`DbuError::NonFinite`] if `length` is `NaN` or infinite, or [`DbuError::Overflow`]
    /// if the quantized tick count falls outside the `i64` range.
    pub fn from_length_rounded(
        length: crate::f64::Length,
        scale: DbuScale,
        rounding: Rounding,
    ) -> Result<Self, DbuError> {
        let si = length.into_si();

        if !si.is_finite() {
            return Err(DbuError::NonFinite);
        }

        let scaled = scale.si_to_scaled_ticks(si);

        if !scaled.is_finite() {
            return Err(DbuError::Overflow);
        }

        let rounded = match rounding {
            Rounding::Nearest => Float::round(scaled),
            Rounding::NearestEven => Float::round_ties_even(scaled),
            Rounding::Floor | Rounding::Ceil | Rounding::TowardZero => {
                let nearest = Float::round(scaled);

                if Magnitude::abs(nearest) < EXACT_F64_INT_LIMIT {
                    let candidate_si = Self::new(nearest as i64, scale).to_length().into_si();

                    match rounding {
                        Rounding::Floor if candidate_si > si => nearest - 1.0,
                        Rounding::Ceil if candidate_si < si => nearest + 1.0,
                        Rounding::TowardZero if nearest > 0.0 && candidate_si > si => nearest - 1.0,
                        Rounding::TowardZero if nearest < 0.0 && candidate_si < si => nearest + 1.0,
                        _ => nearest,
                    }
                } else {
                    match rounding {
                        Rounding::Floor => Float::floor(scaled),
                        Rounding::Ceil => Float::ceil(scaled),
                        Rounding::TowardZero => Float::trunc(scaled),
                        Rounding::Nearest | Rounding::NearestEven => nearest,
                    }
                }
            }
        };

        if !(MIN_I64_F64..MAX_I64_EXCL_F64).contains(&rounded) {
            return Err(DbuError::Overflow);
        }

        Ok(Self::new(rounded as i64, scale))
    }

    /// Convert a typed [`crate::f64::Length`] into `scale` only if it lands on an exact integer tick.
    ///
    /// Verifies that `length` either reconstructs to the identical SI `f64` value or lies within
    /// `<= 1e-9` DBU of an exact integer tick and round-trips cleanly back to `length`.
    ///
    /// # Errors
    ///
    /// Returns [`DbuError::NonFinite`] if `length` is `NaN` or infinite, [`DbuError::Overflow`]
    /// if the tick count falls outside `i64`, or [`DbuError::OffGrid`] if `length` does not land
    /// on an exact integer tick of `scale`.
    pub fn from_length_exact(
        length: crate::f64::Length,
        scale: DbuScale,
    ) -> Result<Self, DbuError> {
        let si = length.into_si();

        if !si.is_finite() {
            return Err(DbuError::NonFinite);
        }

        let scaled = scale.si_to_scaled_ticks(si);

        if !scaled.is_finite() {
            return Err(DbuError::Overflow);
        }

        let rounded = Float::round(scaled);

        if !(MIN_I64_F64..MAX_I64_EXCL_F64).contains(&rounded) {
            return Err(DbuError::Overflow);
        }

        let candidate = Self::new(rounded as i64, scale);
        let reconstructed = candidate.to_length().into_si();

        if reconstructed == si {
            return Ok(candidate);
        }

        let tick_err = Magnitude::abs(scaled - rounded);
        let si_tol = (1.0e-9 * scale.meters_per_dbu()).max(4.0 * f64::EPSILON * Magnitude::abs(si));

        if tick_err <= 1.0e-9 && Magnitude::abs(reconstructed - si) <= si_tol {
            Ok(candidate)
        } else {
            Err(DbuError::OffGrid)
        }
    }

    /// Checked addition of two lengths with matching [`DbuScale`].
    ///
    /// # Errors
    ///
    /// Returns [`DbuError::ScaleMismatch`] if `self.scale() != rhs.scale()`, or
    /// [`DbuError::Overflow`] if `self.ticks() + rhs.ticks()` overflows `i64`.
    #[inline]
    pub const fn checked_add(self, rhs: Self) -> Result<Self, DbuError> {
        if let Err(err) = ensure_same_scale(self.scale, rhs.scale) {
            return Err(err);
        }

        match self.ticks.checked_add(rhs.ticks) {
            Some(sum) => Ok(Self::new(sum, self.scale)),
            None => Err(DbuError::Overflow),
        }
    }

    /// Checked subtraction of two lengths with matching [`DbuScale`].
    ///
    /// # Errors
    ///
    /// Returns [`DbuError::ScaleMismatch`] if `self.scale() != rhs.scale()`, or
    /// [`DbuError::Overflow`] if `self.ticks() - rhs.ticks()` overflows `i64`.
    #[inline]
    pub const fn checked_sub(self, rhs: Self) -> Result<Self, DbuError> {
        if let Err(err) = ensure_same_scale(self.scale, rhs.scale) {
            return Err(err);
        }

        match self.ticks.checked_sub(rhs.ticks) {
            Some(diff) => Ok(Self::new(diff, self.scale)),
            None => Err(DbuError::Overflow),
        }
    }

    /// Checked negation (`-self`).
    ///
    /// # Errors
    ///
    /// Returns [`DbuError::Overflow`] if `self.ticks() == i64::MIN`.
    #[inline]
    pub const fn checked_neg(self) -> Result<Self, DbuError> {
        match self.ticks.checked_neg() {
            Some(neg) => Ok(Self::new(neg, self.scale)),
            None => Err(DbuError::Overflow),
        }
    }

    /// Checked absolute value (`|self|`).
    ///
    /// # Errors
    ///
    /// Returns [`DbuError::Overflow`] if `self.ticks() == i64::MIN`.
    #[inline]
    pub const fn checked_abs(self) -> Result<Self, DbuError> {
        match self.ticks.checked_abs() {
            Some(abs) => Ok(Self::new(abs, self.scale)),
            None => Err(DbuError::Overflow),
        }
    }

    /// Checked scalar multiplication (`self * factor`).
    ///
    /// # Errors
    ///
    /// Returns [`DbuError::Overflow`] if `self.ticks() * factor` overflows `i64`.
    #[inline]
    pub const fn checked_mul_scalar(self, factor: i64) -> Result<Self, DbuError> {
        match self.ticks.checked_mul(factor) {
            Some(prod) => Ok(Self::new(prod, self.scale)),
            None => Err(DbuError::Overflow),
        }
    }

    /// Checked truncating scalar division (`self / divisor`).
    ///
    /// # Errors
    ///
    /// Returns [`DbuError::Overflow`] if `divisor == 0` or `self.ticks() == i64::MIN && divisor == -1`.
    #[inline]
    pub const fn checked_div_scalar(self, divisor: i64) -> Result<Self, DbuError> {
        match self.ticks.checked_div(divisor) {
            Some(quot) => Ok(Self::new(quot, self.scale)),
            None => Err(DbuError::Overflow),
        }
    }

    /// Exact signed `i128` area product (`self * other`) of two lengths with matching [`DbuScale`].
    ///
    /// # Errors
    ///
    /// Returns [`DbuError::ScaleMismatch`] if `self.scale() != other.scale()`.
    #[inline]
    pub const fn checked_area(self, other: Self) -> Result<DbuArea, DbuError> {
        if let Err(err) = ensure_same_scale(self.scale, other.scale) {
            return Err(err);
        }

        let prod = (self.ticks as i128) * (other.ticks as i128);

        Ok(DbuArea::new(prod, self.scale))
    }

    /// Rescale this length into `target` without rounding.
    ///
    /// # Errors
    ///
    /// Returns [`DbuError::OffGrid`] if the length is not an exact integer multiple of `target`,
    /// or [`DbuError::Overflow`] if the rescaled tick count overflows `i64`.
    #[inline]
    pub fn rescale_exact(self, target: DbuScale) -> Result<Self, DbuError> {
        let ticks = self.scale.convert_ticks_exact(self.ticks, target)?;

        Ok(Self::new(ticks, target))
    }

    /// Rescale this length into `target` using exact `i128`/`u128` rounding.
    ///
    /// # Errors
    ///
    /// Returns [`DbuError::Overflow`] if the rescaled tick count overflows `i64`.
    #[inline]
    pub fn rescale_rounded(self, target: DbuScale, rounding: Rounding) -> Result<Self, DbuError> {
        let ticks = self
            .scale
            .convert_ticks_rounded(self.ticks, target, rounding)?;

        Ok(Self::new(ticks, target))
    }
}

impl fmt::Display for DbuLength {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.scale.fm_per_dbu() {
            FM_PER_UM => write!(f, "{} um", self.ticks),
            FM_PER_NM => write!(f, "{} nm", self.ticks),
            FM_PER_PM => write!(f, "{} pm", self.ticks),
            1 => write!(f, "{} fm", self.ticks),
            _ => write!(f, "{} dbu", self.ticks),
        }
    }
}

/// Exact signed integer area in square database units (`i128` ticks² tagged with [`DbuScale`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DbuArea {
    ticks_sq: i128,
    scale: DbuScale,
}

impl DbuArea {
    /// Construct an exact area from signed square DBU ticks and [`DbuScale`].
    #[must_use]
    #[inline]
    pub const fn new(ticks_sq: i128, scale: DbuScale) -> Self {
        Self { ticks_sq, scale }
    }

    /// Construct a zero area in `scale`.
    #[must_use]
    #[inline]
    pub const fn zero(scale: DbuScale) -> Self {
        Self { ticks_sq: 0, scale }
    }

    /// Signed area count in square database units (`dbu^2`).
    #[must_use]
    #[inline]
    pub const fn ticks_sq(self) -> i128 {
        self.ticks_sq
    }

    /// Database-unit scale attached to this area.
    #[must_use]
    #[inline]
    pub const fn scale(self) -> DbuScale {
        self.scale
    }

    /// Convert this exact integer area to a typed physical [`crate::f64::Area`].
    #[must_use]
    #[inline]
    pub fn to_area(self) -> crate::f64::Area {
        let si = if let Some(dbu_per_m) = self.scale.dbu_per_meter_exact() {
            let dbu2_per_m2 = dbu_per_m * dbu_per_m;
            (self.ticks_sq as f64) / (dbu2_per_m2 as f64)
        } else {
            let fm = self.scale.fm_per_dbu() as f64;
            ((self.ticks_sq as f64) * (fm * fm)) / FM2_PER_M2_F64
        };

        crate::f64::Area::from_si(si)
    }

    /// Quantize a typed physical [`crate::f64::Area`] into square ticks of `scale` using `rounding`.
    ///
    /// # Errors
    ///
    /// Returns [`DbuError::NonFinite`] if `area` is `NaN` or infinite, or [`DbuError::Overflow`]
    /// if the quantized square tick count falls outside the `i128` range.
    pub fn from_area_rounded(
        area: crate::f64::Area,
        scale: DbuScale,
        rounding: Rounding,
    ) -> Result<Self, DbuError> {
        let si = area.into_si();

        if !si.is_finite() {
            return Err(DbuError::NonFinite);
        }

        let scaled = if let Some(dbu_per_m) = scale.dbu_per_meter_exact() {
            let dbu2_per_m2 = dbu_per_m * dbu_per_m;
            si * (dbu2_per_m2 as f64)
        } else {
            let fm = scale.fm_per_dbu() as f64;
            (si * FM2_PER_M2_F64) / (fm * fm)
        };

        if !scaled.is_finite() {
            return Err(DbuError::Overflow);
        }

        let rounded = match rounding {
            Rounding::Nearest => Float::round(scaled),
            Rounding::NearestEven => Float::round_ties_even(scaled),
            Rounding::Floor | Rounding::Ceil | Rounding::TowardZero => {
                let nearest = Float::round(scaled);

                if Magnitude::abs(nearest) < EXACT_F64_INT_LIMIT {
                    let candidate_si = Self::new(nearest as i128, scale).to_area().into_si();

                    match rounding {
                        Rounding::Floor if candidate_si > si => nearest - 1.0,
                        Rounding::Ceil if candidate_si < si => nearest + 1.0,
                        Rounding::TowardZero if nearest > 0.0 && candidate_si > si => nearest - 1.0,
                        Rounding::TowardZero if nearest < 0.0 && candidate_si < si => nearest + 1.0,
                        _ => nearest,
                    }
                } else {
                    match rounding {
                        Rounding::Floor => Float::floor(scaled),
                        Rounding::Ceil => Float::ceil(scaled),
                        Rounding::TowardZero => Float::trunc(scaled),
                        Rounding::Nearest | Rounding::NearestEven => nearest,
                    }
                }
            }
        };

        if !(MIN_I128_F64..MAX_I128_EXCL_F64).contains(&rounded) {
            return Err(DbuError::Overflow);
        }

        Ok(Self::new(rounded as i128, scale))
    }

    /// Checked addition of two areas with matching [`DbuScale`].
    ///
    /// # Errors
    ///
    /// Returns [`DbuError::ScaleMismatch`] if `self.scale() != rhs.scale()`, or
    /// [`DbuError::Overflow`] if the sum overflows `i128`.
    #[inline]
    pub const fn checked_add(self, rhs: Self) -> Result<Self, DbuError> {
        if let Err(err) = ensure_same_scale(self.scale, rhs.scale) {
            return Err(err);
        }

        match self.ticks_sq.checked_add(rhs.ticks_sq) {
            Some(sum) => Ok(Self::new(sum, self.scale)),
            None => Err(DbuError::Overflow),
        }
    }

    /// Checked subtraction of two areas with matching [`DbuScale`].
    ///
    /// # Errors
    ///
    /// Returns [`DbuError::ScaleMismatch`] if `self.scale() != rhs.scale()`, or
    /// [`DbuError::Overflow`] if the difference overflows `i128`.
    #[inline]
    pub const fn checked_sub(self, rhs: Self) -> Result<Self, DbuError> {
        if let Err(err) = ensure_same_scale(self.scale, rhs.scale) {
            return Err(err);
        }

        match self.ticks_sq.checked_sub(rhs.ticks_sq) {
            Some(diff) => Ok(Self::new(diff, self.scale)),
            None => Err(DbuError::Overflow),
        }
    }

    /// Checked absolute area (`|self|`).
    ///
    /// # Errors
    ///
    /// Returns [`DbuError::Overflow`] if `self.ticks_sq() == i128::MIN`.
    #[inline]
    pub const fn checked_abs(self) -> Result<Self, DbuError> {
        match self.ticks_sq.checked_abs() {
            Some(abs) => Ok(Self::new(abs, self.scale)),
            None => Err(DbuError::Overflow),
        }
    }
}

impl fmt::Display for DbuArea {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.scale.fm_per_dbu() {
            FM_PER_UM => write!(f, "{} um^2", self.ticks_sq),
            FM_PER_NM => write!(f, "{} nm^2", self.ticks_sq),
            FM_PER_PM => write!(f, "{} pm^2", self.ticks_sq),
            1 => write!(f, "{} fm^2", self.ticks_sq),
            _ => write!(f, "{} dbu^2", self.ticks_sq),
        }
    }
}

/// Exact 2D mask coordinate (`(x, y)` in `i64` ticks tagged with [`DbuScale`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DbuCoord {
    x: i64,
    y: i64,
    scale: DbuScale,
}

impl DbuCoord {
    /// Construct an exact 2D mask coordinate `(x, y)` in `scale`.
    #[must_use]
    #[inline]
    pub const fn new(x: i64, y: i64, scale: DbuScale) -> Self {
        Self { x, y, scale }
    }

    /// Origin point `(0, 0)` in `scale`.
    #[must_use]
    #[inline]
    pub const fn origin(scale: DbuScale) -> Self {
        Self { x: 0, y: 0, scale }
    }

    /// Signed horizontal tick coordinate.
    #[must_use]
    #[inline]
    pub const fn x(self) -> i64 {
        self.x
    }

    /// Signed vertical tick coordinate.
    #[must_use]
    #[inline]
    pub const fn y(self) -> i64 {
        self.y
    }

    /// Database-unit scale attached to this coordinate.
    #[must_use]
    #[inline]
    pub const fn scale(self) -> DbuScale {
        self.scale
    }

    /// Horizontal coordinate as a [`DbuLength`].
    #[must_use]
    #[inline]
    pub const fn x_length(self) -> DbuLength {
        DbuLength::new(self.x, self.scale)
    }

    /// Vertical coordinate as a [`DbuLength`].
    #[must_use]
    #[inline]
    pub const fn y_length(self) -> DbuLength {
        DbuLength::new(self.y, self.scale)
    }

    /// Convert both coordinates to physical [`crate::f64::Length`] values.
    #[must_use]
    #[inline]
    pub fn to_lengths(self) -> (crate::f64::Length, crate::f64::Length) {
        (self.x_length().to_length(), self.y_length().to_length())
    }

    /// Quantize physical `(x, y)` [`crate::f64::Length`] coordinates into `scale` using `rounding`.
    ///
    /// # Errors
    ///
    /// Returns [`DbuError::NonFinite`] if either coordinate is `NaN` or infinite, or
    /// [`DbuError::Overflow`] if either quantized tick count overflows `i64`.
    pub fn from_lengths_rounded(
        x: crate::f64::Length,
        y: crate::f64::Length,
        scale: DbuScale,
        rounding: Rounding,
    ) -> Result<Self, DbuError> {
        let x_len = DbuLength::from_length_rounded(x, scale, rounding)?;
        let y_len = DbuLength::from_length_rounded(y, scale, rounding)?;

        Ok(Self::new(x_len.ticks(), y_len.ticks(), scale))
    }

    /// Translate this point by signed displacements `(dx, dy)` in the same [`DbuScale`].
    ///
    /// # Errors
    ///
    /// Returns [`DbuError::ScaleMismatch`] if `dx` or `dy` uses a different scale, or
    /// [`DbuError::Overflow`] if either coordinate sum overflows `i64`.
    #[inline]
    pub const fn checked_translate(self, dx: DbuLength, dy: DbuLength) -> Result<Self, DbuError> {
        if let Err(err) = ensure_same_scale(self.scale, dx.scale) {
            return Err(err);
        }

        if let Err(err) = ensure_same_scale(self.scale, dy.scale) {
            return Err(err);
        }

        let x = match self.x.checked_add(dx.ticks) {
            Some(v) => v,
            None => return Err(DbuError::Overflow),
        };
        let y = match self.y.checked_add(dy.ticks) {
            Some(v) => v,
            None => return Err(DbuError::Overflow),
        };

        Ok(Self::new(x, y, self.scale))
    }

    /// Compute the signed displacement `(self.x - other.x, self.y - other.y)` between two
    /// coordinates sharing the same [`DbuScale`].
    ///
    /// # Errors
    ///
    /// Returns [`DbuError::ScaleMismatch`] if `self.scale() != other.scale()`, or
    /// [`DbuError::Overflow`] if either coordinate difference overflows `i64`.
    #[inline]
    pub const fn checked_delta(self, other: Self) -> Result<(DbuLength, DbuLength), DbuError> {
        if let Err(err) = ensure_same_scale(self.scale, other.scale) {
            return Err(err);
        }

        let dx = match self.x.checked_sub(other.x) {
            Some(v) => v,
            None => return Err(DbuError::Overflow),
        };
        let dy = match self.y.checked_sub(other.y) {
            Some(v) => v,
            None => return Err(DbuError::Overflow),
        };

        Ok((
            DbuLength::new(dx, self.scale),
            DbuLength::new(dy, self.scale),
        ))
    }

    /// Exact `i128` 2D orientation determinant `(bx - ax) * (cy - ay) - (by - ay) * (cx - ax)`.
    ///
    /// Positive for counter-clockwise `(a, b, c)`, negative for clockwise, and zero for collinear
    /// triples. Avoids catastrophic floating-point cancellation at extreme layout coordinates.
    ///
    /// # Errors
    ///
    /// Returns [`DbuError::ScaleMismatch`] if the three coordinates do not share a [`DbuScale`],
    /// or [`DbuError::Overflow`] if the intermediate products or difference overflow `i128`.
    pub fn orient2d_exact(a: Self, b: Self, c: Self) -> Result<i128, DbuError> {
        ensure_same_scale(a.scale, b.scale)?;
        ensure_same_scale(a.scale, c.scale)?;

        let bax = i128::from(b.x) - i128::from(a.x);
        let bay = i128::from(b.y) - i128::from(a.y);
        let cax = i128::from(c.x) - i128::from(a.x);
        let cay = i128::from(c.y) - i128::from(a.y);

        let lhs = bax.checked_mul(cay).ok_or(DbuError::Overflow)?;
        let rhs = bay.checked_mul(cax).ok_or(DbuError::Overflow)?;

        lhs.checked_sub(rhs).ok_or(DbuError::Overflow)
    }

    /// Exact L1 (Manhattan) distance `|self.x - other.x| + |self.y - other.y|` as a [`DbuLength`].
    ///
    /// # Errors
    ///
    /// Returns [`DbuError::ScaleMismatch`] if `self.scale() != other.scale()`, or
    /// [`DbuError::Overflow`] if the total Manhattan distance overflows `i64`.
    pub fn manhattan_distance(self, other: Self) -> Result<DbuLength, DbuError> {
        ensure_same_scale(self.scale, other.scale)?;

        let dx = (i128::from(self.x) - i128::from(other.x)).unsigned_abs();
        let dy = (i128::from(self.y) - i128::from(other.y)).unsigned_abs();
        let total = dx.checked_add(dy).ok_or(DbuError::Overflow)?;
        let ticks = i64::try_from(total).map_err(|_| DbuError::Overflow)?;

        Ok(DbuLength::new(ticks, self.scale))
    }

    /// Exact squared Euclidean distance `(self.x - other.x)^2 + (self.y - other.y)^2` in `dbu^2`.
    ///
    /// # Errors
    ///
    /// Returns [`DbuError::ScaleMismatch`] if `self.scale() != other.scale()`, or
    /// [`DbuError::Overflow`] if the squared terms or their sum overflow `i128`.
    pub fn squared_distance_dbu2(self, other: Self) -> Result<i128, DbuError> {
        ensure_same_scale(self.scale, other.scale)?;

        let dx = i128::from(self.x) - i128::from(other.x);
        let dy = i128::from(self.y) - i128::from(other.y);

        let dx2 = dx.checked_mul(dx).ok_or(DbuError::Overflow)?;
        let dy2 = dy.checked_mul(dy).ok_or(DbuError::Overflow)?;

        dx2.checked_add(dy2).ok_or(DbuError::Overflow)
    }
}

impl fmt::Display for DbuCoord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "({}, {})", self.x_length(), self.y_length())
    }
}

/// Validated axis-aligned 2D bounding box `[min_x, max_x] × [min_y, max_y]` in integer DBUs.
///
/// Enforces the invariant `min_x <= max_x && min_y <= max_y` at construction and deserialization.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(try_from = "RawDbuBox")
)]
pub struct DbuBox {
    min_x: i64,
    min_y: i64,
    max_x: i64,
    max_y: i64,
    scale: DbuScale,
}

#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
struct RawDbuBox {
    min_x: i64,
    min_y: i64,
    max_x: i64,
    max_y: i64,
    scale: DbuScale,
}

#[cfg(feature = "serde")]
impl TryFrom<RawDbuBox> for DbuBox {
    type Error = DbuError;

    fn try_from(raw: RawDbuBox) -> Result<Self, Self::Error> {
        Self::from_coords(raw.min_x, raw.min_y, raw.max_x, raw.max_y, raw.scale)
    }
}

impl DbuBox {
    /// Construct a validated bounding box from its lower-left (`min`) and upper-right (`max`) corners.
    ///
    /// # Errors
    ///
    /// Returns [`DbuError::ScaleMismatch`] if `min.scale() != max.scale()`, or
    /// [`DbuError::InvalidBounds`] if `min.x() > max.x()` or `min.y() > max.y()`.
    #[inline]
    pub const fn new(min: DbuCoord, max: DbuCoord) -> Result<Self, DbuError> {
        if let Err(err) = ensure_same_scale(min.scale, max.scale) {
            return Err(err);
        }

        Self::from_coords(min.x, min.y, max.x, max.y, min.scale)
    }

    /// Construct a validated bounding box directly from integer bounds and a [`DbuScale`].
    ///
    /// # Errors
    ///
    /// Returns [`DbuError::InvalidBounds`] if `min_x > max_x` or `min_y > max_y`.
    #[inline]
    pub const fn from_coords(
        min_x: i64,
        min_y: i64,
        max_x: i64,
        max_y: i64,
        scale: DbuScale,
    ) -> Result<Self, DbuError> {
        if min_x > max_x || min_y > max_y {
            return Err(DbuError::InvalidBounds);
        }

        Ok(Self {
            min_x,
            min_y,
            max_x,
            max_y,
            scale,
        })
    }

    /// Lower-left corner `(min_x, min_y)`.
    #[must_use]
    #[inline]
    pub const fn min(self) -> DbuCoord {
        DbuCoord::new(self.min_x, self.min_y, self.scale)
    }

    /// Upper-right corner `(max_x, max_y)`.
    #[must_use]
    #[inline]
    pub const fn max(self) -> DbuCoord {
        DbuCoord::new(self.max_x, self.max_y, self.scale)
    }

    /// Database-unit scale attached to this box.
    #[must_use]
    #[inline]
    pub const fn scale(self) -> DbuScale {
        self.scale
    }

    /// Non-negative horizontal span `max_x - min_x` as a [`DbuLength`].
    ///
    /// # Errors
    ///
    /// Returns [`DbuError::Overflow`] if `max_x - min_x` overflows `i64`.
    #[inline]
    pub const fn width(self) -> Result<DbuLength, DbuError> {
        match self.max_x.checked_sub(self.min_x) {
            Some(span) => Ok(DbuLength::new(span, self.scale)),
            None => Err(DbuError::Overflow),
        }
    }

    /// Non-negative vertical span `max_y - min_y` as a [`DbuLength`].
    ///
    /// # Errors
    ///
    /// Returns [`DbuError::Overflow`] if `max_y - min_y` overflows `i64`.
    #[inline]
    pub const fn height(self) -> Result<DbuLength, DbuError> {
        match self.max_y.checked_sub(self.min_y) {
            Some(span) => Ok(DbuLength::new(span, self.scale)),
            None => Err(DbuError::Overflow),
        }
    }

    /// Exact non-negative `i128` area `(max_x - min_x) * (max_y - min_y)` as a [`DbuArea`].
    ///
    /// # Errors
    ///
    /// Returns [`DbuError::Overflow`] if the `i128` product overflows.
    #[inline]
    pub const fn area(self) -> Result<DbuArea, DbuError> {
        let w = (self.max_x as i128) - (self.min_x as i128);
        let h = (self.max_y as i128) - (self.min_y as i128);

        match w.checked_mul(h) {
            Some(ticks_sq) => Ok(DbuArea::new(ticks_sq, self.scale)),
            None => Err(DbuError::Overflow),
        }
    }

    /// Inclusive containment test (`min_x <= point.x <= max_x && min_y <= point.y <= max_y`).
    ///
    /// # Errors
    ///
    /// Returns [`DbuError::ScaleMismatch`] if `point.scale() != self.scale()`.
    #[inline]
    pub const fn contains(self, point: DbuCoord) -> Result<bool, DbuError> {
        if let Err(err) = ensure_same_scale(self.scale, point.scale) {
            return Err(err);
        }

        Ok(point.x >= self.min_x
            && point.x <= self.max_x
            && point.y >= self.min_y
            && point.y <= self.max_y)
    }

    /// Inclusive overlap test between two axis-aligned boxes sharing the same [`DbuScale`].
    ///
    /// # Errors
    ///
    /// Returns [`DbuError::ScaleMismatch`] if `other.scale() != self.scale()`.
    #[inline]
    pub const fn intersects(self, other: Self) -> Result<bool, DbuError> {
        if let Err(err) = ensure_same_scale(self.scale, other.scale) {
            return Err(err);
        }

        Ok(self.min_x <= other.max_x
            && self.max_x >= other.min_x
            && self.min_y <= other.max_y
            && self.max_y >= other.min_y)
    }

    /// Tightest axis-aligned bounding box enclosing both `self` and `other`.
    ///
    /// # Errors
    ///
    /// Returns [`DbuError::ScaleMismatch`] if `other.scale() != self.scale()`.
    #[inline]
    pub fn union(self, other: Self) -> Result<Self, DbuError> {
        ensure_same_scale(self.scale, other.scale)?;

        Ok(Self {
            min_x: self.min_x.min(other.min_x),
            min_y: self.min_y.min(other.min_y),
            max_x: self.max_x.max(other.max_x),
            max_y: self.max_y.max(other.max_y),
            scale: self.scale,
        })
    }

    /// Closed intersection of `self` and `other`, or `Ok(None)` if the boxes are disjoint.
    ///
    /// # Errors
    ///
    /// Returns [`DbuError::ScaleMismatch`] if `other.scale() != self.scale()`.
    #[inline]
    pub fn intersection(self, other: Self) -> Result<Option<Self>, DbuError> {
        ensure_same_scale(self.scale, other.scale)?;

        let min_x = self.min_x.max(other.min_x);
        let min_y = self.min_y.max(other.min_y);
        let max_x = self.max_x.min(other.max_x);
        let max_y = self.max_y.min(other.max_y);

        if min_x <= max_x && min_y <= max_y {
            Ok(Some(Self {
                min_x,
                min_y,
                max_x,
                max_y,
                scale: self.scale,
            }))
        } else {
            Ok(None)
        }
    }

    /// Expand (or shrink for negative `margin`) all four box edges by `margin`.
    ///
    /// # Errors
    ///
    /// Returns [`DbuError::ScaleMismatch`] if `margin.scale() != self.scale()`,
    /// [`DbuError::Overflow`] if any shifted edge overflows `i64`, or [`DbuError::InvalidBounds`]
    /// if a negative margin shrinks the box past empty (`min > max`).
    #[inline]
    pub fn checked_expand(self, margin: DbuLength) -> Result<Self, DbuError> {
        ensure_same_scale(self.scale, margin.scale)?;

        let min_x = self
            .min_x
            .checked_sub(margin.ticks)
            .ok_or(DbuError::Overflow)?;
        let min_y = self
            .min_y
            .checked_sub(margin.ticks)
            .ok_or(DbuError::Overflow)?;
        let max_x = self
            .max_x
            .checked_add(margin.ticks)
            .ok_or(DbuError::Overflow)?;
        let max_y = self
            .max_y
            .checked_add(margin.ticks)
            .ok_or(DbuError::Overflow)?;

        Self::from_coords(min_x, min_y, max_x, max_y, self.scale)
    }
}

/// Exact signed twice-area (`2 * area`) of a simple polygon in square database units via the
/// checked `i128` shoelace sum $\sum_i (x_i y_{i+1} - x_{i+1} y_i)$.
///
/// Positive for counter-clockwise vertex winding, negative for clockwise winding.
///
/// # Errors
///
/// Returns [`DbuError::InvalidBounds`] if `vertices.len() < 3`, [`DbuError::ScaleMismatch`] if
/// vertices carry different [`DbuScale`] values, or [`DbuError::Overflow`] if any term or partial
/// sum overflows `i128`.
pub fn polygon_signed_double_area_exact(vertices: &[DbuCoord]) -> Result<i128, DbuError> {
    if vertices.len() < 3 {
        return Err(DbuError::InvalidBounds);
    }

    let scale = vertices[0].scale();

    for v in &vertices[1..] {
        ensure_same_scale(scale, v.scale())?;
    }

    let mut sum: i128 = 0;

    for (i, &a) in vertices.iter().enumerate() {
        let b = vertices.get(i + 1).copied().unwrap_or(vertices[0]);

        let cross_pos = i128::from(a.x)
            .checked_mul(i128::from(b.y))
            .ok_or(DbuError::Overflow)?;
        let cross_neg = i128::from(b.x)
            .checked_mul(i128::from(a.y))
            .ok_or(DbuError::Overflow)?;
        let term = cross_pos.checked_sub(cross_neg).ok_or(DbuError::Overflow)?;

        sum = sum.checked_add(term).ok_or(DbuError::Overflow)?;
    }

    Ok(sum)
}

/// Exact unsigned physical [`crate::f64::Area`] of a simple polygon computed from its checked
/// `i128` shoelace sum (`|double_area| / 2 * dbu^2`).
///
/// # Errors
///
/// Returns the same [`DbuError`] variants as [`polygon_signed_double_area_exact`]:
/// [`DbuError::InvalidBounds`] for fewer than 3 vertices, [`DbuError::ScaleMismatch`] for mixed
/// scales, or [`DbuError::Overflow`] if the shoelace sum overflows `i128`.
pub fn polygon_area_exact(vertices: &[DbuCoord]) -> Result<crate::f64::Area, DbuError> {
    let double_area = polygon_signed_double_area_exact(vertices)?;
    let scale = vertices[0].scale();
    let abs_double = double_area.unsigned_abs();

    let si = if let Some(dbu_per_m) = scale.dbu_per_meter_exact() {
        let two_dbu2_per_m2 = 2.0 * ((dbu_per_m * dbu_per_m) as f64);
        (abs_double as f64) / two_dbu2_per_m2
    } else {
        let fm = scale.fm_per_dbu() as f64;
        ((abs_double as f64) * (fm * fm)) / (2.0 * FM2_PER_M2_F64)
    };

    Ok(crate::f64::Area::from_si(si))
}
