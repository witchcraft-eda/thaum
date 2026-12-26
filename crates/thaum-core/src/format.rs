//! Human-readable SI and explicit-unit display wrappers for physical quantities.

#[cfg(feature = "alloc")]
use alloc::borrow::Cow;
#[cfg(feature = "alloc")]
use alloc::format;
#[cfg(feature = "alloc")]
use alloc::string::{String, ToString};
use broomstick_core::Magnitude;
use core::fmt;

use crate::unit::{Compound, Defined, Entry, Named};

/// Find a finite reading near `approx` that converts back to the original SI value.
///
/// Checks the nearest two neighbors in each direction and prefers short decimals.
/// Both signs of zero are treated as zero. For lossless serialization, fall back
/// to the original SI value and symbol when this returns `None`.
pub fn try_roundtrip_value(si: f64, approx: f64, to_si: impl Fn(f64) -> f64) -> Option<f64> {
    if !si.is_finite() {
        return None;
    }
    crate::prefixed::shortest_exact_scaled(normalize_zero(si).to_bits(), approx, |v| {
        normalize_zero(to_si(v))
    })
}

/// Choose a short decimal near `approx` that converts back to the original SI
/// value. If no nearby candidate round-trips, keep the supplied approximation.
pub fn roundtrip_value(si: f64, approx: f64, to_si: impl Fn(f64) -> f64) -> f64 {
    try_roundtrip_value(si, approx, to_si).unwrap_or_else(|| normalize_zero(approx))
}

/// Map both signed zeros to positive zero for display.
pub fn normalize_zero(value: f64) -> f64 {
    if value == 0.0 { 0.0 } else { value }
}

/// A label that can be streamed directly into a formatter.
pub trait DisplayUnit: fmt::Display {
    /// A single borrowed symbol, when available.
    fn as_symbol(&self) -> Option<&str>;

    #[doc(hidden)]
    fn needs_group(&self) -> bool {
        self.as_symbol()
            .is_none_or(|s| s.contains(['*', '/', '·', '⋅']))
    }
}

impl DisplayUnit for &str {
    fn as_symbol(&self) -> Option<&str> {
        Some(self)
    }
}

impl<E: Entry> fmt::Display for Named<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(E::SYMBOL)
    }
}

impl<E: Entry> DisplayUnit for Named<E> {
    fn as_symbol(&self) -> Option<&str> {
        Some(E::SYMBOL)
    }
}

impl fmt::Display for Defined<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.symbol)
    }
}

impl DisplayUnit for Defined<'_> {
    fn as_symbol(&self) -> Option<&str> {
        Some(self.symbol)
    }
}

impl<L: DisplayUnit, R: DisplayUnit, const D: bool> fmt::Display for Compound<L, R, D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, f)?;
        f.write_str(if D { "/" } else { "*" })?;
        if self.1.needs_group() {
            f.write_str("(")?;
            fmt::Display::fmt(&self.1, f)?;
            f.write_str(")")
        } else {
            fmt::Display::fmt(&self.1, f)
        }
    }
}

impl<L: DisplayUnit, R: DisplayUnit, const D: bool> DisplayUnit for Compound<L, R, D> {
    fn as_symbol(&self) -> Option<&str> {
        None
    }
}

#[cfg(feature = "alloc")]
fn label(unit: &impl DisplayUnit) -> Cow<'_, str> {
    match unit.as_symbol() {
        Some(text) => Cow::Borrowed(text),
        None => Cow::Owned(unit.to_string()),
    }
}

#[cfg(feature = "alloc")]
impl<Q, S: DisplayUnit> crate::Unit<Q, S> {
    /// Materialize the label, allocating only for a compound expression.
    pub fn symbol(&self) -> Cow<'_, str> {
        label(&self.spec)
    }
}

/// A reading in the requested unit. Width and precision apply to the value.
#[derive(Clone, Copy, Debug)]
pub struct DisplayIn<S = &'static str> {
    value: f64,
    symbol: S,
}

impl<S: DisplayUnit> DisplayIn<S> {
    /// Create a display wrapper pairing a converted reading value with its unit label.
    pub const fn new(value: f64, symbol: S) -> Self {
        Self { value, symbol }
    }

    /// Return the converted numeric reading value.
    pub const fn value(&self) -> f64 {
        self.value
    }

    /// Materialize the label. Formatting the reading directly avoids this
    /// allocation for compound units.
    #[cfg(feature = "alloc")]
    pub fn symbol(&self) -> Cow<'_, str> {
        label(&self.symbol)
    }
}

impl<S: DisplayUnit> fmt::Display for DisplayIn<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_reading(f, self.value, &self.symbol)
    }
}

pub(crate) fn write_reading<T: crate::RealScalar + fmt::Display>(
    f: &mut fmt::Formatter<'_>,
    value: T,
    symbol: &impl DisplayUnit,
) -> fmt::Result {
    if !value.to_f64().is_finite() {
        return f.write_str("—");
    }

    let value = if value.to_f64() == 0.0 {
        T::from_f64(0.0)
    } else {
        value
    };
    fmt::Display::fmt(&value, f)?;

    // Numeric precision and padding must never truncate the label.
    match symbol.as_symbol() {
        Some("") => Ok(()),
        Some(text) => {
            if !matches!(text, "°" | "%") {
                f.write_str(" ")?;
            }
            f.write_str(text)
        }
        None => write!(f, " {symbol}"),
    }
}

/// Wrapper returned by `quantity.display_si(base_symbol)`. See [`display_si`]
/// for prefix selection.
#[derive(Clone, Copy, Debug)]
pub struct DisplaySi {
    si_value: f64,
    base_symbol: &'static str,
}

impl DisplaySi {
    /// Create an engineering SI display wrapper for a canonical SI value and base symbol.
    #[inline]
    pub const fn new(si_value: f64, base_symbol: &'static str) -> Self {
        Self {
            si_value,
            base_symbol,
        }
    }
}

/// Engineering SI prefixes across the full 24-prefix range (`Q`..=`q`, multiples of `10^3`)
/// in descending order with their Unicode, ASCII, SPICE, and LaTeX spellings.
const DISPLAY_PREFIXES: &[(i8, &str, &str, &str, &str)] = &[
    (30, "Q", "Q", "Q", "Q"),
    (27, "R", "R", "R", "R"),
    (24, "Y", "Y", "Y", "Y"),
    (21, "Z", "Z", "Z", "Z"),
    (18, "E", "E", "E", "E"),
    (15, "P", "P", "P", "P"),
    (12, "T", "T", "t", "T"),
    (9, "G", "G", "g", "G"),
    (6, "M", "M", "meg", "M"),
    (3, "k", "k", "k", "k"),
    (0, "", "", "", ""),
    (-3, "m", "m", "m", "m"),
    (-6, "µ", "u", "u", r"\mu"),
    (-9, "n", "n", "n", "n"),
    (-12, "p", "p", "p", "p"),
    (-15, "f", "f", "f", "f"),
    (-18, "a", "a", "a", "a"),
    (-21, "z", "z", "z", "z"),
    (-24, "y", "y", "y", "y"),
    (-27, "r", "r", "r", "r"),
    (-30, "q", "q", "q", "q"),
];

const ZERO_PREFIX_INDEX: usize = 10;

const _: () = assert!(DISPLAY_PREFIXES[ZERO_PREFIX_INDEX].0 == 0);

#[inline]
fn scale_for_exp(si_value: f64, exp10: i8) -> f64 {
    match exp10 {
        30 => si_value / 1e30,
        27 => si_value / 1e27,
        24 => si_value / 1e24,
        -24 => si_value * 1e24,
        -27 => si_value * 1e27,
        -30 => si_value * 1e30,
        _ => crate::unit::LinearScale::decimal(exp10)
            .inverse()
            .apply(si_value),
    }
}

#[inline]
fn threshold_for_exp(exp10: i8) -> f64 {
    match exp10 {
        30 => 1e30,
        27 => 1e27,
        24 => 1e24,
        -24 => 1e-24,
        -27 => 1e-27,
        -30 => 1e-30,
        _ => crate::unit::prefix_threshold(exp10),
    }
}

/// Select the engineering `(scaled_value, prefix)` pair for a finite SI scalar in `[1e-18, 1e15)`
/// (plus zero, which maps to `(0.0, "")`).
///
/// Values outside `[1e-18, 1e15)` and non-finite inputs return `None` so callers can fall back to
/// scientific notation. Uses exact power-of-10 division/multiplication (`1e1..=1e18`) so displayed
/// decimals match IEEE-754 single-rounded values cleanly.
pub fn select_si_prefix(si_value: f64) -> Option<(f64, &'static str)> {
    if !si_value.is_finite() {
        return None;
    }
    let a = Magnitude::abs(si_value);
    if a == 0.0 {
        return Some((0.0, ""));
    }
    if !(1e-18..1e15).contains(&a) {
        return None;
    }
    for &(exp10, unicode, _, _, _) in DISPLAY_PREFIXES {
        if a >= threshold_for_exp(exp10) {
            return Some((scale_for_exp(si_value, exp10), unicode));
        }
    }
    None
}

/// Whether [`display_si`] can safely prepend an engineering prefix to this symbol.
///
/// The formatter accepts prefixable unit symbols and the noise densities
/// `V/rtHz` and `A/rtHz`. It keeps powers such as `m^2` intact because a prefix
/// on the meter would also be squared.
pub fn accepts_display_prefix(symbol: &str) -> bool {
    matches!(symbol, "V/rtHz" | "A/rtHz") || crate::si::is_prefixable_symbol(symbol)
}

/// Format an SI scalar like [`display_si`], with `precision` decimal places.
#[cfg(feature = "alloc")]
pub fn format_si(si_value: f64, base_symbol: &str, precision: usize) -> String {
    format!("{:.precision$}", display_si(si_value, base_symbol))
}

impl fmt::Display for DisplaySi {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&display_si(self.si_value, self.base_symbol), f)
    }
}

/// Stack-allocated formatted number buffer for zero-allocation rounding/trimming checks.
struct NumBuf {
    buf: [u8; 64],
    len: usize,
}

impl NumBuf {
    fn new() -> Self {
        Self {
            buf: [0; 64],
            len: 0,
        }
    }

    fn as_str(&self) -> &str {
        core::str::from_utf8(&self.buf[..self.len]).unwrap_or("")
    }
}

impl fmt::Write for NumBuf {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let bytes = s.as_bytes();
        if self.len + bytes.len() > self.buf.len() {
            return Err(fmt::Error);
        }
        self.buf[self.len..self.len + bytes.len()].copy_from_slice(bytes);
        self.len += bytes.len();
        Ok(())
    }
}

/// Returns `true` if formatting `|scaled|` at `precision` rounds up to `1000` (crossing a prefix decade).
fn rounds_to_thousand(scaled: f64, precision: usize) -> bool {
    use fmt::Write;
    let abs = Magnitude::abs(scaled);
    if abs < 999.5 {
        return false;
    }
    if abs >= 1000.0 {
        return true;
    }
    let mut buf = NumBuf::new();
    if write!(buf, "{abs:.precision$}").is_err() {
        return false;
    }
    let int_part = buf.as_str().split('.').next().unwrap_or("");
    int_part.len() >= 4
}

fn select_prefix_index(
    si_value: f64,
    min_exp: i8,
    max_exp: i8,
    explicit_precision: Option<usize>,
) -> Option<(f64, usize)> {
    let a = Magnitude::abs(si_value);

    if a == 0.0 {
        return Some((0.0, ZERO_PREFIX_INDEX));
    }

    let clamped_min = min_exp.clamp(-30, 30);
    let clamped_max = max_exp.clamp(-30, 30);

    if clamped_min > clamped_max {
        return None;
    }

    let upper = threshold_for_exp(clamped_max) * 1000.0;
    let lower = threshold_for_exp(clamped_min);

    if a < lower || a >= upper {
        return None;
    }

    for (idx, &(exp10, ..)) in DISPLAY_PREFIXES.iter().enumerate() {
        if exp10 > clamped_max || exp10 < clamped_min {
            continue;
        }

        if a >= threshold_for_exp(exp10) {
            let scaled = scale_for_exp(si_value, exp10);
            let p = explicit_precision.unwrap_or(if Magnitude::abs(scaled) >= 100.0 {
                1
            } else {
                2
            });

            if rounds_to_thousand(scaled, p) {
                if idx > 0 && DISPLAY_PREFIXES[idx - 1].0 <= clamped_max {
                    let next_idx = idx - 1;
                    let next_scaled = scale_for_exp(si_value, DISPLAY_PREFIXES[next_idx].0);
                    return Some((next_scaled, next_idx));
                }

                return None;
            }

            return Some((scaled, idx));
        }
    }

    None
}

/// Unit spelling convention used by [`DisplayStyle`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnitNotation {
    /// Unicode SI prefixes and symbols (`µ`, `Ω`, e.g. `"1.50 µV"`, `"2.20 kΩ"`).
    Unicode,
    /// ASCII SI prefixes and symbols (`u`, `ohm`, e.g. `"1.50 uV"`, `"2.20 kohm"`).
    Ascii,
    /// SPICE engineering notation (`meg` for 10^6, `u` for 10^-6, e.g. `"1.5u"`, `"2.2meg"`).
    Spice,
    /// LaTeX math notation (e.g. `"1.50\\,\\mu\\mathrm{V}"`, `"2.20\\,\\mathrm{k}\\Omega"`).
    Latex,
}

/// Composable formatting configuration for physical quantities (`#![no_std]` compatible).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DisplayStyle {
    /// Unit and prefix spelling convention (Unicode, ASCII, SPICE, or LaTeX).
    pub notation: UnitNotation,
    /// Fixed decimal precision, or `None` for adaptive precision (2 below 100, 1 at/above 100; 0 for zero).
    pub precision: Option<usize>,
    /// Whether to emit the base unit symbol after the engineering prefix.
    pub include_unit: bool,
    /// Whether to insert a space between the number and the prefix/unit.
    pub space_before_unit: bool,
    /// Whether to strip trailing decimal zeros (`"1.50"` -> `"1.5"`, `"10.00"` -> `"10"`).
    pub trim_trailing_zeros: bool,
    /// Marker written for `NaN` and `±∞`.
    pub non_finite: &'static str,
    /// Smallest engineering prefix exponent (multiple of 3 in `-30..=30`).
    pub min_prefix_exp: i8,
    /// Largest engineering prefix exponent (multiple of 3 in `-30..=30`).
    pub max_prefix_exp: i8,
}

impl DisplayStyle {
    /// Standard Unicode engineering SI display (`"1.50 µV"`, `"2.20 kΩ"`, `"—"` for non-finite).
    pub const ENGINEERING: Self = Self {
        notation: UnitNotation::Unicode,
        precision: None,
        include_unit: true,
        space_before_unit: true,
        trim_trailing_zeros: false,
        non_finite: "—",
        min_prefix_exp: -18,
        max_prefix_exp: 12,
    };

    /// Pure ASCII engineering SI display (`"1.50 uV"`, `"2.20 kohm"`).
    pub const ASCII: Self = Self {
        notation: UnitNotation::Ascii,
        ..Self::ENGINEERING
    };

    /// Compact SPICE literal without unit tail (`"1.5u"`, `"2.2meg"`, `"10k"`).
    /// Caps lower prefix at femto (`1e-15`) because bare `a` denotes Amperes in SPICE.
    pub const SPICE: Self = Self {
        notation: UnitNotation::Spice,
        precision: None,
        include_unit: false,
        space_before_unit: false,
        trim_trailing_zeros: true,
        non_finite: "0",
        min_prefix_exp: -15,
        max_prefix_exp: 12,
    };

    /// Compact SPICE literal with ASCII unit tail (`"1.5uF"`, `"2.2megohm"`, `"10kohm"`).
    pub const SPICE_WITH_UNIT: Self = Self {
        include_unit: true,
        ..Self::SPICE
    };

    /// LaTeX math display (`"1.50\\,\\mu\\mathrm{V}"`, `"2.20\\,\\mathrm{k}\\Omega"`).
    pub const LATEX: Self = Self {
        notation: UnitNotation::Latex,
        non_finite: r"\text{—}",
        ..Self::ENGINEERING
    };

    /// Override the decimal precision with a fixed number of fractional digits.
    #[inline]
    pub const fn with_precision(mut self, precision: usize) -> Self {
        self.precision = Some(precision);
        self
    }

    /// Set whether the base unit symbol is emitted after the prefix.
    #[inline]
    pub const fn with_unit(mut self, include_unit: bool) -> Self {
        self.include_unit = include_unit;
        self
    }

    /// Set whether a space separates the formatted number from the prefix and unit.
    #[inline]
    pub const fn with_space(mut self, space_before_unit: bool) -> Self {
        self.space_before_unit = space_before_unit;
        self
    }

    /// Set whether trailing fractional zeros and a trailing decimal point are stripped.
    #[inline]
    pub const fn with_trim_zeros(mut self, trim_trailing_zeros: bool) -> Self {
        self.trim_trailing_zeros = trim_trailing_zeros;
        self
    }

    /// Set the placeholder text emitted for `NaN` and infinite values.
    #[inline]
    pub const fn with_non_finite(mut self, marker: &'static str) -> Self {
        self.non_finite = marker;
        self
    }

    /// Restrict the engineering prefix exponents to `[min_exp, max_exp]` (multiples of 3 in `-30..=30`).
    #[inline]
    pub const fn with_prefix_range(mut self, min_exp: i8, max_exp: i8) -> Self {
        self.min_prefix_exp = min_exp;
        self.max_prefix_exp = max_exp;
        self
    }
}

/// Display wrapper pairing a canonical SI value, base symbol, and [`DisplayStyle`].
#[derive(Clone, Copy, Debug)]
pub struct DisplayWith<'a> {
    si_value: f64,
    base_symbol: &'a str,
    style: DisplayStyle,
}

impl<'a> DisplayWith<'a> {
    /// Create a display wrapper pairing a canonical SI value, base symbol, and [`DisplayStyle`].
    #[inline]
    pub const fn new(si_value: f64, base_symbol: &'a str, style: DisplayStyle) -> Self {
        Self {
            si_value,
            base_symbol,
            style,
        }
    }
}

fn write_formatted_number(
    f: &mut fmt::Formatter<'_>,
    value: f64,
    precision: usize,
    scientific: bool,
    sign_plus: bool,
    trim_zeros: bool,
) -> fmt::Result {
    use fmt::Write;
    let value = if value == 0.0 { 0.0 } else { value };
    if !trim_zeros {
        return match (scientific, sign_plus) {
            (false, true) => write!(f, "{value:+.precision$}"),
            (false, false) => write!(f, "{value:.precision$}"),
            (true, true) => write!(f, "{value:+.precision$e}"),
            (true, false) => write!(f, "{value:.precision$e}"),
        };
    }
    let mut buf = NumBuf::new();
    let res = match (scientific, sign_plus) {
        (false, true) => write!(buf, "{value:+.precision$}"),
        (false, false) => write!(buf, "{value:.precision$}"),
        (true, true) => write!(buf, "{value:+.precision$e}"),
        (true, false) => write!(buf, "{value:.precision$e}"),
    };
    if res.is_err() {
        return match (scientific, sign_plus) {
            (false, true) => write!(f, "{value:+.precision$}"),
            (false, false) => write!(f, "{value:.precision$}"),
            (true, true) => write!(f, "{value:+.precision$e}"),
            (true, false) => write!(f, "{value:.precision$e}"),
        };
    }
    let text = buf.as_str();
    if scientific {
        if let Some((mant, exp)) = text.split_once('e') {
            let trimmed = if mant.contains('.') {
                mant.trim_end_matches('0').trim_end_matches('.')
            } else {
                mant
            };
            write!(f, "{trimmed}e{exp}")
        } else {
            f.write_str(text)
        }
    } else if text.contains('.') {
        f.write_str(text.trim_end_matches('0').trim_end_matches('.'))
    } else {
        f.write_str(text)
    }
}

fn superscript_ascii_digit(c: char) -> Option<char> {
    match c {
        '⁰' => Some('0'),
        '¹' => Some('1'),
        '²' => Some('2'),
        '³' => Some('3'),
        '⁴' => Some('4'),
        '⁵' => Some('5'),
        '⁶' => Some('6'),
        '⁷' => Some('7'),
        '⁸' => Some('8'),
        '⁹' => Some('9'),
        _ => None,
    }
}

fn write_ascii_symbol(w: &mut impl fmt::Write, unit: &str) -> fmt::Result {
    let mut chars = unit.chars().peekable();

    while let Some(c) = chars.next() {
        match c {
            'µ' | 'μ' => w.write_str("u")?,
            'Ω' | 'Ω' => w.write_str("ohm")?,
            '°' => w.write_str("deg")?,
            '℃' => w.write_str("degC")?,
            '℉' => w.write_str("degF")?,
            '√' => w.write_str("rt")?,
            'Δ' | '∆' => w.write_str("delta_")?,
            '·' | '⋅' => w.write_str("*")?,
            '−' => w.write_str("-")?,
            '⁻' | '⁺' => {
                w.write_str(if c == '⁻' { "^-" } else { "^+" })?;
                while let Some(d) = chars.peek().copied().and_then(superscript_ascii_digit) {
                    chars.next();
                    w.write_char(d)?;
                }
            }
            other => {
                if let Some(d) = superscript_ascii_digit(other) {
                    w.write_char('^')?;
                    w.write_char(d)?;
                    while let Some(next_d) = chars.peek().copied().and_then(superscript_ascii_digit)
                    {
                        chars.next();
                        w.write_char(next_d)?;
                    }
                } else {
                    w.write_char(other)?;
                }
            }
        }
    }

    Ok(())
}

fn write_latex_unit(
    f: &mut fmt::Formatter<'_>,
    prefix_tex: &str,
    base_symbol: &str,
) -> fmt::Result {
    if prefix_tex.is_empty() && base_symbol.is_empty() {
        return Ok(());
    }
    f.write_str(r"\,")?;
    if !prefix_tex.is_empty() {
        if prefix_tex.starts_with('\\') {
            f.write_str(prefix_tex)?;
        } else {
            write!(f, r"\mathrm{{{prefix_tex}}}")?;
        }
    }
    if !base_symbol.is_empty() {
        match base_symbol {
            "Ω" | "Ω" | "ohm" => f.write_str(r"\Omega")?,
            "°" => f.write_str(r"^{\circ}")?,
            other => write!(f, r"\mathrm{{{other}}}")?,
        }
    }
    Ok(())
}

impl fmt::Display for DisplayWith<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let style = self.style;
        if !self.si_value.is_finite() {
            return f.write_str(style.non_finite);
        }

        let explicit_precision = f.precision().or(style.precision);
        let sign_plus = f.sign_plus();
        let unit_text = if style.include_unit {
            self.base_symbol
        } else {
            ""
        };
        let can_prefix = !style.include_unit || accepts_display_prefix(self.base_symbol);

        let selected = if can_prefix {
            select_prefix_index(
                self.si_value,
                style.min_prefix_exp,
                style.max_prefix_exp,
                explicit_precision,
            )
        } else if self.si_value == 0.0 || (1.0..1000.0).contains(&Magnitude::abs(self.si_value)) {
            let zero_idx = ZERO_PREFIX_INDEX;
            let p = explicit_precision.unwrap_or(if Magnitude::abs(self.si_value) >= 100.0 {
                1
            } else {
                2
            });
            if self.si_value != 0.0 && rounds_to_thousand(self.si_value, p) {
                None
            } else {
                Some((
                    if self.si_value == 0.0 {
                        0.0
                    } else {
                        self.si_value
                    },
                    zero_idx,
                ))
            }
        } else {
            None
        };

        let (prefix_str, scientific, num_val, p) = match selected {
            Some((scaled, idx)) => {
                let (_, unicode, ascii, spice, latex) = DISPLAY_PREFIXES[idx];
                let pfx = match style.notation {
                    UnitNotation::Unicode => unicode,
                    UnitNotation::Ascii => ascii,
                    UnitNotation::Spice => spice,
                    UnitNotation::Latex => latex,
                };
                if scaled == 0.0 && explicit_precision.is_none() {
                    if sign_plus {
                        f.write_str("+0")?;
                    } else {
                        f.write_str("0")?;
                    }
                    return match style.notation {
                        UnitNotation::Latex => write_latex_unit(f, "", unit_text),
                        UnitNotation::Ascii | UnitNotation::Spice => {
                            if !unit_text.is_empty() {
                                if style.space_before_unit {
                                    f.write_str(" ")?;
                                }
                                write_ascii_symbol(f, unit_text)?;
                            }
                            Ok(())
                        }
                        UnitNotation::Unicode => {
                            if !unit_text.is_empty() {
                                if style.space_before_unit {
                                    f.write_str(" ")?;
                                }
                                f.write_str(unit_text)?;
                            }
                            Ok(())
                        }
                    };
                }
                let p = explicit_precision.unwrap_or(if Magnitude::abs(scaled) >= 100.0 {
                    1
                } else {
                    2
                });
                (pfx, false, scaled, p)
            }
            None => {
                let p = explicit_precision.unwrap_or(2);
                ("", true, self.si_value, p)
            }
        };

        write_formatted_number(
            f,
            num_val,
            p,
            scientific,
            sign_plus,
            style.trim_trailing_zeros,
        )?;

        let has_tail = !prefix_str.is_empty() || !unit_text.is_empty();
        if !has_tail {
            return Ok(());
        }
        match style.notation {
            UnitNotation::Latex => write_latex_unit(f, prefix_str, unit_text),
            UnitNotation::Unicode => {
                if style.space_before_unit {
                    f.write_str(" ")?;
                }
                f.write_str(prefix_str)?;
                f.write_str(unit_text)
            }
            UnitNotation::Ascii | UnitNotation::Spice => {
                if style.space_before_unit {
                    f.write_str(" ")?;
                }
                f.write_str(prefix_str)?;
                write_ascii_symbol(f, unit_text)
            }
        }
    }
}

/// Display an SI value using a customizable [`DisplayStyle`].
#[inline]
pub const fn display_with<'a>(
    si_value: f64,
    base_symbol: &'a str,
    style: DisplayStyle,
) -> DisplayWith<'a> {
    DisplayWith::new(si_value, base_symbol, style)
}

/// Display a value in the supplied coherent SI symbol with an engineering
/// prefix where supported. Powers, compound units and `kg` keep their symbol
/// and use scientific notation when a prefix would otherwise be needed.
///
/// ```
/// # extern crate thaum_core as thaum;
/// use thaum::format::display_si;
/// assert_eq!(format!("{:+.2}", display_si(0.001, "V")), "+1.00 mV");
/// assert_eq!(display_si(0.001, "m^2").to_string(), "1.00e-3 m^2");
/// ```
pub fn display_si(si_value: f64, base_symbol: &str) -> DisplayWith<'_> {
    DisplayWith::new(si_value, base_symbol, DisplayStyle::ENGINEERING)
}

/// ASCII spelling for a unit in a serialized reading or series header.
#[cfg(feature = "alloc")]
pub fn normalize_ascii_unit_symbol(unit: &str) -> String {
    let mut out = String::with_capacity(unit.len());
    let _ = write_ascii_symbol(&mut out, unit);
    out
}

/// Format a canonical SI scalar with automatic engineering SI prefixes across the full
/// quecto-to-quetta (`10^-30..=10^30`) range.
///
/// Uses Unicode SI prefixes and symbols (`"1.23 µF"`, `"2.2 kΩ"`, `"4.7 pF"`), normalizes
/// zero (`"0 F"`), preserves negative signs (`"-2.2 kΩ"`), trims trailing fractional zeros,
/// and renders non-finite values as `"—"`.
#[cfg(feature = "alloc")]
pub fn format_engineering(value_si: f64, base_unit: &str) -> String {
    format_engineering_with(value_si, base_unit, None, false)
}

/// Format a canonical SI scalar with automatic engineering SI prefixes across the full
/// quecto-to-quetta (`10^-30..=10^30`) range, with optional fixed decimal precision and
/// ASCII-only spelling (`"u"` for micro, `"ohm"` for ohm).
///
/// When `precision` is `None`, adaptive precision is used and trailing fractional zeros are
/// trimmed (`"2.2 kΩ"`, `"1.23 uF"`). When `precision` is `Some(p)`, exactly `p` decimal
/// places are emitted (`"2.20 kΩ"`). Non-finite values render as `"—"`.
#[cfg(feature = "alloc")]
pub fn format_engineering_with(
    value_si: f64,
    base_unit: &str,
    precision: Option<usize>,
    ascii: bool,
) -> String {
    let base_style = if ascii {
        DisplayStyle::ASCII
    } else {
        DisplayStyle::ENGINEERING
    };

    let mut style = base_style
        .with_prefix_range(-30, 30)
        .with_trim_zeros(precision.is_none());

    if let Some(p) = precision {
        style = style.with_precision(p);
    }

    display_with(value_si, base_unit, style).to_string()
}

/// Stack-allocated parsed exponent for zero-allocation Unicode/LaTeX unit formatting.
struct ParsedExp {
    sign: Option<char>,
    digits: [u8; 24],
    len: usize,
}

impl ParsedExp {
    fn as_digits(&self) -> &str {
        core::str::from_utf8(&self.digits[..self.len]).unwrap_or("")
    }
}

fn ascii_digit_to_superscript(digit: u8) -> char {
    match digit {
        b'0' => '⁰',
        b'1' => '¹',
        b'2' => '²',
        b'3' => '³',
        b'4' => '⁴',
        b'5' => '⁵',
        b'6' => '⁶',
        b'7' => '⁷',
        b'8' => '⁸',
        _ => '⁹',
    }
}

fn take_trailing_exponent(s: &str, pos: &mut usize) -> Option<ParsedExp> {
    let orig = *pos;
    let first = s[*pos..].chars().next()?;

    // 1. Caret exponent: `^2`, `^-3`, `^+2`, `^−2`
    if first == '^' {
        *pos += 1;

        let sign = match s[*pos..].chars().next() {
            Some('+') => {
                *pos += 1;
                Some('+')
            }
            Some(c @ ('-' | '−')) => {
                *pos += c.len_utf8();
                Some('-')
            }
            _ => None,
        };

        let mut digits = [0u8; 24];
        let mut len = 0;

        while let Some(c) = s[*pos..].chars().next().filter(char::is_ascii_digit) {
            if len < digits.len() {
                digits[len] = c as u8;
                len += 1;
            }
            *pos += 1;
        }

        if len > 0 {
            return Some(ParsedExp { sign, digits, len });
        }

        *pos = orig;
        return None;
    }

    // 2. Unicode superscript exponent: `²`, `⁻³`, `⁺²`
    if matches!(first, '⁺' | '⁻') || superscript_ascii_digit(first).is_some() {
        let sign = match first {
            '⁺' => {
                *pos += '⁺'.len_utf8();
                Some('+')
            }
            '⁻' => {
                *pos += '⁻'.len_utf8();
                Some('-')
            }
            _ => None,
        };

        let mut digits = [0u8; 24];
        let mut len = 0;

        while let Some(c) = s[*pos..].chars().next() {
            let Some(d) = superscript_ascii_digit(c) else {
                break;
            };
            if len < digits.len() {
                digits[len] = d as u8;
                len += 1;
            }
            *pos += c.len_utf8();
        }

        if len > 0 {
            return Some(ParsedExp { sign, digits, len });
        }

        *pos = orig;
        return None;
    }

    // 3. UCUM-style attached signed/unsigned exponent at term boundary: `s2`, `s-2`, `cm-3`, `(m.s)-1`
    if matches!(first, '+' | '-') || first.is_ascii_digit() {
        let sign = match first {
            '+' => {
                *pos += 1;
                Some('+')
            }
            '-' => {
                *pos += 1;
                Some('-')
            }
            _ => None,
        };

        let mut digits = [0u8; 24];
        let mut len = 0;

        while let Some(c) = s[*pos..].chars().next().filter(char::is_ascii_digit) {
            if len < digits.len() {
                digits[len] = c as u8;
                len += 1;
            }
            *pos += 1;
        }

        let at_boundary = matches!(
            s[*pos..].chars().next(),
            None | Some('*' | '·' | '⋅' | '.' | '/' | ')' | ' ' | '\t')
        );

        if len > 0 && at_boundary {
            return Some(ParsedExp { sign, digits, len });
        }

        *pos = orig;
    }

    None
}

fn write_exp_unicode(w: &mut impl fmt::Write, exp: &ParsedExp) -> fmt::Result {
    match exp.sign {
        Some('-') => w.write_char('⁻')?,
        Some('+') => w.write_char('⁺')?,
        _ => {}
    }

    for &b in &exp.digits[..exp.len] {
        w.write_char(ascii_digit_to_superscript(b))?;
    }

    Ok(())
}

fn write_exp_latex(w: &mut impl fmt::Write, exp: &ParsedExp) -> fmt::Result {
    w.write_str("^{")?;

    if let Some(sign) = exp.sign {
        w.write_char(sign)?;
    }

    w.write_str(exp.as_digits())?;
    w.write_char('}')
}

fn is_si_prefix_str(pfx: &str) -> bool {
    matches!(
        pfx,
        "Q" | "R"
            | "Y"
            | "Z"
            | "E"
            | "P"
            | "T"
            | "G"
            | "M"
            | "k"
            | "h"
            | "da"
            | "d"
            | "c"
            | "m"
            | "u"
            | "µ"
            | "μ"
            | "n"
            | "p"
            | "f"
            | "a"
            | "z"
            | "y"
            | "r"
            | "q"
    )
}

fn split_prefix_ohm(atom: &str) -> Option<&str> {
    let prefix = atom
        .strip_suffix("ohm")
        .or_else(|| atom.strip_suffix("Ohm"))
        .or_else(|| atom.strip_suffix('Ω'))
        .or_else(|| atom.strip_suffix('Ω'))?;

    if !prefix.is_empty() && is_si_prefix_str(prefix) {
        Some(prefix)
    } else {
        None
    }
}

fn is_micro_unit_tail(rest: &str) -> bool {
    !rest.is_empty()
        && (crate::si::is_prefixable_symbol(rest)
            || matches!(
                rest,
                "Ohm"
                    | "ohm"
                    | "Ω"
                    | "Ω"
                    | "L"
                    | "l"
                    | "bar"
                    | "eV"
                    | "t"
                    | "dyn"
                    | "erg"
                    | "P"
                    | "St"
                    | "G"
                    | "Mx"
                    | "Oe"
            ))
}

fn write_atom_unicode(w: &mut impl fmt::Write, atom: &str) -> fmt::Result {
    match atom {
        "degC" => return w.write_str("°C"),
        "degF" => return w.write_str("°F"),
        "deg" => return w.write_str("°"),
        "delta_degC" => return w.write_str("Δ°C"),
        "delta_degF" => return w.write_str("Δ°F"),
        "delta_K" => return w.write_str("ΔK"),
        "rtHz" => return w.write_str("√Hz"),
        "dBohm" | "dBΩ" | "dBΩ" => return w.write_str("dBΩ"),
        "dBuV" | "dBµV" | "dBμV" => return w.write_str("dBµV"),
        "ohm" | "Ohm" | "Ω" | "Ω" => return w.write_str("Ω"),
        _ => {}
    }

    if let Some(rest) = atom.strip_prefix("delta_") {
        w.write_char('Δ')?;
        return write_atom_unicode(w, rest);
    }

    if let Some(pfx) = split_prefix_ohm(atom) {
        if matches!(pfx, "u" | "µ" | "μ") {
            return w.write_str("µΩ");
        }
        w.write_str(pfx)?;
        return w.write_char('Ω');
    }

    if let Some(rest) = atom
        .strip_prefix('u')
        .or_else(|| atom.strip_prefix('µ'))
        .or_else(|| atom.strip_prefix('μ'))
        && is_micro_unit_tail(rest)
    {
        w.write_char('µ')?;
        return write_atom_unicode(w, rest);
    }

    for c in atom.chars() {
        match c {
            'μ' => w.write_char('µ')?,
            'Ω' => w.write_char('Ω')?,
            other => w.write_char(other)?,
        }
    }

    Ok(())
}

fn write_atom_latex(w: &mut impl fmt::Write, atom: &str) -> fmt::Result {
    match atom {
        "degC" => return w.write_str(r"^{\circ}\mathrm{C}"),
        "degF" => return w.write_str(r"^{\circ}\mathrm{F}"),
        "deg" => return w.write_str(r"^{\circ}"),
        "delta_degC" => return w.write_str(r"\Delta^{\circ}\mathrm{C}"),
        "delta_degF" => return w.write_str(r"\Delta^{\circ}\mathrm{F}"),
        "delta_K" => return w.write_str(r"\Delta\mathrm{K}"),
        "rtHz" => return w.write_str(r"\sqrt{\mathrm{Hz}}"),
        "dBohm" | "dBΩ" | "dBΩ" => return w.write_str(r"\mathrm{dB}\Omega"),
        "dBuV" | "dBµV" | "dBμV" => return w.write_str(r"\mathrm{dB}\mu\mathrm{V}"),
        "ohm" | "Ohm" | "Ω" | "Ω" => return w.write_str(r"\Omega"),
        _ => {}
    }

    if let Some(rest) = atom.strip_prefix("delta_") {
        w.write_str(r"\Delta")?;
        return write_atom_latex(w, rest);
    }

    if let Some(pfx) = split_prefix_ohm(atom) {
        if matches!(pfx, "u" | "µ" | "μ") {
            return w.write_str(r"\mu\Omega");
        }
        return write!(w, r"\mathrm{{{pfx}}}\Omega");
    }

    if let Some(rest) = atom
        .strip_prefix('u')
        .or_else(|| atom.strip_prefix('µ'))
        .or_else(|| atom.strip_prefix('μ'))
        && is_micro_unit_tail(rest)
    {
        w.write_str(r"\mu")?;
        return write_atom_latex(w, rest);
    }

    write!(w, r"\mathrm{{{atom}}}")
}

fn is_unit_atom_char(c: char) -> bool {
    !matches!(c, 'Δ' | '∆' | 'Å' | 'Å')
        && (c.is_alphabetic() || matches!(c, '_' | 'Ω' | 'Ω' | 'µ' | 'μ'))
}

fn write_unit_pretty(w: &mut impl fmt::Write, unit_expr: &str, latex: bool) -> fmt::Result {
    let s = unit_expr.trim();
    let mut pos = 0;

    while pos < s.len() {
        let Some(c) = s[pos..].chars().next() else {
            break;
        };

        match c {
            '(' => {
                w.write_char('(')?;
                pos += 1;
            }
            ')' => {
                w.write_char(')')?;
                pos += 1;

                if let Some(exp) = take_trailing_exponent(s, &mut pos) {
                    if latex {
                        write_exp_latex(w, &exp)?;
                    } else {
                        write_exp_unicode(w, &exp)?;
                    }
                }
            }
            '/' => {
                w.write_char('/')?;
                pos += 1;
            }
            '*' | '·' | '⋅' | '.' => {
                pos += c.len_utf8();

                if latex {
                    w.write_str(r"\cdot")?;
                } else {
                    w.write_char('·')?;
                }
            }
            '%' => {
                pos += 1;

                if latex {
                    w.write_str(r"\%")?;
                } else {
                    w.write_char('%')?;
                }
            }
            '°' => {
                pos += '°'.len_utf8();

                match s[pos..].chars().next() {
                    Some(letter @ ('C' | 'F')) => {
                        pos += 1;

                        if latex {
                            write!(w, r"^{{\circ}}\mathrm{{{letter}}}")?;
                        } else {
                            w.write_char('°')?;
                            w.write_char(letter)?;
                        }
                    }
                    _ => {
                        if latex {
                            w.write_str(r"^{\circ}")?;
                        } else {
                            w.write_char('°')?;
                        }
                    }
                }

                if let Some(exp) = take_trailing_exponent(s, &mut pos) {
                    if latex {
                        write_exp_latex(w, &exp)?;
                    } else {
                        write_exp_unicode(w, &exp)?;
                    }
                }
            }
            '℃' | '℉' => {
                pos += c.len_utf8();
                let letter = if c == '℃' { 'C' } else { 'F' };

                if latex {
                    write!(w, r"^{{\circ}}\mathrm{{{letter}}}")?;
                } else {
                    w.write_char('°')?;
                    w.write_char(letter)?;
                }

                if let Some(exp) = take_trailing_exponent(s, &mut pos) {
                    if latex {
                        write_exp_latex(w, &exp)?;
                    } else {
                        write_exp_unicode(w, &exp)?;
                    }
                }
            }
            'Å' | 'Å' => {
                pos += c.len_utf8();

                if latex {
                    w.write_str(r"\mathrm{\AA}")?;
                } else {
                    w.write_char('Å')?;
                }

                if let Some(exp) = take_trailing_exponent(s, &mut pos) {
                    if latex {
                        write_exp_latex(w, &exp)?;
                    } else {
                        write_exp_unicode(w, &exp)?;
                    }
                }
            }
            '√' => {
                pos += '√'.len_utf8();
                let start = pos;

                while let Some(nc) = s[pos..].chars().next().filter(|&ch| is_unit_atom_char(ch)) {
                    pos += nc.len_utf8();
                }

                let inner = &s[start..pos];

                if latex {
                    w.write_str(r"\sqrt{")?;
                    if !inner.is_empty() {
                        write_atom_latex(w, inner)?;
                    }
                    w.write_char('}')?;
                } else {
                    w.write_char('√')?;
                    if !inner.is_empty() {
                        write_atom_unicode(w, inner)?;
                    }
                }
            }
            'Δ' | '∆' => {
                pos += c.len_utf8();

                if latex {
                    w.write_str(r"\Delta")?;
                } else {
                    w.write_char('Δ')?;
                }
            }
            '[' => {
                let start = pos;
                pos += 1;

                while let Some(nc) = s[pos..].chars().next() {
                    pos += nc.len_utf8();
                    if nc == ']' {
                        break;
                    }
                }

                let tok = &s[start..pos];

                if latex {
                    write!(w, r"\mathrm{{{tok}}}")?;
                } else {
                    w.write_str(tok)?;
                }

                if let Some(exp) = take_trailing_exponent(s, &mut pos) {
                    if latex {
                        write_exp_latex(w, &exp)?;
                    } else {
                        write_exp_unicode(w, &exp)?;
                    }
                }
            }
            ch if ch.is_whitespace() => {
                while let Some(ws) = s[pos..].chars().next().filter(|c| c.is_whitespace()) {
                    pos += ws.len_utf8();
                }

                if latex {
                    w.write_str(r"\,")?;
                } else {
                    w.write_char(' ')?;
                }
            }
            ch if ch.is_ascii_digit() => {
                let start = pos;

                while let Some(d) = s[pos..].chars().next().filter(char::is_ascii_digit) {
                    pos += d.len_utf8();
                }

                if s[pos..].starts_with('.')
                    && s[pos + 1..]
                        .chars()
                        .next()
                        .is_some_and(|d| d.is_ascii_digit())
                {
                    pos += 1;
                    while let Some(d) = s[pos..].chars().next().filter(char::is_ascii_digit) {
                        pos += d.len_utf8();
                    }
                }

                w.write_str(&s[start..pos])?;
            }
            ch if is_unit_atom_char(ch) => {
                let start = pos;

                while let Some(nc) = s[pos..].chars().next().filter(|&ch| is_unit_atom_char(ch)) {
                    pos += nc.len_utf8();
                }

                let atom = &s[start..pos];

                if latex {
                    write_atom_latex(w, atom)?;
                } else {
                    write_atom_unicode(w, atom)?;
                }

                if let Some(exp) = take_trailing_exponent(s, &mut pos) {
                    if latex {
                        write_exp_latex(w, &exp)?;
                    } else {
                        write_exp_unicode(w, &exp)?;
                    }
                }
            }
            other => {
                w.write_char(other)?;
                pos += other.len_utf8();
            }
        }
    }

    Ok(())
}

/// Convert an ASCII or mixed unit expression into crisp Unicode typography.
///
/// Examples:
/// - `"m/s^2"` -> `"m/s²"`
/// - `"m*s^-2"` -> `"m·s⁻²"`
/// - `"uF"` -> `"µF"`
/// - `"kohm"` / `"kOhm"` -> `"kΩ"`
/// - `"degC"` -> `"°C"`
/// - `"cm^-3"` -> `"cm⁻³"`
/// - `"W/(m*K)"` -> `"W/(m·K)"`
#[cfg(feature = "alloc")]
pub fn format_unit_unicode(unit_expr: &str) -> String {
    let mut out = String::with_capacity(unit_expr.len() + 8);
    let _ = write_unit_pretty(&mut out, unit_expr, false);
    out
}

/// Convert an ASCII or Unicode unit expression into clean LaTeX math notation.
///
/// Examples:
/// - `"uF"` / `"µF"` -> `r"\mu\mathrm{F}"`
/// - `"kΩ"` / `"kOhm"` -> `r"\mathrm{k}\Omega"`
/// - `"m/s^2"` -> `r"\mathrm{m}/\mathrm{s}^{2}"`
/// - `"W/(m*K)"` -> `r"\mathrm{W}/(\mathrm{m}\cdot\mathrm{K})"`
/// - `"cm^-3"` -> `r"\mathrm{cm}^{-3}"`
/// - `"°C"` / `"degC"` -> `r"^{\circ}\mathrm{C}"`
#[cfg(feature = "alloc")]
pub fn format_unit_latex(unit_expr: &str) -> String {
    let mut out = String::with_capacity(unit_expr.len() * 2 + 12);
    let _ = write_unit_pretty(&mut out, unit_expr, true);
    out
}

fn write_latex_scientific_number(
    f: &mut fmt::Formatter<'_>,
    value: f64,
    precision: usize,
    sign_plus: bool,
    trim_zeros: bool,
) -> fmt::Result {
    use fmt::Write;

    let value = normalize_zero(value);
    let mut buf = NumBuf::new();

    let res = if sign_plus {
        write!(buf, "{value:+.precision$e}")
    } else {
        write!(buf, "{value:.precision$e}")
    };

    if res.is_err() {
        return write_formatted_number(f, value, precision, true, sign_plus, trim_zeros);
    }

    let text = buf.as_str();

    if let Some((mant, exp)) = text.split_once('e') {
        let mant = if trim_zeros && mant.contains('.') {
            mant.trim_end_matches('0').trim_end_matches('.')
        } else {
            mant
        };
        write!(f, r"{mant}\times 10^{{{exp}}}")
    } else {
        f.write_str(text)
    }
}

fn write_prefixed_latex_tail(
    f: &mut fmt::Formatter<'_>,
    prefix_tex: &str,
    base_unit: &str,
) -> fmt::Result {
    let base = base_unit.trim();

    if prefix_tex.is_empty() && base.is_empty() {
        return Ok(());
    }

    f.write_str(r"\,")?;

    if prefix_tex.is_empty() {
        return write_unit_pretty(f, base, true);
    }

    if base.is_empty() {
        if prefix_tex.starts_with('\\') {
            return f.write_str(prefix_tex);
        }
        return write!(f, r"\mathrm{{{prefix_tex}}}");
    }

    if matches!(base, "Ω" | "Ω" | "ohm" | "Ohm") {
        if prefix_tex.starts_with('\\') {
            f.write_str(prefix_tex)?;
        } else {
            write!(f, r"\mathrm{{{prefix_tex}}}")?;
        }
        return f.write_str(r"\Omega");
    }

    if prefix_tex.starts_with('\\') {
        f.write_str(prefix_tex)?;
        return write_unit_pretty(f, base, true);
    }

    // Merge plain ASCII prefix + leading ASCII unit letters into a single `\mathrm{...}` block
    // (e.g. `k` + `V` -> `\mathrm{kV}`), leaving any trailing compound operators intact.
    let split_idx = base
        .find(|c: char| !c.is_ascii_alphabetic())
        .unwrap_or(base.len());
    let (head, tail) = base.split_at(split_idx);

    if matches!(head, "ohm" | "Ohm") {
        write!(f, r"\mathrm{{{prefix_tex}}}\Omega")?;
        return write_unit_pretty(f, tail, true);
    }

    if !head.is_empty() {
        write!(f, r"\mathrm{{{prefix_tex}{head}}}")?;
        return write_unit_pretty(f, tail, true);
    }

    write!(f, r"\mathrm{{{prefix_tex}}}")?;
    write_unit_pretty(f, base, true)
}

fn select_pretty_prefix(
    si_value: f64,
    can_prefix: bool,
    explicit_precision: Option<usize>,
) -> Option<(f64, usize)> {
    if can_prefix {
        return select_prefix_index(si_value, -30, 30, explicit_precision);
    }

    let abs = Magnitude::abs(si_value);

    if si_value == 0.0 {
        return Some((0.0, ZERO_PREFIX_INDEX));
    }

    if (1.0..1000.0).contains(&abs) {
        let p = explicit_precision.unwrap_or(if abs >= 100.0 { 1 } else { 2 });

        if !rounds_to_thousand(si_value, p) {
            return Some((si_value, ZERO_PREFIX_INDEX));
        }
    }

    None
}

/// Unicode engineering display wrapper implementing [`core::fmt::Display`] with Rust precision
/// and sign flag support (`format!("{:.2}", display_unicode(cap))` -> `"1.23 µF"`).
///
/// Auto-selects SI engineering prefixes across `10^-30..=10^30` for prefixable units and
/// formats compound unit expressions with Unicode typography (`"m/s²"`, `"W/(m·K)"`).
#[derive(Clone, Copy, Debug)]
pub struct DisplayUnicode<S = &'static str> {
    si_value: f64,
    base_unit: S,
    auto_prefix: Option<bool>,
}

impl<S> DisplayUnicode<S> {
    /// Create a Unicode pretty-print display wrapper for a canonical SI scalar and unit label.
    #[inline]
    pub const fn new(si_value: f64, base_unit: S) -> Self {
        Self {
            si_value,
            base_unit,
            auto_prefix: None,
        }
    }

    /// Explicitly enable or disable engineering prefix auto-selection for this wrapper.
    #[inline]
    pub const fn with_auto_prefix(mut self, auto_prefix: bool) -> Self {
        self.auto_prefix = Some(auto_prefix);
        self
    }

    /// Return the underlying canonical SI scalar value.
    #[inline]
    pub const fn si_value(&self) -> f64 {
        self.si_value
    }
}

impl<S: AsRef<str>> fmt::Display for DisplayUnicode<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if !self.si_value.is_finite() {
            return f.write_str("—");
        }

        let unit = self.base_unit.as_ref().trim();
        let explicit_precision = f.precision();
        let sign_plus = f.sign_plus();
        let trim_zeros = explicit_precision.is_none();
        let can_prefix = self
            .auto_prefix
            .unwrap_or_else(|| accepts_display_prefix(unit));

        let selected = select_pretty_prefix(self.si_value, can_prefix, explicit_precision);

        let (prefix_str, scientific, num_val, precision) = match selected {
            Some((scaled, idx)) => {
                if scaled == 0.0 && explicit_precision.is_none() {
                    if sign_plus {
                        f.write_str("+0")?;
                    } else {
                        f.write_str("0")?;
                    }

                    if !unit.is_empty() {
                        f.write_str(" ")?;
                        write_unit_pretty(f, unit, false)?;
                    }

                    return Ok(());
                }

                let p = explicit_precision.unwrap_or(if Magnitude::abs(scaled) >= 100.0 {
                    1
                } else {
                    2
                });

                (DISPLAY_PREFIXES[idx].1, false, scaled, p)
            }
            None => ("", true, self.si_value, explicit_precision.unwrap_or(2)),
        };

        write_formatted_number(f, num_val, precision, scientific, sign_plus, trim_zeros)?;

        if !prefix_str.is_empty() || !unit.is_empty() {
            f.write_str(" ")?;
            f.write_str(prefix_str)?;
            write_unit_pretty(f, unit, false)?;
        }

        Ok(())
    }
}

/// LaTeX math display wrapper implementing [`core::fmt::Display`] with Rust precision and sign
/// flag support (`format!("{:.2}", display_latex(cap))` -> `r"1.23\,\mu\mathrm{F}"`).
///
/// Auto-selects SI engineering prefixes across `10^-30..=10^30` for prefixable units and
/// formats compound unit expressions into clean LaTeX (`r"\mathrm{m}/\mathrm{s}^{2}"`,
/// `r"\mathrm{W}/(\mathrm{m}\cdot\mathrm{K})"`).
#[derive(Clone, Copy, Debug)]
pub struct DisplayLatex<S = &'static str> {
    si_value: f64,
    base_unit: S,
    auto_prefix: Option<bool>,
}

impl<S> DisplayLatex<S> {
    /// Create a LaTeX math display wrapper for a canonical SI scalar and unit label.
    #[inline]
    pub const fn new(si_value: f64, base_unit: S) -> Self {
        Self {
            si_value,
            base_unit,
            auto_prefix: None,
        }
    }

    /// Explicitly enable or disable engineering prefix auto-selection for this wrapper.
    #[inline]
    pub const fn with_auto_prefix(mut self, auto_prefix: bool) -> Self {
        self.auto_prefix = Some(auto_prefix);
        self
    }

    /// Return the underlying canonical SI scalar value.
    #[inline]
    pub const fn si_value(&self) -> f64 {
        self.si_value
    }
}

impl<S: AsRef<str>> fmt::Display for DisplayLatex<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if !self.si_value.is_finite() {
            return f.write_str(r"\text{—}");
        }

        let unit = self.base_unit.as_ref().trim();
        let explicit_precision = f.precision();
        let sign_plus = f.sign_plus();
        let trim_zeros = explicit_precision.is_none();
        let can_prefix = self
            .auto_prefix
            .unwrap_or_else(|| accepts_display_prefix(unit));

        let selected = select_pretty_prefix(self.si_value, can_prefix, explicit_precision);

        let (prefix_tex, scientific, num_val, precision) = match selected {
            Some((scaled, idx)) => {
                if scaled == 0.0 && explicit_precision.is_none() {
                    if sign_plus {
                        f.write_str("+0")?;
                    } else {
                        f.write_str("0")?;
                    }

                    return write_prefixed_latex_tail(f, "", unit);
                }

                let p = explicit_precision.unwrap_or(if Magnitude::abs(scaled) >= 100.0 {
                    1
                } else {
                    2
                });

                (DISPLAY_PREFIXES[idx].4, false, scaled, p)
            }
            None => ("", true, self.si_value, explicit_precision.unwrap_or(2)),
        };

        if scientific {
            write_latex_scientific_number(f, num_val, precision, sign_plus, trim_zeros)?;
        } else {
            write_formatted_number(f, num_val, precision, false, sign_plus, trim_zeros)?;
        }

        write_prefixed_latex_tail(f, prefix_tex, unit)
    }
}

/// Format a typed linear quantity `Q` as a [`DisplayUnicode`] wrapper with automatic engineering
/// prefixes for prefixable SI units and crisp Unicode typography for compound units.
#[cfg(feature = "alloc")]
pub fn display_unicode<Q: crate::PrefixedUnit>(q: Q) -> DisplayUnicode {
    let base = crate::QuantityKind::of_linear::<Q>()
        .map_or(Q::WIRE_BASE_UNIT, crate::QuantityKind::display_symbol);

    DisplayUnicode::new(q.to_si_f64(), base).with_auto_prefix(Q::WIRE_PREFIXABLE)
}

/// Format a typed linear quantity `Q` as a [`DisplayLatex`] wrapper with automatic engineering
/// prefixes for prefixable SI units and clean LaTeX math typography for compound units.
#[cfg(feature = "alloc")]
pub fn display_latex<Q: crate::PrefixedUnit>(q: Q) -> DisplayLatex {
    let base = crate::QuantityKind::of_linear::<Q>()
        .map_or(Q::WIRE_BASE_UNIT, crate::QuantityKind::display_symbol);

    DisplayLatex::new(q.to_si_f64(), base).with_auto_prefix(Q::WIRE_PREFIXABLE)
}
