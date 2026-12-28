#[cfg(feature = "alloc")]
use alloc::format;
#[cfg(feature = "alloc")]
use alloc::string::String;
use core::fmt;

use broomstick_core::Magnitude;

use super::style::{DisplayStyle, DisplayWith};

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
pub(super) const DISPLAY_PREFIXES: &[(i8, &str, &str, &str, &str)] = &[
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

pub(super) const ZERO_PREFIX_INDEX: usize = 10;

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
pub(super) struct NumBuf {
    buf: [u8; 64],
    len: usize,
}

impl NumBuf {
    pub(super) fn new() -> Self {
        Self {
            buf: [0; 64],
            len: 0,
        }
    }

    pub(super) fn as_str(&self) -> &str {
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
pub(super) fn rounds_to_thousand(scaled: f64, precision: usize) -> bool {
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

pub(super) fn select_prefix_index(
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

pub(super) fn write_formatted_number(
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

pub(super) fn superscript_ascii_digit(c: char) -> Option<char> {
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
