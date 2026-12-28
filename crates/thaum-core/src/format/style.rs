#[cfg(feature = "alloc")]
use alloc::string::{String, ToString};
use core::fmt;

use broomstick_core::Magnitude;

use super::si::{
    DISPLAY_PREFIXES, ZERO_PREFIX_INDEX, accepts_display_prefix, rounds_to_thousand,
    select_prefix_index, superscript_ascii_digit, write_formatted_number,
};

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
