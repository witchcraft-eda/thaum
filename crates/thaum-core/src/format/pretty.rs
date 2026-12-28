#[cfg(feature = "alloc")]
use alloc::string::String;
use core::fmt;

use broomstick_core::Magnitude;

use super::normalize_zero;
use super::si::{
    DISPLAY_PREFIXES, NumBuf, ZERO_PREFIX_INDEX, accepts_display_prefix, rounds_to_thousand,
    select_prefix_index, superscript_ascii_digit, write_formatted_number,
};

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
