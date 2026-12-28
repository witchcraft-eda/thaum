//! Human-readable SI and explicit-unit display wrappers for physical quantities.

mod pretty;
mod si;
mod style;

#[cfg(feature = "alloc")]
use alloc::borrow::Cow;
#[cfg(feature = "alloc")]
use alloc::string::ToString;
use core::fmt;

use crate::unit::{Compound, Defined, Entry, Named};

pub use pretty::{DisplayLatex, DisplayUnicode};
#[cfg(feature = "alloc")]
pub use pretty::{display_latex, display_unicode, format_unit_latex, format_unit_unicode};
#[cfg(feature = "alloc")]
pub use si::format_si;
pub use si::{DisplaySi, accepts_display_prefix, display_si, select_si_prefix};
pub use style::{DisplayStyle, DisplayWith, UnitNotation, display_with};
#[cfg(feature = "alloc")]
pub use style::{format_engineering, format_engineering_with, normalize_ascii_unit_symbol};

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
