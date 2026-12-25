//! Canonical ASCII SI-prefixed wire formatting and trait metadata for linear quantities.

#[cfg(feature = "alloc")]
use crate::ParseQuantityError;
use crate::unit::{prefix_threshold, scale_from_prefix_exact, scale_to_prefix_exact};
#[cfg(feature = "alloc")]
use alloc::{format, string::String};
use broomstick_core::Magnitude;

/// Engineering SI prefixes in descending order: `T`, `G`, `M`, `k`, `""`, `m`, `u`, `n`, `p`, `f`, `a`.
pub(crate) const ENGINEERING_PREFIXES: &[(&str, i8)] = &[
    ("T", 12),
    ("G", 9),
    ("M", 6),
    ("k", 3),
    ("", 0),
    ("m", -3),
    ("u", -6),
    ("n", -9),
    ("p", -12),
    ("f", -15),
    ("a", -18),
];

/// Given a target canonical SI bit pattern `target_si_bits` and an approximate value `approx`
/// in a scaled or affine display unit, inspect the tiny ±2-ULP window around `approx` and
/// return the candidate with the shortest decimal string that maps back to `target_si_bits`
/// bit-for-bit under `to_si`.
///
/// Eliminates 1-ULP display noise such as `"62.50000000000001 deg"` or `"699.9999999999999 aF"`
/// while guaranteeing exact IEEE-754 round-trip fidelity.
pub(crate) fn shortest_exact_scaled(
    target_si_bits: u64,
    approx: f64,
    to_si: impl Fn(f64) -> f64,
) -> Option<f64> {
    // Most samples have one round-tripping candidate. Only compare decimal
    // lengths when there is a choice, without allocating formatted strings.
    fn decimal_len(value: f64) -> usize {
        use core::fmt::Write;
        struct Count(usize);
        impl Write for Count {
            fn write_str(&mut self, s: &str) -> core::fmt::Result {
                self.0 += s.len();
                Ok(())
            }
        }
        let mut count = Count(0);
        write!(count, "{value}").expect("infallible counter");
        count.0
    }

    if !approx.is_finite() {
        return None;
    }

    let up1 = approx.next_up();
    let dn1 = approx.next_down();
    let candidates = [approx, up1, dn1, up1.next_up(), dn1.next_down()];

    let mut best = None;
    let mut best_len = None;
    for cand in candidates {
        if !cand.is_finite() {
            continue;
        }
        let clean = if cand == 0.0 { 0.0 } else { cand };
        if to_si(clean).to_bits() == target_si_bits {
            if let Some(previous) = best {
                let len = decimal_len(clean);
                if len >= *best_len.get_or_insert_with(|| decimal_len(previous)) {
                    continue;
                }
                best_len = Some(len);
            }
            best = Some(clean);
        }
    }
    best
}

/// Stack buffer for formatting an `f32` decimal without heap allocation.
struct StackStr {
    buf: [u8; 32],
    len: usize,
}

impl StackStr {
    fn new() -> Self {
        Self {
            buf: [0; 32],
            len: 0,
        }
    }

    fn as_str(&self) -> &str {
        core::str::from_utf8(&self.buf[..self.len]).unwrap_or("")
    }
}

impl core::fmt::Write for StackStr {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        let bytes = s.as_bytes();
        if self.len + bytes.len() > self.buf.len() {
            return Err(core::fmt::Error);
        }
        self.buf[self.len..self.len + bytes.len()].copy_from_slice(bytes);
        self.len += bytes.len();
        Ok(())
    }
}

/// Single-precision counterpart to [`shortest_exact_scaled`]: inspects the ±2-ULP `f32` window
/// around `approx` and returns the shortest `f32` decimal whose parsed `f64` value maps back
/// to `target_si_bits` bit-for-bit in `f32` under `to_si_f32`.
pub(crate) fn shortest_exact_scaled_f32(
    target_si_bits: u32,
    approx: f32,
    to_si_f32: impl Fn(f64) -> f32,
) -> Option<f32> {
    use core::fmt::Write;
    if !approx.is_finite() {
        return None;
    }
    let up1 = approx.next_up();
    let dn1 = approx.next_down();
    let candidates = [approx, up1, dn1, up1.next_up(), dn1.next_down()];

    let mut best = None;
    let mut best_len = usize::MAX;
    for cand in candidates {
        if !cand.is_finite() {
            continue;
        }
        let clean = if cand == 0.0 { 0.0_f32 } else { cand };
        let mut s = StackStr::new();
        if write!(s, "{clean}").is_err() {
            continue;
        }
        let text = s.as_str();
        let Ok(parsed) = text.parse::<f64>() else {
            continue;
        };
        if to_si_f32(parsed).to_bits() == target_si_bits && text.len() < best_len {
            best = Some(clean);
            best_len = text.len();
        }
    }
    best
}

/// Select the engineering ASCII `(scaled_value, prefix_symbol, exp10)` triple for a finite
/// canonical SI `f32` value, eliminating 17-digit `f64`-widening noise while guaranteeing
/// bit-for-bit `f32` round-trip fidelity through `f64` parsing.
pub fn select_ascii_prefix_exact_f32(si_value: f32) -> (f32, &'static str, i8) {
    if si_value == 0.0 || !si_value.is_finite() {
        return (if si_value == 0.0 { 0.0 } else { si_value }, "", 0);
    }
    let target_bits = si_value.to_bits();
    let si_f64 = si_value as f64;
    let a = Magnitude::abs(si_f64);
    if !(1e-18..1e15).contains(&a) {
        return (si_value, "", 0);
    }
    for (idx, &(sym, exp10)) in ENGINEERING_PREFIXES.iter().enumerate() {
        let threshold = prefix_threshold(exp10);
        if a >= threshold {
            let approx = scale_to_prefix_exact(si_f64, exp10) as f32;
            if let Some(exact) = shortest_exact_scaled_f32(target_bits, approx, |c| {
                scale_from_prefix_exact(c, exp10) as f32
            }) {
                if Magnitude::abs(exact) >= 1000.0 && idx > 0 {
                    let (next_sym, next_exp) = ENGINEERING_PREFIXES[idx - 1];
                    let next_approx = scale_to_prefix_exact(si_f64, next_exp) as f32;
                    if let Some(next_exact) =
                        shortest_exact_scaled_f32(target_bits, next_approx, |c| {
                            scale_from_prefix_exact(c, next_exp) as f32
                        })
                    {
                        return (next_exact, next_sym, next_exp);
                    }
                }
                return (exact, sym, exp10);
            }
            return (si_value, "", 0);
        }
    }
    (si_value, "", 0)
}

/// Format a finite `f32` SI scalar with a lossless ASCII prefix where the symbol accepts one,
/// keeping compact `f32` decimal digits instead of `f64`-widened noise.
///
/// # Errors
/// Returns an error message if `si_value` is not finite.
#[cfg(feature = "alloc")]
pub fn format_ascii_prefixed_f32(si_value: f32, base_unit: &str) -> Result<String, &'static str> {
    if !si_value.is_finite() {
        return Err("cannot format a non-finite quantity");
    }
    let (scaled, prefix, _) = select_ascii_prefix_exact_f32(si_value);
    if !prefix.is_empty() && !crate::format::accepts_display_prefix(base_unit) {
        let v = if si_value == 0.0 { 0.0_f32 } else { si_value };
        return Ok(format!("{v} {base_unit}"));
    }
    Ok(format!("{scaled} {prefix}{base_unit}"))
}

/// Select the engineering ASCII `(scaled_value, prefix_symbol, exp10)` triple for a finite
/// canonical SI value, putting `|scaled|` in `[1.0, 1000.0)` over `[1e-18, 1e15)`.
///
/// Uses exact `pow10_exact` scaling plus ±2-ULP shortest-decimal refinement so every finite
/// IEEE-754 `f64` round-trips bit-for-bit without ULP display noise.
/// Zero normalizes to `(0.0, "", 0)`. Extreme values outside `[1e-18, 1e15)` remain unprefixed
/// `(si_value, "", 0)` so Rust's shortest scientific notation round-trips losslessly.
pub fn select_ascii_prefix_exact(si_value: f64) -> (f64, &'static str, i8) {
    if si_value == 0.0 || !si_value.is_finite() {
        return (if si_value == 0.0 { 0.0 } else { si_value }, "", 0);
    }
    let target_bits = si_value.to_bits();
    let a = Magnitude::abs(si_value);
    if !(1e-18..1e15).contains(&a) {
        return (si_value, "", 0);
    }
    for (idx, &(sym, exp10)) in ENGINEERING_PREFIXES.iter().enumerate() {
        let threshold = prefix_threshold(exp10);
        if a >= threshold {
            let approx = scale_to_prefix_exact(si_value, exp10);
            if let Some(exact) =
                shortest_exact_scaled(target_bits, approx, |c| scale_from_prefix_exact(c, exp10))
            {
                if Magnitude::abs(exact) >= 1000.0 && idx > 0 {
                    let (next_sym, next_exp) = ENGINEERING_PREFIXES[idx - 1];
                    let next_approx = scale_to_prefix_exact(si_value, next_exp);
                    if let Some(next_exact) = shortest_exact_scaled(target_bits, next_approx, |c| {
                        scale_from_prefix_exact(c, next_exp)
                    }) {
                        return (next_exact, next_sym, next_exp);
                    }
                }
                return (exact, sym, exp10);
            }
            // Fallback to unprefixed SI guarantees bit-exact round-trip
            return (si_value, "", 0);
        }
    }
    (si_value, "", 0)
}

/// Format a finite SI scalar with a lossless ASCII prefix where the symbol
/// accepts one. Powers, compound units and `kg` retain the unscaled SI value.
///
/// # Errors
/// Returns an error message if `si_value` is not finite.
#[cfg(feature = "alloc")]
pub fn format_ascii_prefixed(si_value: f64, base_unit: &str) -> Result<String, &'static str> {
    if !si_value.is_finite() {
        return Err("cannot format a non-finite quantity");
    }
    let (scaled, prefix, _) = select_ascii_prefix_exact(si_value);
    if !prefix.is_empty() && !crate::format::accepts_display_prefix(base_unit) {
        return Ok(format!("{si_value} {base_unit}"));
    }
    Ok(format!("{scaled} {prefix}{base_unit}"))
}

/// Trait providing canonical ASCII wire-unit metadata and lossless SI conversion for
/// linear physical quantities used with `thaum_series::PrefixedSeries` and `thaum::serde_prefixed`.
#[cfg(feature = "alloc")]
pub trait PrefixedUnit: Sized + Copy + 'static {
    /// Canonical ASCII base unit symbol corresponding to SI scale `1.0` (e.g. `"V"`, `"Hz"`, `"ohm"`).
    const WIRE_BASE_UNIT: &'static str;
    /// Whether single engineering SI prefixes (`T..a`) attach directly before [`Self::WIRE_BASE_UNIT`].
    const WIRE_PREFIXABLE: bool;
    /// Human-readable quantity label for diagnostics.
    const LABEL: &'static str;

    /// Convert this quantity to its canonical SI value as `f64`.
    fn to_si_f64(self) -> f64;

    /// Construct this quantity from a canonical SI `f64` value.
    fn from_si_f64(si: f64) -> Self;

    /// Return the eight SI base dimension exponents (length, amount, time, mass, temperature,
    /// current, angle, luminous intensity).
    fn dimension_exponents() -> [i16; 8];

    /// The same nominal kind identifies both storage precisions.
    #[doc(hidden)]
    fn wire_kind() -> core::any::TypeId {
        core::any::TypeId::of::<Self>()
    }

    /// Parse a wire-formatted quantity string into this typed quantity.
    ///
    /// # Errors
    /// Returns [`ParseQuantityError`] if `text` cannot be parsed, has an incompatible dimension
    /// or nominal kind, or represents a value outside the representable range.
    fn parse_wire(text: &str) -> Result<Self, ParseQuantityError>;

    /// Format as a compact ASCII explicit-unit string, auto-selecting an engineering prefix when
    /// [`Self::WIRE_PREFIXABLE`] is true.
    ///
    /// # Errors
    /// Returns an error message if the quantity's canonical SI value is not finite.
    fn format_wire(self) -> Result<String, &'static str> {
        let si = self.to_si_f64();
        if !si.is_finite() {
            return Err("cannot serialize a non-finite quantity");
        }
        if Self::WIRE_PREFIXABLE {
            format_ascii_prefixed(si, Self::WIRE_BASE_UNIT)
        } else {
            let v = if si == 0.0 { 0.0 } else { si };
            Ok(format!("{v} {}", Self::WIRE_BASE_UNIT))
        }
    }
}

// Both precisions share the same identifier. Only the string is portable.
#[cfg(feature = "alloc")]
macro_rules! quantity_kinds {
    ($($kind:ident => $name:literal,)+) => {
        /// Nominal physical quantity carried by a measurement column.
        #[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
        #[non_exhaustive]
        pub enum QuantityKind {
            $(
                #[doc = concat!("Nominal quantity kind `", $name, "`.")]
                $kind,
            )+
        }

        impl QuantityKind {
            /// Return the canonical `snake_case` identifier for this quantity kind.
            pub fn as_str(self) -> &'static str {
                match self { $(Self::$kind => $name,)+ }
            }

            /// Look up a quantity kind by its canonical identifier.
            pub fn from_name(name: &str) -> Option<Self> {
                match name { $($name => Some(Self::$kind),)+ _ => None }
            }

            /// Return the [`QuantityKind`] corresponding to a [`crate::RuntimeQuantity`] type, if registered.
            pub fn of<Q: crate::RuntimeQuantity>() -> Option<Self> {
                Self::lookup(Q::runtime_kind())
            }

            /// Return the [`QuantityKind`] corresponding to a linear [`PrefixedUnit`] type, if registered.
            pub fn of_linear<Q: PrefixedUnit>() -> Option<Self> {
                Self::lookup(Q::wire_kind())
            }

            pub(crate) fn lookup(id: core::any::TypeId) -> Option<Self> {
                $(if id == core::any::TypeId::of::<crate::f64::$kind>() {
                    return Some(Self::$kind);
                })+
                None
            }

            pub(crate) fn type_id(self) -> core::any::TypeId {
                match self {
                    $(Self::$kind => core::any::TypeId::of::<crate::f64::$kind>(),)+
                }
            }

            /// Physical dimension of this quantity kind.
            pub fn dimension(self) -> crate::dimension::Dimension {
                match self {
                    $(Self::$kind => <crate::f64::$kind as crate::RuntimeQuantity>::runtime_dimension(),)+
                }
            }

            /// Check the declared kind against the unit even on an empty column.
            pub fn accepts(self, unit: &crate::RuntimeUnit) -> bool {
                match self { $(Self::$kind => unit.accepts::<crate::f64::$kind>(),)+ }
            }
        }
    };
}

#[cfg(feature = "alloc")]
macro_rules! impl_prefixed_units {
    ($($ty:ident => ($base:literal, $prefixable:literal, $id:literal)),* $(,)?) => {
        quantity_kinds! {
            Temperature => "temperature",
            AbsolutePressure => "absolute_pressure",
            GaugePressure => "gauge_pressure",
            $($ty => $id,)*
        }

        impl QuantityKind {
            /// Canonical ASCII base unit symbol for wire formatting.
            pub const fn wire_base_unit(self) -> &'static str {
                match self {
                    Self::Temperature => "K",
                    Self::AbsolutePressure => "Pa(a)",
                    Self::GaugePressure => "Pa(g)",
                    $(Self::$ty => $base,)*
                }
            }

            /// Whether single engineering SI prefixes attach directly before [`Self::wire_base_unit`].
            pub const fn wire_prefixable(self) -> bool {
                match self {
                    Self::Temperature | Self::AbsolutePressure | Self::GaugePressure => false,
                    $(Self::$ty => $prefixable,)*
                }
            }

            /// Preferred human-readable SI symbol (e.g. `"Ω"`, `"Hz"`, `"V"`).
            pub const fn display_symbol(self) -> &'static str {
                match self {
                    Self::Temperature => "K",
                    Self::AbsolutePressure => "Pa(a)",
                    Self::GaugePressure => "Pa(g)",
                    $(Self::$ty => <crate::kinds::$ty as crate::LinearKind>::DISPLAY_SYMBOL,)*
                }
            }
        }

        #[test]
        fn every_linear_kind_round_trips_in_both_precisions() {
            fn check<Q: PrefixedUnit>() {
                let wire = Q::from_si_f64(0.125).format_wire().unwrap();
                assert_eq!(Q::parse_wire(&wire).unwrap().to_si_f64(), 0.125, "{wire}");
            }
            $(
                check::<crate::f32::$ty>();
                check::<crate::f64::$ty>();
            )*
        }
    };
}

#[cfg(feature = "alloc")]
include!(concat!(env!("OUT_DIR"), "/wire_units.rs"));

#[cfg(test)]
mod candidate_tests {
    use super::*;
    use std::format;

    #[test]
    fn lazy_decimal_lengths_match_formatted_candidates_at_prefix_boundaries() {
        for &(_, exp) in ENGINEERING_PREFIXES {
            for raw in [
                0.0_f64,
                -0.0,
                0.1,
                1.,
                12.01,
                -55.55,
                999.999,
                1000.,
                f64::MIN_POSITIVE,
            ] {
                for value in [raw.next_down(), raw, raw.next_up()] {
                    let si = scale_from_prefix_exact(value, exp);
                    let approx = scale_to_prefix_exact(si, exp);
                    let up = approx.next_up();
                    let down = approx.next_down();
                    let expected = [approx, up, down, up.next_up(), down.next_down()]
                        .into_iter()
                        .map(|v| if v == 0.0 { 0.0 } else { v })
                        .filter(|&v| {
                            v.is_finite()
                                && scale_from_prefix_exact(v, exp).to_bits() == si.to_bits()
                        })
                        .min_by_key(|v| format!("{v}").len());
                    let actual = shortest_exact_scaled(si.to_bits(), approx, |v| {
                        scale_from_prefix_exact(v, exp)
                    });
                    assert_eq!(actual.map(f64::to_bits), expected.map(f64::to_bits));
                }
            }
        }
    }
}
