//! Linear SI axis formatting, engineering prefix selection, nice-step selection,
//! sign-normalized numeric formatting, and live cursor readout formatting.

use alloc::borrow::ToOwned;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use broomstick_core::{Elementary, Float, Magnitude};

use crate::conversion::{LinearScale, pow10_exact, scale_from_prefix_exact, scale_to_prefix_exact};
use crate::format::{format_unit_unicode, normalize_ascii_unit_symbol};
use crate::{Coordinate, PrefixedUnit, SiPrefix};

use super::types::{
    AxisFormatError, AxisFormatterOptions, AxisScaleFormatter, AxisScaleKind, AxisTick,
    AxisUnitStyle, FormattedAxis, TickPlacementMode,
};

/// Default upper cap on automatically inferred decimal places for major tick labels.
pub(super) const DEFAULT_AUTO_MAX_DECIMALS: usize = 6;

/// Engineering power-of-3 SI prefixes from quetta (`10^30`) down to quecto (`10^-30`).
const ENGINEERING_SI_PREFIXES: &[(i8, Option<SiPrefix>)] = &[
    (30, Some(SiPrefix::Quetta)),
    (27, Some(SiPrefix::Ronna)),
    (24, Some(SiPrefix::Yotta)),
    (21, Some(SiPrefix::Zetta)),
    (18, Some(SiPrefix::Exa)),
    (15, Some(SiPrefix::Peta)),
    (12, Some(SiPrefix::Tera)),
    (9, Some(SiPrefix::Giga)),
    (6, Some(SiPrefix::Mega)),
    (3, Some(SiPrefix::Kilo)),
    (0, None),
    (-3, Some(SiPrefix::Milli)),
    (-6, Some(SiPrefix::Micro)),
    (-9, Some(SiPrefix::Nano)),
    (-12, Some(SiPrefix::Pico)),
    (-15, Some(SiPrefix::Femto)),
    (-18, Some(SiPrefix::Atto)),
    (-21, Some(SiPrefix::Zepto)),
    (-24, Some(SiPrefix::Yocto)),
    (-27, Some(SiPrefix::Ronto)),
    (-30, Some(SiPrefix::Quecto)),
];

impl FormattedAxis {
    /// Format a live cursor coordinate in this axis's exact prefix, unit, and tabular precision.
    pub fn format_cursor_value(&self, value_si: f64) -> String {
        if !value_si.is_finite() {
            return String::from("—");
        }

        let trim = !self.tabular_align;

        match self.scale_kind {
            AxisScaleKind::Linear => {
                let scaled = match self.prefix {
                    Some(prefix) => scale_to_exp(value_si, prefix.exponent()),
                    None => value_si,
                };
                let abs_scaled = Magnitude::abs(scaled);

                if !self.prefixable && abs_scaled != 0.0 && !(1e-4..1e7).contains(&abs_scaled) {
                    let num = format_scientific_clean(scaled, self.cursor_decimals, trim);
                    return append_unit_label(&num, &self.unit_label);
                }

                let num = format_fixed_clean(scaled, self.cursor_decimals, trim);
                append_unit_label(&num, &self.unit_label)
            }
            AxisScaleKind::Log10 => {
                let abs = Magnitude::abs(value_si);

                if self.prefixable && !self.unit_label.is_empty() && (1e-30..1e33).contains(&abs) {
                    let (prefix, exp) = select_engineering_prefix(abs);
                    let scaled = scale_to_exp(value_si, exp);
                    let num = format_fixed_clean(scaled, self.cursor_decimals, trim);
                    let unit =
                        combine_prefix_and_styled_unit(prefix, &self.unit_label, self.unit_style);

                    return append_unit_label(&num, &unit);
                }

                if abs != 0.0 && !(1e-4..1e6).contains(&abs) {
                    let num = format_scientific_clean(value_si, self.cursor_decimals, trim);
                    return append_unit_label(&num, &self.unit_label);
                }

                let num = format_fixed_clean(value_si, self.cursor_decimals, trim);
                append_unit_label(&num, &self.unit_label)
            }
            AxisScaleKind::Decibel(_) | AxisScaleKind::Phase { .. } => {
                let num = format_fixed_clean(value_si, self.cursor_decimals, trim);
                append_unit_label(&num, &self.unit_label)
            }
        }
    }
}

impl AxisScaleFormatter {
    /// Format a linear axis for any typed linear quantity `Q` implementing [`PrefixedUnit`]
    /// and [`Coordinate`].
    ///
    /// # Errors
    ///
    /// Returns [`AxisFormatError::InvalidTargetTicks`] if `target_major_ticks < 2`,
    /// [`AxisFormatError::NonFiniteBounds`] if `min` or `max` is non-finite, or
    /// [`AxisFormatError::InvalidDomain`] if `min >= max`.
    pub fn format_quantity<Q: PrefixedUnit + Coordinate>(
        &self,
        axis_name: &str,
        min: Q,
        max: Q,
    ) -> Result<FormattedAxis, AxisFormatError> {
        let min_si = Float::to_f64(min.into_si());
        let max_si = Float::to_f64(max.into_si());

        self.format_linear_si(
            axis_name,
            Q::WIRE_BASE_UNIT,
            Q::WIRE_PREFIXABLE,
            min_si,
            max_si,
        )
    }

    /// Format a linear SI axis spanning `[min_si, max_si]` with automatic engineering prefix
    /// selection when `prefixable` is `true`.
    ///
    /// # Errors
    ///
    /// Returns [`AxisFormatError::InvalidTargetTicks`] if `target_major_ticks < 2`,
    /// [`AxisFormatError::NonFiniteBounds`] if `min_si` or `max_si` is non-finite, or
    /// [`AxisFormatError::InvalidDomain`] if `min_si >= max_si`.
    pub fn format_linear_si(
        &self,
        axis_name: &str,
        base_unit: &str,
        prefixable: bool,
        min_si: f64,
        max_si: f64,
    ) -> Result<FormattedAxis, AxisFormatError> {
        self.validate_domain(min_si, max_si, false)?;

        let trimmed_base = base_unit.trim();
        let styled_base = format_styled_unit(trimmed_base, self.options.unit_style);
        let ref_mag = Float::max(Magnitude::abs(min_si), Magnitude::abs(max_si));

        let (prefix, prefix_exp) = if prefixable && !trimmed_base.is_empty() {
            select_engineering_prefix(ref_mag)
        } else {
            (None, 0)
        };

        let unit_label =
            combine_prefix_and_styled_unit(prefix, &styled_base, self.options.unit_style);
        let axis_title = build_axis_title(axis_name, &unit_label, self.options.placement);

        let scaled_min = scale_to_exp(min_si, prefix_exp);
        let scaled_max = scale_to_exp(max_si, prefix_exp);
        let step = select_nice_step(scaled_min, scaled_max, self.options.target_major_ticks);

        let step_decimals = step.decimals();
        let max_cap = self
            .options
            .max_decimals
            .unwrap_or(DEFAULT_AUTO_MAX_DECIMALS);
        let scaled_ref = Float::max(Magnitude::abs(scaled_min), Magnitude::abs(scaled_max));
        let use_scientific = self.options.max_decimals.is_none()
            && (step_decimals > DEFAULT_AUTO_MAX_DECIMALS
                || (scaled_ref != 0.0 && !(1e-4..1e7).contains(&scaled_ref) && step.exp >= 6));
        let decimals = step_decimals.min(max_cap);
        let cursor_decimals = compute_cursor_decimals(decimals, self.options.max_decimals);

        let ticks = build_linear_ticks(
            scaled_min,
            scaled_max,
            step,
            prefix_exp,
            decimals,
            use_scientific,
            &styled_base,
            &unit_label,
            self.options,
            true,
        );

        let max_label_chars = max_major_label_chars(&ticks);

        Ok(FormattedAxis {
            axis_title,
            unit_label,
            prefix,
            scale_kind: AxisScaleKind::Linear,
            max_label_chars,
            ticks,
            cursor_decimals,
            unit_style: self.options.unit_style,
            tabular_align: self.options.tabular_align,
            prefixable,
        })
    }
}

// ---------------------------------------------------------------------------
// Internal step selection, exact decimal scaling, and label formatting helpers
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub(super) struct DecimalStep {
    pub(super) mantissa: u8,
    pub(super) exp: i32,
    pub(super) subdivisions: u8,
}

impl DecimalStep {
    pub(super) fn value(self) -> f64 {
        decimal_scaled(i128::from(self.mantissa), self.exp)
    }

    pub(super) fn decimals(self) -> usize {
        if self.exp < 0 {
            usize::try_from(self.exp.unsigned_abs()).unwrap_or(DEFAULT_AUTO_MAX_DECIMALS)
        } else {
            0
        }
    }

    fn minor_step(self) -> (u8, i32) {
        if self.mantissa == 1 && self.subdivisions == 5 {
            (2, self.exp - 1)
        } else {
            (1, self.exp)
        }
    }
}

pub(super) fn decimal_scaled(coeff: i128, exp: i32) -> f64 {
    if coeff == 0 {
        return 0.0;
    }

    let c = coeff as f64;

    if exp == 0 {
        return c;
    }

    if exp > 0 {
        if let Ok(u) = u8::try_from(exp)
            && let Some(mul) = pow10_exact(u)
        {
            return c * mul;
        }

        return c * Elementary::powi(10.0_f64, exp);
    }

    if let Ok(u) = u8::try_from(exp.unsigned_abs())
        && let Some(div) = pow10_exact(u)
    {
        return c / div;
    }

    c * Elementary::powi(10.0_f64, exp)
}

fn threshold_for_exp(exp: i8) -> f64 {
    match exp {
        30 => 1e30,
        27 => 1e27,
        24 => 1e24,
        -24 => 1e-24,
        -27 => 1e-27,
        -30 => 1e-30,
        _ => LinearScale::decimal(exp).apply(1.0),
    }
}

pub(super) fn scale_to_exp(si_value: f64, exp: i8) -> f64 {
    if si_value == 0.0 {
        return 0.0;
    }

    match exp {
        30 => si_value / 1e30,
        27 => si_value / 1e27,
        24 => si_value / 1e24,
        -24 => si_value * 1e24,
        -27 => si_value * 1e27,
        -30 => si_value * 1e30,
        _ => scale_to_prefix_exact(si_value, exp),
    }
}

fn scale_from_exp(display_value: f64, exp: i8) -> f64 {
    if display_value == 0.0 {
        return 0.0;
    }

    match exp {
        30 => display_value * 1e30,
        27 => display_value * 1e27,
        24 => display_value * 1e24,
        -24 => display_value / 1e24,
        -27 => display_value / 1e27,
        -30 => display_value / 1e30,
        _ => scale_from_prefix_exact(display_value, exp),
    }
}

pub(super) fn select_engineering_prefix(ref_mag: f64) -> (Option<SiPrefix>, i8) {
    if ref_mag == 0.0 || !ref_mag.is_finite() || !(1e-30..1e33).contains(&ref_mag) {
        return (None, 0);
    }

    for (idx, &(exp, prefix)) in ENGINEERING_SI_PREFIXES.iter().enumerate() {
        if ref_mag >= threshold_for_exp(exp) {
            if idx > 0 && Magnitude::abs(scale_to_exp(ref_mag, exp)) >= 1000.0 {
                let (next_exp, next_prefix) = ENGINEERING_SI_PREFIXES[idx - 1];
                return (next_prefix, next_exp);
            }

            return (prefix, exp);
        }
    }

    (None, 0)
}

pub(super) fn prefix_for_exp(exp: i8) -> Option<SiPrefix> {
    ENGINEERING_SI_PREFIXES
        .iter()
        .find(|&&(e, _)| e == exp)
        .and_then(|&(_, p)| p)
}

pub(super) fn format_styled_unit(base_unit: &str, style: AxisUnitStyle) -> String {
    if base_unit.is_empty() {
        return String::new();
    }

    match style {
        AxisUnitStyle::Unicode => format_unit_unicode(base_unit),
        AxisUnitStyle::Ascii => normalize_ascii_unit_symbol(base_unit),
    }
}

pub(super) fn combine_prefix_and_styled_unit(
    prefix: Option<SiPrefix>,
    styled_base: &str,
    style: AxisUnitStyle,
) -> String {
    let pfx = match (prefix, style) {
        (Some(p), AxisUnitStyle::Unicode) => p.symbol(),
        (Some(p), AxisUnitStyle::Ascii) => p.ascii_symbol(),
        (None, _) => "",
    };

    if pfx.is_empty() {
        styled_base.to_owned()
    } else {
        format!("{pfx}{styled_base}")
    }
}

pub(super) fn build_axis_title(
    axis_name: &str,
    unit_label: &str,
    placement: TickPlacementMode,
) -> String {
    let name = axis_name.trim();

    match placement {
        TickPlacementMode::SharedHeader => {
            if name.is_empty() {
                unit_label.to_owned()
            } else if unit_label.is_empty() {
                name.to_owned()
            } else {
                format!("{name} ({unit_label})")
            }
        }
        TickPlacementMode::InlineUnit => name.to_owned(),
    }
}

pub(super) fn append_unit_label(number: &str, unit: &str) -> String {
    if unit.is_empty() {
        return number.to_owned();
    }

    if matches!(unit, "°" | "%") {
        format!("{number}{unit}")
    } else {
        format!("{number} {unit}")
    }
}

fn is_negative_zero_str(text: &str) -> bool {
    let Some(rest) = text.strip_prefix('-') else {
        return false;
    };

    !rest.is_empty() && rest.bytes().all(|b| b == b'0' || b == b'.')
}

fn format_fixed_clean(value: f64, decimals: usize, trim_trailing_zeros: bool) -> String {
    let normalized = if value == 0.0 { 0.0 } else { value };
    let mut out = format!("{normalized:.decimals$}");

    if trim_trailing_zeros && decimals > 0 && out.contains('.') {
        let trimmed_len = out.trim_end_matches('0').trim_end_matches('.').len();
        out.truncate(trimmed_len);
    }

    if is_negative_zero_str(&out) {
        out.remove(0);
    }

    out
}

fn format_scientific_clean(value: f64, decimals: usize, trim_trailing_zeros: bool) -> String {
    if value == 0.0 {
        return String::from("0");
    }

    let raw = format!("{value:.decimals$e}");

    let Some((mant, exp)) = raw.split_once('e') else {
        return raw;
    };

    let clean_mant = if trim_trailing_zeros && mant.contains('.') {
        mant.trim_end_matches('0').trim_end_matches('.')
    } else {
        mant
    };

    let final_mant = if is_negative_zero_str(clean_mant) {
        &clean_mant[1..]
    } else {
        clean_mant
    };

    if final_mant == "0" || final_mant.bytes().all(|b| b == b'0' || b == b'.') {
        String::from("0")
    } else {
        format!("{final_mant}e{exp}")
    }
}

pub(super) fn compute_cursor_decimals(tick_decimals: usize, max_decimals: Option<usize>) -> usize {
    let auto = tick_decimals.saturating_add(2).clamp(2, 6);

    match max_decimals {
        Some(cap) => auto.min(cap),
        None => auto,
    }
}

pub(super) fn max_major_label_chars(ticks: &[AxisTick]) -> usize {
    ticks
        .iter()
        .filter(|tick| tick.is_major)
        .map(|tick| tick.label.chars().count())
        .max()
        .unwrap_or(0)
}

pub(super) fn tick_index_bounds(min: f64, max: f64, step: f64) -> Option<(i64, i64, usize)> {
    if !step.is_finite() || step <= 0.0 {
        return None;
    }

    let eps = 1e-9;
    let first_f = Float::ceil(min / step - eps);
    let last_f = Float::floor(max / step + eps);

    if !first_f.is_finite()
        || !last_f.is_finite()
        || Magnitude::abs(first_f) > 4.5e15
        || Magnitude::abs(last_f) > 4.5e15
    {
        return None;
    }

    let first_k = first_f as i64;
    let last_k = last_f as i64;

    if last_k < first_k {
        return Some((first_k, last_k, 0));
    }

    let count = usize::try_from(last_k - first_k + 1).ok()?;
    Some((first_k, last_k, count))
}

pub(super) fn mantissa_simplicity(mantissa: u8) -> u8 {
    match mantissa {
        1 => 0,
        5 => 1,
        2 => 2,
        4 => 3,
        _ => 4,
    }
}

pub(super) fn select_nice_step(min: f64, max: f64, target_major_ticks: usize) -> DecimalStep {
    const MANTISSAS: &[(u8, u8)] = &[(1, 5), (2, 2), (5, 5)];

    let span = max - min;
    let raw_step = if span.is_finite() && span > 0.0 {
        span / (target_major_ticks.saturating_sub(1).max(1) as f64)
    } else {
        let half_span = 0.5 * max - 0.5 * min;
        let denom = target_major_ticks.saturating_sub(1).max(1) as f64;
        (half_span / denom) * 2.0
    };
    let log_step = if raw_step.is_finite() && raw_step > 0.0 {
        Elementary::log10(raw_step)
    } else {
        0.0
    };
    let base_exp = if log_step.is_finite() {
        (Float::floor(log_step) as i32).clamp(-308, 308)
    } else {
        0
    };

    let mut best: Option<((usize, bool, u8, usize), DecimalStep)> = None;

    for exp in (base_exp - 2)..=(base_exp + 1) {
        for &(mantissa, subdivisions) in MANTISSAS {
            let candidate = DecimalStep {
                mantissa,
                exp,
                subdivisions,
            };

            let Some((_, _, count)) = tick_index_bounds(min, max, candidate.value()) else {
                continue;
            };

            if count < 2 {
                continue;
            }

            let score = (
                count.abs_diff(target_major_ticks),
                count > target_major_ticks,
                mantissa_simplicity(mantissa),
                count,
            );

            if best.is_none_or(|(best_score, _)| score < best_score) {
                best = Some((score, candidate));
            }
        }
    }

    best.map_or(
        DecimalStep {
            mantissa: 1,
            exp: base_exp,
            subdivisions: 5,
        },
        |(_, step)| step,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_linear_ticks(
    scaled_min: f64,
    scaled_max: f64,
    step: DecimalStep,
    prefix_exp: i8,
    decimals: usize,
    use_scientific: bool,
    zero_inline_unit: &str,
    nonzero_inline_unit: &str,
    options: AxisFormatterOptions,
    zero_uses_base_unit: bool,
) -> Vec<AxisTick> {
    let step_val = step.value();
    let Some((first_k, last_k, count)) = tick_index_bounds(scaled_min, scaled_max, step_val) else {
        return build_fallback_endpoint_ticks(
            scaled_min,
            scaled_max,
            prefix_exp,
            decimals,
            use_scientific,
            zero_inline_unit,
            nonzero_inline_unit,
            options,
            zero_uses_base_unit,
        );
    };

    if count == 0 {
        return build_fallback_endpoint_ticks(
            scaled_min,
            scaled_max,
            prefix_exp,
            decimals,
            use_scientific,
            zero_inline_unit,
            nonzero_inline_unit,
            options,
            zero_uses_base_unit,
        );
    }

    let (minor_mantissa, minor_exp) = step.minor_step();
    let minor_step_val = decimal_scaled(i128::from(minor_mantissa), minor_exp);
    let minor_tol = minor_step_val * 1e-9;
    let total_exp = step.exp + i32::from(prefix_exp);
    let minor_total_exp = minor_exp + i32::from(prefix_exp);
    let trim = !options.tabular_align;

    let mut ticks = Vec::with_capacity(count * usize::from(step.subdivisions.max(1)));

    // Leading partial-interval minor ticks strictly inside (scaled_min, first_major).
    if options.include_minor_ticks {
        emit_decimal_minor_ticks(
            &mut ticks,
            first_k - 1,
            step,
            minor_mantissa,
            minor_exp,
            minor_total_exp,
            scaled_min,
            scaled_max,
            minor_tol,
        );
    }

    for k in first_k..=last_k {
        let coeff = i128::from(k) * i128::from(step.mantissa);
        let display_value = decimal_scaled(coeff, step.exp);
        let value_si = decimal_scaled(coeff, total_exp);

        let num = if use_scientific {
            format_scientific_clean(display_value, decimals.min(3), trim)
        } else {
            format_fixed_clean(display_value, decimals, trim)
        };

        let label = match options.placement {
            TickPlacementMode::SharedHeader => num,
            TickPlacementMode::InlineUnit => {
                let unit = if zero_uses_base_unit && k == 0 {
                    zero_inline_unit
                } else {
                    nonzero_inline_unit
                };

                append_unit_label(&num, unit)
            }
        };

        ticks.push(AxisTick {
            value_si,
            display_value,
            label,
            is_major: true,
        });

        if options.include_minor_ticks {
            emit_decimal_minor_ticks(
                &mut ticks,
                k,
                step,
                minor_mantissa,
                minor_exp,
                minor_total_exp,
                scaled_min,
                scaled_max,
                minor_tol,
            );
        }
    }

    ticks
}

#[allow(clippy::too_many_arguments)]
fn emit_decimal_minor_ticks(
    ticks: &mut Vec<AxisTick>,
    major_k: i64,
    step: DecimalStep,
    minor_mantissa: u8,
    minor_exp: i32,
    minor_total_exp: i32,
    scaled_min: f64,
    scaled_max: f64,
    minor_tol: f64,
) {
    let subs = i128::from(step.subdivisions);
    let base_idx = i128::from(major_k) * subs;

    for sub in 1..subs {
        let coeff = (base_idx + sub) * i128::from(minor_mantissa);
        let display_value = decimal_scaled(coeff, minor_exp);

        if display_value > scaled_min + minor_tol && display_value < scaled_max - minor_tol {
            let value_si = decimal_scaled(coeff, minor_total_exp);

            ticks.push(AxisTick {
                value_si,
                display_value,
                label: String::new(),
                is_major: false,
            });
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_fallback_endpoint_ticks(
    scaled_min: f64,
    scaled_max: f64,
    prefix_exp: i8,
    decimals: usize,
    use_scientific: bool,
    zero_inline_unit: &str,
    nonzero_inline_unit: &str,
    options: AxisFormatterOptions,
    zero_uses_base_unit: bool,
) -> Vec<AxisTick> {
    let trim = !options.tabular_align;

    [scaled_min, scaled_max]
        .into_iter()
        .map(|display_value| {
            let clean_display = if display_value == 0.0 {
                0.0
            } else {
                display_value
            };
            let value_si = scale_from_exp(clean_display, prefix_exp);
            let num = if use_scientific {
                format_scientific_clean(clean_display, decimals.min(3), trim)
            } else {
                format_fixed_clean(clean_display, decimals, trim)
            };

            let label = match options.placement {
                TickPlacementMode::SharedHeader => num,
                TickPlacementMode::InlineUnit => {
                    let unit = if zero_uses_base_unit && clean_display == 0.0 {
                        zero_inline_unit
                    } else {
                        nonzero_inline_unit
                    };

                    append_unit_label(&num, unit)
                }
            };

            AxisTick {
                value_si,
                display_value: clean_display,
                label,
                is_major: true,
            }
        })
        .collect()
}
