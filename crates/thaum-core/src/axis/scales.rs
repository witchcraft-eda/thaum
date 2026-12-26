//! Base-10 logarithmic, decibel, and angular phase axis tick generation and phase unwrapping.

use alloc::borrow::ToOwned;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::f64::consts::{PI, TAU};
use core::ops::Range;

use broomstick_core::{Elementary, Float, Magnitude};

use super::linear::{
    DEFAULT_AUTO_MAX_DECIMALS, DecimalStep, append_unit_label, build_axis_title,
    build_linear_ticks, combine_prefix_and_styled_unit, compute_cursor_decimals, decimal_scaled,
    format_styled_unit, mantissa_simplicity, max_major_label_chars, prefix_for_exp, scale_to_exp,
    select_engineering_prefix, select_nice_step, tick_index_bounds,
};
use super::types::{
    AxisFormatError, AxisFormatterOptions, AxisScaleFormatter, AxisScaleKind, AxisTick,
    AxisUnitStyle, DbScaleKind, FormattedAxis, PhaseAxisMode, PhaseUnit, TickPlacementMode,
};

/// Standard engineering decibel steps: `(mantissa, exp10, minor_subdivisions)`.
const DB_STEPS: &[(u8, i32, u8)] = &[
    (1, 0, 5),
    (2, 0, 2),
    (5, 0, 5),
    (1, 1, 5),
    (2, 1, 2),
    (4, 1, 4),
    (5, 1, 5),
    (1, 2, 5),
];

/// Standard angular degree steps: `(degrees, minor_subdivisions)`.
const DEGREE_STEPS: &[(i64, i64)] = &[(15, 3), (30, 2), (45, 3), (90, 2), (180, 2), (360, 4)];

/// Standard radian π-fraction steps: `(numerator, denominator, minor_subdivisions)`.
const RADIAN_PI_STEPS: &[(i64, i64, i64)] = &[(1, 4, 2), (1, 2, 2), (1, 1, 2), (2, 1, 2)];

impl AxisScaleFormatter {
    /// Format a base-10 logarithmic axis spanning strictly positive `[min_si, max_si]` with
    /// decade major ticks formatted in their natural SI prefix and `2, 3, 5 × 10^k` minor ticks.
    ///
    /// # Errors
    ///
    /// Returns [`AxisFormatError::InvalidTargetTicks`] if `target_major_ticks < 2`,
    /// [`AxisFormatError::NonFiniteBounds`] if `min_si` or `max_si` is non-finite, or
    /// [`AxisFormatError::InvalidDomain`] if `min_si <= 0.0` or `min_si >= max_si`.
    pub fn format_log10(
        &self,
        axis_name: &str,
        base_unit: &str,
        prefixable: bool,
        min_si: f64,
        max_si: f64,
    ) -> Result<FormattedAxis, AxisFormatError> {
        self.validate_domain(min_si, max_si, true)?;

        let trimmed_base = base_unit.trim();
        let styled_base = format_styled_unit(trimmed_base, self.options.unit_style);
        let axis_title = build_axis_title(axis_name, &styled_base, self.options.placement);
        let cursor_decimals = compute_cursor_decimals(0, self.options.max_decimals);

        let log_min = Elementary::log10(min_si);
        let log_max = Elementary::log10(max_si);
        let eps = 1e-9;

        let first_exp = Float::ceil(log_min - eps) as i32;
        let last_exp = Float::floor(log_max + eps) as i32;
        let decade_count = if last_exp >= first_exp {
            usize::try_from(last_exp - first_exp + 1).unwrap_or(0)
        } else {
            0
        };

        let ticks = if decade_count >= 2 {
            build_log10_decade_ticks(
                min_si,
                max_si,
                log_min,
                first_exp,
                last_exp,
                decade_count,
                &styled_base,
                prefixable,
                self.options,
            )
        } else {
            build_log10_subdecade_ticks(
                min_si,
                max_si,
                log_min,
                log_max,
                &styled_base,
                prefixable,
                self.options,
            )
        };

        let max_label_chars = max_major_label_chars(&ticks);

        Ok(FormattedAxis {
            axis_title,
            unit_label: styled_base,
            prefix: None,
            scale_kind: AxisScaleKind::Log10,
            max_label_chars,
            ticks,
            cursor_decimals,
            unit_style: self.options.unit_style,
            tabular_align: self.options.tabular_align,
            prefixable,
        })
    }

    /// Format a decibel axis (`dB`, `dBm`, `dBc/Hz`, `dBV`, `dBµV`) using crisp engineering
    /// step intervals from `{1, 2, 5, 10, 20, 40, 50, 100}` dB.
    ///
    /// # Errors
    ///
    /// Returns [`AxisFormatError::InvalidTargetTicks`] if `target_major_ticks < 2`,
    /// [`AxisFormatError::NonFiniteBounds`] if `min_db` or `max_db` is non-finite, or
    /// [`AxisFormatError::InvalidDomain`] if `min_db >= max_db`.
    pub fn format_decibel(
        &self,
        axis_name: &str,
        kind: DbScaleKind,
        min_db: f64,
        max_db: f64,
    ) -> Result<FormattedAxis, AxisFormatError> {
        self.validate_domain(min_db, max_db, false)?;

        let unit_label = kind.unit_label(self.options.unit_style).to_owned();
        let axis_title = build_axis_title(axis_name, &unit_label, self.options.placement);

        let step = select_db_step(min_db, max_db, self.options.target_major_ticks);
        let step_decimals = step.decimals();
        let max_cap = self
            .options
            .max_decimals
            .unwrap_or(DEFAULT_AUTO_MAX_DECIMALS);
        let decimals = step_decimals.min(max_cap);
        let cursor_decimals = compute_cursor_decimals(decimals, self.options.max_decimals);

        let ticks = build_linear_ticks(
            min_db,
            max_db,
            step,
            0,
            decimals,
            false,
            &unit_label,
            &unit_label,
            self.options,
            false,
        );

        let max_label_chars = max_major_label_chars(&ticks);

        Ok(FormattedAxis {
            axis_title,
            unit_label,
            prefix: None,
            scale_kind: AxisScaleKind::Decibel(kind),
            max_label_chars,
            ticks,
            cursor_decimals,
            unit_style: self.options.unit_style,
            tabular_align: self.options.tabular_align,
            prefixable: false,
        })
    }

    /// Format an angular phase axis in degrees or radians, supporting both unwrapped continuous
    /// sweeps and `±180°` / `±π` principal-branch wrapping.
    ///
    /// # Errors
    ///
    /// Returns [`AxisFormatError::InvalidTargetTicks`] if `target_major_ticks < 2`,
    /// [`AxisFormatError::NonFiniteBounds`] if `min_val` or `max_val` is non-finite, or
    /// [`AxisFormatError::InvalidDomain`] if `min_val >= max_val`.
    pub fn format_phase(
        &self,
        axis_name: &str,
        unit: PhaseUnit,
        mode: PhaseAxisMode,
        min_val: f64,
        max_val: f64,
    ) -> Result<FormattedAxis, AxisFormatError> {
        self.validate_domain(min_val, max_val, false)?;

        let unit_label = unit.unit_label(self.options.unit_style).to_owned();
        let axis_title = build_axis_title(axis_name, &unit_label, self.options.placement);
        let scale_kind = AxisScaleKind::Phase { unit, mode };

        let (eff_min, eff_max) = match (unit, mode) {
            (PhaseUnit::Degrees, PhaseAxisMode::Wrapped180) => {
                let lo = Float::max(min_val, -180.0);
                let hi = Float::min(max_val, 180.0);

                if lo < hi { (lo, hi) } else { (-180.0, 180.0) }
            }
            (PhaseUnit::Radians, PhaseAxisMode::Wrapped180) => {
                let lo = Float::max(min_val, -PI);
                let hi = Float::min(max_val, PI);

                if lo < hi { (lo, hi) } else { (-PI, PI) }
            }
            (_, PhaseAxisMode::Unwrapped) => (min_val, max_val),
        };

        let (ticks, cursor_decimals) = match unit {
            PhaseUnit::Degrees => {
                build_degree_phase_ticks(eff_min, eff_max, &unit_label, self.options)
            }
            PhaseUnit::Radians => {
                build_radian_phase_ticks(eff_min, eff_max, &unit_label, self.options)
            }
        };

        let max_label_chars = max_major_label_chars(&ticks);

        Ok(FormattedAxis {
            axis_title,
            unit_label,
            prefix: None,
            scale_kind,
            max_label_chars,
            ticks,
            cursor_decimals,
            unit_style: self.options.unit_style,
            tabular_align: self.options.tabular_align,
            prefixable: false,
        })
    }
}

/// Continuously unwrap a slice of phase angles in radians by removing `2π` jumps exceeding `π`.
pub fn unwrap_phase_rad(phases_rad: &[f64]) -> Vec<f64> {
    unwrap_phase_period(phases_rad, TAU)
}

/// Continuously unwrap a slice of phase angles in degrees by removing `360°` jumps exceeding `180°`.
pub fn unwrap_phase_deg(phases_deg: &[f64]) -> Vec<f64> {
    unwrap_phase_period(phases_deg, 360.0)
}

/// Partition a wrapped phase trace into contiguous polyline index ranges, splitting whenever
/// `|phases[i] - phases[i - 1]| > 0.5 * period` (or across non-finite samples) so plotters
/// omit vertical branch-cut flyback strokes at `±180°` or `±π`.
pub fn split_wrapped_phase_segments(phases: &[f64], period: f64) -> Vec<Range<usize>> {
    if phases.is_empty() {
        return Vec::new();
    }

    let check_jump = period.is_finite() && period > 0.0;
    let half_period = 0.5 * period;
    let mut segments = Vec::new();
    let mut seg_start: Option<usize> = None;

    for (idx, &val) in phases.iter().enumerate() {
        if !val.is_finite() {
            if let Some(start) = seg_start.take() {
                segments.push(start..idx);
            }

            continue;
        }

        match seg_start {
            None => {
                seg_start = Some(idx);
            }
            Some(start) => {
                if check_jump && Magnitude::abs(val - phases[idx - 1]) > half_period {
                    segments.push(start..idx);
                    seg_start = Some(idx);
                }
            }
        }
    }

    if let Some(start) = seg_start {
        segments.push(start..phases.len());
    }

    segments
}

// ---------------------------------------------------------------------------
// Decibel, log10, and angular phase tick builders
// ---------------------------------------------------------------------------

fn select_db_step(min_db: f64, max_db: f64, target_major_ticks: usize) -> DecimalStep {
    let span = max_db - min_db;
    let raw_step = span / (target_major_ticks.saturating_sub(1).max(1) as f64);

    if !(0.7..=150.0).contains(&raw_step) {
        return select_nice_step(min_db, max_db, target_major_ticks);
    }

    let mut best: Option<((usize, bool, u8, usize), DecimalStep)> = None;

    for &(mantissa, exp, subdivisions) in DB_STEPS {
        let candidate = DecimalStep {
            mantissa,
            exp,
            subdivisions,
        };

        let Some((_, _, count)) = tick_index_bounds(min_db, max_db, candidate.value()) else {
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

    best.map_or_else(
        || select_nice_step(min_db, max_db, target_major_ticks),
        |(_, step)| step,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_log10_decade_ticks(
    min_si: f64,
    max_si: f64,
    log_min: f64,
    first_exp: i32,
    last_exp: i32,
    decade_count: usize,
    styled_base: &str,
    prefixable: bool,
    options: AxisFormatterOptions,
) -> Vec<AxisTick> {
    let target = options.target_major_ticks.max(2);

    let decade_stride: i32 = if decade_count > 2 * target {
        if decade_count <= 3 * target {
            2
        } else if decade_count <= 4 * target + 3 {
            3
        } else {
            let approx = decade_count.div_ceil(target);
            let snapped = approx.div_ceil(3) * 3;
            i32::try_from(snapped.max(3)).unwrap_or(3)
        }
    } else {
        1
    };

    let major_start = if decade_stride == 1 {
        first_exp
    } else {
        let aligned = first_exp.div_euclid(decade_stride) * decade_stride;
        if aligned < first_exp {
            aligned + decade_stride
        } else {
            aligned
        }
    };

    let min_guard = min_si * (1.0 + 1e-12);
    let max_guard = max_si * (1.0 - 1e-12);
    let floor_exp = Float::floor(log_min) as i32;
    let mut ticks = Vec::new();

    if decade_stride == 1 {
        // Leading partial-decade minor ticks strictly inside (min_si, 10^first_exp).
        if options.include_minor_ticks && floor_exp < first_exp {
            emit_log10_minor_ticks(&mut ticks, floor_exp, min_guard, max_guard);
        }

        for exp in first_exp..=last_exp {
            let (value_si, display_value, label) =
                format_log10_major_tick(1, exp, styled_base, prefixable, options.unit_style);

            ticks.push(AxisTick {
                value_si,
                display_value,
                label,
                is_major: true,
            });

            if options.include_minor_ticks {
                emit_log10_minor_ticks(&mut ticks, exp, min_guard, max_guard);
            }
        }
    } else {
        for exp in first_exp..=last_exp {
            let is_major = (exp - major_start).rem_euclid(decade_stride) == 0;

            if is_major {
                let (value_si, display_value, label) =
                    format_log10_major_tick(1, exp, styled_base, prefixable, options.unit_style);

                ticks.push(AxisTick {
                    value_si,
                    display_value,
                    label,
                    is_major: true,
                });
            } else if options.include_minor_ticks {
                let value_si = decimal_scaled(1, exp);

                if value_si > min_guard && value_si < max_guard {
                    ticks.push(AxisTick {
                        value_si,
                        display_value: value_si,
                        label: String::new(),
                        is_major: false,
                    });
                }
            }
        }
    }

    ticks
}

fn emit_log10_minor_ticks(ticks: &mut Vec<AxisTick>, exp: i32, min_guard: f64, max_guard: f64) {
    const LOG_MINORS: &[i128] = &[2, 3, 5];

    for &m in LOG_MINORS {
        let value_si = decimal_scaled(m, exp);

        if value_si > min_guard && value_si < max_guard {
            ticks.push(AxisTick {
                value_si,
                display_value: value_si,
                label: String::new(),
                is_major: false,
            });
        }
    }
}

fn build_log10_subdecade_ticks(
    min_si: f64,
    max_si: f64,
    log_min: f64,
    log_max: f64,
    styled_base: &str,
    prefixable: bool,
    options: AxisFormatterOptions,
) -> Vec<AxisTick> {
    const SUBDECADE_MAJORS: &[u8] = &[1, 2, 3, 5];

    let start_exp = Float::floor(log_min) as i32;
    let end_exp = Float::floor(log_max) as i32;
    let min_lo = min_si * (1.0 - 1e-12);
    let max_hi = max_si * (1.0 + 1e-12);

    let mut ticks = Vec::new();

    for exp in start_exp..=end_exp {
        for &m in SUBDECADE_MAJORS {
            let value_si = decimal_scaled(i128::from(m), exp);

            if value_si >= min_lo && value_si <= max_hi {
                let (si, display, label) =
                    format_log10_major_tick(m, exp, styled_base, prefixable, options.unit_style);

                ticks.push(AxisTick {
                    value_si: si,
                    display_value: display,
                    label,
                    is_major: true,
                });
            }
        }
    }

    if ticks.len() >= 2 {
        return ticks;
    }

    // Ultra-narrow logarithmic zoom (< 1/5 decade): fall back to crisp engineering linear steps.
    let (prefix, prefix_exp) = if prefixable && !styled_base.is_empty() {
        select_engineering_prefix(max_si)
    } else {
        (None, 0)
    };
    let unit_label = combine_prefix_and_styled_unit(prefix, styled_base, options.unit_style);
    let scaled_min = scale_to_exp(min_si, prefix_exp);
    let scaled_max = scale_to_exp(max_si, prefix_exp);
    let step = select_nice_step(scaled_min, scaled_max, options.target_major_ticks);
    let max_cap = options.max_decimals.unwrap_or(DEFAULT_AUTO_MAX_DECIMALS);
    let decimals = step.decimals().min(max_cap);
    let inline_opts = options.with_placement(TickPlacementMode::InlineUnit);

    build_linear_ticks(
        scaled_min,
        scaled_max,
        step,
        prefix_exp,
        decimals,
        false,
        styled_base,
        &unit_label,
        inline_opts,
        false,
    )
}

fn format_log10_major_tick(
    mantissa: u8,
    exp: i32,
    styled_base: &str,
    prefixable: bool,
    style: AxisUnitStyle,
) -> (f64, f64, String) {
    let value_si = decimal_scaled(i128::from(mantissa), exp);

    if prefixable && !styled_base.is_empty() && (-30..=32).contains(&exp) {
        let prefix_exp = i8::try_from(exp.div_euclid(3) * 3).unwrap_or(0);
        let rem = exp - i32::from(prefix_exp);
        let mult: u32 = match rem {
            0 => 1,
            1 => 10,
            _ => 100,
        };

        let display_int = u32::from(mantissa) * mult;
        let display_value = f64::from(display_int);
        let prefix = prefix_for_exp(prefix_exp);
        let unit = combine_prefix_and_styled_unit(prefix, styled_base, style);
        let num = format!("{display_int}");
        let label = append_unit_label(&num, &unit);

        return (value_si, display_value, label);
    }

    let num = if mantissa == 1 && (0..=2).contains(&exp) {
        let int_val = match exp {
            0 => 1,
            1 => 10,
            _ => 100,
        };
        format!("{int_val}")
    } else if mantissa == 1 {
        match style {
            AxisUnitStyle::Unicode => format!("10{}", format_superscript_i32(exp)),
            AxisUnitStyle::Ascii => format!("1e{exp}"),
        }
    } else {
        format!("{mantissa}e{exp}")
    };

    let label = append_unit_label(&num, styled_base);
    (value_si, value_si, label)
}

fn format_superscript_i32(value: i32) -> String {
    let text = format!("{value}");
    let mut out = String::with_capacity(text.len() * 3);

    for ch in text.chars() {
        let sup = match ch {
            '-' => '⁻',
            '0' => '⁰',
            '1' => '¹',
            '2' => '²',
            '3' => '³',
            '4' => '⁴',
            '5' => '⁵',
            '6' => '⁶',
            '7' => '⁷',
            '8' => '⁸',
            '9' => '⁹',
            other => other,
        };
        out.push(sup);
    }

    out
}

fn build_degree_phase_ticks(
    min_deg: f64,
    max_deg: f64,
    unit_label: &str,
    options: AxisFormatterOptions,
) -> (Vec<AxisTick>, usize) {
    let span = max_deg - min_deg;
    let target = options.target_major_ticks;

    // Tiny spans (< 15°) use fine decimal steps (`{1, 2, 5} × 10^k`).
    if span < 15.0 {
        let step = select_nice_step(min_deg, max_deg, target);
        let max_cap = options.max_decimals.unwrap_or(DEFAULT_AUTO_MAX_DECIMALS);
        let decimals = step.decimals().min(max_cap);
        let cursor_decimals = compute_cursor_decimals(decimals, options.max_decimals);
        let ticks = build_linear_ticks(
            min_deg, max_deg, step, 0, decimals, false, unit_label, unit_label, options, false,
        );

        return (ticks, cursor_decimals);
    }

    // Search standard degree steps first; for very wide multi-turn spans also consider multiples of 360°.
    let mut best: Option<((usize, bool, usize), i64, i64)> = None;

    for &(step_deg, subdivisions) in DEGREE_STEPS {
        let Some((_, _, count)) = tick_index_bounds(min_deg, max_deg, step_deg as f64) else {
            continue;
        };

        if count < 2 {
            continue;
        }

        let score = (count.abs_diff(target), count > target, count);

        if best.is_none_or(|(best_score, _, _)| score < best_score) {
            best = Some((score, step_deg, subdivisions));
        }
    }

    let raw_turns = (span / (target.saturating_sub(1).max(1) as f64)) / 360.0;

    if raw_turns > 1.0 {
        let base_exp = Float::floor(Elementary::log10(raw_turns)) as i32;

        for exp in (base_exp - 1)..=(base_exp + 1) {
            if exp < 0 {
                continue;
            }

            let Some(pow) = 10_i64.checked_pow(u32::try_from(exp).unwrap_or(0)) else {
                continue;
            };

            for &(m, subs) in &[(1_i64, 4_i64), (2, 2), (5, 5)] {
                let Some(step_deg) = 360_i64.checked_mul(m).and_then(|v| v.checked_mul(pow)) else {
                    continue;
                };

                let Some((_, _, count)) = tick_index_bounds(min_deg, max_deg, step_deg as f64)
                else {
                    continue;
                };

                if count < 2 {
                    continue;
                }

                let score = (count.abs_diff(target), count > target, count);

                if best.is_none_or(|(best_score, _, _)| score < best_score) {
                    best = Some((score, step_deg, subs));
                }
            }
        }
    }

    let Some((_, step_deg, subdivisions)) = best else {
        let step = select_nice_step(min_deg, max_deg, target);
        let max_cap = options.max_decimals.unwrap_or(DEFAULT_AUTO_MAX_DECIMALS);
        let decimals = step.decimals().min(max_cap);
        let cursor_decimals = compute_cursor_decimals(decimals, options.max_decimals);
        let ticks = build_linear_ticks(
            min_deg, max_deg, step, 0, decimals, false, unit_label, unit_label, options, false,
        );

        return (ticks, cursor_decimals);
    };

    let step_f = step_deg as f64;
    let minor_step_f = step_f / (subdivisions as f64);
    let minor_tol = minor_step_f * 1e-9;
    let Some((first_k, last_k, count)) = tick_index_bounds(min_deg, max_deg, step_f) else {
        return (Vec::new(), compute_cursor_decimals(0, options.max_decimals));
    };

    let mut ticks = Vec::with_capacity(count * usize::try_from(subdivisions).unwrap_or(2));

    if options.include_minor_ticks {
        emit_uniform_minor_ticks(
            &mut ticks,
            (first_k - 1) as f64 * step_f,
            minor_step_f,
            subdivisions,
            min_deg,
            max_deg,
            minor_tol,
        );
    }

    for k in first_k..=last_k {
        let deg_int = k * step_deg;
        let val = deg_int as f64;
        let num = format!("{deg_int}");
        let label = match options.placement {
            TickPlacementMode::SharedHeader => num,
            TickPlacementMode::InlineUnit => append_unit_label(&num, unit_label),
        };

        ticks.push(AxisTick {
            value_si: val,
            display_value: val,
            label,
            is_major: true,
        });

        if options.include_minor_ticks {
            emit_uniform_minor_ticks(
                &mut ticks,
                val,
                minor_step_f,
                subdivisions,
                min_deg,
                max_deg,
                minor_tol,
            );
        }
    }

    (ticks, compute_cursor_decimals(0, options.max_decimals))
}

fn build_radian_phase_ticks(
    min_rad: f64,
    max_rad: f64,
    unit_label: &str,
    options: AxisFormatterOptions,
) -> (Vec<AxisTick>, usize) {
    type RadianStepCandidate = ((usize, bool, usize), i64, i64, i64);

    let target = options.target_major_ticks;
    let span = max_rad - min_rad;

    let mut best: Option<RadianStepCandidate> = None;

    for &(num, den, subs) in RADIAN_PI_STEPS {
        let step_rad = (num as f64) * PI / (den as f64);
        let Some((_, _, count)) = tick_index_bounds(min_rad, max_rad, step_rad) else {
            continue;
        };

        if count < 2 {
            continue;
        }

        let score = (count.abs_diff(target), count > target, count);

        if best.is_none_or(|(best_score, _, _, _)| score < best_score) {
            best = Some((score, num, den, subs));
        }
    }

    let raw_pi_mult = (span / (target.saturating_sub(1).max(1) as f64)) / PI;

    if raw_pi_mult > 2.0 {
        let base_exp = Float::floor(Elementary::log10(raw_pi_mult)) as i32;

        for exp in (base_exp - 1)..=(base_exp + 1) {
            if exp < 0 {
                continue;
            }

            let Some(pow) = 10_i64.checked_pow(u32::try_from(exp).unwrap_or(0)) else {
                continue;
            };

            for &m in &[1_i64, 2, 5] {
                let Some(num) = m.checked_mul(pow) else {
                    continue;
                };

                let step_rad = (num as f64) * PI;
                let Some((_, _, count)) = tick_index_bounds(min_rad, max_rad, step_rad) else {
                    continue;
                };

                if count < 2 {
                    continue;
                }

                let score = (count.abs_diff(target), count > target, count);

                if best.is_none_or(|(best_score, _, _, _)| score < best_score) {
                    best = Some((score, num, 1, 2));
                }
            }
        }
    }

    let Some((_, num, den, subdivisions)) = best else {
        // Very narrow radian span (< π/4): fall back to decimal radian ticks.
        let step = select_nice_step(min_rad, max_rad, target);
        let max_cap = options.max_decimals.unwrap_or(DEFAULT_AUTO_MAX_DECIMALS);
        let decimals = step.decimals().min(max_cap);
        let cursor_decimals = compute_cursor_decimals(decimals, options.max_decimals);
        let ticks = build_linear_ticks(
            min_rad, max_rad, step, 0, decimals, false, unit_label, unit_label, options, false,
        );

        return (ticks, cursor_decimals);
    };

    let step_rad = (num as f64) * PI / (den as f64);
    let minor_step_rad = step_rad / (subdivisions as f64);
    let minor_tol = minor_step_rad * 1e-9;
    let Some((first_k, last_k, count)) = tick_index_bounds(min_rad, max_rad, step_rad) else {
        return (Vec::new(), compute_cursor_decimals(0, options.max_decimals));
    };

    let mut ticks = Vec::with_capacity(count * usize::try_from(subdivisions).unwrap_or(2));

    if options.include_minor_ticks {
        let leading_start = ((first_k - 1) * num) as f64 * PI / (den as f64);
        emit_uniform_minor_ticks(
            &mut ticks,
            leading_start,
            minor_step_rad,
            subdivisions,
            min_rad,
            max_rad,
            minor_tol,
        );
    }

    for k in first_k..=last_k {
        let total_num = k * num;
        let val = if total_num == 0 {
            0.0
        } else {
            (total_num as f64) * PI / (den as f64)
        };
        let label = format_pi_fraction(total_num, den, options.unit_style);

        ticks.push(AxisTick {
            value_si: val,
            display_value: val,
            label,
            is_major: true,
        });

        if options.include_minor_ticks {
            emit_uniform_minor_ticks(
                &mut ticks,
                val,
                minor_step_rad,
                subdivisions,
                min_rad,
                max_rad,
                minor_tol,
            );
        }
    }

    (ticks, compute_cursor_decimals(0, options.max_decimals))
}

fn emit_uniform_minor_ticks(
    ticks: &mut Vec<AxisTick>,
    major_val: f64,
    minor_step: f64,
    subdivisions: i64,
    min_bound: f64,
    max_bound: f64,
    tol: f64,
) {
    for sub in 1..subdivisions {
        let raw = major_val + (sub as f64) * minor_step;
        let val = if Magnitude::abs(raw) <= tol { 0.0 } else { raw };

        if val > min_bound + tol && val < max_bound - tol {
            ticks.push(AxisTick {
                value_si: val,
                display_value: val,
                label: String::new(),
                is_major: false,
            });
        }
    }
}

const fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }

    a
}

fn format_pi_fraction(num: i64, den: i64, style: AxisUnitStyle) -> String {
    if num == 0 {
        return String::from("0");
    }

    let pi = match style {
        AxisUnitStyle::Unicode => "π",
        AxisUnitStyle::Ascii => "pi",
    };

    let g = gcd_u64(num.unsigned_abs(), den.unsigned_abs());
    let rn = num / (g as i64);
    let rd = den / (g as i64);

    if rd == 1 {
        match rn {
            1 => pi.to_owned(),
            -1 => format!("-{pi}"),
            other => format!("{other}{pi}"),
        }
    } else {
        match rn {
            1 => format!("{pi}/{rd}"),
            -1 => format!("-{pi}/{rd}"),
            other => format!("{other}{pi}/{rd}"),
        }
    }
}

fn unwrap_phase_period(phases: &[f64], period: f64) -> Vec<f64> {
    let Some(&first) = phases.first() else {
        return Vec::new();
    };

    let half_period = 0.5 * period;
    let mut out = Vec::with_capacity(phases.len());
    out.push(first);

    let mut offset = 0.0;
    let mut prev = first;

    for &curr in &phases[1..] {
        if !curr.is_finite() {
            out.push(curr);
            continue;
        }

        if prev.is_finite() {
            let delta = curr - prev;

            if Magnitude::abs(delta) > half_period {
                let turns = Float::round(delta / period);
                offset -= turns * period;
            }
        }

        out.push(curr + offset);
        prev = curr;
    }

    out
}
