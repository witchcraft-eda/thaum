//! Dimensional plot axis tick generation, engineering unit formatting, and strip grouping.
//!
//! Provides deterministic, `#![no_std]` + `alloc` axis formatting across linear SI,
//! base-10 logarithmic, decibel, and angular phase scales alongside dimension-aware
//! waveform strip grouping and spine-width alignment.

#![cfg(feature = "alloc")]

use alloc::borrow::ToOwned;
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::f64::consts::{PI, TAU};
use core::hash::{Hash, Hasher};
use core::ops::Range;

use broomstick_core::{Elementary, Float, Magnitude};

use crate::conversion::{LinearScale, pow10_exact, scale_from_prefix_exact, scale_to_prefix_exact};
use crate::dimension::Dimension;
use crate::format::{format_unit_unicode, normalize_ascii_unit_symbol};
use crate::{Coordinate, ParseQuantityError, PrefixedUnit, QuantityKind, RuntimeUnit, SiPrefix};

/// Default upper cap on automatically inferred decimal places for major tick labels.
const DEFAULT_AUTO_MAX_DECIMALS: usize = 6;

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

/// Errors returned while configuring or formatting a dimensional plot axis.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum AxisFormatError {
    /// One or both axis bounds were `NaN` or infinite.
    #[error("axis bounds must be finite")]
    NonFiniteBounds,
    /// The axis domain is empty, inverted (`min >= max`), or non-positive for a log scale.
    #[error(
        "invalid axis domain: min must be strictly less than max (and strictly positive for log scales)"
    )]
    InvalidDomain,
    /// Fewer than two target major ticks were requested.
    #[error("target_major_ticks must be at least 2")]
    InvalidTargetTicks,
    /// Failed to parse a unit expression while classifying or formatting an axis.
    #[error(transparent)]
    Parse(#[from] ParseQuantityError),
}

/// Logarithmic decibel scale convention for magnitude, power, or phase-noise axes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum DbScaleKind {
    /// Field or amplitude ratio in decibels (`20 log10`, `"dB"`).
    Db20,
    /// Power ratio in decibels (`10 log10`, `"dB"`).
    Db10,
    /// Absolute power referenced to `1 mW` (`"dBm"`).
    Dbm,
    /// Single-sideband phase-noise spectral density (`"dBc/Hz"`).
    DbcPerHz,
    /// Absolute voltage referenced to `1 V` (`"dBV"`).
    Dbv,
    /// Absolute voltage referenced to `1 µV` (`"dBµV"` / `"dBuV"`).
    Dbuv,
}

impl DbScaleKind {
    /// Return the formatted unit label for this decibel scale in `style`.
    #[inline]
    pub const fn unit_label(self, style: AxisUnitStyle) -> &'static str {
        match self {
            Self::Db20 | Self::Db10 => "dB",
            Self::Dbm => "dBm",
            Self::DbcPerHz => "dBc/Hz",
            Self::Dbv => "dBV",
            Self::Dbuv => match style {
                AxisUnitStyle::Unicode => "dBµV",
                AxisUnitStyle::Ascii => "dBuV",
            },
        }
    }
}

/// Angular unit displayed on a phase axis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PhaseUnit {
    /// Phase angles expressed in degrees (`°` or `deg`).
    #[default]
    Degrees,
    /// Phase angles expressed in radians (`rad`, with `π` ticks).
    Radians,
}

impl PhaseUnit {
    /// Return the formatted unit label for this angular unit in `style`.
    #[inline]
    pub const fn unit_label(self, style: AxisUnitStyle) -> &'static str {
        match (self, style) {
            (Self::Degrees, AxisUnitStyle::Unicode) => "°",
            (Self::Degrees, AxisUnitStyle::Ascii) => "deg",
            (Self::Radians, _) => "rad",
        }
    }
}

/// Branch-wrapping policy for a phase axis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PhaseAxisMode {
    /// Continuous unwrapped phase spanning arbitrary turns.
    #[default]
    Unwrapped,
    /// Principal-branch phase wrapped to `[-180°, 180°]` (or `[-π, π]`).
    Wrapped180,
}

/// Coordinate scale family represented by a [`FormattedAxis`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum AxisScaleKind {
    /// Linear SI scale with shared or inline metric prefixes.
    #[default]
    Linear,
    /// Base-10 logarithmic scale with decade major ticks and `2, 3, 5` minor ticks.
    Log10,
    /// Logarithmic decibel scale with standard engineering dB intervals.
    Decibel(DbScaleKind),
    /// Angular phase scale in degrees or radians.
    Phase {
        /// Angular unit (`Degrees` or `Radians`).
        unit: PhaseUnit,
        /// Unwrapped continuous or `±180°` / `±π` wrapped display mode.
        mode: PhaseAxisMode,
    },
}

/// Where unit labels appear relative to the axis title and major tick labels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum TickPlacementMode {
    /// Display the shared scaled unit once in the axis title (e.g. `"Time (ns)"`) and
    /// emit purely numeric major tick labels (`"0"`, `"100"`, `"200"`, `"300"`).
    #[default]
    SharedHeader,
    /// Keep the axis title bare (e.g. `"Time"`) and attach the unit to every major tick
    /// label (`"0 s"`, `"100 ns"`, `"200 ns"`, `"300 ns"`).
    InlineUnit,
}

/// Typography convention for unit symbols and mathematical constants on axes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum AxisUnitStyle {
    /// Unicode engineering typography (`µ`, `Ω`, `°`, `π`, `√Hz`).
    #[default]
    Unicode,
    /// Pure ASCII typography (`u`, `ohm`, `deg`, `pi`, `rtHz`).
    Ascii,
}

/// Configuration controlling tick density, unit placement, typography, and tabular precision.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AxisFormatterOptions {
    /// Target number of major ticks across the axis domain (must be `>= 2`; defaults to `6`).
    pub target_major_ticks: usize,
    /// Whether to emit unlabelled minor ticks between major ticks (defaults to `true`).
    pub include_minor_ticks: bool,
    /// Whether units appear once in the axis header or inline on each major tick.
    pub placement: TickPlacementMode,
    /// Unicode or ASCII typography for unit symbols and `π`.
    pub unit_style: AxisUnitStyle,
    /// Whether major ticks share a uniform decimal precision for fixed-width tabular spines
    /// (defaults to `true`).
    pub tabular_align: bool,
    /// Optional explicit upper limit on fractional decimal places (defaults to `None`, auto-capped at `6`).
    pub max_decimals: Option<usize>,
}

impl Default for AxisFormatterOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl AxisFormatterOptions {
    /// Construct formatter options with publication-grade defaults.
    #[inline]
    pub const fn new() -> Self {
        Self {
            target_major_ticks: 6,
            include_minor_ticks: true,
            placement: TickPlacementMode::SharedHeader,
            unit_style: AxisUnitStyle::Unicode,
            tabular_align: true,
            max_decimals: None,
        }
    }

    /// Set the target major tick count (validated to be `>= 2` when formatting).
    #[inline]
    pub const fn with_target_major_ticks(mut self, target_major_ticks: usize) -> Self {
        self.target_major_ticks = target_major_ticks;
        self
    }

    /// Enable or disable minor tick generation.
    #[inline]
    pub const fn with_minor_ticks(mut self, include_minor_ticks: bool) -> Self {
        self.include_minor_ticks = include_minor_ticks;
        self
    }

    /// Choose shared-header vs inline-unit tick placement.
    #[inline]
    pub const fn with_placement(mut self, placement: TickPlacementMode) -> Self {
        self.placement = placement;
        self
    }

    /// Choose Unicode or ASCII unit typography.
    #[inline]
    pub const fn with_unit_style(mut self, unit_style: AxisUnitStyle) -> Self {
        self.unit_style = unit_style;
        self
    }

    /// Enable or disable uniform decimal precision across major ticks.
    #[inline]
    pub const fn with_tabular_align(mut self, tabular_align: bool) -> Self {
        self.tabular_align = tabular_align;
        self
    }

    /// Cap the maximum number of fractional decimal places (`usize` or `Option<usize>`).
    #[inline]
    pub fn with_max_decimals(mut self, max_decimals: impl Into<Option<usize>>) -> Self {
        self.max_decimals = max_decimals.into();
        self
    }
}

/// A single major or minor tick along a [`FormattedAxis`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AxisTick {
    /// Exact coordinate in the canonical SI, decibel, or angular unit of the axis.
    pub value_si: f64,
    /// Coordinate scaled into the displayed axis unit (e.g. `100.0` for `100 ns`).
    pub display_value: f64,
    /// Formatted deterministic label for major ticks, or empty for minor ticks.
    pub label: String,
    /// `true` for major labelled ticks, `false` for minor ticks.
    pub is_major: bool,
}

/// A fully formatted axis specification ready for plotting, HUD readouts, and spine alignment.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FormattedAxis {
    /// Axis header title (e.g. `"Time (ns)"` for `SharedHeader` or `"Time"` for `InlineUnit`).
    pub axis_title: String,
    /// Active formatted unit label (e.g. `"ns"`, `"µA"`, `"dB"`, `"°"`, `"dBc/Hz"`).
    pub unit_label: String,
    /// Shared SI prefix chosen for linear axes, or `None` when unprefixed or multi-decade.
    #[cfg_attr(feature = "serde", serde(with = "serde_opt_si_prefix"))]
    pub prefix: Option<SiPrefix>,
    /// Coordinate scale family used to build this axis.
    pub scale_kind: AxisScaleKind,
    /// Maximum Unicode character count (`label.chars().count()`) across all major ticks.
    pub max_label_chars: usize,
    /// Ordered major and minor ticks along the axis.
    pub ticks: Vec<AxisTick>,
    cursor_decimals: usize,
    unit_style: AxisUnitStyle,
    tabular_align: bool,
    prefixable: bool,
}

impl FormattedAxis {
    /// Iterate over all major ticks in ascending order.
    pub fn major_ticks(&self) -> impl Iterator<Item = &AxisTick> {
        self.ticks.iter().filter(|tick| tick.is_major)
    }

    /// Iterate over all minor ticks in ascending order.
    pub fn minor_ticks(&self) -> impl Iterator<Item = &AxisTick> {
        self.ticks.iter().filter(|tick| !tick.is_major)
    }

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

/// Publication-grade axis scale formatter supporting linear SI, log10, decibel, and phase axes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AxisScaleFormatter {
    options: AxisFormatterOptions,
}

impl AxisScaleFormatter {
    /// Construct a formatter with the supplied [`AxisFormatterOptions`].
    #[inline]
    pub const fn new(options: AxisFormatterOptions) -> Self {
        Self { options }
    }

    /// Return the active [`AxisFormatterOptions`].
    #[inline]
    pub const fn options(&self) -> AxisFormatterOptions {
        self.options
    }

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

    fn validate_domain(
        &self,
        min: f64,
        max: f64,
        require_positive: bool,
    ) -> Result<(), AxisFormatError> {
        if self.options.target_major_ticks < 2 {
            return Err(AxisFormatError::InvalidTargetTicks);
        }

        if !min.is_finite() || !max.is_finite() {
            return Err(AxisFormatError::NonFiniteBounds);
        }

        if min >= max || (require_positive && min <= 0.0) {
            return Err(AxisFormatError::InvalidDomain);
        }

        Ok(())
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

/// Canonical strip-grouping key separating incompatible physical dimensions, nominal quantity
/// kinds, logarithmic decibel scales, noise spectral densities, phase angles, and digital buses.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum DimensionGroupKey {
    /// Linear SI physical quantity grouped by dimension and optional nominal quantity kind
    /// (e.g. distinguishing `Energy` in `J` from `Torque` in `N·m`).
    Si {
        /// Physical base-dimension exponents.
        #[cfg_attr(feature = "serde", serde(with = "serde_dimension"))]
        dimension: Dimension,
        /// Optional nominal quantity kind preserving semantic distinctions at equal dimension.
        #[cfg_attr(feature = "serde", serde(with = "serde_opt_quantity_kind"))]
        kind: Option<QuantityKind>,
    },
    /// Logarithmic decibel scale (`dB`, `dBm`, `dBc/Hz`, `dBV`, `dBµV`).
    Logarithmic(DbScaleKind),
    /// Spectral noise density canonicalized to its coherent ASCII density unit
    /// (e.g. `"V/rtHz"`, `"A/rtHz"`, `"V^2/Hz"`, `"A^2/Hz"`).
    NoiseDensity {
        /// Canonical ASCII noise density unit string.
        unit: String,
    },
    /// Angular phase strip (`Degrees` or `Radians`).
    Phase(PhaseUnit),
    /// Digital logic or multi-bit bus waveform strip.
    DigitalBus,
    /// Application-defined custom strip grouping key.
    Custom(String),
}

impl DimensionGroupKey {
    /// Build a strip key for any compile-time typed linear quantity `Q`.
    pub fn of_quantity<Q: PrefixedUnit>() -> Self {
        Self::Si {
            dimension: Dimension::from_exponents(Q::dimension_exponents()),
            kind: QuantityKind::of_linear::<Q>(),
        }
    }

    /// Classify a unit label string into a canonical [`DimensionGroupKey`].
    ///
    /// Recognizes decibel scales (`dB`, `dBm`, `dBc/Hz`, `dBV`, `dBuV`, `dBµV`), noise
    /// spectral densities (`V/rtHz`, `V/√Hz`, `nV/√Hz`, `pA/rtHz`, `V^2/Hz`, `A^2/Hz`),
    /// phase units (`deg`, `°`, `rad`), torque expressions (`N·m`, `N*m`), and arbitrary
    /// SI or UCUM unit expressions.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if `label` is empty or cannot be parsed as a known
    /// decibel, noise-density, phase, SI, or UCUM unit expression.
    pub fn from_unit_label(label: &str) -> Result<Self, ParseQuantityError> {
        let trimmed = label.trim();

        if trimmed.is_empty() {
            return Err(ParseQuantityError::new("expected a unit label"));
        }

        if let Some(db_kind) = parse_db_unit_label(trimmed) {
            return Ok(Self::Logarithmic(db_kind));
        }

        if let Some(noise_unit) = parse_noise_density_label(trimmed) {
            return Ok(Self::NoiseDensity {
                unit: noise_unit.to_owned(),
            });
        }

        if let Some(phase_unit) = parse_phase_unit_label(trimmed) {
            return Ok(Self::Phase(phase_unit));
        }

        if is_torque_unit_label(trimmed) {
            return Ok(Self::Si {
                dimension: Dimension::ENERGY,
                kind: Some(QuantityKind::Torque),
            });
        }

        if let Ok(unit) = RuntimeUnit::parse(trimmed) {
            let kind = unit.kind_id().and_then(QuantityKind::lookup);

            return Ok(Self::Si {
                dimension: unit.dimension(),
                kind,
            });
        }

        let ucum = crate::ucum::parse_ucum_unit(trimmed)?;

        Ok(Self::Si {
            dimension: ucum.dimension(),
            kind: ucum.kind(),
        })
    }

    /// Construct a logarithmic decibel strip key.
    #[inline]
    pub const fn logarithmic(kind: DbScaleKind) -> Self {
        Self::Logarithmic(kind)
    }

    /// Construct an angular phase strip key.
    #[inline]
    pub const fn phase(unit: PhaseUnit) -> Self {
        Self::Phase(unit)
    }

    /// Construct a digital bus strip key.
    #[inline]
    pub const fn digital_bus() -> Self {
        Self::DigitalBus
    }

    fn variant_rank(&self) -> u8 {
        match self {
            Self::Si { .. } => 0,
            Self::Logarithmic(_) => 1,
            Self::NoiseDensity { .. } => 2,
            Self::Phase(_) => 3,
            Self::DigitalBus => 4,
            Self::Custom(_) => 5,
        }
    }
}

impl Hash for DimensionGroupKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.variant_rank().hash(state);

        match self {
            Self::Si { dimension, kind } => {
                dimension.to_exponents().hash(state);
                kind.hash(state);
            }
            Self::Logarithmic(kind) => kind.hash(state),
            Self::NoiseDensity { unit } => unit.hash(state),
            Self::Phase(unit) => unit.hash(state),
            Self::DigitalBus => {}
            Self::Custom(label) => label.hash(state),
        }
    }
}

impl PartialOrd for DimensionGroupKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for DimensionGroupKey {
    fn cmp(&self, other: &Self) -> Ordering {
        self.variant_rank()
            .cmp(&other.variant_rank())
            .then_with(|| match (self, other) {
                (
                    Self::Si {
                        dimension: d_a,
                        kind: k_a,
                    },
                    Self::Si {
                        dimension: d_b,
                        kind: k_b,
                    },
                ) => d_a.to_exponents().cmp(&d_b.to_exponents()).then_with(|| {
                    k_a.map(QuantityKind::as_str)
                        .cmp(&k_b.map(QuantityKind::as_str))
                }),
                (Self::Logarithmic(a), Self::Logarithmic(b)) => a.cmp(b),
                (Self::NoiseDensity { unit: a }, Self::NoiseDensity { unit: b }) => a.cmp(b),
                (Self::Phase(a), Self::Phase(b)) => a.cmp(b),
                (Self::Custom(a), Self::Custom(b)) => a.cmp(b),
                _ => Ordering::Equal,
            })
    }
}

/// A single stacked plot strip containing all items that share a compatible [`DimensionGroupKey`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StripGroup<T> {
    /// Shared dimensional or scale key for every item in this strip.
    pub key: DimensionGroupKey,
    /// Items assigned to this strip in deterministic first-seen order.
    pub items: Vec<T>,
}

/// Partition `(key, item)` pairs into [`StripGroup`] strips sharing a [`DimensionGroupKey`],
/// preserving deterministic first-seen order of both strips and items within each strip.
pub fn group_into_strips<T>(
    items: impl IntoIterator<Item = (DimensionGroupKey, T)>,
) -> Vec<StripGroup<T>> {
    let mut index_by_key: BTreeMap<DimensionGroupKey, usize> = BTreeMap::new();
    let mut groups: Vec<StripGroup<T>> = Vec::new();

    for (key, item) in items {
        if let Some(&idx) = index_by_key.get(&key) {
            groups[idx].items.push(item);
        } else {
            let idx = groups.len();
            index_by_key.insert(key.clone(), idx);
            groups.push(StripGroup {
                key,
                items: vec![item],
            });
        }
    }

    groups
}

/// Compute the uniform left-spine character width required to align all stacked plot axes.
pub fn aligned_spine_chars(axes: &[FormattedAxis]) -> usize {
    axes.iter()
        .map(|axis| axis.max_label_chars)
        .max()
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Internal step selection, exact decimal scaling, and label formatting helpers
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct DecimalStep {
    mantissa: u8,
    exp: i32,
    subdivisions: u8,
}

impl DecimalStep {
    fn value(self) -> f64 {
        decimal_scaled(i128::from(self.mantissa), self.exp)
    }

    fn decimals(self) -> usize {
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

fn decimal_scaled(coeff: i128, exp: i32) -> f64 {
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

fn scale_to_exp(si_value: f64, exp: i8) -> f64 {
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

fn select_engineering_prefix(ref_mag: f64) -> (Option<SiPrefix>, i8) {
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

fn prefix_for_exp(exp: i8) -> Option<SiPrefix> {
    ENGINEERING_SI_PREFIXES
        .iter()
        .find(|&&(e, _)| e == exp)
        .and_then(|&(_, p)| p)
}

fn format_styled_unit(base_unit: &str, style: AxisUnitStyle) -> String {
    if base_unit.is_empty() {
        return String::new();
    }

    match style {
        AxisUnitStyle::Unicode => format_unit_unicode(base_unit),
        AxisUnitStyle::Ascii => normalize_ascii_unit_symbol(base_unit),
    }
}

fn combine_prefix_and_styled_unit(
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

fn build_axis_title(axis_name: &str, unit_label: &str, placement: TickPlacementMode) -> String {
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

fn append_unit_label(number: &str, unit: &str) -> String {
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

fn compute_cursor_decimals(tick_decimals: usize, max_decimals: Option<usize>) -> usize {
    let auto = tick_decimals.saturating_add(2).clamp(2, 6);

    match max_decimals {
        Some(cap) => auto.min(cap),
        None => auto,
    }
}

fn max_major_label_chars(ticks: &[AxisTick]) -> usize {
    ticks
        .iter()
        .filter(|tick| tick.is_major)
        .map(|tick| tick.label.chars().count())
        .max()
        .unwrap_or(0)
}

fn tick_index_bounds(min: f64, max: f64, step: f64) -> Option<(i64, i64, usize)> {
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

fn mantissa_simplicity(mantissa: u8) -> u8 {
    match mantissa {
        1 => 0,
        5 => 1,
        2 => 2,
        4 => 3,
        _ => 4,
    }
}

fn select_nice_step(min: f64, max: f64, target_major_ticks: usize) -> DecimalStep {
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
fn build_linear_ticks(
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

// ---------------------------------------------------------------------------
// DimensionGroupKey classification helpers
// ---------------------------------------------------------------------------

fn parse_db_unit_label(label: &str) -> Option<DbScaleKind> {
    match label {
        "dB" | "db" | "dB20" => Some(DbScaleKind::Db20),
        "dB10" => Some(DbScaleKind::Db10),
        "dBm" | "dbm" => Some(DbScaleKind::Dbm),
        "dBc/Hz" | "dbc/Hz" | "dBc/hz" => Some(DbScaleKind::DbcPerHz),
        "dBV" | "dbV" => Some(DbScaleKind::Dbv),
        "dBuV" | "dBµV" | "dBμV" | "dbuV" => Some(DbScaleKind::Dbuv),
        _ => None,
    }
}

fn parse_phase_unit_label(label: &str) -> Option<PhaseUnit> {
    match label {
        "°" | "deg" | "degree" | "degrees" => Some(PhaseUnit::Degrees),
        "rad" | "radian" | "radians" => Some(PhaseUnit::Radians),
        _ => None,
    }
}

fn strip_optional_si_prefix(token: &str, target_base: &str) -> bool {
    if token == target_base {
        return true;
    }

    let Some(prefix_str) = token.strip_suffix(target_base) else {
        return false;
    };

    SiPrefix::from_symbol(prefix_str).is_some()
}

fn parse_noise_density_label(label: &str) -> Option<&'static str> {
    let (raw_num, raw_den) = label.split_once('/')?;
    let num = raw_num.trim();
    let den = raw_den.trim();

    if matches!(
        den,
        "rtHz" | "√Hz" | "sqrt(Hz)" | "sqrtHz" | "Hz^0.5" | "Hz^(1/2)" | "Hz^(0.5)"
    ) {
        if strip_optional_si_prefix(num, "V") {
            return Some("V/rtHz");
        }

        if strip_optional_si_prefix(num, "A") {
            return Some("A/rtHz");
        }
    }

    if den == "Hz" {
        let ascii_num = normalize_ascii_unit_symbol(num);
        let squared_base = ascii_num
            .strip_suffix("^2")
            .or_else(|| ascii_num.strip_suffix('2'))
            .map(|s| s.trim().trim_start_matches('(').trim_end_matches(')'));

        if let Some(base) = squared_base {
            if strip_optional_si_prefix(base, "V") {
                return Some("V^2/Hz");
            }

            if strip_optional_si_prefix(base, "A") {
                return Some("A^2/Hz");
            }
        }
    }

    None
}

fn is_torque_unit_label(label: &str) -> bool {
    if matches!(label, "newton_meter" | "newton_metre" | "N_m") {
        return true;
    }

    if label.contains('/') || label.contains('^') {
        return false;
    }

    let mut parts = label.split(['*', '·', '⋅', '.']);
    let Some(lhs) = parts.next().map(str::trim) else {
        return false;
    };
    let Some(rhs) = parts.next().map(str::trim) else {
        return false;
    };

    if parts.next().is_some() {
        return false;
    }

    strip_optional_si_prefix(lhs, "N") && strip_optional_si_prefix(rhs, "m")
}

// ---------------------------------------------------------------------------
// Optional serde field adapters for types lacking upstream serde impls
// ---------------------------------------------------------------------------

#[cfg(feature = "serde")]
mod serde_dimension {
    use crate::dimension::Dimension;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(dim: &Dimension, serializer: S) -> Result<S::Ok, S::Error> {
        dim.to_exponents().serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Dimension, D::Error> {
        let exponents = <[i16; 8]>::deserialize(deserializer)?;
        Ok(Dimension::from_exponents(exponents))
    }
}

#[cfg(feature = "serde")]
mod serde_opt_quantity_kind {
    use crate::QuantityKind;
    use alloc::string::String;
    use serde::{Deserialize, Deserializer, Serializer, de::Error as _};

    pub fn serialize<S: Serializer>(
        kind: &Option<QuantityKind>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        match kind {
            Some(k) => serializer.serialize_some(k.as_str()),
            None => serializer.serialize_none(),
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<QuantityKind>, D::Error> {
        let name = Option::<String>::deserialize(deserializer)?;

        match name {
            Some(s) => QuantityKind::from_name(&s)
                .map(Some)
                .ok_or_else(|| D::Error::custom("unknown QuantityKind name")),
            None => Ok(None),
        }
    }
}

#[cfg(feature = "serde")]
mod serde_opt_si_prefix {
    use crate::SiPrefix;
    use alloc::string::String;
    use serde::{Deserialize, Deserializer, Serializer, de::Error as _};

    pub fn serialize<S: Serializer>(
        prefix: &Option<SiPrefix>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        match prefix {
            Some(p) => serializer.serialize_some(p.symbol()),
            None => serializer.serialize_none(),
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<SiPrefix>, D::Error> {
        let sym = Option::<String>::deserialize(deserializer)?;

        match sym {
            Some(s) => SiPrefix::from_symbol(&s)
                .map(Some)
                .ok_or_else(|| D::Error::custom("unknown SiPrefix symbol")),
            None => Ok(None),
        }
    }
}
