//! Core error, option, scale, tick, and formatter types for dimensional plot axes.

use alloc::string::String;
use alloc::vec::Vec;

use crate::{ParseQuantityError, SiPrefix};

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
    pub(super) cursor_decimals: usize,
    pub(super) unit_style: AxisUnitStyle,
    pub(super) tabular_align: bool,
    pub(super) prefixable: bool,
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
}

/// Publication-grade axis scale formatter supporting linear SI, log10, decibel, and phase axes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AxisScaleFormatter {
    pub(super) options: AxisFormatterOptions,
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

    pub(super) fn validate_domain(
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

// ---------------------------------------------------------------------------
// Optional serde field adapter for Option<SiPrefix>
// ---------------------------------------------------------------------------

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
