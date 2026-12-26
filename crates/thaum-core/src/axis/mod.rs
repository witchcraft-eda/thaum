//! Dimensional plot axis tick generation, engineering unit formatting, and strip grouping.
//!
//! Provides deterministic, `#![no_std]` + `alloc` axis formatting across linear SI,
//! base-10 logarithmic, decibel, and angular phase scales alongside dimension-aware
//! waveform strip grouping and spine-width alignment.

#![cfg(feature = "alloc")]

mod grouping;
mod linear;
mod scales;
mod types;

pub use grouping::{DimensionGroupKey, StripGroup, aligned_spine_chars, group_into_strips};
pub use scales::{split_wrapped_phase_segments, unwrap_phase_deg, unwrap_phase_rad};
pub use types::{
    AxisFormatError, AxisFormatterOptions, AxisScaleFormatter, AxisScaleKind, AxisTick,
    AxisUnitStyle, DbScaleKind, FormattedAxis, PhaseAxisMode, PhaseUnit, TickPlacementMode,
};
