//! Typed 2D eye-diagram density histograms and physical eye-opening metrics for NRZ and PAM-4.
//!
//! [`EyeGrid`] folds a time-domain [`Trace`] modulo a symbol unit interval (`UI`) into a
//! row-major 2D density grid and extracts typed physical [`EyeGrid::eye_height`],
//! [`EyeGrid::eye_width`], and [`EyeGrid::eye_center`] measurements. [`Pam4EyeGrid`] extends
//! this analysis to 4-level PAM-4 signaling with three independently measured stacked sub-eyes,
//! decision slicer thresholds, and IEEE 802.3 Ratio of Level Mismatch (RLM).

use alloc::vec;
use alloc::vec::Vec;

use broomstick_core::{Arithmetic, Float, Magnitude};
use thaum::{Coordinate, SampleValue};

use crate::{Trace, TraceError};

/// Configuration for building an [`EyeGrid`] from a [`Trace`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EyeGridOptions<X, Y> {
    /// Duration of one symbol / unit interval (UI). Must be strictly positive and finite.
    pub unit_interval: X,
    /// Phase offset subtracted from each axis coordinate before folding. Must be finite.
    pub offset: X,
    /// Number of unit intervals spanned across the horizontal axis (default `2.0`).
    /// Must be strictly positive and finite.
    pub span_uis: f64,
    /// Number of horizontal time bins (must be `>= 4`).
    pub time_bins: usize,
    /// Number of vertical value bins (must be `>= 4`).
    pub value_bins: usize,
    /// Optional explicit `(y_min, y_max)` vertical window. When `None`, bounds are inferred
    /// from the trace's `[min, max]` with 5% padding on each side.
    pub value_bounds: Option<(Y, Y)>,
    /// Minimum linear interpolation subsamples emitted per trace segment (default `4`,
    /// must be `>= 1`). Fast edges are automatically oversampled further so trajectories
    /// paint continuously across vertical and horizontal bins without gaps.
    pub subsamples_per_segment: usize,
}

impl<X: Coordinate, Y> EyeGridOptions<X, Y> {
    /// Create eye-diagram options with default `offset = 0`, `span_uis = 2.0`,
    /// auto-scaled `value_bounds = None`, and `subsamples_per_segment = 4`.
    pub fn new(unit_interval: X, time_bins: usize, value_bins: usize) -> Self {
        Self {
            unit_interval,
            offset: X::from_si(X::Scalar::from_f64(0.0)),
            span_uis: 2.0,
            time_bins,
            value_bins,
            value_bounds: None,
            subsamples_per_segment: 4,
        }
    }
}

/// Typed 2D eye-diagram density histogram (`time_bins × value_bins`, row-major).
#[derive(Clone, Debug, PartialEq)]
pub struct EyeGrid<X, Y> {
    time_bins: usize,
    value_bins: usize,
    unit_interval: X,
    span_uis: f64,
    value_bounds: (Y, Y),
    total_hits: u64,
    counts: Vec<u64>,
    eye_opening: Option<EyeOpening>,
}

/// Detected eye-opening geometry in bin coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EyeOpening {
    /// Horizontal opening span in bins.
    pub width_bins: usize,
    /// Horizontal center of the opening in continuous bin coordinates `[0, time_bins)`.
    pub center_t_bins: f64,
    /// Vertical opening span in bins across the central eye aperture.
    pub height_bins: usize,
    /// Vertical center of the opening in continuous bin coordinates `[0, value_bins)`.
    pub center_v_bins: f64,
}

/// Maximum accumulated subsamples between exact `rem_euclid` phase resynchronizations
/// so monotonic phase stepping bounds floating-point drift to ~`1e-13` bins even over
/// multi-million-sample waveforms.
const PHASE_RESYNC_STEPS: usize = 256;

#[inline(always)]
fn ceil_clamped_usize(v: f64, max_val: usize) -> usize {
    if v >= (max_val as f64) {
        max_val
    } else if v <= 0.0 {
        0
    } else {
        let floor_v = v as usize;
        floor_v + usize::from(v > (floor_v as f64))
    }
}

#[inline(always)]
fn fold_phase(x_rel: f64, ui: f64) -> f64 {
    let raw = Float::rem_euclid(x_rel, ui);

    if raw >= ui { 0.0 } else { raw }
}

impl<X: SampleValue, Y: SampleValue> EyeGrid<X, Y> {
    /// Fold a [`Trace`] into a 2D eye-diagram density grid using `options`.
    ///
    /// # Errors
    ///
    /// Returns [`TraceError::NonFinite`] if `unit_interval`, `offset`, `span_uis`, or explicit
    /// `value_bounds` are non-finite; [`TraceError::Outside`] if `unit_interval <= 0`,
    /// `span_uis <= 0`, or `y_min >= y_max`; or [`TraceError::Shape`] if `time_bins < 4`,
    /// `value_bins < 4`, `subsamples_per_segment == 0`, or `time_bins * value_bins` overflows.
    pub fn from_trace<A, B>(
        trace: &Trace<X, Y, A, B>,
        options: EyeGridOptions<X, Y>,
    ) -> Result<Self, TraceError>
    where
        A: AsRef<[X]>,
        B: AsRef<[Y]>,
    {
        Ok(Self::from_trace_with_min_max(trace, options)?.0)
    }

    fn from_trace_with_min_max<A, B>(
        trace: &Trace<X, Y, A, B>,
        options: EyeGridOptions<X, Y>,
    ) -> Result<(Self, Option<(Y, Y)>), TraceError>
    where
        A: AsRef<[X]>,
        B: AsRef<[Y]>,
    {
        let ui = options.unit_interval.sample_value();
        let offset = options.offset.sample_value();

        if !ui.is_finite() || !offset.is_finite() || !options.span_uis.is_finite() {
            return Err(TraceError::NonFinite);
        }

        if ui <= 0.0 || options.span_uis <= 0.0 {
            return Err(TraceError::Outside);
        }

        if options.time_bins < 4 || options.value_bins < 4 || options.subsamples_per_segment == 0 {
            return Err(TraceError::Shape);
        }

        let total_cells = options
            .time_bins
            .checked_mul(options.value_bins)
            .ok_or(TraceError::Shape)?;

        let span_x = ui * options.span_uis;

        if !span_x.is_finite() || span_x <= 0.0 {
            return Err(TraceError::NonFinite);
        }

        let mut cached_min_max = None;

        let (value_bounds, y_lo, y_hi) = match options.value_bounds {
            Some((lo, hi)) => {
                let lo_v = lo.sample_value();
                let hi_v = hi.sample_value();

                if !lo_v.is_finite() || !hi_v.is_finite() {
                    return Err(TraceError::NonFinite);
                }

                if lo_v >= hi_v {
                    return Err(TraceError::Outside);
                }

                ((lo, hi), lo_v, hi_v)
            }
            None => {
                let (min_y, max_y) = trace.min_max();
                cached_min_max = Some((min_y, max_y));

                let raw_lo = min_y.sample_value();
                let raw_hi = max_y.sample_value();
                let range = raw_hi - raw_lo;

                if !range.is_finite() {
                    return Err(TraceError::NonFinite);
                }

                let pad = if range > 0.0 {
                    0.05 * range
                } else {
                    Magnitude::abs(raw_lo).max(1.0) * 0.05
                };

                let lo_v = raw_lo - pad;
                let hi_v = raw_hi + pad;

                let lo = Y::try_from_sample(lo_v).unwrap_or(min_y);
                let hi = Y::try_from_sample(hi_v).unwrap_or(max_y);
                let resolved_lo = lo.sample_value();
                let resolved_hi = hi.sample_value();

                if !resolved_lo.is_finite() || !resolved_hi.is_finite() {
                    return Err(TraceError::NonFinite);
                }

                if resolved_lo >= resolved_hi {
                    return Err(TraceError::Outside);
                }

                ((lo, hi), resolved_lo, resolved_hi)
            }
        };

        let y_span = y_hi - y_lo;

        if !y_span.is_finite() || y_span <= 0.0 {
            return Err(TraceError::NonFinite);
        }

        let mut counts = vec![0u64; total_cells];
        let mut total_hits = 0u64;

        let xs = trace.axis();
        let ys = trace.values();
        let n = xs.len();
        let time_bins = options.time_bins;
        let value_bins = options.value_bins;
        let time_bins_f = time_bins as f64;
        let value_bins_f = value_bins as f64;
        let max_t_bin = time_bins - 1;
        let max_v_bin = value_bins - 1;
        let max_dx_steps = time_bins.saturating_mul(2);
        let max_dy_steps = value_bins.saturating_mul(2);

        let inv_ui = 1.0 / ui;
        let inv_span_x_tb = time_bins_f / span_x;
        let inv_y_span_vb = value_bins_f / y_span;

        let fast_reciprocals = inv_ui.is_finite()
            && inv_ui > 0.0
            && inv_span_x_tb.is_finite()
            && inv_span_x_tb > 0.0
            && inv_y_span_vb.is_finite()
            && inv_y_span_vb > 0.0;

        let exact_integer_uis = if options.span_uis >= 1.0
            && options.span_uis <= time_bins_f
            && Float::floor(options.span_uis) == options.span_uis
        {
            let m = options.span_uis as usize;

            if m >= 1 && time_bins.is_multiple_of(m) {
                Some(m)
            } else {
                None
            }
        } else {
            None
        };

        if fast_reciprocals && let Some(span_uis_int) = exact_integer_uis {
            let cols_per_ui = time_bins / span_uis_int;
            let cols_per_ui_f = cols_per_ui as f64;
            let max_tile_t_bin = cols_per_ui - 1;
            let tile_len = cols_per_ui * value_bins;
            let inv_ui_cols = cols_per_ui_f / ui;

            let tile = &mut counts[..tile_len];
            let mut single_ui_hits = 0u64;
            let mut t_pos = 0.0_f64;
            let mut phase_synced = false;
            let mut steps_since_resync = 0usize;

            for i in 0..(n - 1) {
                let x0 = xs[i].sample_value();
                let x1 = xs[i + 1].sample_value();
                let y0 = ys[i].sample_value();
                let y1 = ys[i + 1].sample_value();

                if (y0 < y_lo && y1 < y_lo) || (y0 > y_hi && y1 > y_hi) {
                    phase_synced = false;
                    continue;
                }

                let dx = x1 - x0;
                let dy = y1 - y0;

                let dx_bins = ceil_clamped_usize(dx * inv_span_x_tb, max_dx_steps);
                let dy_bins = ceil_clamped_usize(Magnitude::abs(dy) * inv_y_span_vb, max_dy_steps);
                let steps = options.subsamples_per_segment.max(dx_bins).max(dy_bins);
                let inv_steps = 1.0 / (steps as f64);
                let dx_step = dx * inv_steps;
                let dt_step = dx_step * inv_ui_cols;

                if dx_step < ui && dt_step < cols_per_ui_f {
                    if !phase_synced || steps_since_resync >= PHASE_RESYNC_STEPS || dx >= ui {
                        let base = fold_phase(x0 - offset, ui);
                        let synced = base * inv_ui_cols;
                        t_pos = if synced >= cols_per_ui_f { 0.0 } else { synced };
                        phase_synced = true;
                        steps_since_resync = 0;
                    }

                    steps_since_resync += steps;

                    if y0 >= y_lo && y0 <= y_hi && y1 >= y_lo && y1 <= y_hi {
                        let mut v_pos = (y0 - y_lo) * inv_y_span_vb;
                        let dv_step = (dy * inv_y_span_vb) * inv_steps;

                        for _ in 0..steps {
                            let t_bin = (t_pos as usize).min(max_tile_t_bin);
                            let v_bin = (v_pos as usize).min(max_v_bin);

                            tile[t_bin * value_bins + v_bin] += 1;

                            t_pos += dt_step;

                            if t_pos >= cols_per_ui_f {
                                t_pos -= cols_per_ui_f;
                            }

                            v_pos += dv_step;
                        }

                        single_ui_hits += steps as u64;
                    } else {
                        let mut y = y0;
                        let dy_step = dy * inv_steps;

                        for _ in 0..steps {
                            if y >= y_lo && y <= y_hi {
                                let t_bin = (t_pos as usize).min(max_tile_t_bin);
                                let v_bin = (((y - y_lo) * inv_y_span_vb) as usize).min(max_v_bin);

                                tile[t_bin * value_bins + v_bin] += 1;
                                single_ui_hits += 1;
                            }

                            t_pos += dt_step;

                            if t_pos >= cols_per_ui_f {
                                t_pos -= cols_per_ui_f;
                            }

                            y += dy_step;
                        }
                    }
                } else {
                    phase_synced = false;

                    for k in 0..steps {
                        let alpha = (k as f64) * inv_steps;
                        let y = Arithmetic::mul_add(alpha, dy, y0);

                        if y < y_lo || y > y_hi {
                            continue;
                        }

                        let x = Arithmetic::mul_add(alpha, dx, x0);
                        let base = fold_phase(x - offset, ui);
                        let t_bin = ((base * inv_ui_cols) as usize).min(max_tile_t_bin);
                        let v_bin = (((y - y_lo) * inv_y_span_vb) as usize).min(max_v_bin);

                        tile[t_bin * value_bins + v_bin] += 1;
                        single_ui_hits += 1;
                    }
                }
            }

            let x_last = xs[n - 1].sample_value();
            let y_last = ys[n - 1].sample_value();

            if y_last >= y_lo && y_last <= y_hi {
                let base = fold_phase(x_last - offset, ui);
                let t_bin = ((base * inv_ui_cols) as usize).min(max_tile_t_bin);
                let v_bin = (((y_last - y_lo) * inv_y_span_vb) as usize).min(max_v_bin);

                tile[t_bin * value_bins + v_bin] += 1;
                single_ui_hits += 1;
            }

            for copy_idx in 1..span_uis_int {
                counts.copy_within(0..tile_len, copy_idx * tile_len);
            }

            total_hits = single_ui_hits.saturating_mul(span_uis_int as u64);
        } else if fast_reciprocals {
            let ui_bins = time_bins_f / options.span_uis;
            let mut t_pos = 0.0_f64;
            let mut phase_synced = false;
            let mut steps_since_resync = 0usize;

            for i in 0..(n - 1) {
                let x0 = xs[i].sample_value();
                let x1 = xs[i + 1].sample_value();
                let y0 = ys[i].sample_value();
                let y1 = ys[i + 1].sample_value();

                if (y0 < y_lo && y1 < y_lo) || (y0 > y_hi && y1 > y_hi) {
                    phase_synced = false;
                    continue;
                }

                let dx = x1 - x0;
                let dy = y1 - y0;

                let dx_bins = ceil_clamped_usize(dx * inv_span_x_tb, max_dx_steps);
                let dy_bins = ceil_clamped_usize(Magnitude::abs(dy) * inv_y_span_vb, max_dy_steps);
                let steps = options.subsamples_per_segment.max(dx_bins).max(dy_bins);
                let inv_steps = 1.0 / (steps as f64);
                let dx_step = dx * inv_steps;
                let dt_step = dx_step * inv_span_x_tb;

                if dx_step < ui && dt_step < ui_bins {
                    if !phase_synced || steps_since_resync >= PHASE_RESYNC_STEPS || dx >= ui {
                        let base = fold_phase(x0 - offset, ui);
                        let synced = base * inv_span_x_tb;
                        t_pos = if synced >= ui_bins { 0.0 } else { synced };
                        phase_synced = true;
                        steps_since_resync = 0;
                    }

                    steps_since_resync += steps;

                    if y0 >= y_lo && y0 <= y_hi && y1 >= y_lo && y1 <= y_hi {
                        let mut v_pos = (y0 - y_lo) * inv_y_span_vb;
                        let dv_step = (dy * inv_y_span_vb) * inv_steps;

                        for _ in 0..steps {
                            let v_bin = (v_pos as usize).min(max_v_bin);
                            let mut t_copy = t_pos;

                            while t_copy < time_bins_f {
                                let t_bin = (t_copy as usize).min(max_t_bin);

                                counts[t_bin * value_bins + v_bin] += 1;
                                total_hits += 1;
                                t_copy += ui_bins;
                            }

                            t_pos += dt_step;

                            if t_pos >= ui_bins {
                                t_pos -= ui_bins;
                            }

                            v_pos += dv_step;
                        }
                    } else {
                        let mut y = y0;
                        let dy_step = dy * inv_steps;

                        for _ in 0..steps {
                            if y >= y_lo && y <= y_hi {
                                let v_bin = (((y - y_lo) * inv_y_span_vb) as usize).min(max_v_bin);
                                let mut t_copy = t_pos;

                                while t_copy < time_bins_f {
                                    let t_bin = (t_copy as usize).min(max_t_bin);

                                    counts[t_bin * value_bins + v_bin] += 1;
                                    total_hits += 1;
                                    t_copy += ui_bins;
                                }
                            }

                            t_pos += dt_step;

                            if t_pos >= ui_bins {
                                t_pos -= ui_bins;
                            }

                            y += dy_step;
                        }
                    }
                } else {
                    phase_synced = false;

                    for k in 0..steps {
                        let alpha = (k as f64) * inv_steps;
                        let y = Arithmetic::mul_add(alpha, dy, y0);

                        if y < y_lo || y > y_hi {
                            continue;
                        }

                        let x = Arithmetic::mul_add(alpha, dx, x0);
                        let base = fold_phase(x - offset, ui);
                        let v_bin = (((y - y_lo) * inv_y_span_vb) as usize).min(max_v_bin);
                        let mut ui_copy = 0usize;

                        loop {
                            let folded = Arithmetic::mul_add(ui_copy as f64, ui, base);

                            if folded >= span_x {
                                break;
                            }

                            let t_bin = ((folded * inv_span_x_tb) as usize).min(max_t_bin);

                            counts[t_bin * value_bins + v_bin] += 1;
                            total_hits += 1;
                            ui_copy += 1;
                        }
                    }
                }
            }

            let x_last = xs[n - 1].sample_value();
            let y_last = ys[n - 1].sample_value();

            if y_last >= y_lo && y_last <= y_hi {
                let base = fold_phase(x_last - offset, ui);
                let v_bin = (((y_last - y_lo) * inv_y_span_vb) as usize).min(max_v_bin);
                let mut ui_copy = 0usize;

                loop {
                    let folded = Arithmetic::mul_add(ui_copy as f64, ui, base);

                    if folded >= span_x {
                        break;
                    }

                    let t_bin = ((folded * inv_span_x_tb) as usize).min(max_t_bin);

                    counts[t_bin * value_bins + v_bin] += 1;
                    total_hits += 1;
                    ui_copy += 1;
                }
            }
        } else {
            for i in 0..(n - 1) {
                let x0 = xs[i].sample_value();
                let x1 = xs[i + 1].sample_value();
                let y0 = ys[i].sample_value();
                let y1 = ys[i + 1].sample_value();

                let dx_bins = Float::ceil(((x1 - x0) / span_x) * time_bins_f) as usize;
                let dy_bins =
                    Float::ceil((Magnitude::abs(y1 - y0) / y_span) * value_bins_f) as usize;
                let steps = options
                    .subsamples_per_segment
                    .max(dx_bins.min(max_dx_steps))
                    .max(dy_bins.min(max_dy_steps));
                let steps_f = steps as f64;
                let end_k = if i + 2 == n { steps + 1 } else { steps };

                for k in 0..end_k {
                    let alpha = (k as f64) / steps_f;
                    let x = Arithmetic::mul_add(alpha, x1 - x0, x0);
                    let y = Arithmetic::mul_add(alpha, y1 - y0, y0);

                    if y < y_lo || y > y_hi {
                        continue;
                    }

                    let v_norm = (y - y_lo) / y_span;
                    let v_bin = (Float::floor(v_norm * value_bins_f) as usize).min(max_v_bin);

                    let base = fold_phase(x - offset, ui);
                    let mut ui_copy = 0usize;

                    loop {
                        let folded = Arithmetic::mul_add(ui_copy as f64, ui, base);

                        if folded >= span_x {
                            break;
                        }

                        let t_norm = folded / span_x;
                        let t_bin = (Float::floor(t_norm * time_bins_f) as usize).min(max_t_bin);

                        counts[t_bin * value_bins + v_bin] += 1;
                        total_hits += 1;
                        ui_copy += 1;
                    }
                }
            }
        }

        let mut grid = Self {
            time_bins,
            value_bins,
            unit_interval: options.unit_interval,
            span_uis: options.span_uis,
            value_bounds,
            total_hits,
            counts,
            eye_opening: None,
        };

        grid.eye_opening = grid.detect_eye_opening();

        Ok((grid, cached_min_max))
    }

    /// Cached detected eye-opening geometry in bin coordinates, or `None` if the eye is closed.
    #[inline]
    pub fn eye_opening(&self) -> Option<EyeOpening> {
        self.eye_opening
    }

    /// Number of horizontal time bins.
    #[inline]
    pub fn time_bins(&self) -> usize {
        self.time_bins
    }

    /// Number of vertical value bins.
    #[inline]
    pub fn value_bins(&self) -> usize {
        self.value_bins
    }

    /// Configured symbol unit interval (UI).
    #[inline]
    pub fn unit_interval(&self) -> X {
        self.unit_interval
    }

    /// Number of unit intervals spanned by the horizontal axis.
    #[inline]
    pub fn span_uis(&self) -> f64 {
        self.span_uis
    }

    /// Inclusive `(y_min, y_max)` vertical window bounds of the grid.
    #[inline]
    pub fn value_bounds(&self) -> (Y, Y) {
        self.value_bounds
    }

    /// Total number of histogram bin hits accumulated across all cells.
    #[inline]
    pub fn total_hits(&self) -> u64 {
        self.total_hits
    }

    /// Borrow the row-major hit counts (`time_bins * value_bins`, indexed as
    /// `t_bin * value_bins + v_bin`).
    #[inline]
    pub fn counts(&self) -> &[u64] {
        &self.counts
    }

    /// Return the hit count at `(t_bin, v_bin)`, or `None` if either index is out of bounds.
    #[inline]
    pub fn count_at(&self, t_bin: usize, v_bin: usize) -> Option<u64> {
        if t_bin < self.time_bins && v_bin < self.value_bins {
            Some(self.counts[t_bin * self.value_bins + v_bin])
        } else {
            None
        }
    }

    /// Maximum hit count across all cells (`0` if the grid has no hits).
    pub fn max_count(&self) -> u64 {
        self.counts.iter().copied().max().unwrap_or(0)
    }

    /// Axis coordinate at the center of horizontal bin `t_bin`.
    pub fn bin_center_x(&self, t_bin: usize) -> Option<X> {
        if t_bin >= self.time_bins {
            return None;
        }

        let span_x = self.unit_interval.sample_value() * self.span_uis;
        let raw = (((t_bin as f64) + 0.5) / (self.time_bins as f64)) * span_x;

        X::try_from_sample(raw)
    }

    /// Value coordinate at the center of vertical bin `v_bin`.
    pub fn bin_center_y(&self, v_bin: usize) -> Option<Y> {
        if v_bin >= self.value_bins {
            return None;
        }

        let y_lo = self.value_bounds.0.sample_value();
        let y_hi = self.value_bounds.1.sample_value();
        let frac = ((v_bin as f64) + 0.5) / (self.value_bins as f64);
        let raw = Arithmetic::mul_add(frac, y_hi - y_lo, y_lo);

        Y::try_from_sample(raw)
    }

    /// Find the largest contiguous zero-hit vertical gap `(v_lo, v_hi)` strictly enclosed
    /// between active lower and upper hits in column `t_bin`.
    fn enclosed_vertical_gap(&self, t_bin: usize) -> Option<(usize, usize)> {
        let col = &self.counts[(t_bin * self.value_bins)..((t_bin + 1) * self.value_bins)];

        let first_hit = col.iter().position(|&c| c > 0)?;
        let last_hit = col.iter().rposition(|&c| c > 0)?;

        if last_hit <= first_hit + 1 {
            return None;
        }

        let mut best: Option<(usize, usize)> = None;
        let mut v = first_hit + 1;

        while v < last_hit {
            if col[v] != 0 {
                v += 1;
                continue;
            }

            let start = v;

            while v < last_hit && col[v] == 0 {
                v += 1;
            }

            let end = v;
            let len = end - start;

            if best.is_none_or(|(b_start, b_end)| len > (b_end - b_start)) {
                best = Some((start, end));
            }
        }

        best
    }

    /// Find the longest contiguous zero-hit horizontal gap along row `v_bin`.
    ///
    /// Prefers interior zero runs bounded on both sides by hits; if no interior run exists
    /// (for example a 1-UI grid whose eye wraps around `t = 0`), checks the circular run
    /// crossing the horizontal boundary when at least one hit is present on `v_bin`.
    fn horizontal_gap_at(&self, v_bin: usize) -> Option<(usize, f64)> {
        let mut best_interior: Option<(usize, usize)> = None;
        let mut has_any_hit = false;

        let mut t = 0usize;

        while t < self.time_bins {
            if self.counts[t * self.value_bins + v_bin] > 0 {
                has_any_hit = true;
                t += 1;
                continue;
            }

            let start = t;

            while t < self.time_bins && self.counts[t * self.value_bins + v_bin] == 0 {
                t += 1;
            }

            let end = t;

            // Strictly interior gap: bounded on both left and right by hits.
            if start > 0 && end < self.time_bins {
                let len = end - start;
                let mid = f64::midpoint(start as f64, end as f64);
                let grid_mid = (self.time_bins as f64) * 0.5;

                let better = match best_interior {
                    None => true,
                    Some((b_start, b_end)) => {
                        let b_len = b_end - b_start;
                        let b_mid = f64::midpoint(b_start as f64, b_end as f64);

                        len > b_len
                            || (len == b_len
                                && Magnitude::abs(mid - grid_mid)
                                    < Magnitude::abs(b_mid - grid_mid))
                    }
                };

                if better {
                    best_interior = Some((start, end));
                }
            }
        }

        if let Some((start, end)) = best_interior {
            let width = end - start;
            let center = f64::midpoint(start as f64, end as f64);

            return Some((width, center));
        }

        if !has_any_hit {
            return None;
        }

        // Check periodic boundary wrap (useful for 1-UI eyes straddling `t = 0`).
        let mut leading_zeros = 0usize;

        while leading_zeros < self.time_bins
            && self.counts[leading_zeros * self.value_bins + v_bin] == 0
        {
            leading_zeros += 1;
        }

        let mut trailing_zeros = 0usize;

        while trailing_zeros < self.time_bins
            && self.counts[(self.time_bins - 1 - trailing_zeros) * self.value_bins + v_bin] == 0
        {
            trailing_zeros += 1;
        }

        let wrapped_width = leading_zeros + trailing_zeros;

        if wrapped_width == 0 || wrapped_width >= self.time_bins {
            return None;
        }

        let start = (self.time_bins - trailing_zeros) as f64;
        let center = Float::rem_euclid(start + 0.5 * (wrapped_width as f64), self.time_bins as f64);

        Some((wrapped_width, center))
    }

    fn detect_eye_opening(&self) -> Option<EyeOpening> {
        if self.total_hits == 0 {
            return None;
        }

        // Step 1: find the column(s) with the widest enclosed vertical opening.
        let mut best_col_gap: Option<(usize, usize)> = None;
        let mut best_gap_len = 0usize;

        for t_bin in 0..self.time_bins {
            if let Some((v_lo, v_hi)) = self.enclosed_vertical_gap(t_bin) {
                let len = v_hi - v_lo;

                if len > best_gap_len {
                    best_gap_len = len;
                    best_col_gap = Some((v_lo, v_hi));
                }
            }
        }

        let (peak_v_lo, peak_v_hi) = best_col_gap?;
        let mid_v_bin = usize::midpoint(peak_v_lo, peak_v_hi - 1);

        // Step 2: measure horizontal eye opening along the vertical mid-level bin.
        let (width_bins, center_t_bins) = self.horizontal_gap_at(mid_v_bin)?;

        // Step 3: intersect vertical openings across the central 10% of the eye width so
        // eye height reflects the clean central aperture rather than a single lucky column.
        let center_col = (Float::floor(center_t_bins) as usize).min(self.time_bins - 1);
        let half_window = width_bins / 20;

        let mut common_lo = 0usize;
        let mut common_hi = self.value_bins;

        for delta in 0..=half_window {
            let left_col = (center_col + self.time_bins - delta) % self.time_bins;
            let right_col = (center_col + delta) % self.time_bins;

            for col_idx in [left_col, right_col] {
                let (v_lo, v_hi) = self.enclosed_vertical_gap(col_idx)?;
                common_lo = common_lo.max(v_lo);
                common_hi = common_hi.min(v_hi);

                if common_lo >= common_hi {
                    return None;
                }
            }
        }

        let height_bins = common_hi - common_lo;
        let center_v_bins = f64::midpoint(common_lo as f64, common_hi as f64);

        // Re-evaluate horizontal opening at the refined aperture midpoint when it shifted.
        let refined_v_bin = usize::midpoint(common_lo, common_hi - 1);
        let (final_width_bins, final_center_t_bins) = self
            .horizontal_gap_at(refined_v_bin)
            .unwrap_or((width_bins, center_t_bins));

        Some(EyeOpening {
            width_bins: final_width_bins,
            center_t_bins: final_center_t_bins,
            height_bins,
            center_v_bins,
        })
    }
}

impl<X: SampleValue + Coordinate, Y: SampleValue + Coordinate> EyeGrid<X, Y> {
    /// Physical vertical opening of the detected eye in units of `Y`.
    ///
    /// Returns the cached vertical span across the central 10% aperture around the eye's
    /// horizontal center in $O(1)$, or `None` if the eye is closed.
    pub fn eye_height(&self) -> Option<Y> {
        let opening = self.eye_opening?;
        let y_span =
            self.value_bounds.1.into_si().to_f64() - self.value_bounds.0.into_si().to_f64();
        let height_si = ((opening.height_bins as f64) / (self.value_bins as f64)) * y_span;

        if !height_si.is_finite() || height_si <= 0.0 {
            return None;
        }

        Some(Y::from_si(Y::Scalar::from_f64(height_si)))
    }

    /// Physical horizontal opening of the detected eye in units of `X`.
    ///
    /// Returns the cached horizontal span along the vertical eye midpoint (capped at one
    /// unit interval) in $O(1)$, or `None` if the eye is closed.
    pub fn eye_width(&self) -> Option<X> {
        let opening = self.eye_opening?;
        let ui_si = self.unit_interval.into_si().to_f64();
        let span_x_si = ui_si * self.span_uis;
        let width_si =
            (((opening.width_bins as f64) / (self.time_bins as f64)) * span_x_si).min(ui_si);

        if !width_si.is_finite() || width_si <= 0.0 {
            return None;
        }

        Some(X::from_si(X::Scalar::from_f64(width_si)))
    }

    /// Physical `(t_center, v_center)` coordinates of the detected eye opening in $O(1)$,
    /// or `None` if the eye is closed.
    pub fn eye_center(&self) -> Option<(X, Y)> {
        let opening = self.eye_opening?;
        let ui_si = self.unit_interval.into_si().to_f64();
        let span_x_si = ui_si * self.span_uis;
        let y_lo_si = self.value_bounds.0.into_si().to_f64();
        let y_hi_si = self.value_bounds.1.into_si().to_f64();

        let t_si = (opening.center_t_bins / (self.time_bins as f64)) * span_x_si;
        let v_si = Arithmetic::mul_add(
            opening.center_v_bins / (self.value_bins as f64),
            y_hi_si - y_lo_si,
            y_lo_si,
        );

        if !t_si.is_finite() || !v_si.is_finite() {
            return None;
        }

        Some((
            X::from_si(X::Scalar::from_f64(t_si)),
            Y::from_si(Y::Scalar::from_f64(v_si)),
        ))
    }
}

/// Configuration for building a [`Pam4EyeGrid`] (3-eye stacked PAM-4 diagram) from a [`Trace`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pam4EyeOptions<X, Y> {
    /// Underlying 2D eye-diagram histogram parameters.
    pub grid: EyeGridOptions<X, Y>,
    /// Optional explicit nominal PAM-4 symbol levels `[L0, L1, L2, L3]` ordered strictly
    /// ascending (`L0 < L1 < L2 < L3`). When `None`, the four rail levels are estimated
    /// automatically from the trace's vertical density distribution.
    pub nominal_levels: Option<[Y; 4]>,
    /// Optional explicit decision slicer thresholds `[T0, T1, T2]` strictly interleaved between
    /// adjacent nominal levels (`L0 < T0 < L1 < T1 < L2 < T2 < L3`). When `None`, exact
    /// midpoints `[(L0 + L1) / 2, (L1 + L2) / 2, (L2 + L3) / 2]` are used.
    pub slice_thresholds: Option<[Y; 3]>,
}

impl<X: Coordinate, Y> Pam4EyeOptions<X, Y> {
    /// Create PAM-4 eye-diagram options with default [`EyeGridOptions`] and automatic
    /// nominal-level and slicer-threshold estimation.
    pub fn new(unit_interval: X, time_bins: usize, value_bins: usize) -> Self {
        Self {
            grid: EyeGridOptions::new(unit_interval, time_bins, value_bins),
            nominal_levels: None,
            slice_thresholds: None,
        }
    }
}

/// Physical eye-opening measurements for one of the three stacked PAM-4 sub-eyes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pam4SubEye<X, Y> {
    /// Sub-eye index: `0` = lower (`[L0, L1]`), `1` = middle (`[L1, L2]`), `2` = upper (`[L2, L3]`).
    pub index: usize,
    /// Decision slicer threshold for this sub-eye.
    pub threshold: Y,
    /// Vertical eye opening around the central phase aperture, or `None` if closed.
    pub height: Option<Y>,
    /// Horizontal eye opening along the slicer threshold bin, or `None` if closed.
    pub width: Option<X>,
    /// Physical `(t_center, v_center)` coordinates of the sub-eye opening, or `None` if closed.
    pub center: Option<(X, Y)>,
}

/// Summary of PAM-4 nominal levels, decision slicer thresholds, stacked sub-eye openings,
/// worst-case opening, and IEEE 802.3 Ratio of Level Mismatch (RLM).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pam4EyeMetrics<X, Y> {
    /// Nominal PAM-4 rail levels `[L0, L1, L2, L3]`.
    pub nominal_levels: [Y; 4],
    /// Decision slicer thresholds `[T0, T1, T2]` separating adjacent nominal levels.
    pub slice_thresholds: [Y; 3],
    /// Measured openings for the lower (`0`), middle (`1`), and upper (`2`) sub-eyes.
    pub sub_eyes: [Pam4SubEye<X, Y>; 3],
    /// IEEE 802.3 Ratio of Level Mismatch (`1.0` for equally spaced levels).
    pub rlm: f64,
    /// Minimum vertical opening across the three sub-eyes, or `None` if any sub-eye is closed.
    pub worst_eye_height: Option<Y>,
    /// Minimum horizontal opening across the three sub-eyes, or `None` if any sub-eye is closed.
    pub worst_eye_width: Option<X>,
}

/// Multi-level PAM-4 (3-eye stacked) 2D eye-diagram density histogram with per-sub-eye
/// opening metrics, slicer thresholds, and IEEE 802.3 RLM.
#[derive(Clone, Debug, PartialEq)]
pub struct Pam4EyeGrid<X, Y> {
    inner: EyeGrid<X, Y>,
    nominal_levels: [Y; 4],
    slice_thresholds: [Y; 3],
    sub_eyes: [Pam4SubEye<X, Y>; 3],
    rlm: f64,
}

fn compute_pam4_rlm(levels: [f64; 4]) -> f64 {
    let v_mid = f64::midpoint(levels[0], levels[3]);
    let v_peak = 0.5 * (levels[3] - levels[0]);
    let es1 = (levels[1] - v_mid) / v_peak;
    let es2 = (levels[2] - v_mid) / v_peak;

    (3.0 * es2)
        .min(3.0 * (-es1))
        .min(2.0 - 3.0 * es2)
        .min(2.0 + 3.0 * es1)
}

impl<X: SampleValue, Y: SampleValue> EyeGrid<X, Y> {
    fn value_to_v_bin(&self, y_val: f64) -> Option<usize> {
        let y_lo = self.value_bounds.0.sample_value();
        let y_hi = self.value_bounds.1.sample_value();
        let y_span = y_hi - y_lo;

        if !y_val.is_finite() || y_val < y_lo || y_val > y_hi || y_span <= 0.0 {
            return None;
        }

        let v_norm = (y_val - y_lo) / y_span;
        let v_bin =
            (Float::floor(v_norm * (self.value_bins as f64)) as usize).min(self.value_bins - 1);

        Some(v_bin)
    }

    /// Find the contiguous zero-hit vertical gap `(v_lo, v_hi)` containing `thresh_bin` and
    /// bounded below by a hit in `search_lo..thresh_bin` and above by a hit in
    /// `(thresh_bin + 1)..=search_hi`.
    fn enclosed_vertical_gap_around(
        &self,
        t_bin: usize,
        thresh_bin: usize,
        search_lo: usize,
        search_hi: usize,
    ) -> Option<(usize, usize)> {
        let col = &self.counts[(t_bin * self.value_bins)..((t_bin + 1) * self.value_bins)];

        if col[thresh_bin] != 0 {
            return None;
        }

        let mut hit_below: Option<usize> = None;

        if thresh_bin > search_lo {
            for v in (search_lo..thresh_bin).rev() {
                if col[v] > 0 {
                    hit_below = Some(v);
                    break;
                }
            }
        }

        let v_lo = hit_below? + 1;

        let mut hit_above: Option<usize> = None;

        if thresh_bin < search_hi {
            for (offset, &count) in col[(thresh_bin + 1)..=search_hi].iter().enumerate() {
                if count > 0 {
                    hit_above = Some(thresh_bin + 1 + offset);
                    break;
                }
            }
        }

        let v_hi = hit_above?;

        if v_lo < v_hi {
            Some((v_lo, v_hi))
        } else {
            None
        }
    }

    fn detect_sub_eye_opening(
        &self,
        thresh_bin: usize,
        search_lo: usize,
        search_hi: usize,
    ) -> Option<EyeOpening> {
        if self.total_hits == 0 {
            return None;
        }

        // Measure horizontal eye opening directly along the decision slicer threshold bin.
        let (width_bins, center_t_bins) = self.horizontal_gap_at(thresh_bin)?;

        // Intersect enclosed vertical openings around `thresh_bin` across the central 10%
        // phase aperture of the sub-eye.
        let center_col = (Float::floor(center_t_bins) as usize).min(self.time_bins - 1);
        let half_window = width_bins / 20;

        let mut common_lo = search_lo;
        let mut common_hi = search_hi + 1;

        for delta in 0..=half_window {
            let left_col = (center_col + self.time_bins - delta) % self.time_bins;
            let right_col = (center_col + delta) % self.time_bins;

            for col_idx in [left_col, right_col] {
                let (v_lo, v_hi) =
                    self.enclosed_vertical_gap_around(col_idx, thresh_bin, search_lo, search_hi)?;
                common_lo = common_lo.max(v_lo);
                common_hi = common_hi.min(v_hi);

                if common_lo >= common_hi {
                    return None;
                }
            }
        }

        let height_bins = common_hi - common_lo;
        let center_v_bins = f64::midpoint(common_lo as f64, common_hi as f64);

        Some(EyeOpening {
            width_bins,
            center_t_bins,
            height_bins,
            center_v_bins,
        })
    }
}

fn estimate_pam4_levels<X: SampleValue + Coordinate, Y: SampleValue + Coordinate>(
    grid: &EyeGrid<X, Y>,
    raw_lo: f64,
    raw_hi: f64,
) -> Result<[Y; 4], TraceError> {
    let y_lo = grid.value_bounds.0.into_si().to_f64();
    let y_hi = grid.value_bounds.1.into_si().to_f64();
    let y_span = y_hi - y_lo;
    let vb = grid.value_bins;
    let vb_f = vb as f64;

    let mut row_hits = vec![0u64; vb];

    for t_bin in 0..grid.time_bins {
        let col = &grid.counts[(t_bin * vb)..((t_bin + 1) * vb)];

        for (v_bin, &count) in col.iter().enumerate() {
            row_hits[v_bin] = row_hits[v_bin].saturating_add(count);
        }
    }

    let (base_lo, base_hi) = if raw_hi > raw_lo {
        (raw_lo, raw_hi)
    } else {
        (
            Arithmetic::mul_add(0.1, y_span, y_lo),
            Arithmetic::mul_add(0.9, y_span, y_lo),
        )
    };
    let base_step = (base_hi - base_lo) / 3.0;
    let mut centers = [
        base_lo,
        Arithmetic::mul_add(1.0, base_step, base_lo),
        Arithmetic::mul_add(2.0, base_step, base_lo),
        base_hi,
    ];

    if raw_hi > raw_lo && grid.total_hits > 0 {
        for _iter in 0..4 {
            let bounds = [
                f64::midpoint(centers[0], centers[1]),
                f64::midpoint(centers[1], centers[2]),
                f64::midpoint(centers[2], centers[3]),
            ];

            let mut next_centers = centers;
            let mut all_valid = true;

            for k in 0..4 {
                let lo_v = if k == 0 {
                    0
                } else {
                    let norm = ((bounds[k - 1] - y_lo) / y_span).clamp(0.0, 1.0);
                    (Float::floor(norm * vb_f) as usize).min(vb)
                };
                let hi_v = if k == 3 {
                    vb
                } else {
                    let norm = ((bounds[k] - y_lo) / y_span).clamp(0.0, 1.0);
                    (Float::floor(norm * vb_f) as usize).min(vb)
                };

                if lo_v >= hi_v {
                    all_valid = false;
                    break;
                }

                let mut peak_bin = lo_v;
                let mut peak_hits = 0u64;

                for (offset, &hits) in row_hits[lo_v..hi_v].iter().enumerate() {
                    if hits > peak_hits {
                        peak_hits = hits;
                        peak_bin = lo_v + offset;
                    }
                }

                if peak_hits == 0 {
                    all_valid = false;
                    break;
                }

                // Average contiguous bins at >= 25% of the local rail peak so symmetric rail
                // noise cancels while asymmetric transition tails are excluded.
                let cutoff = (peak_hits / 4).max(1);
                let mut win_lo = peak_bin;

                while win_lo > lo_v && row_hits[win_lo - 1] >= cutoff {
                    win_lo -= 1;
                }

                let mut win_hi = peak_bin + 1;

                while win_hi < hi_v && row_hits[win_hi] >= cutoff {
                    win_hi += 1;
                }

                let mut weighted_sum = 0.0_f64;
                let mut total_w = 0.0_f64;

                for (offset, &hits) in row_hits[win_lo..win_hi].iter().enumerate() {
                    let v_bin = win_lo + offset;
                    let frac = ((v_bin as f64) + 0.5) / vb_f;
                    let y_center = Arithmetic::mul_add(frac, y_span, y_lo);
                    let w = hits as f64;

                    weighted_sum = Arithmetic::mul_add(w, y_center, weighted_sum);
                    total_w += w;
                }

                if total_w > 0.0 {
                    next_centers[k] = weighted_sum / total_w;
                } else {
                    all_valid = false;
                    break;
                }
            }

            if all_valid
                && next_centers[0] < next_centers[1]
                && next_centers[1] < next_centers[2]
                && next_centers[2] < next_centers[3]
            {
                centers = next_centers;
            } else {
                break;
            }
        }
    }

    let levels = [
        Y::from_si(Y::Scalar::from_f64(centers[0])),
        Y::from_si(Y::Scalar::from_f64(centers[1])),
        Y::from_si(Y::Scalar::from_f64(centers[2])),
        Y::from_si(Y::Scalar::from_f64(centers[3])),
    ];

    let l0 = levels[0].into_si().to_f64();
    let l1 = levels[1].into_si().to_f64();
    let l2 = levels[2].into_si().to_f64();
    let l3 = levels[3].into_si().to_f64();

    if !l0.is_finite() || !l1.is_finite() || !l2.is_finite() || !l3.is_finite() {
        return Err(TraceError::NonFinite);
    }

    if !(l0 < l1 && l1 < l2 && l2 < l3) {
        return Err(TraceError::Outside);
    }

    Ok(levels)
}

impl<X: SampleValue + Coordinate, Y: SampleValue + Coordinate> Pam4EyeGrid<X, Y> {
    /// Fold a [`Trace`] into a 3-eye stacked PAM-4 eye diagram using `options` and measure
    /// all three sub-eye openings and the IEEE 802.3 Ratio of Level Mismatch (RLM).
    ///
    /// # Errors
    ///
    /// Returns [`TraceError`] if the underlying [`EyeGrid`] options fail validation, if any
    /// supplied `nominal_levels` or `slice_thresholds` entry is non-finite, if
    /// `nominal_levels` are not strictly ascending (`L0 < L1 < L2 < L3`), or if
    /// `slice_thresholds` do not lie strictly between adjacent nominal levels
    /// (`L0 < T0 < L1 < T1 < L2 < T2 < L3`).
    pub fn from_trace<A, B>(
        trace: &Trace<X, Y, A, B>,
        options: Pam4EyeOptions<X, Y>,
    ) -> Result<Self, TraceError>
    where
        A: AsRef<[X]>,
        B: AsRef<[Y]>,
    {
        let (inner, cached_min_max) = EyeGrid::from_trace_with_min_max(trace, options.grid)?;

        let nominal_levels = match options.nominal_levels {
            Some(levels) => {
                let vals = [
                    levels[0].into_si().to_f64(),
                    levels[1].into_si().to_f64(),
                    levels[2].into_si().to_f64(),
                    levels[3].into_si().to_f64(),
                ];

                if vals.iter().any(|v| !v.is_finite()) {
                    return Err(TraceError::NonFinite);
                }

                if !(vals[0] < vals[1] && vals[1] < vals[2] && vals[2] < vals[3]) {
                    return Err(TraceError::Outside);
                }

                if !(vals[3] - vals[0]).is_finite() {
                    return Err(TraceError::NonFinite);
                }

                levels
            }
            None => {
                let (min_y, max_y) = cached_min_max.unwrap_or_else(|| trace.min_max());
                let raw_lo = min_y.into_si().to_f64();
                let raw_hi = max_y.into_si().to_f64();

                estimate_pam4_levels(&inner, raw_lo, raw_hi)?
            }
        };

        let level_si = [
            nominal_levels[0].into_si().to_f64(),
            nominal_levels[1].into_si().to_f64(),
            nominal_levels[2].into_si().to_f64(),
            nominal_levels[3].into_si().to_f64(),
        ];

        let slice_thresholds = match options.slice_thresholds {
            Some(thresholds) => {
                let t_si = [
                    thresholds[0].into_si().to_f64(),
                    thresholds[1].into_si().to_f64(),
                    thresholds[2].into_si().to_f64(),
                ];

                if t_si.iter().any(|v| !v.is_finite()) {
                    return Err(TraceError::NonFinite);
                }

                if !(level_si[0] < t_si[0]
                    && t_si[0] < level_si[1]
                    && level_si[1] < t_si[1]
                    && t_si[1] < level_si[2]
                    && level_si[2] < t_si[2]
                    && t_si[2] < level_si[3])
                {
                    return Err(TraceError::Outside);
                }

                thresholds
            }
            None => {
                let t0 = Y::from_si(Y::Scalar::from_f64(f64::midpoint(level_si[0], level_si[1])));
                let t1 = Y::from_si(Y::Scalar::from_f64(f64::midpoint(level_si[1], level_si[2])));
                let t2 = Y::from_si(Y::Scalar::from_f64(f64::midpoint(level_si[2], level_si[3])));

                let t_si = [
                    t0.into_si().to_f64(),
                    t1.into_si().to_f64(),
                    t2.into_si().to_f64(),
                ];

                if !(level_si[0] < t_si[0]
                    && t_si[0] < level_si[1]
                    && level_si[1] < t_si[1]
                    && t_si[1] < level_si[2]
                    && level_si[2] < t_si[2]
                    && t_si[2] < level_si[3])
                {
                    return Err(TraceError::Outside);
                }

                [t0, t1, t2]
            }
        };

        let rlm = compute_pam4_rlm(level_si);

        let thresh_bins = [
            inner.value_to_v_bin(slice_thresholds[0].sample_value()),
            inner.value_to_v_bin(slice_thresholds[1].sample_value()),
            inner.value_to_v_bin(slice_thresholds[2].sample_value()),
        ];

        let ui_si = inner.unit_interval.into_si().to_f64();
        let span_x_si = ui_si * inner.span_uis;
        let y_lo_si = inner.value_bounds.0.into_si().to_f64();
        let y_hi_si = inner.value_bounds.1.into_si().to_f64();
        let y_span_si = y_hi_si - y_lo_si;
        let tb_f = inner.time_bins as f64;
        let vb_f = inner.value_bins as f64;

        let measure_sub_eye = |index: usize| -> Pam4SubEye<X, Y> {
            let threshold = slice_thresholds[index];

            let Some(thresh_bin) = thresh_bins[index] else {
                return Pam4SubEye {
                    index,
                    threshold,
                    height: None,
                    width: None,
                    center: None,
                };
            };

            let search_lo = if index == 0 {
                0
            } else {
                thresh_bins[index - 1].unwrap_or(0)
            };
            let search_hi = if index == 2 {
                inner.value_bins - 1
            } else {
                thresh_bins[index + 1].unwrap_or(inner.value_bins - 1)
            };

            let Some(opening) = inner.detect_sub_eye_opening(thresh_bin, search_lo, search_hi)
            else {
                return Pam4SubEye {
                    index,
                    threshold,
                    height: None,
                    width: None,
                    center: None,
                };
            };

            let height_si = ((opening.height_bins as f64) / vb_f) * y_span_si;
            let width_si = (((opening.width_bins as f64) / tb_f) * span_x_si).min(ui_si);
            let t_si = (opening.center_t_bins / tb_f) * span_x_si;
            let v_si = Arithmetic::mul_add(opening.center_v_bins / vb_f, y_span_si, y_lo_si);

            let height = if height_si.is_finite() && height_si > 0.0 {
                Some(Y::from_si(Y::Scalar::from_f64(height_si)))
            } else {
                None
            };

            let width = if width_si.is_finite() && width_si > 0.0 {
                Some(X::from_si(X::Scalar::from_f64(width_si)))
            } else {
                None
            };

            let center = if t_si.is_finite() && v_si.is_finite() {
                Some((
                    X::from_si(X::Scalar::from_f64(t_si)),
                    Y::from_si(Y::Scalar::from_f64(v_si)),
                ))
            } else {
                None
            };

            Pam4SubEye {
                index,
                threshold,
                height,
                width,
                center,
            }
        };

        let sub_eyes = [measure_sub_eye(0), measure_sub_eye(1), measure_sub_eye(2)];

        Ok(Self {
            inner,
            nominal_levels,
            slice_thresholds,
            sub_eyes,
            rlm,
        })
    }
}

impl<X: SampleValue, Y: SampleValue> Pam4EyeGrid<X, Y> {
    /// Borrow the underlying 2D [`EyeGrid`] density histogram.
    #[inline]
    pub fn grid(&self) -> &EyeGrid<X, Y> {
        &self.inner
    }

    /// Nominal PAM-4 rail levels `[L0, L1, L2, L3]`.
    #[inline]
    pub fn nominal_levels(&self) -> [Y; 4] {
        self.nominal_levels
    }

    /// Decision slicer thresholds `[T0, T1, T2]`.
    #[inline]
    pub fn slice_thresholds(&self) -> [Y; 3] {
        self.slice_thresholds
    }

    /// Return the measured [`Pam4SubEye`] for `index` (`0` = lower, `1` = middle, `2` = upper),
    /// or `None` if `index >= 3`.
    #[inline]
    pub fn sub_eye(&self, index: usize) -> Option<Pam4SubEye<X, Y>> {
        self.sub_eyes.get(index).copied()
    }

    /// Borrow all three stacked sub-eye measurements `[lower, middle, upper]`.
    #[inline]
    pub fn sub_eyes(&self) -> &[Pam4SubEye<X, Y>; 3] {
        &self.sub_eyes
    }

    /// IEEE 802.3 Ratio of Level Mismatch (`1.0` for equally spaced levels).
    #[inline]
    pub fn rlm(&self) -> f64 {
        self.rlm
    }

    /// Minimum vertical eye opening across all three stacked sub-eyes, or `None` if any
    /// sub-eye is closed.
    pub fn worst_eye_height(&self) -> Option<Y> {
        let h0 = self.sub_eyes[0].height?;
        let h1 = self.sub_eyes[1].height?;
        let h2 = self.sub_eyes[2].height?;

        let mut worst = h0;

        if h1.sample_value() < worst.sample_value() {
            worst = h1;
        }

        if h2.sample_value() < worst.sample_value() {
            worst = h2;
        }

        Some(worst)
    }

    /// Minimum horizontal eye opening across all three stacked sub-eyes, or `None` if any
    /// sub-eye is closed.
    pub fn worst_eye_width(&self) -> Option<X> {
        let w0 = self.sub_eyes[0].width?;
        let w1 = self.sub_eyes[1].width?;
        let w2 = self.sub_eyes[2].width?;

        let mut worst = w0;

        if w1.sample_value() < worst.sample_value() {
            worst = w1;
        }

        if w2.sample_value() < worst.sample_value() {
            worst = w2;
        }

        Some(worst)
    }

    /// Bundle all PAM-4 levels, slicer thresholds, sub-eye measurements, worst-case openings,
    /// and RLM into a copyable [`Pam4EyeMetrics`] summary.
    pub fn metrics(&self) -> Pam4EyeMetrics<X, Y> {
        Pam4EyeMetrics {
            nominal_levels: self.nominal_levels,
            slice_thresholds: self.slice_thresholds,
            sub_eyes: self.sub_eyes,
            rlm: self.rlm,
            worst_eye_height: self.worst_eye_height(),
            worst_eye_width: self.worst_eye_width(),
        }
    }
}
