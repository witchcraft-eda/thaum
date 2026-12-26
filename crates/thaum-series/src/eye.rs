//! Typed 2D eye-diagram density histogram and physical eye-opening metrics.
//!
//! [`EyeGrid`] folds a time-domain [`Trace`] modulo a symbol unit interval (`UI`) into a
//! row-major 2D density grid and extracts typed physical [`EyeGrid::eye_height`],
//! [`EyeGrid::eye_width`], and [`EyeGrid::eye_center`] measurements.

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
}

/// Detected eye-opening geometry in bin coordinates.
#[derive(Clone, Copy, Debug)]
struct EyeOpening {
    /// Horizontal opening span in bins.
    width_bins: usize,
    /// Horizontal center of the opening in continuous bin coordinates `[0, time_bins)`.
    center_t_bins: f64,
    /// Vertical opening span in bins across the central eye aperture.
    height_bins: usize,
    /// Vertical center of the opening in continuous bin coordinates `[0, value_bins)`.
    center_v_bins: f64,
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
        let max_dx_steps = time_bins.saturating_mul(2);
        let max_dy_steps = value_bins.saturating_mul(2);

        for i in 0..(n - 1) {
            let x0 = xs[i].sample_value();
            let x1 = xs[i + 1].sample_value();
            let y0 = ys[i].sample_value();
            let y1 = ys[i + 1].sample_value();

            let dx_bins = Float::ceil(((x1 - x0) / span_x) * time_bins_f) as usize;
            let dy_bins = Float::ceil((Magnitude::abs(y1 - y0) / y_span) * value_bins_f) as usize;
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
                let v_bin = (Float::floor(v_norm * value_bins_f) as usize).min(value_bins - 1);

                // Trigger on every symbol boundary `k * UI` so every UI window across
                // `[0, span_uis * UI)` receives complete overlaid trajectories.
                let raw_base = Float::rem_euclid(x - offset, ui);
                let base = if raw_base >= ui { 0.0 } else { raw_base };
                let mut ui_copy = 0usize;

                loop {
                    let folded = Arithmetic::mul_add(ui_copy as f64, ui, base);

                    if folded >= span_x {
                        break;
                    }

                    let t_norm = folded / span_x;
                    let t_bin = (Float::floor(t_norm * time_bins_f) as usize).min(time_bins - 1);

                    counts[t_bin * value_bins + v_bin] += 1;
                    total_hits += 1;
                    ui_copy += 1;
                }
            }
        }

        Ok(Self {
            time_bins,
            value_bins,
            unit_interval: options.unit_interval,
            span_uis: options.span_uis,
            value_bounds,
            total_hits,
            counts,
        })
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
    /// Scans the central 10% aperture around the eye's horizontal center and returns the
    /// largest enclosed zero-hit vertical span, or `None` if the eye is closed.
    pub fn eye_height(&self) -> Option<Y> {
        let opening = self.detect_eye_opening()?;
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
    /// Measures the largest contiguous zero-hit horizontal span along the vertical eye
    /// midpoint (capped at one unit interval), or `None` if the eye is closed.
    pub fn eye_width(&self) -> Option<X> {
        let opening = self.detect_eye_opening()?;
        let ui_si = self.unit_interval.into_si().to_f64();
        let span_x_si = ui_si * self.span_uis;
        let width_si =
            (((opening.width_bins as f64) / (self.time_bins as f64)) * span_x_si).min(ui_si);

        if !width_si.is_finite() || width_si <= 0.0 {
            return None;
        }

        Some(X::from_si(X::Scalar::from_f64(width_si)))
    }

    /// Physical `(t_center, v_center)` coordinates of the detected eye opening, or `None`
    /// if the eye is closed.
    pub fn eye_center(&self) -> Option<(X, Y)> {
        let opening = self.detect_eye_opening()?;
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
