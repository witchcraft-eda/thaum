//! Aligned multi-corner and Monte Carlo waveform ensemble container.
//!
//! [`CornerSeries`] stores multiple PVT corner or Monte Carlo trial waveforms aligned onto
//! one shared, validated `Arc<[X]>` independent axis and provides unit-safe pointwise
//! envelopes (min/max, compensated mean, sample standard deviation, sigma bands, R-7
//! quantile bands), worst-case corner identification, LOD pyramids, and zero-allocation
//! envelope decimation.

use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use broomstick_core::{Arithmetic, Elementary, Float, Magnitude};
use broomstick_interpolation::Cursor;
use broomstick_sum::Accumulator;
use thaum::{Coordinate, SampleValue};

use crate::{SeriesError, SharedTrace, Trace, TraceError, WaveformPyramid};

/// A corner identifier paired with its waveform [`Trace`].
pub type TaggedTrace<X, Y, A = Vec<X>, B = Vec<Y>> = (CornerTag, Trace<X, Y, A, B>);

/// Paired `(min_pyramid, max_pyramid)` zoom pyramids covering a multi-corner ensemble.
pub type EnvelopePyramids<X, Y> = (WaveformPyramid<X, Y>, WaveformPyramid<X, Y>);

/// Identifier for a PVT (process/voltage/temperature) corner or Monte Carlo simulation trial.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CornerTag {
    /// Human-readable corner label (for example `"tt_25c"`, `"ss_125c"`, `"mc_0001"`).
    pub name: String,
    /// Optional random seed identifying a Monte Carlo trial.
    pub seed: Option<u64>,
}

impl CornerTag {
    /// Construct a deterministic PVT corner tag without a Monte Carlo seed.
    pub fn pvt(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            seed: None,
        }
    }

    /// Construct a Monte Carlo corner tag named `"mc_{seed:04}"` with the given `seed`.
    pub fn monte_carlo(seed: u64) -> Self {
        Self {
            name: format!("mc_{seed:04}"),
            seed: Some(seed),
        }
    }

    /// Construct a Monte Carlo corner tag with an explicit `name` and `seed`.
    pub fn monte_carlo_named(name: impl Into<String>, seed: u64) -> Self {
        Self {
            name: name.into(),
            seed: Some(seed),
        }
    }
}

/// Three aligned traces representing lower, central, and upper statistical envelopes over
/// one shared `Arc<[X]>` independent axis.
#[derive(Clone, Debug)]
pub struct EnvelopeBand<X, Y> {
    /// Lower envelope trace (for example `mean - k * sigma` or lower quantile).
    pub lower: SharedTrace<X, Y>,
    /// Central tendency trace (for example mean or median).
    pub center: SharedTrace<X, Y>,
    /// Upper envelope trace (for example `mean + k * sigma` or upper quantile).
    pub upper: SharedTrace<X, Y>,
}

impl<X: SampleValue + PartialEq, Y: SampleValue + PartialEq> PartialEq for EnvelopeBand<X, Y> {
    fn eq(&self, other: &Self) -> bool {
        self.lower == other.lower && self.center == other.center && self.upper == other.upper
    }
}

/// Aligned multi-corner / Monte Carlo waveform ensemble sharing a single validated
/// `Arc<[X]>` independent axis.
#[derive(Clone, Debug, PartialEq)]
pub struct CornerSeries<X, Y> {
    axis: Arc<[X]>,
    corners: Vec<(CornerTag, Vec<Y>)>,
}

fn validate_axis<X: SampleValue>(axis: &[X]) -> Result<(), TraceError> {
    if axis.len() < 2 {
        return Err(TraceError::TooFewKnots {
            axis: 0,
            count: axis.len(),
        });
    }

    let first = axis[0].sample_value();

    if !first.is_finite() {
        return Err(TraceError::NonFiniteKnot { axis: 0, index: 0 });
    }

    let mut prev = first;

    for (index, &x) in axis.iter().enumerate().skip(1) {
        let cur = x.sample_value();

        if !cur.is_finite() {
            return Err(TraceError::NonFiniteKnot { axis: 0, index });
        }

        if cur <= prev {
            return Err(TraceError::NonIncreasing { axis: 0, index });
        }

        prev = cur;
    }

    if !(prev - first).is_finite() {
        return Err(TraceError::AxisTooWide { axis: 0 });
    }

    Ok(())
}

fn reconstruct_sample<Y: SampleValue>(raw: f64, index: usize) -> Result<Y, SeriesError> {
    if !raw.is_finite() || !Y::Precision::from_f64(raw).to_f64().is_finite() {
        return Err(SeriesError::SampleRange { index });
    }

    Y::try_from_sample(raw).ok_or(SeriesError::SampleRange { index })
}

fn reconstruct_coordinate<Y: Coordinate>(si: f64, index: usize) -> Result<Y, SeriesError> {
    let narrowed = Y::Scalar::from_f64(si);

    if !si.is_finite() || !narrowed.to_f64().is_finite() {
        return Err(SeriesError::SampleRange { index });
    }

    Ok(Y::from_si(narrowed))
}

fn quantile_r7(sorted: &[f64], p: f64) -> f64 {
    let last = sorted.len() - 1;

    if last == 0 || p <= 0.0 {
        return sorted[0];
    }

    if p >= 1.0 {
        return sorted[last];
    }

    let h = p * (last as f64);
    let lo = Float::floor(h) as usize;
    let hi = (lo + 1).min(last);
    let frac = h - (lo as f64);

    Arithmetic::mul_add(frac, sorted[hi] - sorted[lo], sorted[lo])
}

impl<X: SampleValue, Y: SampleValue> CornerSeries<X, Y> {
    /// Create an empty corner ensemble over a validated, strictly increasing `axis`.
    ///
    /// # Errors
    ///
    /// Returns [`TraceError`] if `axis` has fewer than two points, contains a non-finite
    /// value, is not strictly increasing, or spans a non-finite width.
    pub fn new(axis: Vec<X>) -> Result<Self, TraceError> {
        validate_axis(&axis)?;

        Ok(Self {
            axis: Arc::from(axis),
            corners: Vec::new(),
        })
    }

    /// Create an empty corner ensemble from an already-shared `Arc<[X]>` axis.
    ///
    /// # Errors
    ///
    /// Returns [`TraceError`] if `axis` has fewer than two points, contains a non-finite
    /// value, is not strictly increasing, or spans a non-finite width.
    pub fn from_shared_axis(axis: Arc<[X]>) -> Result<Self, TraceError> {
        validate_axis(&axis)?;

        Ok(Self {
            axis,
            corners: Vec::new(),
        })
    }

    /// Align arbitrary-knot corner traces onto the merged, deduplicated union of their
    /// knots across their common overlapping domain `[max(start_i), min(end_i)]` via
    /// linear interpolation with reusable segment cursors.
    ///
    /// # Errors
    ///
    /// Returns [`TraceError::Shape`] if `corners` is empty, [`TraceError::Outside`] if the
    /// corner domains do not overlap over a non-degenerate interval (`start >= end`), or
    /// another [`TraceError`] if interpolating any corner trace or validating the merged
    /// axis fails.
    pub fn from_aligned_traces<A, B>(
        corners: &[TaggedTrace<X, Y, A, B>],
    ) -> Result<Self, TraceError>
    where
        A: AsRef<[X]>,
        B: AsRef<[Y]>,
    {
        if corners.is_empty() {
            return Err(TraceError::Shape);
        }

        let mut start_v = f64::NEG_INFINITY;
        let mut end_v = f64::INFINITY;

        for (_, trace) in corners {
            let (d0, d1) = trace.domain();
            start_v = start_v.max(d0.sample_value());
            end_v = end_v.min(d1.sample_value());
        }

        if start_v >= end_v {
            return Err(TraceError::Outside);
        }

        let mut merged = Vec::new();

        for (_, trace) in corners {
            let ax = trace.axis();
            let lo = ax.partition_point(|x| x.sample_value() < start_v);
            let hi = ax.partition_point(|x| x.sample_value() <= end_v);

            merged.extend_from_slice(&ax[lo..hi]);
        }

        merged.sort_unstable_by(|a, b| a.sample_value().total_cmp(&b.sample_value()));
        merged.dedup_by(|a, b| a.sample_value() == b.sample_value());

        validate_axis(&merged)?;

        let axis: Arc<[X]> = Arc::from(merged);
        let mut aligned = Vec::with_capacity(corners.len());

        for (tag, trace) in corners {
            let mut cursor = Cursor::default();
            let mut values = Vec::with_capacity(axis.len());

            for &x in axis.iter() {
                values.push(trace.interpolate_with_cursor(x, &mut cursor)?);
            }

            aligned.push((tag.clone(), values));
        }

        Ok(Self {
            axis,
            corners: aligned,
        })
    }

    /// Append a corner waveform aligned to this ensemble's shared axis.
    ///
    /// # Errors
    ///
    /// Returns [`SeriesError::LengthMismatch`] if `values.len() != self.len()`, or
    /// [`SeriesError::InvalidTrace`] with [`TraceError::NonFiniteSample`] if any sample
    /// in `values` is non-finite.
    pub fn push_corner(&mut self, tag: CornerTag, values: Vec<Y>) -> Result<(), SeriesError> {
        if values.len() != self.axis.len() {
            return Err(SeriesError::LengthMismatch {
                samples: values.len(),
                coordinates: self.axis.len(),
            });
        }

        for (index, &y) in values.iter().enumerate() {
            if !y.sample_value().is_finite() {
                return Err(SeriesError::InvalidTrace(TraceError::NonFiniteSample {
                    index,
                }));
            }
        }

        self.corners.push((tag, values));

        Ok(())
    }

    /// Borrow the shared independent axis slice.
    #[inline]
    pub fn axis(&self) -> &[X] {
        &self.axis
    }

    /// Clone the `Arc` handle to the shared independent axis.
    #[inline]
    pub fn shared_axis(&self) -> Arc<[X]> {
        Arc::clone(&self.axis)
    }

    /// Number of sample points along the shared axis.
    #[inline]
    pub fn len(&self) -> usize {
        self.axis.len()
    }

    /// Always `false` for a valid corner series.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.axis.is_empty()
    }

    /// Number of corner waveforms currently stored in the ensemble.
    #[inline]
    pub fn corner_count(&self) -> usize {
        self.corners.len()
    }

    /// Iterate over all corner tags in insertion order.
    pub fn tags(&self) -> impl ExactSizeIterator<Item = &CornerTag> + DoubleEndedIterator + '_ {
        self.corners.iter().map(|(tag, _)| tag)
    }

    /// Borrow the tag and extract a [`SharedTrace`] for the corner at `index`.
    pub fn corner(&self, index: usize) -> Option<(&CornerTag, SharedTrace<X, Y>)> {
        let (tag, values) = self.corners.get(index)?;
        let trace = Trace::from_columns(Arc::clone(&self.axis), values.clone()).ok()?;

        Some((tag, trace))
    }

    /// Borrow the contiguous sample slice of corner `index` without cloning.
    #[inline]
    pub fn corner_values(&self, index: usize) -> Option<&[Y]> {
        self.corners.get(index).map(|(_, values)| values.as_slice())
    }

    /// Iterate over `(tag, values)` slices across all corners without cloning.
    pub fn corners_iter(
        &self,
    ) -> impl ExactSizeIterator<Item = (&CornerTag, &[Y])> + DoubleEndedIterator + '_ {
        self.corners
            .iter()
            .map(|(tag, values)| (tag, values.as_slice()))
    }

    /// Look up the first corner matching `name` and extract its [`SharedTrace`].
    pub fn corner_by_name(&self, name: &str) -> Option<(&CornerTag, SharedTrace<X, Y>)> {
        let (tag, values) = self.corners.iter().find(|(tag, _)| tag.name == name)?;
        let trace = Trace::from_columns(Arc::clone(&self.axis), values.clone()).ok()?;

        Some((tag, trace))
    }

    /// Compute the pointwise minimum envelope across all corners.
    ///
    /// # Errors
    ///
    /// Returns [`SeriesError::InvalidTrace`] with [`TraceError::Shape`] if no corners have
    /// been added.
    pub fn min_trace(&self) -> Result<SharedTrace<X, Y>, SeriesError> {
        if self.corners.is_empty() {
            return Err(SeriesError::InvalidTrace(TraceError::Shape));
        }

        let n = self.axis.len();
        let mut out = Vec::with_capacity(n);

        for i in 0..n {
            let mut best = self.corners[0].1[i];
            let mut best_v = best.sample_value();

            for (_, ys) in &self.corners[1..] {
                let y = ys[i];
                let v = y.sample_value();

                if v < best_v {
                    best = y;
                    best_v = v;
                }
            }

            out.push(best);
        }

        Ok(Trace::from_columns(Arc::clone(&self.axis), out)?)
    }

    /// Compute the pointwise maximum envelope across all corners.
    ///
    /// # Errors
    ///
    /// Returns [`SeriesError::InvalidTrace`] with [`TraceError::Shape`] if no corners have
    /// been added.
    pub fn max_trace(&self) -> Result<SharedTrace<X, Y>, SeriesError> {
        if self.corners.is_empty() {
            return Err(SeriesError::InvalidTrace(TraceError::Shape));
        }

        let n = self.axis.len();
        let mut out = Vec::with_capacity(n);

        for i in 0..n {
            let mut best = self.corners[0].1[i];
            let mut best_v = best.sample_value();

            for (_, ys) in &self.corners[1..] {
                let y = ys[i];
                let v = y.sample_value();

                if v > best_v {
                    best = y;
                    best_v = v;
                }
            }

            out.push(best);
        }

        Ok(Trace::from_columns(Arc::clone(&self.axis), out)?)
    }

    /// Compute the pointwise arithmetic mean across all corners using compensated summation
    /// ([`broomstick_sum::Accumulator`]).
    ///
    /// # Errors
    ///
    /// Returns [`SeriesError::InvalidTrace`] with [`TraceError::Shape`] if no corners have
    /// been added, or [`SeriesError::SampleRange`] if a mean value overflows `Y`.
    pub fn mean_trace(&self) -> Result<SharedTrace<X, Y>, SeriesError> {
        if self.corners.is_empty() {
            return Err(SeriesError::InvalidTrace(TraceError::Shape));
        }

        let n = self.axis.len();
        let m = self.corners.len() as f64;
        let mut out = Vec::with_capacity(n);

        for i in 0..n {
            let mut acc = Accumulator::<f64>::new();

            for (_, ys) in &self.corners {
                acc.add(ys[i].sample_value());
            }

            let mean = acc.total() / m;
            out.push(reconstruct_sample(mean, i)?);
        }

        Ok(Trace::from_columns(Arc::clone(&self.axis), out)?)
    }

    /// Compute the pointwise R-7 linear-interpolated `(q_low, median, q_high)` quantile band
    /// across all corners (for example `p_low = 0.01`, `p_high = 0.99`).
    ///
    /// # Errors
    ///
    /// Returns [`SeriesError::InvalidTrace`] with [`TraceError::Shape`] if no corners have
    /// been added, [`TraceError::NonFinite`] if `p_low` or `p_high` is non-finite,
    /// [`TraceError::Outside`] if `!(0.0 <= p_low <= p_high <= 1.0)`, or
    /// [`SeriesError::SampleRange`] if any interpolated quantile cannot be reconstructed as `Y`.
    pub fn quantile_band(
        &self,
        p_low: f64,
        p_high: f64,
    ) -> Result<EnvelopeBand<X, Y>, SeriesError> {
        if !p_low.is_finite() || !p_high.is_finite() {
            return Err(SeriesError::InvalidTrace(TraceError::NonFinite));
        }

        if p_low < 0.0 || p_high > 1.0 || p_low > p_high {
            return Err(SeriesError::InvalidTrace(TraceError::Outside));
        }

        if self.corners.is_empty() {
            return Err(SeriesError::InvalidTrace(TraceError::Shape));
        }

        let n = self.axis.len();
        let mut lower_vals = Vec::with_capacity(n);
        let mut center_vals = Vec::with_capacity(n);
        let mut upper_vals = Vec::with_capacity(n);
        let mut scratch = Vec::with_capacity(self.corners.len());

        for i in 0..n {
            scratch.clear();

            for (_, ys) in &self.corners {
                scratch.push(ys[i].sample_value());
            }

            scratch.sort_unstable_by(f64::total_cmp);

            let q_lo = quantile_r7(&scratch, p_low);
            let q_mid = quantile_r7(&scratch, 0.5);
            let q_hi = quantile_r7(&scratch, p_high);

            lower_vals.push(reconstruct_sample(q_lo, i)?);
            center_vals.push(reconstruct_sample(q_mid, i)?);
            upper_vals.push(reconstruct_sample(q_hi, i)?);
        }

        let lower = Trace::from_columns(Arc::clone(&self.axis), lower_vals)?;
        let center = Trace::from_columns(Arc::clone(&self.axis), center_vals)?;
        let upper = Trace::from_columns(Arc::clone(&self.axis), upper_vals)?;

        Ok(EnvelopeBand {
            lower,
            center,
            upper,
        })
    }

    /// Identify the corner, sample index, axis coordinate, and value achieving the global
    /// minimum across the entire ensemble.
    ///
    /// Returns `None` if no corners have been added.
    pub fn worst_case_min_corner(&self) -> Option<(&CornerTag, usize, X, Y)> {
        if self.corners.is_empty() {
            return None;
        }

        let mut best_tag = &self.corners[0].0;
        let mut best_idx = 0usize;
        let mut best_y = self.corners[0].1[0];
        let mut best_v = best_y.sample_value();

        for (tag, ys) in &self.corners {
            for (idx, &y) in ys.iter().enumerate() {
                let v = y.sample_value();

                if v < best_v {
                    best_tag = tag;
                    best_idx = idx;
                    best_y = y;
                    best_v = v;
                }
            }
        }

        Some((best_tag, best_idx, self.axis[best_idx], best_y))
    }

    /// Identify the corner, sample index, axis coordinate, and value achieving the global
    /// maximum across the entire ensemble.
    ///
    /// Returns `None` if no corners have been added.
    pub fn worst_case_max_corner(&self) -> Option<(&CornerTag, usize, X, Y)> {
        if self.corners.is_empty() {
            return None;
        }

        let mut best_tag = &self.corners[0].0;
        let mut best_idx = 0usize;
        let mut best_y = self.corners[0].1[0];
        let mut best_v = best_y.sample_value();

        for (tag, ys) in &self.corners {
            for (idx, &y) in ys.iter().enumerate() {
                let v = y.sample_value();

                if v > best_v {
                    best_tag = tag;
                    best_idx = idx;
                    best_y = y;
                    best_v = v;
                }
            }
        }

        Some((best_tag, best_idx, self.axis[best_idx], best_y))
    }

    /// Build paired `(min_pyramid, max_pyramid)` hierarchical zoom pyramids covering the
    /// pointwise minimum and maximum envelopes across all corners.
    ///
    /// Both pyramids share this ensemble's `Arc<[X]>` axis handle without copying it.
    ///
    /// # Errors
    ///
    /// Returns [`SeriesError::InvalidTrace`] with [`TraceError::Shape`] if no corners have
    /// been added or if `fanout < 2`.
    pub fn envelope_pyramids(&self, fanout: usize) -> Result<EnvelopePyramids<X, Y>, SeriesError> {
        if self.corners.is_empty() || fanout < 2 {
            return Err(SeriesError::InvalidTrace(TraceError::Shape));
        }

        let n = self.axis.len();
        let mut min_vals = Vec::with_capacity(n);
        let mut max_vals = Vec::with_capacity(n);

        for i in 0..n {
            let mut lo = self.corners[0].1[i];
            let mut hi = lo;
            let mut lo_v = lo.sample_value();
            let mut hi_v = lo_v;

            for (_, ys) in &self.corners[1..] {
                let y = ys[i];
                let v = y.sample_value();

                if v < lo_v {
                    lo = y;
                    lo_v = v;
                }

                if v > hi_v {
                    hi = y;
                    hi_v = v;
                }
            }

            min_vals.push(lo);
            max_vals.push(hi);
        }

        let min_pyramid =
            WaveformPyramid::from_shared(Arc::clone(&self.axis), Arc::from(min_vals), fanout)?;
        let max_pyramid =
            WaveformPyramid::from_shared(Arc::clone(&self.axis), Arc::from(max_vals), fanout)?;

        Ok((min_pyramid, max_pyramid))
    }

    /// Decimate the pointwise cross-corner min/max envelope into at most `buckets` bins,
    /// writing representative axis coordinates alongside exact per-bucket lower and upper
    /// bounds directly into caller-owned slices with zero heap allocations.
    ///
    /// Validation runs before any writes, leaving output slices untouched on error.
    /// Returns the number of envelope buckets written (`self.len().min(buckets)`).
    ///
    /// # Errors
    ///
    /// Returns [`SeriesError::InvalidTrace`] with [`TraceError::Shape`] if no corners have
    /// been added or `buckets == 0`, or [`SeriesError::OutputLength`] if `out_x`, `out_min`,
    /// and `out_max` do not share equal length or are shorter than `self.len().min(buckets)`.
    pub fn decimate_envelope_into(
        &self,
        buckets: usize,
        out_x: &mut [X],
        out_min: &mut [Y],
        out_max: &mut [Y],
    ) -> Result<usize, SeriesError> {
        if self.corners.is_empty() || buckets == 0 {
            return Err(SeriesError::InvalidTrace(TraceError::Shape));
        }

        if out_min.len() != out_x.len() {
            return Err(SeriesError::OutputLength {
                expected: out_x.len(),
                actual: out_min.len(),
            });
        }

        if out_max.len() != out_x.len() {
            return Err(SeriesError::OutputLength {
                expected: out_x.len(),
                actual: out_max.len(),
            });
        }

        let n = self.axis.len();
        let out_count = n.min(buckets);

        if out_x.len() < out_count {
            return Err(SeriesError::OutputLength {
                expected: out_count,
                actual: out_x.len(),
            });
        }

        if n <= buckets {
            for i in 0..n {
                let mut lo = self.corners[0].1[i];
                let mut hi = lo;
                let mut lo_v = lo.sample_value();
                let mut hi_v = lo_v;

                for (_, ys) in &self.corners[1..] {
                    let y = ys[i];
                    let v = y.sample_value();

                    if v < lo_v {
                        lo = y;
                        lo_v = v;
                    }

                    if v > hi_v {
                        hi = y;
                        hi_v = v;
                    }
                }

                out_x[i] = self.axis[i];
                out_min[i] = lo;
                out_max[i] = hi;
            }

            return Ok(n);
        }

        let n_u128 = n as u128;
        let buckets_u128 = buckets as u128;

        for b in 0..buckets {
            let start = ((b as u128 * n_u128) / buckets_u128) as usize;
            let end = (((b + 1) as u128 * n_u128) / buckets_u128) as usize;

            let mut lo = self.corners[0].1[start];
            let mut hi = lo;
            let mut lo_v = lo.sample_value();
            let mut hi_v = lo_v;

            for (_, ys) in &self.corners {
                for &y in &ys[start..end] {
                    let v = y.sample_value();

                    if v < lo_v {
                        lo = y;
                        lo_v = v;
                    }

                    if v > hi_v {
                        hi = y;
                        hi_v = v;
                    }
                }
            }

            let rep_idx = usize::midpoint(start, end - 1);
            out_x[b] = self.axis[rep_idx];
            out_min[b] = lo;
            out_max[b] = hi;
        }

        Ok(buckets)
    }
}

impl<X: SampleValue, Y: SampleValue + Coordinate> CornerSeries<X, Y> {
    fn pointwise_mean_and_sigma(&self, index: usize) -> (f64, f64) {
        let count = self.corners.len();
        let m = count as f64;

        let mut mean_acc = Accumulator::<f64>::new();

        for (_, ys) in &self.corners {
            mean_acc.add(ys[index].into_si().to_f64());
        }

        let mean = mean_acc.total() / m;

        if count <= 1 {
            return (mean, 0.0);
        }

        let mut max_dev = 0.0_f64;

        for (_, ys) in &self.corners {
            let dev = Magnitude::abs(ys[index].into_si().to_f64() - mean);
            max_dev = max_dev.max(dev);
        }

        if max_dev == 0.0 || !max_dev.is_finite() {
            return (mean, if max_dev == 0.0 { 0.0 } else { f64::NAN });
        }

        let mut sq_acc = Accumulator::<f64>::new();
        let mut corr_acc = Accumulator::<f64>::new();

        for (_, ys) in &self.corners {
            let u = (ys[index].into_si().to_f64() - mean) / max_dev;
            sq_acc.add(u * u);
            corr_acc.add(u);
        }

        let corr = corr_acc.total();
        let sum_sq = (sq_acc.total() - (corr * corr) / m).max(0.0);
        let sigma = max_dev * Elementary::sqrt(sum_sq / ((count - 1) as f64));

        (mean, sigma)
    }

    /// Compute the pointwise unbiased sample standard deviation (`N - 1` denominator, or zero
    /// when `corner_count() == 1`) as a typed [`SharedTrace<X, Y>`].
    ///
    /// # Errors
    ///
    /// Returns [`SeriesError::InvalidTrace`] with [`TraceError::Shape`] if no corners have
    /// been added, or [`SeriesError::SampleRange`] if any computed standard deviation
    /// overflows `Y`.
    pub fn std_dev_trace(&self) -> Result<SharedTrace<X, Y>, SeriesError> {
        if self.corners.is_empty() {
            return Err(SeriesError::InvalidTrace(TraceError::Shape));
        }

        let n = self.axis.len();
        let mut out = Vec::with_capacity(n);

        for i in 0..n {
            let (_, sigma) = self.pointwise_mean_and_sigma(i);
            out.push(reconstruct_coordinate(sigma, i)?);
        }

        Ok(Trace::from_columns(Arc::clone(&self.axis), out)?)
    }

    /// Compute the pointwise `[mean - k * sigma, mean, mean + k * sigma]` statistical band
    /// across all corners.
    ///
    /// # Errors
    ///
    /// Returns [`SeriesError::InvalidTrace`] with [`TraceError::NonFinite`] if `k` is
    /// non-finite, [`TraceError::Outside`] if `k < 0.0`, [`TraceError::Shape`] if no
    /// corners have been added, or [`SeriesError::SampleRange`] if any bound overflows `Y`.
    pub fn sigma_band(&self, k: f64) -> Result<EnvelopeBand<X, Y>, SeriesError> {
        if !k.is_finite() {
            return Err(SeriesError::InvalidTrace(TraceError::NonFinite));
        }

        if k < 0.0 {
            return Err(SeriesError::InvalidTrace(TraceError::Outside));
        }

        if self.corners.is_empty() {
            return Err(SeriesError::InvalidTrace(TraceError::Shape));
        }

        let n = self.axis.len();
        let mut lower_vals = Vec::with_capacity(n);
        let mut center_vals = Vec::with_capacity(n);
        let mut upper_vals = Vec::with_capacity(n);

        for i in 0..n {
            let (mean, sigma) = self.pointwise_mean_and_sigma(i);
            let half = k * sigma;

            lower_vals.push(reconstruct_coordinate(mean - half, i)?);
            center_vals.push(reconstruct_coordinate(mean, i)?);
            upper_vals.push(reconstruct_coordinate(mean + half, i)?);
        }

        let lower = Trace::from_columns(Arc::clone(&self.axis), lower_vals)?;
        let center = Trace::from_columns(Arc::clone(&self.axis), center_vals)?;
        let upper = Trace::from_columns(Arc::clone(&self.axis), upper_vals)?;

        Ok(EnvelopeBand {
            lower,
            center,
            upper,
        })
    }
}
