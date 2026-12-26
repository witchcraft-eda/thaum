//! Hierarchical min/max level-of-detail (LOD) waveform zoom pyramid.
//!
//! [`WaveformPyramid`] precomputes hierarchical min/max envelope buckets over a validated
//! [`Trace`] so arbitrary viewport queries execute in $O(\log N + \text{target\_buckets})$ time
//! with zero heap allocations while preserving exact global and per-bucket extrema.

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use thaum::SampleValue;

use crate::{Trace, TraceError};

/// Summary of a contiguous raw-sample span at a coarse pyramid level.
///
/// Each bucket covers raw level-0 indices `start_index..end_index` (axis span
/// `[x_start, x_end]`) and records the exact minimum and maximum samples within that span.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PyramidBucket<X, Y> {
    /// Axis coordinate of the first raw sample covered by this bucket.
    pub x_start: X,
    /// Axis coordinate of the last raw sample covered by this bucket.
    pub x_end: X,
    /// Axis coordinate of the minimum sample inside this bucket.
    pub x_min: X,
    /// Minimum sample value inside this bucket.
    pub y_min: Y,
    /// Axis coordinate of the maximum sample inside this bucket.
    pub x_max: X,
    /// Maximum sample value inside this bucket.
    pub y_max: Y,
    /// Inclusive start index into level 0 (raw samples).
    pub start_index: usize,
    /// Exclusive end index into level 0 (raw samples).
    pub end_index: usize,
}

#[derive(Clone, Copy)]
struct Extrema<X, Y> {
    x_min: X,
    y_min: Y,
    min_v: f64,
    x_max: X,
    y_max: Y,
    max_v: f64,
}

impl<X: SampleValue, Y: SampleValue> Extrema<X, Y> {
    #[inline]
    fn from_sample(x: X, y: Y) -> Self {
        let v = y.sample_value();

        Self {
            x_min: x,
            y_min: y,
            min_v: v,
            x_max: x,
            y_max: y,
            max_v: v,
        }
    }

    #[inline]
    fn from_bucket(bucket: PyramidBucket<X, Y>) -> Self {
        Self {
            x_min: bucket.x_min,
            y_min: bucket.y_min,
            min_v: bucket.y_min.sample_value(),
            x_max: bucket.x_max,
            y_max: bucket.y_max,
            max_v: bucket.y_max.sample_value(),
        }
    }

    #[inline]
    fn merge_sample(&mut self, x: X, y: Y) {
        let v = y.sample_value();
        let xv = x.sample_value();

        if v < self.min_v || (v == self.min_v && xv < self.x_min.sample_value()) {
            self.min_v = v;
            self.x_min = x;
            self.y_min = y;
        }

        if v > self.max_v || (v == self.max_v && xv < self.x_max.sample_value()) {
            self.max_v = v;
            self.x_max = x;
            self.y_max = y;
        }
    }

    #[inline]
    fn merge_bucket(&mut self, bucket: PyramidBucket<X, Y>) {
        let b_min = bucket.y_min.sample_value();
        let b_min_x = bucket.x_min.sample_value();

        if b_min < self.min_v || (b_min == self.min_v && b_min_x < self.x_min.sample_value()) {
            self.min_v = b_min;
            self.x_min = bucket.x_min;
            self.y_min = bucket.y_min;
        }

        let b_max = bucket.y_max.sample_value();
        let b_max_x = bucket.x_max.sample_value();

        if b_max > self.max_v || (b_max == self.max_v && b_max_x < self.x_max.sample_value()) {
            self.max_v = b_max;
            self.x_max = bucket.x_max;
            self.y_max = bucket.y_max;
        }
    }
}

/// Multi-level hierarchical min/max zoom pyramid built over a validated waveform.
///
/// Level `0` stores the full-resolution raw samples (`Arc<[X]>`, `Arc<[Y]>`). Each coarser
/// level `k >= 1` merges `fanout` consecutive elements from level `k - 1` into exact
/// [`PyramidBucket`] summaries, enabling exact $O(\log N + \text{target\_buckets})$
/// viewport queries with zero heap allocations via [`Self::query_viewport_into`].
#[derive(Clone, Debug, PartialEq)]
pub struct WaveformPyramid<X, Y> {
    axis: Arc<[X]>,
    values: Arc<[Y]>,
    levels: Vec<Vec<PyramidBucket<X, Y>>>,
    fanout: usize,
}

fn build_levels<X: SampleValue, Y: SampleValue>(
    axis: &[X],
    values: &[Y],
    fanout: usize,
) -> Vec<Vec<PyramidBucket<X, Y>>> {
    let n = axis.len();
    let mut levels: Vec<Vec<PyramidBucket<X, Y>>> = Vec::new();

    // Level 1: group consecutive raw samples in chunks of `fanout`.
    let level1_count = n.div_ceil(fanout);
    let mut level1 = Vec::with_capacity(level1_count);

    for chunk_idx in 0..level1_count {
        let start = chunk_idx * fanout;
        let end = (start + fanout).min(n);

        let mut ext = Extrema::from_sample(axis[start], values[start]);

        for idx in (start + 1)..end {
            ext.merge_sample(axis[idx], values[idx]);
        }

        level1.push(PyramidBucket {
            x_start: axis[start],
            x_end: axis[end - 1],
            x_min: ext.x_min,
            y_min: ext.y_min,
            x_max: ext.x_max,
            y_max: ext.y_max,
            start_index: start,
            end_index: end,
        });
    }

    levels.push(level1);

    // Coarser levels: merge `fanout` consecutive buckets until a single root bucket remains.
    while let Some(prev) = levels.last() {
        if prev.len() <= 1 {
            break;
        }

        let next_count = prev.len().div_ceil(fanout);
        let mut next = Vec::with_capacity(next_count);

        for chunk_idx in 0..next_count {
            let start = chunk_idx * fanout;
            let end = (start + fanout).min(prev.len());

            let first = prev[start];
            let last = prev[end - 1];
            let mut ext = Extrema::from_bucket(first);

            for &bucket in &prev[(start + 1)..end] {
                ext.merge_bucket(bucket);
            }

            next.push(PyramidBucket {
                x_start: first.x_start,
                x_end: last.x_end,
                x_min: ext.x_min,
                y_min: ext.y_min,
                x_max: ext.x_max,
                y_max: ext.y_max,
                start_index: first.start_index,
                end_index: last.end_index,
            });
        }

        levels.push(next);
    }

    levels
}

impl<X: SampleValue, Y: SampleValue> WaveformPyramid<X, Y> {
    /// Build a zoom pyramid from an already-validated [`Trace`] with the requested `fanout`.
    ///
    /// # Errors
    ///
    /// Returns [`TraceError::Shape`] if `fanout < 2`.
    pub fn from_trace<A, B>(trace: &Trace<X, Y, A, B>, fanout: usize) -> Result<Self, TraceError>
    where
        A: AsRef<[X]>,
        B: AsRef<[Y]>,
    {
        if fanout < 2 {
            return Err(TraceError::Shape);
        }

        let axis: Arc<[X]> = Arc::from(trace.axis());
        let values: Arc<[Y]> = Arc::from(trace.values());
        let levels = build_levels(&axis, &values, fanout);

        Ok(Self {
            axis,
            values,
            levels,
            fanout,
        })
    }

    /// Build a zoom pyramid from borrowed `axis` and `values` slices after validating them.
    ///
    /// # Errors
    ///
    /// Returns [`TraceError::Shape`] if `fanout < 2`, or another [`TraceError`] if `axis`
    /// and `values` fail trace validation.
    pub fn from_slices(axis: &[X], values: &[Y], fanout: usize) -> Result<Self, TraceError> {
        if fanout < 2 {
            return Err(TraceError::Shape);
        }

        let trace = Trace::from_slices(axis, values)?;

        Self::from_trace(&trace, fanout)
    }

    /// Build a zoom pyramid from owned `axis` and `values` vectors after validating them.
    ///
    /// # Errors
    ///
    /// Returns [`TraceError::Shape`] if `fanout < 2`, or another [`TraceError`] if `axis`
    /// and `values` fail trace validation.
    pub fn new(axis: Vec<X>, values: Vec<Y>, fanout: usize) -> Result<Self, TraceError> {
        if fanout < 2 {
            return Err(TraceError::Shape);
        }

        Trace::from_slices(&axis, &values)?;

        let axis: Arc<[X]> = Arc::from(axis);
        let values: Arc<[Y]> = Arc::from(values);
        let levels = build_levels(&axis, &values, fanout);

        Ok(Self {
            axis,
            values,
            levels,
            fanout,
        })
    }

    /// Build a zoom pyramid from already-shared `Arc<[X]>` and `Arc<[Y]>` buffers.
    ///
    /// # Errors
    ///
    /// Returns [`TraceError::Shape`] if `fanout < 2`, or another [`TraceError`] if `axis`
    /// and `values` fail trace validation.
    pub fn from_shared(
        axis: Arc<[X]>,
        values: Arc<[Y]>,
        fanout: usize,
    ) -> Result<Self, TraceError> {
        if fanout < 2 {
            return Err(TraceError::Shape);
        }

        Trace::from_slices(&axis, &values)?;

        let levels = build_levels(&axis, &values, fanout);

        Ok(Self {
            axis,
            values,
            levels,
            fanout,
        })
    }

    /// Branching factor between consecutive pyramid levels (always `>= 2`).
    #[inline]
    pub fn fanout(&self) -> usize {
        self.fanout
    }

    /// Total number of levels in the pyramid, including level `0` (raw samples).
    #[inline]
    pub fn level_count(&self) -> usize {
        1 + self.levels.len()
    }

    /// Number of raw samples stored at level `0`.
    #[inline]
    pub fn len(&self) -> usize {
        self.axis.len()
    }

    /// Always `false` for a valid pyramid.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.axis.is_empty()
    }

    /// Inclusive `(x_first, x_last)` domain of the full waveform.
    #[inline]
    pub fn domain(&self) -> (X, X) {
        (self.axis[0], self.axis[self.axis.len() - 1])
    }

    /// Borrow the full-resolution level-0 axis coordinates.
    #[inline]
    pub fn axis(&self) -> &[X] {
        &self.axis
    }

    /// Borrow the full-resolution level-0 sample values.
    #[inline]
    pub fn values(&self) -> &[Y] {
        &self.values
    }

    /// Clone the `Arc` handle to the full-resolution level-0 axis coordinates.
    #[inline]
    pub fn shared_axis(&self) -> Arc<[X]> {
        Arc::clone(&self.axis)
    }

    /// Clone the `Arc` handle to the full-resolution level-0 sample values.
    #[inline]
    pub fn shared_values(&self) -> Arc<[Y]> {
        Arc::clone(&self.values)
    }

    /// Number of samples (for level `0`) or buckets (for coarse level `>= 1`), or `None` if
    /// `level >= self.level_count()`.
    pub fn level_len(&self, level: usize) -> Option<usize> {
        if level == 0 {
            Some(self.axis.len())
        } else {
            self.levels.get(level - 1).map(Vec::len)
        }
    }

    /// Borrow the precomputed [`PyramidBucket`] slice for coarse `level >= 1`.
    ///
    /// Returns `None` for level `0` (which stores raw samples via [`Self::axis`] and
    /// [`Self::values`]) or when `level >= self.level_count()`.
    pub fn level_buckets(&self, level: usize) -> Option<&[PyramidBucket<X, Y>]> {
        if level == 0 {
            None
        } else {
            self.levels.get(level - 1).map(Vec::as_slice)
        }
    }

    /// Materialize a specific pyramid `level` as ascending `(x, y)` min/max envelope samples
    /// directly into caller-owned slices with zero heap allocations.
    ///
    /// Level `0` copies all raw samples verbatim. Each coarse level `level >= 1` emits each
    /// bucket's `(x_min, y_min)` and `(x_max, y_max)` in ascending axis order (emitting once
    /// when both coincide). Validation runs before any writes.
    ///
    /// # Errors
    ///
    /// Returns [`TraceError::Outside`] if `level >= self.level_count()`, or
    /// [`TraceError::SampleCount`] if `out_x.len() != out_y.len()` or either output buffer
    /// is smaller than the number of points produced by `level`.
    pub fn decimate_level_into(
        &self,
        level: usize,
        out_x: &mut [X],
        out_y: &mut [Y],
    ) -> Result<usize, TraceError> {
        if out_x.len() != out_y.len() {
            return Err(TraceError::SampleCount {
                expected: out_x.len(),
                actual: out_y.len(),
            });
        }

        if level == 0 {
            let n = self.axis.len();

            if out_x.len() < n {
                return Err(TraceError::SampleCount {
                    expected: n,
                    actual: out_x.len(),
                });
            }

            out_x[..n].copy_from_slice(&self.axis);
            out_y[..n].copy_from_slice(&self.values);

            return Ok(n);
        }

        let buckets = self.levels.get(level - 1).ok_or(TraceError::Outside)?;

        let mut needed = 0usize;

        for bucket in buckets {
            needed += if bucket.x_min.sample_value() == bucket.x_max.sample_value() {
                1
            } else {
                2
            };
        }

        if out_x.len() < needed {
            return Err(TraceError::SampleCount {
                expected: needed,
                actual: out_x.len(),
            });
        }

        let mut written = 0usize;

        for bucket in buckets {
            let min_x = bucket.x_min.sample_value();
            let max_x = bucket.x_max.sample_value();

            if min_x == max_x {
                out_x[written] = bucket.x_min;
                out_y[written] = bucket.y_min;
                written += 1;
            } else if min_x < max_x {
                out_x[written] = bucket.x_min;
                out_y[written] = bucket.y_min;
                out_x[written + 1] = bucket.x_max;
                out_y[written + 1] = bucket.y_max;
                written += 2;
            } else {
                out_x[written] = bucket.x_max;
                out_y[written] = bucket.y_max;
                out_x[written + 1] = bucket.x_min;
                out_y[written + 1] = bucket.y_min;
                written += 2;
            }
        }

        Ok(written)
    }

    /// Query the exact min/max envelope over an arbitrary viewport `[x_min, x_max]` into
    /// caller-owned slices with zero heap allocations.
    ///
    /// All raw samples inside `[x_min, x_max]` are partitioned into at most `target_buckets`
    /// contiguous intervals. When the viewport contains at most `2 * target_buckets` raw
    /// samples, every sample in `[x_min, x_max]` is copied verbatim. Otherwise each bucket
    /// emits its exact `(x_min, y_min)` and `(x_max, y_max)` in strictly ascending axis order,
    /// guaranteeing 100% exact containment of the raw minimum, maximum, and every single-sample
    /// glitch inside `[x_min, x_max]`.
    ///
    /// Validation runs before any writes, leaving `out_x` and `out_y` untouched on error.
    /// Returns the exact number of `(x, y)` pairs written.
    ///
    /// # Errors
    ///
    /// Returns [`TraceError::Shape`] if `target_buckets == 0`, [`TraceError::NonFinite`] if
    /// `x_min` or `x_max` is non-finite, [`TraceError::Outside`] if `x_min > x_max`, or
    /// [`TraceError::SampleCount`] if `out_x.len() != out_y.len()` or the output slices are
    /// smaller than `raw_count.min(2 * target_buckets)`.
    pub fn query_viewport_into(
        &self,
        x_min: X,
        x_max: X,
        target_buckets: usize,
        out_x: &mut [X],
        out_y: &mut [Y],
    ) -> Result<usize, TraceError> {
        if target_buckets == 0 {
            return Err(TraceError::Shape);
        }

        if out_x.len() != out_y.len() {
            return Err(TraceError::SampleCount {
                expected: out_x.len(),
                actual: out_y.len(),
            });
        }

        let x_lo = x_min.sample_value();
        let x_hi = x_max.sample_value();

        if !x_lo.is_finite() || !x_hi.is_finite() {
            return Err(TraceError::NonFinite);
        }

        if x_lo > x_hi {
            return Err(TraceError::Outside);
        }

        let raw_start = self.axis.partition_point(|x| x.sample_value() < x_lo);
        let raw_end = self.axis.partition_point(|x| x.sample_value() <= x_hi);
        let raw_count = raw_end.saturating_sub(raw_start);

        let max_points = target_buckets.saturating_mul(2);
        let capacity_needed = raw_count.min(max_points);

        if out_x.len() < capacity_needed {
            return Err(TraceError::SampleCount {
                expected: capacity_needed,
                actual: out_x.len(),
            });
        }

        if raw_count == 0 {
            return Ok(0);
        }

        if raw_count <= max_points {
            out_x[..raw_count].copy_from_slice(&self.axis[raw_start..raw_end]);
            out_y[..raw_count].copy_from_slice(&self.values[raw_start..raw_end]);

            return Ok(raw_count);
        }

        // When zoomed tightly enough that each bucket spans only a few raw samples,
        // delegate directly to `Trace::decimate_minmax_lod_into` on level 0.
        if raw_count <= target_buckets.saturating_mul(self.fanout.saturating_mul(2)) {
            let sub = Trace::from_slices(
                &self.axis[raw_start..raw_end],
                &self.values[raw_start..raw_end],
            )?;

            return sub.decimate_minmax_lod_into(target_buckets, out_x, out_y);
        }

        let raw_count_u128 = raw_count as u128;
        let buckets_u128 = target_buckets as u128;
        let mut written = 0usize;

        for b in 0..target_buckets {
            let s_b = raw_start + ((b as u128 * raw_count_u128) / buckets_u128) as usize;
            let e_b = raw_start + (((b + 1) as u128 * raw_count_u128) / buckets_u128) as usize;

            let ext = self.range_extrema(s_b, e_b);
            let min_x = ext.x_min.sample_value();
            let max_x = ext.x_max.sample_value();

            if min_x == max_x {
                out_x[written] = ext.x_min;
                out_y[written] = ext.y_min;
                written += 1;
            } else if min_x < max_x {
                out_x[written] = ext.x_min;
                out_y[written] = ext.y_min;
                out_x[written + 1] = ext.x_max;
                out_y[written + 1] = ext.y_max;
                written += 2;
            } else {
                out_x[written] = ext.x_max;
                out_y[written] = ext.y_max;
                out_x[written + 1] = ext.x_min;
                out_y[written + 1] = ext.y_min;
                written += 2;
            }
        }

        Ok(written)
    }

    /// Convenience wrapper around [`Self::query_viewport_into`] that allocates and returns
    /// owned `(xs, ys)` vectors sized to the exact number of emitted points.
    ///
    /// # Errors
    ///
    /// Returns [`TraceError::Shape`] if `target_buckets == 0`, [`TraceError::NonFinite`] if
    /// `x_min` or `x_max` is non-finite, or [`TraceError::Outside`] if `x_min > x_max`.
    pub fn query_viewport(
        &self,
        x_min: X,
        x_max: X,
        target_buckets: usize,
    ) -> Result<(Vec<X>, Vec<Y>), TraceError> {
        if target_buckets == 0 {
            return Err(TraceError::Shape);
        }

        let x_lo = x_min.sample_value();
        let x_hi = x_max.sample_value();

        if !x_lo.is_finite() || !x_hi.is_finite() {
            return Err(TraceError::NonFinite);
        }

        if x_lo > x_hi {
            return Err(TraceError::Outside);
        }

        let raw_start = self.axis.partition_point(|x| x.sample_value() < x_lo);
        let raw_end = self.axis.partition_point(|x| x.sample_value() <= x_hi);
        let raw_count = raw_end.saturating_sub(raw_start);

        if raw_count == 0 {
            return Ok((Vec::new(), Vec::new()));
        }

        let cap = raw_count.min(target_buckets.saturating_mul(2));
        let mut out_x = vec![self.axis[raw_start]; cap];
        let mut out_y = vec![self.values[raw_start]; cap];

        let written =
            self.query_viewport_into(x_min, x_max, target_buckets, &mut out_x, &mut out_y)?;
        out_x.truncate(written);
        out_y.truncate(written);

        Ok((out_x, out_y))
    }

    /// Compute the exact `(x_min, y_min)` and `(x_max, y_max)` over raw index range `lo..hi`
    /// (`lo < hi`) by climbing the fanout-`k` bucket tree bottom-up in $O(k \log_k (hi - lo))$.
    fn range_extrema(&self, lo: usize, hi: usize) -> Extrema<X, Y> {
        debug_assert!(lo < hi && hi <= self.axis.len());

        let k = self.fanout;
        let threshold = k.saturating_mul(2);
        let mut acc: Option<Extrema<X, Y>> = None;

        let mut l = lo;
        let mut r = hi;

        // Level 0 (raw samples).
        if r - l <= threshold || self.levels.is_empty() {
            let mut ext = Extrema::from_sample(self.axis[l], self.values[l]);

            for idx in (l + 1)..r {
                ext.merge_sample(self.axis[idx], self.values[idx]);
            }

            return ext;
        }

        let next_l = l.div_ceil(k) * k;
        let prev_r = (r / k) * k;

        for idx in l..next_l {
            match &mut acc {
                Some(ext) => ext.merge_sample(self.axis[idx], self.values[idx]),
                None => acc = Some(Extrema::from_sample(self.axis[idx], self.values[idx])),
            }
        }

        for idx in prev_r..r {
            match &mut acc {
                Some(ext) => ext.merge_sample(self.axis[idx], self.values[idx]),
                None => acc = Some(Extrema::from_sample(self.axis[idx], self.values[idx])),
            }
        }

        l = next_l / k;
        r = prev_r / k;

        // Coarse levels 1..=self.levels.len().
        for (level_idx, buckets) in self.levels.iter().enumerate() {
            if l >= r {
                break;
            }

            let is_top = level_idx + 1 == self.levels.len();

            if r - l <= threshold || is_top {
                for &bucket in &buckets[l..r] {
                    match &mut acc {
                        Some(ext) => ext.merge_bucket(bucket),
                        None => acc = Some(Extrema::from_bucket(bucket)),
                    }
                }

                break;
            }

            let next_l = l.div_ceil(k) * k;
            let prev_r = (r / k) * k;

            for &bucket in &buckets[l..next_l] {
                match &mut acc {
                    Some(ext) => ext.merge_bucket(bucket),
                    None => acc = Some(Extrema::from_bucket(bucket)),
                }
            }

            for &bucket in &buckets[prev_r..r] {
                match &mut acc {
                    Some(ext) => ext.merge_bucket(bucket),
                    None => acc = Some(Extrema::from_bucket(bucket)),
                }
            }

            l = next_l / k;
            r = prev_r / k;
        }

        acc.expect("non-empty index interval always produces extrema")
    }
}
