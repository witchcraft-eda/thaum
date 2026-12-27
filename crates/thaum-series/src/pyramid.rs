//! Hierarchical 4-tuple `(first, min, max, last)` level-of-detail (LOD) waveform zoom pyramid.
//!
//! [`WaveformPyramid`] precomputes hierarchical 4-tuple envelope buckets over a validated
//! [`Trace`] so arbitrary viewport queries execute in $O(\log N + \text{target\_columns})$ time
//! with zero heap allocations while preserving exact global extrema, every single-sample glitch,
//! and continuous inter-column edge transitions (`col[k - 1].y_last` -> `col[k].y_first`).

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

#[cfg(target_arch = "x86_64")]
use thaum::RawSampleSlice;
use thaum::SampleValue;

use crate::trace::decimate_minmax_lod_slices;
use crate::{Trace, TraceError};

#[cfg(target_arch = "x86_64")]
const PYRAMID_CHUNK_BATCH: usize = 64;

/// Summary of a contiguous raw-sample span at a coarse pyramid level.
///
/// Each bucket covers raw level-0 indices `start_index..end_index` (axis span
/// `[x_start, x_end]`) and records the exact 4-tuple `(first, min, max, last)` envelope
/// within that span.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PyramidBucket<X, Y> {
    /// Axis coordinate of the first raw sample covered by this bucket.
    pub x_start: X,
    /// Value of the first raw sample covered by this bucket.
    pub y_first: Y,
    /// Axis coordinate of the minimum sample inside this bucket.
    pub x_min: X,
    /// Minimum sample value inside this bucket.
    pub y_min: Y,
    /// Axis coordinate of the maximum sample inside this bucket.
    pub x_max: X,
    /// Maximum sample value inside this bucket.
    pub y_max: Y,
    /// Axis coordinate of the last raw sample covered by this bucket.
    pub x_end: X,
    /// Value of the last raw sample covered by this bucket.
    pub y_last: Y,
    /// Inclusive start index into level 0 (raw samples).
    pub start_index: usize,
    /// Exclusive end index into level 0 (raw samples).
    pub end_index: usize,
}

/// Exact 4-tuple `(first, min, max, last)` envelope for one viewport pixel column.
///
/// Columns returned by [`WaveformPyramid::query_columns_into`] partition the visible level-0
/// samples contiguously without gaps or overlap, so connecting `col[k - 1].y_last` to
/// `col[k].y_first` bridges every fast-slew inter-column edge while `[y_min, y_max]`
/// encloses every intra-column excursion and single-sample glitch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EnvelopeColumn<X, Y> {
    /// Axis coordinate of the first raw sample in this column.
    pub x_first: X,
    /// Entry sample value of this column.
    pub y_first: Y,
    /// Axis coordinate of the minimum sample inside this column.
    pub x_min: X,
    /// Minimum sample value inside this column.
    pub y_min: Y,
    /// Axis coordinate of the maximum sample inside this column.
    pub x_max: X,
    /// Maximum sample value inside this column.
    pub y_max: Y,
    /// Axis coordinate of the last raw sample in this column.
    pub x_last: X,
    /// Exit sample value of this column.
    pub y_last: Y,
    /// Number of raw level-0 samples aggregated into this column.
    pub sample_count: usize,
}

impl<X: Copy, Y: Copy> EnvelopeColumn<X, Y> {
    /// Construct a single-sample envelope column where `first`, `min`, `max`, and `last`
    /// all equal `(x, y)` and `sample_count == 1`.
    #[inline]
    pub const fn single(x: X, y: Y) -> Self {
        Self {
            x_first: x,
            y_first: y,
            x_min: x,
            y_min: y,
            x_max: x,
            y_max: y,
            x_last: x,
            y_last: y,
            sample_count: 1,
        }
    }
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

    /// Merge a bucket that is strictly to the right of all previously merged buckets.
    /// Since `axis` is strictly increasing, ties always keep the earlier (smaller `x`) sample.
    #[inline(always)]
    fn merge_bucket_ascending(&mut self, bucket: PyramidBucket<X, Y>) {
        let b_min = bucket.y_min.sample_value();

        if b_min < self.min_v {
            self.min_v = b_min;
            self.x_min = bucket.x_min;
            self.y_min = bucket.y_min;
        }

        let b_max = bucket.y_max.sample_value();

        if b_max > self.max_v {
            self.max_v = b_max;
            self.x_max = bucket.x_max;
            self.y_max = bucket.y_max;
        }
    }
}

/// Multi-level hierarchical 4-tuple `(first, min, max, last)` zoom pyramid built over a
/// validated waveform.
///
/// Level `0` stores the full-resolution raw samples (`Arc<[X]>`, `Arc<[Y]>`). Each coarser
/// level `k >= 1` merges `fanout` consecutive elements from level `k - 1` into exact 4-tuple
/// [`PyramidBucket`] summaries, enabling exact $O(\log N + \text{target\_columns})$ viewport
/// queries with zero heap allocations via [`Self::query_columns_into`],
/// [`Self::query_polyline_4tuple_into`], and [`Self::query_viewport_into`].
#[derive(Clone, Debug, PartialEq)]
pub struct WaveformPyramid<X, Y> {
    axis: Arc<[X]>,
    values: Arc<[Y]>,
    levels: Vec<Vec<PyramidBucket<X, Y>>>,
    fanout: usize,
}

/// Returns `+0.0` for every finite `f64` and `NaN` for `±Inf` or `NaN` using a single FP
/// `fsub` instruction so finiteness checks stay in SIMD vector registers without branches.
#[inline(always)]
#[allow(clippy::eq_op)]
fn finite_zero(x: f64) -> f64 {
    x - x
}

/// Pinpoint the earliest index inside `slice` whose `sample_value()` equals `target`.
#[inline]
fn find_first_equal<Y: SampleValue>(slice: &[Y], target: f64) -> usize {
    for (idx, item) in slice.iter().enumerate() {
        if item.sample_value() == target {
            return idx;
        }
    }

    0
}

/// Scan a contiguous level-0 value chunk with 4-way NEON-vectorizable `fminnm`/`fmaxnm`
/// over 16-sample (128-byte cache-line) tiles, tracking only the earliest winning tile for
/// `min` and `max` and pinpointing exact earliest indices inside a single 16-sample tile.
///
/// When `CHECK_FINITE` is `true`, simultaneously checks every element for `NaN`/`±Inf` in the
/// same pass (zero extra memory pass over `values`), returning `None` if any sample is non-finite.
#[inline]
fn chunk_extrema_indices<Y: SampleValue, const CHECK_FINITE: bool>(
    chunk: &[Y],
) -> Option<(usize, usize)> {
    #[cfg(target_arch = "x86_64")]
    if let Some(raw) = Y::raw_sample_slice(chunk) {
        return match raw {
            RawSampleSlice::F64(s) => {
                if CHECK_FINITE && !thaum_simd::all_finite(s) {
                    return None;
                }
                thaum_simd::__argmin_argmax_f64(s)
            }
            RawSampleSlice::F32(s) => {
                if CHECK_FINITE && !thaum_simd::all_finite(s) {
                    return None;
                }
                thaum_simd::__argmin_argmax_f32(s)
            }
        };
    }

    let len = chunk.len();
    let v0 = chunk[0].sample_value();

    if len == 1 {
        if CHECK_FINITE && !v0.is_finite() {
            return None;
        }

        return Some((0, 0));
    }

    if len < 16 {
        let mut min_v = v0;
        let mut max_v = v0;
        let mut min_rel = 0_usize;
        let mut max_rel = 0_usize;
        let mut all_finite = !CHECK_FINITE || v0.is_finite();

        for (idx, item) in chunk.iter().enumerate().skip(1) {
            let v = item.sample_value();

            if CHECK_FINITE {
                all_finite &= v.is_finite();
            }

            if v < min_v {
                min_v = v;
                min_rel = idx;
            }

            if v > max_v {
                max_v = v;
                max_rel = idx;
            }
        }

        if CHECK_FINITE && !all_finite {
            return None;
        }

        return Some((min_rel, max_rel));
    }

    let mut best_min = f64::INFINITY;
    let mut best_max = f64::NEG_INFINITY;
    let mut min_tile = 0_usize;
    let mut max_tile = 0_usize;
    let mut finite_acc = [0.0_f64; 4];

    let (tiles, rem) = chunk.as_chunks::<16>();

    for (tile_idx, tile) in tiles.iter().enumerate() {
        let mut lo = [
            tile[0].sample_value(),
            tile[1].sample_value(),
            tile[2].sample_value(),
            tile[3].sample_value(),
        ];
        let mut hi = lo;

        if CHECK_FINITE {
            for k in 0..4 {
                finite_acc[k] += finite_zero(lo[k]);
            }
        }

        for row in 1..4 {
            let base = row * 4;
            let v = [
                tile[base].sample_value(),
                tile[base + 1].sample_value(),
                tile[base + 2].sample_value(),
                tile[base + 3].sample_value(),
            ];

            for k in 0..4 {
                lo[k] = lo[k].min(v[k]);
                hi[k] = hi[k].max(v[k]);
            }

            if CHECK_FINITE {
                for k in 0..4 {
                    finite_acc[k] += finite_zero(v[k]);
                }
            }
        }

        let tile_min = lo[0].min(lo[1]).min(lo[2].min(lo[3]));
        let tile_max = hi[0].max(hi[1]).max(hi[2].max(hi[3]));
        let tile_start = tile_idx * 16;

        if tile_min < best_min {
            best_min = tile_min;
            min_tile = tile_start;
        }

        if tile_max > best_max {
            best_max = tile_max;
            max_tile = tile_start;
        }
    }

    if CHECK_FINITE && (finite_acc[0] + finite_acc[1] + finite_acc[2] + finite_acc[3]) != 0.0 {
        return None;
    }

    let mut min_rel = min_tile + find_first_equal(&chunk[min_tile..min_tile + 16], best_min);
    let mut max_rel = max_tile + find_first_equal(&chunk[max_tile..max_tile + 16], best_max);

    if !rem.is_empty() {
        let rem_base = tiles.len() * 16;

        for (j, item) in rem.iter().enumerate() {
            let v = item.sample_value();

            if CHECK_FINITE && !v.is_finite() {
                return None;
            }

            if v < best_min {
                best_min = v;
                min_rel = rem_base + j;
            }

            if v > best_max {
                best_max = v;
                max_rel = rem_base + j;
            }
        }
    }

    Some((min_rel, max_rel))
}

/// Fast branchless SIMD-vectorizable validation of `axis` (len >= 2, matching lengths, finite
/// endpoints and span, strictly increasing everywhere). On any failure, callers fall back to
/// [`Trace::from_slices`] so the exact [`TraceError`] variant and index are preserved verbatim.
#[inline]
fn fast_axis_valid<X: SampleValue, Y: SampleValue>(axis: &[X], values: &[Y]) -> bool {
    let n = axis.len();
    if n < 2 || n != values.len() {
        return false;
    }

    #[cfg(target_arch = "x86_64")]
    if let Some(raw_axis) = X::raw_sample_slice(axis) {
        return match raw_axis {
            RawSampleSlice::F64(s) => thaum_simd::__is_strictly_increasing_finite_f64(s),
            RawSampleSlice::F32(s) => thaum_simd::__is_strictly_increasing_finite_f32(s),
        };
    }

    let first = axis[0].sample_value();
    let last = axis[n - 1].sample_value();
    if !first.is_finite() || !last.is_finite() || !(last - first).is_finite() {
        return false;
    }

    let mut ok = true;
    let mut prev = first;
    let (blocks, rem) = axis[1..].as_chunks::<8>();

    for b in blocks {
        let a0 = b[0].sample_value();
        let a1 = b[1].sample_value();
        let a2 = b[2].sample_value();
        let a3 = b[3].sample_value();
        let a4 = b[4].sample_value();
        let a5 = b[5].sample_value();
        let a6 = b[6].sample_value();
        let a7 = b[7].sample_value();

        ok &= (prev < a0)
            & (a0 < a1)
            & (a1 < a2)
            & (a2 < a3)
            & (a3 < a4)
            & (a4 < a5)
            & (a5 < a6)
            & (a6 < a7);
        prev = a7;
    }

    for item in rem {
        let v = item.sample_value();
        ok &= prev < v;
        prev = v;
    }

    ok
}

fn build_levels<X: SampleValue, Y: SampleValue, const CHECK_FINITE: bool>(
    axis: &[X],
    values: &[Y],
    fanout: usize,
) -> Option<Vec<Vec<PyramidBucket<X, Y>>>> {
    let n = axis.len();
    let mut levels: Vec<Vec<PyramidBucket<X, Y>>> = Vec::new();

    // Level 1: group consecutive raw samples in chunks of `fanout`.
    // On `x86_64`, dispatch batched runtime AVX-512F / AVX2 `argmin_argmax_chunks` kernels
    // (with a fused SIMD `all_finite` guard when `CHECK_FINITE` is enabled).
    // On `aarch64` and non-raw sample types, run the 4-way NEON-vectorizable 128-byte tile loop.
    let level1_count = n.div_ceil(fanout);
    let mut level1 = Vec::with_capacity(level1_count);

    #[cfg(target_arch = "x86_64")]
    let used_x86_fast_path = if let Some(raw_slice) = Y::raw_sample_slice(values) {
        let mut pairs = [(0usize, 0usize); PYRAMID_CHUNK_BATCH];
        let mut chunk_idx = 0usize;

        while chunk_idx < level1_count {
            let batch_chunks = (level1_count - chunk_idx).min(PYRAMID_CHUNK_BATCH);
            let sample_start = chunk_idx * fanout;
            let sample_end = ((chunk_idx + batch_chunks) * fanout).min(n);

            if CHECK_FINITE {
                let finite = match raw_slice {
                    RawSampleSlice::F64(raw_y) => thaum_simd::__argmin_argmax_chunks_f64_checked(
                        &raw_y[sample_start..sample_end],
                        fanout,
                        sample_start,
                        &mut pairs[..batch_chunks],
                    ),
                    RawSampleSlice::F32(raw_y) => thaum_simd::__argmin_argmax_chunks_f32_checked(
                        &raw_y[sample_start..sample_end],
                        fanout,
                        sample_start,
                        &mut pairs[..batch_chunks],
                    ),
                };
                if !finite {
                    return None;
                }
            } else {
                match raw_slice {
                    RawSampleSlice::F64(raw_y) => {
                        thaum_simd::__argmin_argmax_chunks_f64(
                            &raw_y[sample_start..sample_end],
                            fanout,
                            sample_start,
                            &mut pairs[..batch_chunks],
                        );
                    }
                    RawSampleSlice::F32(raw_y) => {
                        thaum_simd::__argmin_argmax_chunks_f32(
                            &raw_y[sample_start..sample_end],
                            fanout,
                            sample_start,
                            &mut pairs[..batch_chunks],
                        );
                    }
                }
            }

            level1.extend(pairs[..batch_chunks].iter().enumerate().map(
                |(local_c, &(min_idx, max_idx))| {
                    let start = sample_start + local_c * fanout;
                    let end = (start + fanout).min(n);

                    PyramidBucket {
                        x_start: axis[start],
                        y_first: values[start],
                        x_min: axis[min_idx],
                        y_min: values[min_idx],
                        x_max: axis[max_idx],
                        y_max: values[max_idx],
                        x_end: axis[end - 1],
                        y_last: values[end - 1],
                        start_index: start,
                        end_index: end,
                    }
                },
            ));

            chunk_idx += batch_chunks;
        }

        true
    } else {
        false
    };

    #[cfg(not(target_arch = "x86_64"))]
    let used_x86_fast_path = false;

    if !used_x86_fast_path {
        for chunk_idx in 0..level1_count {
            let start = chunk_idx * fanout;
            let end = (start + fanout).min(n);

            let (min_rel, max_rel) = chunk_extrema_indices::<Y, CHECK_FINITE>(&values[start..end])?;
            let min_idx = start + min_rel;
            let max_idx = start + max_rel;

            level1.push(PyramidBucket {
                x_start: axis[start],
                y_first: values[start],
                x_min: axis[min_idx],
                y_min: values[min_idx],
                x_max: axis[max_idx],
                y_max: values[max_idx],
                x_end: axis[end - 1],
                y_last: values[end - 1],
                start_index: start,
                end_index: end,
            });
        }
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
                ext.merge_bucket_ascending(bucket);
            }

            next.push(PyramidBucket {
                x_start: first.x_start,
                y_first: first.y_first,
                x_min: ext.x_min,
                y_min: ext.y_min,
                x_max: ext.x_max,
                y_max: ext.y_max,
                x_end: last.x_end,
                y_last: last.y_last,
                start_index: first.start_index,
                end_index: last.end_index,
            });
        }

        levels.push(next);
    }

    Some(levels)
}

/// Construct coarse pyramid levels `1..` directly from borrowed `axis` and `values` slices
/// using the SIMD 128-byte-tile builder and fused validation without cloning level-0 arrays
/// into `Arc<[_]>`.
pub(crate) fn build_coarse_levels_borrowed<X: SampleValue, Y: SampleValue>(
    axis: &[X],
    values: &[Y],
    fanout: usize,
) -> Result<Vec<Vec<PyramidBucket<X, Y>>>, TraceError> {
    if fanout < 2 {
        return Err(TraceError::Shape);
    }

    if !fast_axis_valid(axis, values) {
        Trace::from_slices(axis, values)?;
    }

    let Some(levels) = build_levels::<X, Y, true>(axis, values, fanout) else {
        Trace::from_slices(axis, values)?;
        unreachable!("Trace::from_slices rejects non-finite values");
    };

    Ok(levels)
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
        let levels = build_levels::<X, Y, false>(&axis, &values, fanout)
            .expect("Trace values are already validated finite");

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
        let levels = build_coarse_levels_borrowed(axis, values, fanout)?;
        let axis: Arc<[X]> = Arc::from(axis);
        let values: Arc<[Y]> = Arc::from(values);

        Ok(Self {
            axis,
            values,
            levels,
            fanout,
        })
    }

    /// Build a zoom pyramid from owned `axis` and `values` vectors after validating them.
    ///
    /// # Errors
    ///
    /// Returns [`TraceError::Shape`] if `fanout < 2`, or another [`TraceError`] if `axis`
    /// and `values` fail trace validation.
    pub fn new(axis: Vec<X>, values: Vec<Y>, fanout: usize) -> Result<Self, TraceError> {
        let levels = build_coarse_levels_borrowed(&axis, &values, fanout)?;
        let axis: Arc<[X]> = Arc::from(axis);
        let values: Arc<[Y]> = Arc::from(values);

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
        let levels = build_coarse_levels_borrowed(&axis, &values, fanout)?;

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
        // delegate directly to `decimate_minmax_lod_slices` on already-validated level 0.
        if raw_count <= target_buckets.saturating_mul(self.fanout.saturating_mul(2)) {
            return decimate_minmax_lod_slices(
                &self.axis[raw_start..raw_end],
                &self.values[raw_start..raw_end],
                target_buckets,
                out_x,
                out_y,
            );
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

    /// Query exact 4-tuple `(first, min, max, last)` envelope columns over an arbitrary
    /// viewport `[x_min, x_max]` directly into caller-owned storage with zero heap allocations.
    ///
    /// Level-0 samples inside `[x_min, x_max]` are partitioned into
    /// `raw_count.min(target_columns)` contiguous non-empty columns. Each column records its
    /// exact entry sample `(x_first, y_first)`, exact extrema `(x_min, y_min)` and
    /// `(x_max, y_max)` queried in $O(\log N)$ via the precomputed bucket tree, and exact exit
    /// sample `(x_last, y_last)`. Because adjacent columns partition contiguous raw indices
    /// without gaps, connecting `col[k - 1].y_last` to `col[k].y_first` preserves every
    /// fast-slew inter-column edge.
    ///
    /// Validation runs before any writes, leaving `out` untouched on error. Returns the exact
    /// number of [`EnvelopeColumn`] entries written.
    ///
    /// # Errors
    ///
    /// Returns [`TraceError::Shape`] if `target_columns == 0`, [`TraceError::NonFinite`] if
    /// `x_min` or `x_max` is non-finite, [`TraceError::Outside`] if `x_min > x_max`, or
    /// [`TraceError::SampleCount`] if `out.len() < raw_count.min(target_columns)`.
    pub fn query_columns_into(
        &self,
        x_min: X,
        x_max: X,
        target_columns: usize,
        out: &mut [EnvelopeColumn<X, Y>],
    ) -> Result<usize, TraceError> {
        if target_columns == 0 {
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
        let column_count = raw_count.min(target_columns);

        if out.len() < column_count {
            return Err(TraceError::SampleCount {
                expected: column_count,
                actual: out.len(),
            });
        }

        if column_count == 0 {
            return Ok(0);
        }

        if raw_count <= target_columns {
            for (slot, idx) in out[..raw_count].iter_mut().zip(raw_start..raw_end) {
                *slot = EnvelopeColumn::single(self.axis[idx], self.values[idx]);
            }

            return Ok(raw_count);
        }

        let raw_count_u128 = raw_count as u128;
        let cols_u128 = target_columns as u128;

        for (col, slot) in out[..target_columns].iter_mut().enumerate() {
            let c_start = raw_start + ((col as u128 * raw_count_u128) / cols_u128) as usize;
            let c_end = raw_start + (((col + 1) as u128 * raw_count_u128) / cols_u128) as usize;

            let ext = self.range_extrema(c_start, c_end);

            *slot = EnvelopeColumn {
                x_first: self.axis[c_start],
                y_first: self.values[c_start],
                x_min: ext.x_min,
                y_min: ext.y_min,
                x_max: ext.x_max,
                y_max: ext.y_max,
                x_last: self.axis[c_end - 1],
                y_last: self.values[c_end - 1],
                sample_count: c_end - c_start,
            };
        }

        Ok(target_columns)
    }

    /// Convenience wrapper around [`Self::query_columns_into`] that allocates and returns
    /// owned [`EnvelopeColumn`] values for `[x_min, x_max]`.
    ///
    /// # Errors
    ///
    /// Returns [`TraceError::Shape`] if `target_columns == 0`, [`TraceError::NonFinite`] if
    /// `x_min` or `x_max` is non-finite, or [`TraceError::Outside`] if `x_min > x_max`.
    pub fn query_columns(
        &self,
        x_min: X,
        x_max: X,
        target_columns: usize,
    ) -> Result<Vec<EnvelopeColumn<X, Y>>, TraceError> {
        if target_columns == 0 {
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
            return Ok(Vec::new());
        }

        let cap = raw_count.min(target_columns);
        let mut out =
            vec![EnvelopeColumn::single(self.axis[raw_start], self.values[raw_start]); cap];

        let written = self.query_columns_into(x_min, x_max, target_columns, &mut out)?;
        out.truncate(written);

        Ok(out)
    }

    /// Query a continuous 4-tuple `(first, min/max in axis order, last)` polyline over
    /// `[x_min, x_max]` into caller-owned slices with zero heap allocations.
    ///
    /// When the viewport contains at most `4 * target_buckets` raw samples, every sample in
    /// `[x_min, x_max]` is copied verbatim. Otherwise `raw_start..raw_end` is partitioned into
    /// `target_buckets` contiguous buckets and each bucket emits its deduplicated
    /// `(first, earlier extremum, later extremum, last)` points in strictly ascending axis order
    /// (at most `4 * target_buckets` points total), joining adjacent buckets seamlessly across
    /// every fast-slew boundary while preserving exact extrema and glitches.
    ///
    /// Validation runs before any writes, leaving `out_x` and `out_y` untouched on error.
    /// Returns the exact number of `(x, y)` pairs written.
    ///
    /// # Errors
    ///
    /// Returns [`TraceError::Shape`] if `target_buckets == 0`, [`TraceError::NonFinite`] if
    /// `x_min` or `x_max` is non-finite, [`TraceError::Outside`] if `x_min > x_max`, or
    /// [`TraceError::SampleCount`] if `out_x.len() != out_y.len()` or the output slices are
    /// smaller than `raw_count.min(4 * target_buckets)`.
    pub fn query_polyline_4tuple_into(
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

        let max_points = target_buckets.saturating_mul(4);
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

        let raw_count_u128 = raw_count as u128;
        let buckets_u128 = target_buckets as u128;
        let mut written = 0usize;

        for b in 0..target_buckets {
            let s_b = raw_start + ((b as u128 * raw_count_u128) / buckets_u128) as usize;
            let e_b = raw_start + (((b + 1) as u128 * raw_count_u128) / buckets_u128) as usize;

            let ext = self.range_extrema(s_b, e_b);
            let x_first = self.axis[s_b];
            let y_first = self.values[s_b];
            let x_last = self.axis[e_b - 1];
            let y_last = self.values[e_b - 1];

            let (mid1_x, mid1_y, mid2_x, mid2_y) =
                if ext.x_min.sample_value() <= ext.x_max.sample_value() {
                    (ext.x_min, ext.y_min, ext.x_max, ext.y_max)
                } else {
                    (ext.x_max, ext.y_max, ext.x_min, ext.y_min)
                };

            let candidates = [
                (x_first, y_first),
                (mid1_x, mid1_y),
                (mid2_x, mid2_y),
                (x_last, y_last),
            ];

            let mut prev_x = f64::NEG_INFINITY;

            for (cx, cy) in candidates {
                let cx_v = cx.sample_value();

                if cx_v > prev_x {
                    out_x[written] = cx;
                    out_y[written] = cy;
                    written += 1;
                    prev_x = cx_v;
                }
            }
        }

        Ok(written)
    }

    /// Convenience wrapper around [`Self::query_polyline_4tuple_into`] that allocates and
    /// returns owned `(xs, ys)` vectors sized to the exact number of emitted points.
    ///
    /// # Errors
    ///
    /// Returns [`TraceError::Shape`] if `target_buckets == 0`, [`TraceError::NonFinite`] if
    /// `x_min` or `x_max` is non-finite, or [`TraceError::Outside`] if `x_min > x_max`.
    pub fn query_polyline_4tuple(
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

        let cap = raw_count.min(target_buckets.saturating_mul(4));
        let mut out_x = vec![self.axis[raw_start]; cap];
        let mut out_y = vec![self.values[raw_start]; cap];

        let written =
            self.query_polyline_4tuple_into(x_min, x_max, target_buckets, &mut out_x, &mut out_y)?;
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
            let (min_rel, max_rel) = chunk_extrema_indices::<Y, false>(&self.values[l..r])
                .expect("non-empty validated slice always yields extrema");
            let min_idx = l + min_rel;
            let max_idx = l + max_rel;

            return Extrema {
                x_min: self.axis[min_idx],
                y_min: self.values[min_idx],
                min_v: self.values[min_idx].sample_value(),
                x_max: self.axis[max_idx],
                y_max: self.values[max_idx],
                max_v: self.values[max_idx].sample_value(),
            };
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

#[cfg(test)]
mod tests {
    use alloc::sync::Arc;
    use alloc::vec;
    use alloc::vec::Vec;

    use thaum::f64::*;

    use super::*;

    #[test]
    fn simd_pyramid_matches_naive_extrema_and_exact_errors() {
        let n = 531usize;
        let xs: Vec<Time> = (0..n).map(|i| (i as f64) * nanosecond).collect();
        let mut ys: Vec<Voltage> = (0..n)
            .map(|i| ((i as f64 * 0.13).sin() + 0.25 * (i as f64 * 0.37).cos()) * volt)
            .collect();

        // Inject exact duplicate extrema and a signed-zero tie to verify earliest-index rules.
        ys[19] = -4.5 * volt;
        ys[31] = -4.5 * volt;
        ys[140] = 6.25 * volt;
        ys[155] = 6.25 * volt;

        let shared_x: Arc<[Time]> = Arc::from(xs.as_slice());
        let shared_y: Arc<[Voltage]> = Arc::from(ys.as_slice());

        for &fanout in &[2usize, 7, 16, 17, 64, 256] {
            let pyr_shared =
                WaveformPyramid::from_shared(Arc::clone(&shared_x), Arc::clone(&shared_y), fanout)
                    .unwrap();
            let pyr_slices = WaveformPyramid::from_slices(&xs, &ys, fanout).unwrap();
            assert_eq!(pyr_shared, pyr_slices);

            let lvl1 = pyr_shared.level_buckets(1).unwrap();
            for b in lvl1 {
                let mut ref_ext = Extrema::from_sample(xs[b.start_index], ys[b.start_index]);
                for idx in (b.start_index + 1)..b.end_index {
                    ref_ext.merge_sample(xs[idx], ys[idx]);
                }

                assert_eq!(b.x_min, ref_ext.x_min);
                assert_eq!(b.y_min, ref_ext.y_min);
                assert_eq!(b.x_max, ref_ext.x_max);
                assert_eq!(b.y_max, ref_ext.y_max);
                assert_eq!(b.y_first, ys[b.start_index]);
                assert_eq!(b.y_last, ys[b.end_index - 1]);
            }
        }

        // Verify exact TraceError parity on invalid inputs across tile and remainder positions.
        for bad_idx in [0usize, 15, 16, 37, n - 1] {
            for bad_val in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let mut bad_ys = ys.clone();
                bad_ys[bad_idx] = bad_val * volt;

                let expected = Trace::from_slices(&xs, &bad_ys).unwrap_err();
                let got = WaveformPyramid::from_slices(&xs, &bad_ys, 64).unwrap_err();
                assert_eq!(got, expected);
            }
        }

        let mut bad_xs = xs.clone();
        bad_xs[42] = bad_xs[41];
        assert_eq!(
            WaveformPyramid::from_slices(&bad_xs, &ys, 64).unwrap_err(),
            Trace::from_slices(&bad_xs, &ys).unwrap_err()
        );

        let mut nan_xs = xs.clone();
        nan_xs[33] = f64::NAN * nanosecond;
        assert_eq!(
            WaveformPyramid::from_slices(&nan_xs, &ys, 64).unwrap_err(),
            Trace::from_slices(&nan_xs, &ys).unwrap_err()
        );

        // Flat trace with -0.0 / +0.0 preserves earliest index 0.
        let flat_y = vec![0.0 * volt, -0.0 * volt, 0.0 * volt];
        let mut flat_long = vec![0.0 * volt; 35];
        flat_long[17] = -0.0 * volt;
        let pyr_flat = WaveformPyramid::from_slices(&xs[..35], &flat_long, 32).unwrap();
        let b0 = pyr_flat.level_buckets(1).unwrap()[0];
        assert_eq!(b0.x_min, xs[0]);
        assert_eq!(b0.x_max, xs[0]);
        let pyr_tiny = WaveformPyramid::from_slices(&xs[..3], &flat_y, 2).unwrap();
        assert_eq!(pyr_tiny.level_buckets(1).unwrap()[0].x_min, xs[0]);

        // Verify borrowed coarse-level builder matches WaveformPyramid::from_slices identically.
        for &fanout in &[2usize, 4, 17, 64] {
            let borrowed = build_coarse_levels_borrowed(&xs, &ys, fanout).unwrap();
            let full = WaveformPyramid::from_slices(&xs, &ys, fanout).unwrap();

            assert_eq!(borrowed.len(), full.level_count() - 1);

            for (idx, level) in borrowed.iter().enumerate() {
                assert_eq!(level.as_slice(), full.level_buckets(idx + 1).unwrap());
            }
        }

        assert_eq!(
            build_coarse_levels_borrowed(&xs, &ys, 1).unwrap_err(),
            TraceError::Shape
        );
        assert_eq!(
            build_coarse_levels_borrowed(&bad_xs, &ys, 4).unwrap_err(),
            Trace::from_slices(&bad_xs, &ys).unwrap_err()
        );
    }
}
