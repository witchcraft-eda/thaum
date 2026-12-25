//! Level-of-detail (LOD) decimation, uniform resampling, and multi-trace axis alignment.

use alloc::vec::Vec;

use broomstick_core::Arithmetic;
use broomstick_interpolation::Cursor;
use thaum::SampleValue;

use super::{Trace, TraceError, reconstruct_sample};

impl<X: SampleValue, Y: SampleValue, A: AsRef<[X]>, B: AsRef<[Y]>> Trace<X, Y, A, B> {
    /// Decimate the trace into `buckets` contiguous min/max envelope buckets, writing `(x, y)`
    /// points directly into caller-owned slices with zero heap allocations.
    ///
    /// When `self.len() <= 2 * buckets`, every original `(x, y)` sample is copied verbatim.
    /// Otherwise `0..self.len()` is partitioned into `buckets` contiguous non-empty buckets and
    /// each bucket emits its minimum and maximum sample in ascending index order (emitting only
    /// once when `min_idx == max_idx`). Validation runs before any writes, so `out_x` and `out_y`
    /// remain untouched on error.
    ///
    /// Returns the exact number of `(x, y)` pairs written.
    ///
    /// # Errors
    ///
    /// Returns [`TraceError::Shape`] if `buckets == 0`, or [`TraceError::SampleCount`] if
    /// `out_x.len() != out_y.len()` or either output buffer has length smaller than
    /// `self.len().min(2 * buckets)`.
    pub fn decimate_minmax_lod_into(
        &self,
        buckets: usize,
        out_x: &mut [X],
        out_y: &mut [Y],
    ) -> Result<usize, TraceError> {
        if buckets == 0 {
            return Err(TraceError::Shape);
        }

        if out_x.len() != out_y.len() {
            return Err(TraceError::SampleCount {
                expected: out_x.len(),
                actual: out_y.len(),
            });
        }

        let n = self.len();
        let capacity_needed = n.min(buckets.saturating_mul(2));

        if out_x.len() < capacity_needed {
            return Err(TraceError::SampleCount {
                expected: capacity_needed,
                actual: out_x.len(),
            });
        }

        let xs = self.axis();
        let ys = self.values();

        if n <= buckets.saturating_mul(2) {
            out_x[..n].copy_from_slice(xs);
            out_y[..n].copy_from_slice(ys);

            return Ok(n);
        }

        let n_u128 = n as u128;
        let buckets_u128 = buckets as u128;
        let mut written = 0usize;

        for b in 0..buckets {
            let start = ((b as u128 * n_u128) / buckets_u128) as usize;
            let end = (((b + 1) as u128 * n_u128) / buckets_u128) as usize;

            let mut min_idx = start;
            let mut max_idx = start;
            let mut min_val = ys[start].sample_value();
            let mut max_val = min_val;

            for (offset, &y) in ys[start + 1..end].iter().enumerate() {
                let idx = start + 1 + offset;
                let v = y.sample_value();

                if v < min_val {
                    min_val = v;
                    min_idx = idx;
                }

                if v > max_val {
                    max_val = v;
                    max_idx = idx;
                }
            }

            if min_idx == max_idx {
                out_x[written] = xs[min_idx];
                out_y[written] = ys[min_idx];
                written += 1;
            } else {
                let (first, second) = if min_idx < max_idx {
                    (min_idx, max_idx)
                } else {
                    (max_idx, min_idx)
                };

                out_x[written] = xs[first];
                out_y[written] = ys[first];
                out_x[written + 1] = xs[second];
                out_y[written + 1] = ys[second];
                written += 2;
            }
        }

        Ok(written)
    }

    /// Resample the trace onto `count` uniformly spaced points spanning its exact domain
    /// `[first, last]`, reusing a single interpolation `Cursor`.
    ///
    /// The first and last output samples preserve the exact original endpoint knots and values.
    ///
    /// # Errors
    ///
    /// Returns [`TraceError::TooFewKnots`] if `count < 2`, or another [`TraceError`] if
    /// reconstructing an intermediate knot or interpolating its value fails (for example,
    /// non-increasing knots when `count` exceeds the scalar resolution of `X`).
    pub fn resample_uniform(&self, count: usize) -> Result<Trace<X, Y>, TraceError> {
        if count < 2 {
            return Err(TraceError::TooFewKnots { axis: 0, count });
        }

        let (x_first, y_first) = self.first();
        let (x_last, y_last) = self.last();
        let (d0, d1) = self.curve.domain();
        let span = d1 - d0;
        let denom = (count - 1) as f64;

        let mut xs = Vec::with_capacity(count);
        let mut ys = Vec::with_capacity(count);
        let mut cursor = Cursor::default();

        xs.push(x_first);
        ys.push(y_first);

        for i in 1..(count - 1) {
            let t = (i as f64) / denom;
            let raw_x = if d0.is_sign_negative() != d1.is_sign_negative() {
                (1.0 - t) * d0 + t * d1
            } else if t <= 0.5 {
                Arithmetic::mul_add(t, span, d0)
            } else {
                let s = ((count - 1 - i) as f64) / denom;
                Arithmetic::mul_add(-s, span, d1)
            }
            .clamp(d0, d1);

            let x = reconstruct_sample::<X>(raw_x)?;
            let y = self.interpolate_with_cursor(x, &mut cursor)?;

            xs.push(x);
            ys.push(y);
        }

        xs.push(x_last);
        ys.push(y_last);

        Trace::new(xs, ys)
    }
}

/// Align two traces onto the merged, deduplicated sorted union of their knots within their
/// overlapping domain `[max(a0, b0), min(a1, b1)]`.
///
/// Both traces are evaluated onto the shared axis using reusable segment cursors, preserving
/// every original knot from either trace inside the overlap and including both overlap endpoints.
///
/// # Errors
///
/// Returns [`TraceError::Outside`] if the two domains do not overlap or touch at only a single
/// point (`start >= end`), or another [`TraceError`] if interpolating either trace or validating
/// the aligned outputs fails.
#[allow(clippy::type_complexity)]
pub fn align_traces<X, Y1, Y2, A1, B1, A2, B2>(
    a: &Trace<X, Y1, A1, B1>,
    b: &Trace<X, Y2, A2, B2>,
) -> Result<(Trace<X, Y1>, Trace<X, Y2>), TraceError>
where
    X: SampleValue,
    Y1: SampleValue,
    Y2: SampleValue,
    A1: AsRef<[X]>,
    B1: AsRef<[Y1]>,
    A2: AsRef<[X]>,
    B2: AsRef<[Y2]>,
{
    let (a_start, a_end) = a.domain();
    let (b_start, b_end) = b.domain();

    let start_v = a_start.sample_value().max(b_start.sample_value());
    let end_v = a_end.sample_value().min(b_end.sample_value());

    if start_v >= end_v {
        return Err(TraceError::Outside);
    }

    let ax = a.axis();
    let bx = b.axis();

    let mut i = ax.partition_point(|x| x.sample_value() < start_v);
    let mut j = bx.partition_point(|x| x.sample_value() < start_v);
    let i_end = ax.partition_point(|x| x.sample_value() <= end_v);
    let j_end = bx.partition_point(|x| x.sample_value() <= end_v);

    let mut merged = Vec::with_capacity((i_end - i) + (j_end - j));

    while i < i_end && j < j_end {
        let xv = ax[i].sample_value();
        let yv = bx[j].sample_value();

        if xv < yv {
            merged.push(ax[i]);
            i += 1;
        } else if yv < xv {
            merged.push(bx[j]);
            j += 1;
        } else {
            merged.push(ax[i]);
            i += 1;
            j += 1;
        }
    }

    merged.extend_from_slice(&ax[i..i_end]);
    merged.extend_from_slice(&bx[j..j_end]);

    let mut cursor_a = Cursor::default();
    let mut cursor_b = Cursor::default();
    let mut values_a = Vec::with_capacity(merged.len());
    let mut values_b = Vec::with_capacity(merged.len());

    for &x in &merged {
        values_a.push(a.interpolate_with_cursor(x, &mut cursor_a)?);
        values_b.push(b.interpolate_with_cursor(x, &mut cursor_b)?);
    }

    let aligned_a = Trace::new(merged.clone(), values_a)?;
    let aligned_b = Trace::new(merged, values_b)?;

    Ok((aligned_a, aligned_b))
}
