use alloc::vec;
use alloc::vec::Vec;
use core::marker::PhantomData;
use core::ops::Range;

use broomstick_interpolation::{Boundary, Cursor, Curve, Interpolation, Samples};
use thaum::{Coordinate, PrefixedUnit, RawSampleSlice, RealScalar, SampleValue};

use crate::PrefixedSeries;

mod arithmetic;
mod lod;
mod metrics;
pub use arithmetic::check_axis;
pub use lod::align_traces;
pub(crate) use lod::decimate_minmax_lod_slices;
pub use metrics::EdgeDirection;

/// Errors in the axis, sample sequence or query coordinate.
pub use broomstick_interpolation::Error as TraceError;

fn reconstruct_sample<Y: SampleValue>(raw: f64) -> Result<Y, TraceError> {
    if !raw.is_finite() || !Y::Precision::from_f64(raw).to_f64().is_finite() {
        return Err(TraceError::NonFinite);
    }
    Y::try_from_sample(raw).ok_or(TraceError::Outside)
}

/// Paired quantities with a strictly increasing axis and at least two samples.
/// Construction checks the axis and sample values once. Interpolation rejects
/// out-of-domain coordinates. Use [`Trace::from_slices`] to borrow both columns,
/// or pair an `Arc<[X]>` axis across multiple traces via [`crate::Dataset`].
#[derive(Clone, Debug)]
pub struct Trace<X, Y, A = Vec<X>, B = Vec<Y>> {
    curve: Curve<Columns<X, Y, A, B>>,
}

/// A validated trace over borrowed slices, with no sample allocations.
pub type TraceRef<'a, X, Y> = Trace<X, Y, &'a [X], &'a [Y]>;

#[derive(Clone, Debug)]
struct Columns<X, Y, A, B> {
    axis: A,
    values: B,
    marker: PhantomData<(X, Y)>,
}

impl<X: SampleValue + PartialEq, Y: SampleValue + PartialEq, A: AsRef<[X]>, B: AsRef<[Y]>> PartialEq
    for Trace<X, Y, A, B>
{
    fn eq(&self, other: &Self) -> bool {
        self.curve.data().axis.as_ref() == other.curve.data().axis.as_ref()
            && self.curve.data().values.as_ref() == other.curve.data().values.as_ref()
    }
}

impl<X: SampleValue, Y: SampleValue, A: AsRef<[X]>, B: AsRef<[Y]>> Samples<1>
    for Columns<X, Y, A, B>
{
    fn count(&self, _: usize) -> usize {
        self.axis.as_ref().len()
    }

    fn boundary(&self, _: usize) -> Boundary {
        Boundary::Reject
    }

    fn knot(&self, _: usize, i: usize) -> f64 {
        self.axis.as_ref()[i].sample_value()
    }

    fn sample_count(&self) -> usize {
        self.values.as_ref().len()
    }

    fn value(&self, i: usize) -> f64 {
        self.values.as_ref()[i].sample_value()
    }
}

impl<X: SampleValue, Y: SampleValue> Trace<X, Y> {
    /// Construct an owned trace from matching `axis` and `values` vectors.
    ///
    /// # Errors
    ///
    /// Returns [`TraceError`] if `axis` and `values` differ in length, have fewer than
    /// two points, contain non-finite values, or if `axis` is not strictly increasing
    /// or spans a non-finite width.
    pub fn new(axis: Vec<X>, values: Vec<Y>) -> Result<Self, TraceError> {
        Self::build(axis, values)
    }

    /// Borrow `axis` and `values` slices as a validated zero-copy [`TraceRef`].
    ///
    /// # Errors
    ///
    /// Returns [`TraceError`] if `axis` and `values` differ in length, have fewer than
    /// two points, contain non-finite values, or if `axis` is not strictly increasing
    /// or spans a non-finite width.
    pub fn from_slices<'a>(
        axis: &'a [X],
        values: &'a [Y],
    ) -> Result<TraceRef<'a, X, Y>, TraceError> {
        Trace::build(axis, values)
    }

    /// Build a typed [`Trace`] from a pair of [`PrefixedSeries`] columns.
    ///
    /// # Errors
    ///
    /// Returns [`TraceError`] if the converted columns differ in length, have fewer than
    /// two points, contain non-finite values, or if `axis` is not strictly increasing.
    pub fn from_prefixed(
        axis: &PrefixedSeries<X>,
        values: &PrefixedSeries<Y>,
    ) -> Result<Self, TraceError>
    where
        X: PrefixedUnit,
        Y: PrefixedUnit,
    {
        Self::new(axis.to_quantities(), values.to_quantities())
    }
}

impl<X: SampleValue, Y: SampleValue, A: AsRef<[X]>, B: AsRef<[Y]>> Trace<X, Y, A, B> {
    /// Construct a trace over arbitrary `AsRef` containers (e.g. `Arc<[X]>` and `Vec<Y>`).
    ///
    /// # Errors
    ///
    /// Returns [`TraceError`] if `axis` and `values` differ in length, have fewer than
    /// two points, contain non-finite values, or if `axis` is not strictly increasing
    /// or spans a non-finite width.
    pub fn from_columns(axis: A, values: B) -> Result<Self, TraceError> {
        Self::build(axis, values)
    }

    fn build(axis: A, values: B) -> Result<Self, TraceError> {
        let data = Columns {
            axis,
            values,
            marker: PhantomData,
        };
        Ok(Self {
            curve: Curve::from_data(data, Interpolation::Linear)?,
        })
    }

    /// Number of samples in the trace (always at least 2).
    #[inline]
    pub fn len(&self) -> usize {
        self.axis().len()
    }

    /// Always `false` for a valid trace (included for collection API parity).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.axis().is_empty()
    }

    /// Borrow the independent axis coordinates.
    #[inline]
    pub fn axis(&self) -> &[X] {
        self.curve.data().axis.as_ref()
    }

    /// Borrow the dependent sample values.
    #[inline]
    pub fn values(&self) -> &[Y] {
        self.curve.data().values.as_ref()
    }

    /// First `(x, y)` sample pair.
    #[inline]
    pub fn first(&self) -> (X, Y) {
        (self.axis()[0], self.values()[0])
    }

    /// Last `(x, y)` sample pair.
    #[inline]
    pub fn last(&self) -> (X, Y) {
        let i = self.len() - 1;
        (self.axis()[i], self.values()[i])
    }

    /// Inclusive `(x_min, x_max)` domain of the independent axis.
    #[inline]
    pub fn domain(&self) -> (X, X) {
        let x = self.axis();
        (x[0], x[x.len() - 1])
    }

    /// Iterate over `(x, y)` sample pairs in axis order.
    pub fn iter(&self) -> impl DoubleEndedIterator<Item = (X, Y)> + ExactSizeIterator + '_ {
        self.axis()
            .iter()
            .copied()
            .zip(self.values().iter().copied())
    }

    /// The smallest sample, in its original representation.
    pub fn min(&self) -> Y {
        self.argmin().2
    }

    /// The largest sample, in its original representation.
    pub fn max(&self) -> Y {
        self.argmax().2
    }

    /// Both minimum and maximum samples in a single pass.
    pub fn min_max(&self) -> (Y, Y) {
        let values = self.values();
        if let Some(raw) = Y::raw_sample_slice(values) {
            let (mi, ma) = match raw {
                RawSampleSlice::F64(s) => thaum_simd::__argmin_argmax_f64(s).unwrap_or((0, 0)),
                RawSampleSlice::F32(s) => thaum_simd::__argmin_argmax_f32(s).unwrap_or((0, 0)),
            };
            return (values[mi], values[ma]);
        }
        let mut lo = values[0];
        let mut hi = values[0];
        let mut lo_v = lo.sample_value();
        let mut hi_v = hi.sample_value();
        for &y in &values[1..] {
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
        (lo, hi)
    }

    /// Index, coordinate, and value of the first minimum sample.
    pub fn argmin(&self) -> (usize, X, Y) {
        let x = self.axis();
        let y = self.values();
        if let Some(raw) = Y::raw_sample_slice(y) {
            let best_i = match raw {
                RawSampleSlice::F64(s) => {
                    thaum_simd::__argmin_argmax_f64(s).map_or(0, |(mi, _)| mi)
                }
                RawSampleSlice::F32(s) => {
                    thaum_simd::__argmin_argmax_f32(s).map_or(0, |(mi, _)| mi)
                }
            };
            return (best_i, x[best_i], y[best_i]);
        }
        let mut best_i = 0;
        let mut best_v = y[0].sample_value();
        for (i, &val) in y.iter().enumerate().skip(1) {
            let v = val.sample_value();
            if v < best_v {
                best_i = i;
                best_v = v;
            }
        }
        (best_i, x[best_i], y[best_i])
    }

    /// Index, coordinate, and value of the first maximum sample.
    pub fn argmax(&self) -> (usize, X, Y) {
        let x = self.axis();
        let y = self.values();
        if let Some(raw) = Y::raw_sample_slice(y) {
            let best_i = match raw {
                RawSampleSlice::F64(s) => {
                    thaum_simd::__argmin_argmax_f64(s).map_or(0, |(_, ma)| ma)
                }
                RawSampleSlice::F32(s) => {
                    thaum_simd::__argmin_argmax_f32(s).map_or(0, |(_, ma)| ma)
                }
            };
            return (best_i, x[best_i], y[best_i]);
        }
        let mut best_i = 0;
        let mut best_v = y[0].sample_value();
        for (i, &val) in y.iter().enumerate().skip(1) {
            let v = val.sample_value();
            if v > best_v {
                best_i = i;
                best_v = v;
            }
        }
        (best_i, x[best_i], y[best_i])
    }

    /// Peak-to-peak excursion `max - min` in physical step units.
    pub fn peak_to_peak(&self) -> Y::StepQuantity {
        let (lo, hi) = self.min_max();
        let native_span = hi.sample_value() - lo.sample_value();
        let si = Y::step_scale().apply(native_span);
        Y::StepQuantity::from_si(Y::Precision::from_f64(si))
    }

    /// Linearly interpolate the trace at `coordinate`.
    ///
    /// # Errors
    ///
    /// Returns [`TraceError`] if `coordinate` is non-finite, lies outside [`Self::domain`],
    /// or if the interpolated value is non-finite or cannot be reconstructed as `Y`.
    pub fn interpolate(&self, coordinate: X) -> Result<Y, TraceError> {
        let value = self.curve.sample(coordinate.sample_value())?;
        reconstruct_sample(value)
    }

    /// Interpolate at `coordinate`, reusing a caller-owned segment hint.
    ///
    /// # Errors
    ///
    /// Returns [`TraceError`] if `coordinate` is non-finite, lies outside [`Self::domain`],
    /// or if the interpolated value is non-finite or cannot be reconstructed as `Y`.
    pub fn interpolate_with_cursor(
        &self,
        coordinate: X,
        cursor: &mut Cursor,
    ) -> Result<Y, TraceError> {
        let value = self
            .curve
            .sample_with_cursor(coordinate.sample_value(), cursor)?;
        reconstruct_sample(value)
    }

    /// Return all ascending axis coordinates inside [`Self::domain`] where the piecewise-linear
    /// trace equals `target`.
    #[must_use]
    pub fn crossings(&self, target: Y) -> Vec<X> {
        self.curve
            .crossings(target.sample_value())
            .into_iter()
            .filter_map(X::try_from_sample)
            .collect()
    }

    /// Return the smallest axis coordinate inside [`Self::domain`] where the trace equals `target`.
    #[must_use]
    pub fn first_crossing(&self, target: Y) -> Option<X> {
        self.curve
            .first_crossing(target.sample_value())
            .and_then(X::try_from_sample)
    }

    /// Borrow a contiguous sub-range of samples as a zero-copy [`TraceRef`].
    ///
    /// # Errors
    ///
    /// Returns [`TraceError`] if `range` is out of bounds or selects fewer than two samples.
    pub fn slice(&self, range: Range<usize>) -> Result<TraceRef<'_, X, Y>, TraceError> {
        let x = self.axis().get(range.clone()).ok_or(TraceError::Outside)?;
        let y = self.values().get(range).ok_or(TraceError::Outside)?;
        Trace::from_slices(x, y)
    }

    /// Extract a sub-trace on `[start, end]`, interpolating endpoints onto `start` and `end`
    /// when they lie strictly between stored knots.
    ///
    /// # Errors
    ///
    /// Returns [`TraceError`] if `start` or `end` is non-finite, if `start >= end`,
    /// if either bound lies outside [`Self::domain`], or if endpoint interpolation fails.
    pub fn window(&self, start: X, end: X) -> Result<Trace<X, Y>, TraceError> {
        let s = start.sample_value();
        let e = end.sample_value();
        if !s.is_finite() || !e.is_finite() {
            return Err(TraceError::NonFinite);
        }
        let (d0, d1) = self.curve.domain();
        if s < d0 || e > d1 || s >= e {
            return Err(TraceError::Outside);
        }

        let mut cursor = Cursor::default();
        let y_start = self.interpolate_with_cursor(start, &mut cursor)?;
        let mut xs = vec![start];
        let mut ys = vec![y_start];
        for (&x, &y) in self.axis().iter().zip(self.values()) {
            let xv = x.sample_value();
            if xv > s && xv < e {
                xs.push(x);
                ys.push(y);
            }
        }
        let y_end = self.interpolate_with_cursor(end, &mut cursor)?;
        xs.push(end);
        ys.push(y_end);
        Trace::new(xs, ys)
    }

    /// Transform sample values while keeping the validated independent axis.
    ///
    /// # Errors
    ///
    /// Returns [`TraceError`] if any mapped value is non-finite or fails trace validation.
    pub fn map_values<Z: SampleValue>(
        &self,
        mut f: impl FnMut(Y) -> Z,
    ) -> Result<Trace<X, Z>, TraceError> {
        let values: Vec<Z> = self.values().iter().copied().map(&mut f).collect();
        Trace::new(self.axis().to_vec(), values)
    }

    /// Convert both columns into headered [`PrefixedSeries`] wire objects.
    pub fn to_prefixed(&self) -> (PrefixedSeries<X>, PrefixedSeries<Y>)
    where
        X: PrefixedUnit,
        Y: PrefixedUnit,
    {
        (
            PrefixedSeries::from_quantities(self.axis()),
            PrefixedSeries::from_quantities(self.values()),
        )
    }
}

macro_rules! time_trace {
    ($time:ty) => {
        impl<Y: SampleValue, A: AsRef<[$time]>, B: AsRef<[Y]>> Trace<$time, Y, A, B> {
            /// Time between the first and last samples.
            pub fn duration(&self) -> $time {
                let x = self.axis();
                x[x.len() - 1] - x[0]
            }
        }
    };
}

time_trace!(thaum::f32::Time);
time_trace!(thaum::f64::Time);

#[cfg(feature = "tables")]
impl<X: SampleValue, Y: SampleValue, A: AsRef<[X]>, B: AsRef<[Y]>> Trace<X, Y, A, B> {
    /// Copy the samples into a reusable table with a chosen boundary policy.
    ///
    /// # Errors
    ///
    /// Returns [`TraceError`] if constructing the [`thaum_tables::Curve`] fails for
    /// the requested `boundary` and `interpolation`.
    pub fn to_curve(
        &self,
        boundary: Boundary,
        interpolation: thaum_tables::Interpolation,
    ) -> Result<thaum_tables::Curve<X, Y>, TraceError> {
        let axis = thaum_tables::Axis::new(self.axis().to_vec(), boundary);
        thaum_tables::Curve::new(axis, self.values().to_vec(), interpolation)
    }
}

#[cfg(feature = "serde")]
mod serialization {
    use super::*;
    use crate::UnitSeries;
    use serde::{
        Deserialize, Deserializer, Serialize, Serializer,
        de::Error as _,
        ser::{Error as _, SerializeStruct},
    };
    use thaum::SeriesSample;

    impl<X: SeriesSample, Y: SeriesSample, A: AsRef<[X]>, B: AsRef<[Y]>> Serialize
        for Trace<X, Y, A, B>
    {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            let x = UnitSeries::from_samples(self.axis()).map_err(S::Error::custom)?;
            let y = UnitSeries::from_samples(self.values()).map_err(S::Error::custom)?;
            let mut out = serializer.serialize_struct("Trace", 2)?;
            out.serialize_field("x", &x)?;
            out.serialize_field("y", &y)?;
            out.end()
        }
    }

    impl<'de, X: SeriesSample, Y: SeriesSample> Deserialize<'de> for Trace<X, Y> {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            #[derive(Deserialize)]
            #[serde(deny_unknown_fields)]
            struct Data {
                x: UnitSeries,
                y: UnitSeries,
            }

            let data = Data::deserialize(deserializer)?;
            let x = data.x.to_samples().map_err(D::Error::custom)?;
            let y = data.y.to_samples().map_err(D::Error::custom)?;
            Self::new(x, y).map_err(D::Error::custom)
        }
    }
}
