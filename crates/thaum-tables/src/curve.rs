//! Typed 1D curve interpolation, root crossing, differentiation, and integration.

use alloc::vec::Vec;
use core::marker::PhantomData;
use core::ops::Mul;

use broomstick_core::{Float, Scaled};
use broomstick_interpolation::{Boundary, Cursor, Error, Samples};
use broomstick_sum::ScaledSum;
use thaum::Coordinate;
use thaum::conversion::LinearScale;
#[cfg(feature = "autodiff")]
use thaum::differentiation::Dual;

use crate::makima;
use crate::types::{
    Axis, CurveData, Interpolation, SliceAxis, SliceCurveData, TypedSplineBoundary,
    physical_secant, reconstruct_value, slope, slope_from_native,
};
use crate::{Slope, Value};

#[derive(Clone, Debug)]
enum CurveInner<D> {
    Broomstick(broomstick_interpolation::Curve<D>),
    Makima(makima::MakimaCurve<D>),
}

/// Typed 1D curve supporting linear, shape-preserving PCHIP (`MonotoneCubic`),
/// Modified Akima (`Makima`), and global $C^2$ cubic spline interpolation.
#[derive(Clone, Debug)]
pub struct Curve<X, V, D = CurveData<X, V>> {
    inner: CurveInner<D>,
    marker: PhantomData<fn(X) -> V>,
}

/// Zero-copy borrowed 1D curve over caller-owned slices.
pub type CurveRef<'a, X, V> = Curve<X, V, SliceCurveData<'a, X, V>>;

impl<X, V, D: PartialEq + Samples<1>> PartialEq for Curve<X, V, D> {
    fn eq(&self, other: &Self) -> bool {
        let self_data = match &self.inner {
            CurveInner::Broomstick(c) => c.data(),
            CurveInner::Makima(c) => c.data(),
        };
        let other_data = match &other.inner {
            CurveInner::Broomstick(c) => c.data(),
            CurveInner::Makima(c) => c.data(),
        };
        let self_kind = match &self.inner {
            CurveInner::Broomstick(c) => Interpolation::from(c.interpolation()),
            CurveInner::Makima(_) => Interpolation::Makima,
        };
        let other_kind = match &other.inner {
            CurveInner::Broomstick(c) => Interpolation::from(c.interpolation()),
            CurveInner::Makima(_) => Interpolation::Makima,
        };

        self_data == other_data && self_kind == other_kind
    }
}

impl<X: Value, V: Value> Samples<1> for CurveData<X, V> {
    fn count(&self, _: usize) -> usize {
        self.axis.knots.len()
    }

    fn boundary(&self, _: usize) -> Boundary {
        self.axis.boundary
    }

    fn knot(&self, _: usize, i: usize) -> f64 {
        self.axis.knots[i].sample_value()
    }

    fn sample_count(&self) -> usize {
        self.values.len()
    }

    fn value(&self, i: usize) -> f64 {
        self.values[i].sample_value()
    }
}

impl<X: Value, V: Value> Samples<1> for SliceCurveData<'_, X, V> {
    fn count(&self, _: usize) -> usize {
        self.axis.knots.len()
    }

    fn boundary(&self, _: usize) -> Boundary {
        self.axis.boundary
    }

    fn knot(&self, _: usize, i: usize) -> f64 {
        self.axis.knots[i].sample_value()
    }

    fn sample_count(&self) -> usize {
        self.values.len()
    }

    fn value(&self, i: usize) -> f64 {
        self.values[i].sample_value()
    }
}

impl<X: Value, V: Value> TryFrom<CurveData<X, V>> for Curve<X, V> {
    type Error = Error;

    fn try_from(data: CurveData<X, V>) -> Result<Self, Error> {
        let kind = data.interpolation;
        Self::from_data(data, kind)
    }
}

impl<'a, X: Value, V: Value> TryFrom<SliceCurveData<'a, X, V>> for CurveRef<'a, X, V> {
    type Error = Error;

    fn try_from(data: SliceCurveData<'a, X, V>) -> Result<Self, Error> {
        let kind = data.interpolation;
        Self::from_data(data, kind)
    }
}

impl<X: Value, V: Value> Curve<X, V> {
    /// Construct an owned 1D curve with the requested interpolation mode.
    ///
    /// # Errors
    ///
    /// Rejects invalid axes (fewer than two knots, non-finite or non-increasing knots, or
    /// overflowing span), mismatched sample counts, non-finite samples, open periodic seams,
    /// or non-finite cubic spline endpoint slopes.
    pub fn new(
        axis: Axis<X>,
        values: Vec<V>,
        interpolation: impl Into<Interpolation>,
    ) -> Result<Self, Error> {
        CurveData {
            axis,
            values,
            interpolation: interpolation.into(),
        }
        .try_into()
    }

    /// Construct an owned $C^2$ cubic spline using physical SI endpoint slopes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] if converting clamped endpoint slopes overflows, or any
    /// validation error from [`Self::new`].
    pub fn new_with_typed_spline(
        axis: Axis<X>,
        values: Vec<V>,
        boundary: TypedSplineBoundary<X, V>,
    ) -> Result<Self, Error> {
        let native = boundary.into_native()?;
        Self::new(axis, values, Interpolation::CubicSpline(native))
    }

    /// Construct a zero-copy borrowed curve referencing caller-owned knot and value slices.
    ///
    /// # Errors
    ///
    /// Rejects invalid axes, mismatched sample counts, non-finite samples, open periodic
    /// seams, or non-finite cubic spline endpoint slopes.
    pub fn from_slices<'a>(
        knots: &'a [X],
        values: &'a [V],
        boundary: Boundary,
        interpolation: impl Into<Interpolation>,
    ) -> Result<CurveRef<'a, X, V>, Error> {
        let interpolation = interpolation.into();
        let data = SliceCurveData {
            axis: SliceAxis::new(knots, boundary),
            values,
            interpolation,
        };

        Curve::from_data(data, interpolation)
    }

    /// Construct a zero-copy borrowed $C^2$ cubic spline using physical SI endpoint slopes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] if converting clamped endpoint slopes overflows, or any
    /// validation error from [`Self::from_slices`].
    pub fn from_slices_with_typed_spline<'a>(
        knots: &'a [X],
        values: &'a [V],
        boundary: Boundary,
        spline: TypedSplineBoundary<X, V>,
    ) -> Result<CurveRef<'a, X, V>, Error> {
        let native = spline.into_native()?;
        Self::from_slices(knots, values, boundary, Interpolation::CubicSpline(native))
    }
}

impl<X: Value, V: Value, D: Samples<1>> Curve<X, V, D> {
    /// Construct a typed 1D curve over a custom sample source `D`.
    ///
    /// # Errors
    ///
    /// Rejects invalid axes (fewer than two knots, non-finite or non-increasing knots, or
    /// overflowing span), mismatched sample counts, non-finite samples, open periodic seams,
    /// or non-finite cubic spline endpoint slopes.
    pub fn from_data(data: D, interpolation: impl Into<Interpolation>) -> Result<Self, Error> {
        let interpolation = interpolation.into();

        let inner = match interpolation {
            Interpolation::Linear => {
                CurveInner::Broomstick(broomstick_interpolation::Curve::from_data(
                    data,
                    broomstick_interpolation::Interpolation::Linear,
                )?)
            }
            Interpolation::MonotoneCubic => {
                CurveInner::Broomstick(broomstick_interpolation::Curve::from_data(
                    data,
                    broomstick_interpolation::Interpolation::MonotoneCubic,
                )?)
            }
            Interpolation::CubicSpline(boundary) => {
                CurveInner::Broomstick(broomstick_interpolation::Curve::from_data(
                    data,
                    broomstick_interpolation::Interpolation::CubicSpline(boundary),
                )?)
            }
            Interpolation::Makima => CurveInner::Makima(makima::MakimaCurve::from_data(data)?),
        };

        Ok(Self {
            inner,
            marker: PhantomData,
        })
    }

    /// Borrow the underlying 1D sample storage.
    pub fn data(&self) -> &D {
        match &self.inner {
            CurveInner::Broomstick(c) => c.data(),
            CurveInner::Makima(c) => c.data(),
        }
    }

    /// Interpolation mode used between adjacent knots.
    #[inline]
    pub fn interpolation(&self) -> Interpolation {
        match &self.inner {
            CurveInner::Broomstick(c) => Interpolation::from(c.interpolation()),
            CurveInner::Makima(_) => Interpolation::Makima,
        }
    }

    /// Inclusive `(min, max)` domain of the curve's independent axis.
    pub fn domain(&self) -> (X, X) {
        let (lo, hi) = match &self.inner {
            CurveInner::Broomstick(c) => c.domain(),
            CurveInner::Makima(c) => c.domain(),
        };

        (
            X::try_from_sample(lo).expect("validated first knot is representable"),
            X::try_from_sample(hi).expect("validated last knot is representable"),
        )
    }

    /// Interpolate the curve value at `x`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] if `x` or the interpolated value is non-finite or
    /// overflows the precision of `V`, or [`Error::Outside`] if `x` lies outside the
    /// domain under [`Boundary::Reject`] or the value violates the domain of `V`.
    pub fn sample(&self, x: X) -> Result<V, Error> {
        let raw = match &self.inner {
            CurveInner::Broomstick(c) => c.sample(x.sample_value())?,
            CurveInner::Makima(c) => c.sample_with_hint(x.sample_value(), &mut 0)?,
        };

        reconstruct_value(raw)
    }

    /// Interpolate only the value, reusing a caller-owned segment cursor.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] if `x` or the interpolated value is non-finite or
    /// overflows the precision of `V`, or [`Error::Outside`] if `x` lies outside the
    /// domain under [`Boundary::Reject`] or the value violates the domain of `V`.
    pub fn sample_with_cursor(&self, x: X, cursor: &mut Cursor) -> Result<V, Error> {
        let raw = match &self.inner {
            CurveInner::Broomstick(c) => c.sample_with_cursor(x.sample_value(), cursor)?,
            CurveInner::Makima(c) => c.sample_with_hint(x.sample_value(), &mut 0)?,
        };

        reconstruct_value(raw)
    }

    /// Interpolate a batch of typed coordinates into `out`, reusing a single segment cursor
    /// with zero heap allocations.
    ///
    /// Length mismatches, non-finite query coordinates, and out-of-domain coordinates under
    /// [`Boundary::Reject`] are rejected before writing to `out`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::SampleCount`] if `xs.len() != out.len()`, [`Error::NonFinite`] if
    /// any coordinate or interpolated value is non-finite or overflows `V`, or
    /// [`Error::Outside`] if any coordinate lies outside the domain under [`Boundary::Reject`]
    /// or a reconstructed value violates the domain of `V`.
    pub fn sample_many_into(&self, xs: &[X], out: &mut [V]) -> Result<(), Error> {
        if xs.len() != out.len() {
            return Err(Error::SampleCount {
                expected: xs.len(),
                actual: out.len(),
            });
        }

        let data = self.data();
        let boundary = data.boundary(0);
        let lo = data.knot(0, 0);
        let hi = data.knot(0, data.count(0) - 1);

        for &x in xs {
            let raw = x.sample_value();

            if !raw.is_finite() {
                return Err(Error::NonFinite);
            }

            if boundary == Boundary::Reject && (raw < lo || raw > hi) {
                return Err(Error::Outside);
            }
        }

        match &self.inner {
            CurveInner::Broomstick(c) => {
                let mut cursor = Cursor::default();

                for (&x, dst) in xs.iter().zip(out.iter_mut()) {
                    let raw = c.sample_with_cursor(x.sample_value(), &mut cursor)?;
                    *dst = reconstruct_value(raw)?;
                }
            }
            CurveInner::Makima(c) => {
                let mut hint = 0usize;

                for (&x, dst) in xs.iter().zip(out.iter_mut()) {
                    let raw = c.sample_with_hint(x.sample_value(), &mut hint)?;
                    *dst = reconstruct_value(raw)?;
                }
            }
        }

        Ok(())
    }

    /// Interpolate a batch of typed coordinates into `out`, reusing a single cursor.
    ///
    /// Equivalent to [`Self::sample_many_into`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::SampleCount`] if `xs.len() != out.len()`, or any lookup error
    /// from [`Self::sample`].
    pub fn sample_many(&self, xs: &[X], out: &mut [V]) -> Result<(), Error> {
        self.sample_many_into(xs, out)
    }

    /// Interpolate the curve value and physical derivative at `x`.
    ///
    /// At interior linear knots, returns the right derivative.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] if `x`, the interpolated value, or the physical slope
    /// is non-finite or overflows, or [`Error::Outside`] if `x` lies outside the domain
    /// under [`Boundary::Reject`] or the value violates the domain of `V`.
    pub fn sample_with_slope(&self, x: X) -> Result<(V, Slope<X, V>), Error> {
        self.sample_with_slope_and_cursor(x, &mut Cursor::default())
    }

    /// Return the physical first derivative of the curve at `x`.
    ///
    /// At interior linear knots, returns the right derivative.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] if `x`, the interpolated value, or the physical slope
    /// is non-finite or overflows, or [`Error::Outside`] if `x` lies outside the domain
    /// under [`Boundary::Reject`] or the value violates the domain of `V`.
    pub fn derivative(&self, x: X) -> Result<Slope<X, V>, Error> {
        self.sample_with_slope(x).map(|(_, d)| d)
    }

    /// Return the physical first derivative of the curve at `x`, reusing a segment cursor.
    ///
    /// At interior linear knots, returns the right derivative.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] if `x`, the interpolated value, or the physical slope
    /// is non-finite or overflows, or [`Error::Outside`] if `x` lies outside the domain
    /// under [`Boundary::Reject`] or the value violates the domain of `V`.
    pub fn derivative_with_cursor(&self, x: X, cursor: &mut Cursor) -> Result<Slope<X, V>, Error> {
        self.sample_with_slope_and_cursor(x, cursor).map(|(_, d)| d)
    }

    /// Propagate a physical input step, even when the point uses a native scale.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] if the input, interpolated value, slope, or propagated
    /// tangent is non-finite, or [`Error::Outside`] if `x.value` lies outside the domain
    /// under [`Boundary::Reject`] or the value violates the domain of `V`.
    #[cfg(feature = "autodiff")]
    pub fn sample_dual(
        &self,
        x: Dual<X, X::StepQuantity>,
    ) -> Result<Dual<V, V::StepQuantity>, Error> {
        let (v, d) = self.sample_with_slope(x.value)?;
        let tangent = d.apply(x.tangent);

        if !tangent.into_si().to_f64().is_finite() {
            return Err(Error::NonFinite);
        }

        Ok(Dual::new(v, tangent))
    }

    /// Interpolate the curve value and physical derivative at `x`, reusing a segment cursor.
    ///
    /// At interior linear knots, returns the right derivative.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] if `x`, the interpolated value, or the physical slope
    /// is non-finite or overflows, or [`Error::Outside`] if `x` lies outside the domain
    /// under [`Boundary::Reject`] or the value violates the domain of `V`.
    pub fn sample_with_slope_and_cursor(
        &self,
        x: X,
        cursor: &mut Cursor,
    ) -> Result<(V, Slope<X, V>), Error> {
        match &self.inner {
            CurveInner::Broomstick(c) => {
                let (v, d) =
                    c.sample_with_slope_by(x.sample_value(), cursor, physical_secant::<X, V>)?;

                Ok((reconstruct_value(v)?, slope(d)?))
            }
            CurveInner::Makima(c) => {
                let (v, d) = c.sample_with_slope_and_hint(x.sample_value(), &mut 0)?;

                Ok((reconstruct_value(v)?, slope_from_native::<X, V>(d)?))
            }
        }
    }

    /// Return all ascending coordinates inside [`Self::domain`] where the curve equals `target`.
    #[must_use]
    pub fn crossings(&self, target: V) -> Vec<X> {
        let raw_crossings = match &self.inner {
            CurveInner::Broomstick(c) => c.crossings(target.sample_value()),
            CurveInner::Makima(c) => c.crossings(target.sample_value()),
        };

        raw_crossings
            .into_iter()
            .filter_map(X::try_from_sample)
            .collect()
    }

    /// Return the smallest coordinate inside [`Self::domain`] where the curve equals `target`.
    #[must_use]
    pub fn first_crossing(&self, target: V) -> Option<X> {
        let raw = match &self.inner {
            CurveInner::Broomstick(c) => c.first_crossing(target.sample_value()),
            CurveInner::Makima(c) => c.first_crossing(target.sample_value()),
        };

        raw.and_then(X::try_from_sample)
    }

    /// Integrate the piecewise-linear or cubic Hermite curve over its exact domain,
    /// applying physical step scales in extended range before narrowing to `Z`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] if the integral is non-finite or overflows the scalar
    /// precision of `Z`.
    pub fn integrate<Z: Coordinate>(&self) -> Result<Z, Error>
    where
        V: Value<Step = V>,
        V::StepQuantity: Mul<X::StepQuantity, Output = Z>,
    {
        let mut sum = ScaledSum::<f64>::new();

        let mut accumulate = |segment: broomstick_interpolation::Segment| {
            let width = Scaled::new(segment.width);
            let [a, b] = segment.values;
            let half_width = width.shifted(-1);

            sum.add_product(half_width, Scaled::new(a));
            sum.add_product(half_width, Scaled::new(b));

            if let Some([m, k]) = segment.slopes {
                let delta = Scaled::from(m) - Scaled::from(k);
                sum.add_product(width * width, delta / Scaled::from(12.0));
            }
        };

        match &self.inner {
            CurveInner::Broomstick(c) => {
                for segment in c.segments() {
                    accumulate(segment);
                }
            }
            CurveInner::Makima(c) => {
                for segment in c.segments() {
                    accumulate(segment);
                }
            }
        }

        let mut total = sum.total();

        for scale in [V::step_scale(), X::step_scale()] {
            total = match scale {
                LinearScale::Multiply(f) => total.product(Scaled::new(f)),
                LinearScale::Divide(f) => total.quotient(Scaled::new(f)),
            };
        }

        let si = total.rounded();
        let narrowed = Z::Scalar::from_f64(si);

        if !si.is_finite() || !narrowed.to_f64().is_finite() {
            return Err(Error::NonFinite);
        }

        Ok(Z::from_si(narrowed))
    }
}
