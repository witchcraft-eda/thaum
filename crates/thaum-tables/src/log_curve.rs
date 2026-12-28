//! Typed 1D logarithmic-axis curves (`LogCurve`).

use alloc::vec::Vec;
use core::marker::PhantomData;

use broomstick_core::{Elementary, Float};
use broomstick_interpolation::{Boundary, Cursor, Error, LogScale};

use crate::Value;
use crate::makima;
use crate::types::{Axis, Interpolation, reconstruct_value};

#[derive(Clone, Debug)]
enum LogCurveInner {
    Broomstick(broomstick_interpolation::LogCurve),
    Makima {
        inner: makima::MakimaCurve<makima::OwnedRawCurveData>,
        y_scale: LogScale,
        x_domain: (f64, f64),
    },
}

/// Typed 1D curve over a positive logarithmic independent axis (`ln(x)`), supporting
/// linear ordinates (e.g. Bode magnitude in `Decibel` or phase in `Angle`) and
/// logarithmic ordinates (e.g. power-law noise spectral density).
#[derive(Clone, Debug)]
pub struct LogCurve<X, V> {
    inner: LogCurveInner,
    marker: PhantomData<fn(X) -> V>,
}

impl<X: Value, V: Value> LogCurve<X, V> {
    /// Construct a logarithmic-axis 1D curve from an owned axis and sample values.
    ///
    /// # Errors
    ///
    /// Rejects invalid axes, non-positive knots, non-positive samples when
    /// `y_scale == LogScale::Log`, mismatched counts, non-finite inputs, and open periodic seams.
    pub fn new(
        axis: Axis<X>,
        values: Vec<V>,
        y_scale: LogScale,
        interpolation: impl Into<Interpolation>,
    ) -> Result<Self, Error> {
        Self::from_slices(&axis.knots, &values, axis.boundary, y_scale, interpolation)
    }

    /// Construct a logarithmic-axis 1D curve from borrowed knot and value slices.
    ///
    /// # Errors
    ///
    /// Rejects invalid axes, non-positive knots, non-positive samples when
    /// `y_scale == LogScale::Log`, mismatched counts, non-finite inputs, and open periodic seams.
    pub fn from_slices(
        knots: &[X],
        values: &[V],
        boundary: Boundary,
        y_scale: LogScale,
        interpolation: impl Into<Interpolation>,
    ) -> Result<Self, Error> {
        let raw_x: Vec<f64> = knots.iter().map(|x| x.sample_value()).collect();
        let raw_y: Vec<f64> = values.iter().map(|v| v.sample_value()).collect();
        let interpolation = interpolation.into();

        let inner = match interpolation {
            Interpolation::Linear => {
                LogCurveInner::Broomstick(broomstick_interpolation::LogCurve::from_slices(
                    &raw_x,
                    &raw_y,
                    boundary,
                    y_scale,
                    broomstick_interpolation::Interpolation::Linear,
                )?)
            }
            Interpolation::MonotoneCubic => {
                LogCurveInner::Broomstick(broomstick_interpolation::LogCurve::from_slices(
                    &raw_x,
                    &raw_y,
                    boundary,
                    y_scale,
                    broomstick_interpolation::Interpolation::MonotoneCubic,
                )?)
            }
            Interpolation::CubicSpline(spline) => {
                LogCurveInner::Broomstick(broomstick_interpolation::LogCurve::from_slices(
                    &raw_x,
                    &raw_y,
                    boundary,
                    y_scale,
                    broomstick_interpolation::Interpolation::CubicSpline(spline),
                )?)
            }
            Interpolation::Makima => {
                makima::validate_raw_knots(&raw_x)?;

                if raw_x[0] <= 0.0 {
                    return Err(Error::NonPositiveKnot);
                }

                if raw_y.len() != raw_x.len() {
                    return Err(Error::SampleCount {
                        expected: raw_x.len(),
                        actual: raw_y.len(),
                    });
                }

                if let Some(index) = raw_y.iter().position(|v| !v.is_finite()) {
                    return Err(Error::NonFiniteSample { index });
                }

                let x_domain = (raw_x[0], raw_x[raw_x.len() - 1]);
                let ln_knots: Vec<f64> = raw_x.iter().map(|&x| Elementary::ln(x)).collect();

                let transformed_y = match y_scale {
                    LogScale::Linear => raw_y,
                    LogScale::Log => {
                        if raw_y.iter().any(|&v| v <= 0.0) {
                            return Err(Error::Outside);
                        }

                        raw_y.iter().map(|&v| Elementary::ln(v)).collect()
                    }
                };

                let curve = makima::MakimaCurve::from_data(makima::OwnedRawCurveData {
                    knots: ln_knots,
                    values: transformed_y,
                    boundary,
                })?;

                LogCurveInner::Makima {
                    inner: curve,
                    y_scale,
                    x_domain,
                }
            }
        };

        Ok(Self {
            inner,
            marker: PhantomData,
        })
    }

    /// Inclusive `(min, max)` domain of the positive independent axis.
    pub fn domain(&self) -> (X, X) {
        let (lo, hi) = match &self.inner {
            LogCurveInner::Broomstick(c) => c.domain(),
            LogCurveInner::Makima { x_domain, .. } => *x_domain,
        };

        (
            X::try_from_sample(lo).expect("validated first knot"),
            X::try_from_sample(hi).expect("validated last knot"),
        )
    }

    /// Scaling mode used for the ordinate ([`LogScale::Linear`] or [`LogScale::Log`]).
    #[inline]
    pub fn y_scale(&self) -> LogScale {
        match &self.inner {
            LogCurveInner::Broomstick(c) => c.y_scale(),
            LogCurveInner::Makima { y_scale, .. } => *y_scale,
        }
    }

    /// Interpolation mode used in transformed coordinates.
    #[inline]
    pub fn interpolation(&self) -> Interpolation {
        match &self.inner {
            LogCurveInner::Broomstick(c) => Interpolation::from(c.interpolation()),
            LogCurveInner::Makima { .. } => Interpolation::Makima,
        }
    }

    /// Interpolate the curve value at a positive coordinate `x`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] if `x` or the interpolated value is non-finite or
    /// overflows the precision of `V`, or [`Error::Outside`] if `x` is non-positive,
    /// lies outside the domain under [`Boundary::Reject`], or the value violates the domain of `V`.
    pub fn sample(&self, x: X) -> Result<V, Error> {
        self.sample_with_cursor(x, &mut Cursor::default())
    }

    /// Interpolate the curve value at a positive coordinate `x`, reusing a segment cursor.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] if `x` or the interpolated value is non-finite or
    /// overflows the precision of `V`, or [`Error::Outside`] if `x` is non-positive,
    /// lies outside the domain under [`Boundary::Reject`], or the value violates the domain of `V`.
    pub fn sample_with_cursor(&self, x: X, cursor: &mut Cursor) -> Result<V, Error> {
        let raw = match &self.inner {
            LogCurveInner::Broomstick(c) => c.sample_with_cursor(x.sample_value(), cursor)?,
            LogCurveInner::Makima { inner, y_scale, .. } => {
                let x_val = x.sample_value();

                if !x_val.is_finite() {
                    return Err(Error::NonFinite);
                }

                if x_val <= 0.0 {
                    return Err(Error::Outside);
                }

                let y = inner.sample_with_hint(Elementary::ln(x_val), &mut 0)?;

                match y_scale {
                    LogScale::Linear => y,
                    LogScale::Log => Elementary::exp(y),
                }
            }
        };

        reconstruct_value(raw)
    }

    /// Interpolate a batch of positive coordinates into `out`, reusing a single cursor.
    ///
    /// # Errors
    ///
    /// Returns [`Error::SampleCount`] if `xs.len() != out.len()`, or any lookup error
    /// from [`Self::sample`].
    pub fn sample_many(&self, xs: &[X], out: &mut [V]) -> Result<(), Error> {
        if xs.len() != out.len() {
            return Err(Error::SampleCount {
                expected: xs.len(),
                actual: out.len(),
            });
        }

        match &self.inner {
            LogCurveInner::Broomstick(c) => {
                let mut cursor = Cursor::default();

                for (&x, dst) in xs.iter().zip(out.iter_mut()) {
                    *dst = reconstruct_value(c.sample_with_cursor(x.sample_value(), &mut cursor)?)?;
                }
            }
            LogCurveInner::Makima { inner, y_scale, .. } => {
                let mut hint = 0usize;

                for (&x, dst) in xs.iter().zip(out.iter_mut()) {
                    let x_val = x.sample_value();

                    if !x_val.is_finite() {
                        return Err(Error::NonFinite);
                    }

                    if x_val <= 0.0 {
                        return Err(Error::Outside);
                    }

                    let y = inner.sample_with_hint(Elementary::ln(x_val), &mut hint)?;
                    let raw = match y_scale {
                        LogScale::Linear => y,
                        LogScale::Log => Elementary::exp(y),
                    };

                    *dst = reconstruct_value(raw)?;
                }
            }
        }

        Ok(())
    }

    /// Return all ascending coordinates inside [`Self::domain`] where the curve equals `target`.
    #[must_use]
    pub fn crossings(&self, target: V) -> Vec<X> {
        let raw_target = target.sample_value();

        let raw_crossings = match &self.inner {
            LogCurveInner::Broomstick(c) => c.crossings(raw_target),
            LogCurveInner::Makima {
                inner,
                y_scale,
                x_domain: (lo, hi),
            } => {
                if !raw_target.is_finite() {
                    return Vec::new();
                }

                let transformed = match y_scale {
                    LogScale::Linear => raw_target,
                    LogScale::Log => {
                        if raw_target <= 0.0 {
                            return Vec::new();
                        }

                        Elementary::ln(raw_target)
                    }
                };

                inner
                    .crossings(transformed)
                    .into_iter()
                    .map(|u| Float::clamp(Elementary::exp(u), *lo, *hi))
                    .collect()
            }
        };

        raw_crossings
            .into_iter()
            .filter_map(X::try_from_sample)
            .collect()
    }

    /// Return the smallest coordinate inside [`Self::domain`] where the curve equals `target`.
    #[must_use]
    pub fn first_crossing(&self, target: V) -> Option<X> {
        let raw_target = target.sample_value();

        let raw = match &self.inner {
            LogCurveInner::Broomstick(c) => c.first_crossing(raw_target),
            LogCurveInner::Makima {
                inner,
                y_scale,
                x_domain: (lo, hi),
            } => {
                if !raw_target.is_finite() {
                    return None;
                }

                let transformed = match y_scale {
                    LogScale::Linear => raw_target,
                    LogScale::Log => (raw_target > 0.0).then(|| Elementary::ln(raw_target))?,
                };

                inner
                    .first_crossing(transformed)
                    .map(|u| Float::clamp(Elementary::exp(u), *lo, *hi))
            }
        };

        raw.and_then(X::try_from_sample)
    }
}
