//! Typed 1D complex-valued curves (`ComplexCurve`).

use alloc::vec::Vec;
use core::marker::PhantomData;

use broomstick_core::{Elementary, Float};
use broomstick_interpolation::{Boundary, ComplexInterpolation, Cursor, Error, LogScale};
use thaum::Coordinate;

use crate::Value;
use crate::makima;
use crate::types::{Axis, Interpolation};

#[derive(Clone, Debug)]
enum ComplexCurveInner {
    Broomstick(broomstick_interpolation::ComplexCurve),
    Makima {
        first: makima::MakimaCurve<makima::OwnedRawCurveData>,
        second: makima::MakimaCurve<makima::OwnedRawCurveData>,
        x_scale: LogScale,
        repr: ComplexInterpolation,
        x_domain: (f64, f64),
    },
}

/// Typed 1D complex-valued curve supporting Cartesian (`Re/Im`) and unwrapped Polar
/// (`|z| e^{jθ}`) interpolation on linear or logarithmic axes (e.g. Touchstone S/Y/Z
/// parameters and AC transfer functions).
#[derive(Clone, Debug)]
pub struct ComplexCurve<X, V> {
    inner: ComplexCurveInner,
    marker: PhantomData<fn(X) -> V>,
}

impl<X: Value, V: Coordinate<Scalar = f64>> ComplexCurve<X, V> {
    /// Construct a complex-valued 1D curve from an owned axis and complex sample values.
    ///
    /// # Errors
    ///
    /// Rejects invalid axes, non-positive knots when `x_scale == LogScale::Log`,
    /// mismatched counts, non-finite samples, and open periodic seams.
    pub fn new(
        axis: Axis<X>,
        values: &[thaum::Complex<V>],
        x_scale: LogScale,
        representation: ComplexInterpolation,
        interpolation: impl Into<Interpolation>,
    ) -> Result<Self, Error> {
        Self::from_slices(
            &axis.knots,
            values,
            axis.boundary,
            x_scale,
            representation,
            interpolation,
        )
    }

    /// Construct a complex-valued 1D curve from borrowed knot and complex sample slices.
    ///
    /// # Errors
    ///
    /// Rejects invalid axes, non-positive knots when `x_scale == LogScale::Log`,
    /// mismatched counts, non-finite samples, and open periodic seams.
    pub fn from_slices(
        knots: &[X],
        values: &[thaum::Complex<V>],
        boundary: Boundary,
        x_scale: LogScale,
        representation: ComplexInterpolation,
        interpolation: impl Into<Interpolation>,
    ) -> Result<Self, Error> {
        let raw_x: Vec<f64> = knots.iter().map(|x| x.sample_value()).collect();
        let raw_z: Vec<broomstick_complex::Complex64> = values
            .iter()
            .map(|z| broomstick_complex::Complex64::new(z.re.into_si(), z.im.into_si()))
            .collect();
        let interpolation = interpolation.into();

        let inner = match interpolation {
            Interpolation::Linear => {
                ComplexCurveInner::Broomstick(broomstick_interpolation::ComplexCurve::from_slices(
                    &raw_x,
                    &raw_z,
                    boundary,
                    x_scale,
                    representation,
                    broomstick_interpolation::Interpolation::Linear,
                )?)
            }
            Interpolation::MonotoneCubic => {
                ComplexCurveInner::Broomstick(broomstick_interpolation::ComplexCurve::from_slices(
                    &raw_x,
                    &raw_z,
                    boundary,
                    x_scale,
                    representation,
                    broomstick_interpolation::Interpolation::MonotoneCubic,
                )?)
            }
            Interpolation::CubicSpline(spline) => {
                ComplexCurveInner::Broomstick(broomstick_interpolation::ComplexCurve::from_slices(
                    &raw_x,
                    &raw_z,
                    boundary,
                    x_scale,
                    representation,
                    broomstick_interpolation::Interpolation::CubicSpline(spline),
                )?)
            }
            Interpolation::Makima => {
                makima::validate_raw_knots(&raw_x)?;

                if raw_z.len() != raw_x.len() {
                    return Err(Error::SampleCount {
                        expected: raw_x.len(),
                        actual: raw_z.len(),
                    });
                }

                if let Some(index) = raw_z
                    .iter()
                    .position(|z| !z.re.is_finite() || !z.im.is_finite())
                {
                    return Err(Error::NonFiniteSample { index });
                }

                let x_domain = (raw_x[0], raw_x[raw_x.len() - 1]);
                let mapped_knots = match x_scale {
                    LogScale::Linear => raw_x,
                    LogScale::Log => {
                        if raw_x[0] <= 0.0 {
                            return Err(Error::NonPositiveKnot);
                        }

                        raw_x.iter().map(|&k| Elementary::ln(k)).collect()
                    }
                };

                let (v1, v2): (Vec<f64>, Vec<f64>) = match representation {
                    ComplexInterpolation::Cartesian => (
                        raw_z.iter().map(|z| z.re).collect(),
                        raw_z.iter().map(|z| z.im).collect(),
                    ),
                    ComplexInterpolation::Polar => {
                        let mut mags = Vec::with_capacity(raw_z.len());
                        let mut phases = Vec::with_capacity(raw_z.len());
                        let mut prev_phase = 0.0_f64;

                        for (i, z) in raw_z.iter().enumerate() {
                            mags.push(Float::hypot(z.re, z.im));

                            let raw = Float::atan2(z.im, z.re);
                            let unwrapped = if i == 0 {
                                raw
                            } else {
                                let mut delta = raw - prev_phase;
                                delta -= Float::round(delta / core::f64::consts::TAU)
                                    * core::f64::consts::TAU;
                                prev_phase + delta
                            };

                            prev_phase = unwrapped;
                            phases.push(unwrapped);
                        }

                        (mags, phases)
                    }
                };

                let first = makima::MakimaCurve::from_data(makima::OwnedRawCurveData {
                    knots: mapped_knots.clone(),
                    values: v1,
                    boundary,
                })?;
                let second = makima::MakimaCurve::from_data(makima::OwnedRawCurveData {
                    knots: mapped_knots,
                    values: v2,
                    boundary,
                })?;

                ComplexCurveInner::Makima {
                    first,
                    second,
                    x_scale,
                    repr: representation,
                    x_domain,
                }
            }
        };

        Ok(Self {
            inner,
            marker: PhantomData,
        })
    }

    /// Inclusive `(min, max)` domain of the independent axis.
    pub fn domain(&self) -> (X, X) {
        let (lo, hi) = match &self.inner {
            ComplexCurveInner::Broomstick(c) => c.domain(),
            ComplexCurveInner::Makima { x_domain, .. } => *x_domain,
        };

        (
            X::try_from_sample(lo).expect("validated first knot"),
            X::try_from_sample(hi).expect("validated last knot"),
        )
    }

    /// Scaling mode of the independent axis ([`LogScale::Linear`] or [`LogScale::Log`]).
    #[inline]
    pub fn x_scale(&self) -> LogScale {
        match &self.inner {
            ComplexCurveInner::Broomstick(c) => c.x_scale(),
            ComplexCurveInner::Makima { x_scale, .. } => *x_scale,
        }
    }

    /// Complex coordinate representation ([`ComplexInterpolation::Cartesian`] or [`ComplexInterpolation::Polar`]).
    #[inline]
    pub fn representation(&self) -> ComplexInterpolation {
        match &self.inner {
            ComplexCurveInner::Broomstick(c) => c.representation(),
            ComplexCurveInner::Makima { repr, .. } => *repr,
        }
    }

    /// Underlying scalar interpolation mode.
    #[inline]
    pub fn interpolation(&self) -> Interpolation {
        match &self.inner {
            ComplexCurveInner::Broomstick(c) => Interpolation::from(c.interpolation()),
            ComplexCurveInner::Makima { .. } => Interpolation::Makima,
        }
    }

    /// Interpolate the complex value at `x`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] if `x` or either interpolated component is non-finite,
    /// or [`Error::Outside`] if `x` is non-positive on a logarithmic axis or lies outside
    /// the domain under [`Boundary::Reject`].
    pub fn sample(&self, x: X) -> Result<thaum::Complex<V>, Error> {
        self.sample_with_cursor(x, &mut Cursor::default())
    }

    /// Interpolate the complex value at `x`, reusing a segment cursor.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] if `x` or either interpolated component is non-finite,
    /// or [`Error::Outside`] if `x` is non-positive on a logarithmic axis or lies outside
    /// the domain under [`Boundary::Reject`].
    pub fn sample_with_cursor(
        &self,
        x: X,
        cursor: &mut Cursor,
    ) -> Result<thaum::Complex<V>, Error> {
        let (re, im) = match &self.inner {
            ComplexCurveInner::Broomstick(c) => {
                let z = c.sample_with_cursor(x.sample_value(), cursor)?;
                (z.re, z.im)
            }
            ComplexCurveInner::Makima {
                first,
                second,
                x_scale,
                repr,
                ..
            } => {
                let raw_x = x.sample_value();
                let q = match x_scale {
                    LogScale::Linear => raw_x,
                    LogScale::Log => {
                        if !raw_x.is_finite() {
                            return Err(Error::NonFinite);
                        }

                        if raw_x <= 0.0 {
                            return Err(Error::Outside);
                        }

                        Elementary::ln(raw_x)
                    }
                };

                let mut hint = 0usize;
                let a = first.sample_with_hint(q, &mut hint)?;
                let b = second.sample_with_hint(q, &mut hint)?;

                let (re, im) = match repr {
                    ComplexInterpolation::Cartesian => (a, b),
                    ComplexInterpolation::Polar => {
                        let (s, c) = Elementary::sin_cos(b);
                        (a * c, a * s)
                    }
                };

                if !re.is_finite() || !im.is_finite() {
                    return Err(Error::NonFinite);
                }

                (re, im)
            }
        };

        Ok(thaum::Complex::new(V::from_si(re), V::from_si(im)))
    }

    /// Interpolate a batch of coordinates into `out`, reusing a single cursor.
    ///
    /// # Errors
    ///
    /// Returns [`Error::SampleCount`] if `xs.len() != out.len()`, or any lookup error
    /// from [`Self::sample`].
    pub fn sample_many(&self, xs: &[X], out: &mut [thaum::Complex<V>]) -> Result<(), Error> {
        if xs.len() != out.len() {
            return Err(Error::SampleCount {
                expected: xs.len(),
                actual: out.len(),
            });
        }

        match &self.inner {
            ComplexCurveInner::Broomstick(c) => {
                let mut cursor = Cursor::default();

                for (&x, dst) in xs.iter().zip(out.iter_mut()) {
                    let z = c.sample_with_cursor(x.sample_value(), &mut cursor)?;
                    *dst = thaum::Complex::new(V::from_si(z.re), V::from_si(z.im));
                }
            }
            ComplexCurveInner::Makima {
                first,
                second,
                x_scale,
                repr,
                ..
            } => {
                let mut hint = 0usize;

                for (&x, dst) in xs.iter().zip(out.iter_mut()) {
                    let raw_x = x.sample_value();
                    let q = match x_scale {
                        LogScale::Linear => raw_x,
                        LogScale::Log => {
                            if !raw_x.is_finite() {
                                return Err(Error::NonFinite);
                            }

                            if raw_x <= 0.0 {
                                return Err(Error::Outside);
                            }

                            Elementary::ln(raw_x)
                        }
                    };

                    let a = first.sample_with_hint(q, &mut hint)?;
                    let b = second.sample_with_hint(q, &mut hint)?;

                    let (re, im) = match repr {
                        ComplexInterpolation::Cartesian => (a, b),
                        ComplexInterpolation::Polar => {
                            let (s, c) = Elementary::sin_cos(b);
                            (a * c, a * s)
                        }
                    };

                    if !re.is_finite() || !im.is_finite() {
                        return Err(Error::NonFinite);
                    }

                    *dst = thaum::Complex::new(V::from_si(re), V::from_si(im));
                }
            }
        }

        Ok(())
    }
}
