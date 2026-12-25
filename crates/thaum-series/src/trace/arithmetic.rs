use alloc::vec::Vec;
use core::ops::{Add, Div, Mul, Sub};

use super::Trace;
use crate::SeriesError;
use broomstick_core::{Elementary, Scaled};
use broomstick_interpolation::Cursor;
use broomstick_sum::ScaledSum;
use thaum::conversion::LinearScale;
use thaum::f64::{Current, Frequency, Voltage, ampere, volt};
use thaum::{Coordinate, ReadingError, RealScalar, SampleValue, Slope};
use thaum_signals::{CurrentNoiseDensity, CurrentPsd, VoltageNoiseDensity, VoltagePsd};

/// Require exact coordinates after conversion to a common scale. Callers
/// can explicitly resample a trace if the two axes have different knots.
///
/// # Errors
///
/// Returns [`SeriesError::LengthMismatch`] if `left` and `right` have different lengths,
/// or [`SeriesError::AxisMismatch`] if their coordinates differ at any index.
pub fn check_axis<X: SampleValue>(left: &[X], right: &[X]) -> Result<(), SeriesError> {
    if left.len() != right.len() {
        return Err(SeriesError::LengthMismatch {
            samples: left.len(),
            coordinates: right.len(),
        });
    }

    if let Some(index) = left
        .iter()
        .zip(right)
        .position(|(a, b)| a.sample_value() != b.sample_value())
    {
        return Err(SeriesError::AxisMismatch { index });
    }
    Ok(())
}

// Accumulate in the native scales, then convert the result just once. A
// derivative needs the ratio of the two scales, an integral their product.
fn checked<T: Coordinate>(
    index: usize,
    value: f64,
    numerator: LinearScale,
    denominator: LinearScale,
) -> Result<T, SeriesError> {
    numerator
        .try_convert_to(value, denominator)
        .map(T::from_si)
        .map_err(|_| SeriesError::SampleRange { index })
}

fn apply_scale(scaled: Scaled<f64>, scale: LinearScale) -> Scaled<f64> {
    match scale {
        LinearScale::Multiply(f) => scaled.product(Scaled::new(f)),
        LinearScale::Divide(f) => scaled.quotient(Scaled::new(f)),
    }
}

macro_rules! binary {
    ($method:ident, $op:ident, $action:ident) => {
        #[doc = concat!(
            "Apply `",
            stringify!($op),
            "` to samples on identical axes.\n\n",
            "# Errors\n\n",
            "Returns [`SeriesError::LengthMismatch`] or [`SeriesError::AxisMismatch`] if the ",
            "two traces do not share identical axis coordinates, or [`SeriesError::InvalidTrace`] ",
            "if any resulting sample fails trace validation.",
        )]
        pub fn $method<Z, C, D>(
            &self,
            other: &Trace<X, Z, C, D>,
        ) -> Result<Trace<X, Y::Output>, SeriesError>
        where
            Z: SampleValue,
            C: AsRef<[X]>,
            D: AsRef<[Z]>,
            Y: $op<Z>,
            Y::Output: SampleValue,
        {
            check_axis(self.axis(), other.axis())?;
            let values = self
                .values()
                .iter()
                .copied()
                .zip(other.values().iter().copied())
                .map(|(a, b)| a.$action(b))
                .collect();
            Ok(Trace::new(self.axis().to_vec(), values)?)
        }
    };
}

impl<X: SampleValue, Y: SampleValue, A: AsRef<[X]>, B: AsRef<[Y]>> Trace<X, Y, A, B> {
    binary!(try_add, Add, add);
    binary!(try_sub, Sub, sub);
    binary!(try_mul, Mul, mul);
    binary!(try_div, Div, div);

    /// Interpolate at new, strictly increasing knots within the original domain,
    /// reusing a segment cursor so monotonic grids run in $O(M + N)$ instead of $O(M \log N)$.
    ///
    /// # Errors
    ///
    /// Returns [`SeriesError::InvalidTrace`] if any target knot is non-finite or outside
    /// [`Self::domain`], or if `axis` fails trace validation.
    pub fn resample(&self, axis: &[X]) -> Result<Trace<X, Y>, SeriesError> {
        let mut cursor = Cursor::default();
        let mut values = Vec::with_capacity(axis.len());
        for &x in axis {
            values.push(self.interpolate_with_cursor(x, &mut cursor)?);
        }
        Ok(Trace::new(axis.to_vec(), values)?)
    }

    /// The area under the piecewise-linear curve. The unit is determined
    /// by the samples and the axis step, for example watts times seconds.
    /// Readings on either axis apply their step scales in extended range before
    /// narrowing to `Z`, avoiding intermediate overflow.
    ///
    /// # Errors
    ///
    /// Returns [`SeriesError::SampleRange`] if the integrated result is non-finite or
    /// overflows the precision of `Z`.
    pub fn integrate<Z: Coordinate>(&self) -> Result<Z, SeriesError>
    where
        Y: SampleValue<Step = Y>,
        Y::StepQuantity: Mul<X::StepQuantity, Output = Z>,
    {
        let mut sum = ScaledSum::<f64>::new();
        for segment in self.curve.segments() {
            let half_width = Scaled::new(segment.width).shifted(-1);
            let [a, b] = segment.values;
            sum.add_product(half_width, Scaled::new(a));
            sum.add_product(half_width, Scaled::new(b));
        }
        let mut total = sum.total();
        total = apply_scale(total, Y::step_scale());
        total = apply_scale(total, X::step_scale());
        let si = total.rounded();
        let narrowed = Z::Scalar::from_f64(si);
        if !si.is_finite() || !narrowed.to_f64().is_finite() {
            return Err(SeriesError::SampleRange {
                index: self.axis().len() - 1,
            });
        }
        Ok(Z::from_si(narrowed))
    }

    /// Accumulated area at every knot, starting at zero.
    ///
    /// # Errors
    ///
    /// Returns [`SeriesError::Integration`] if cumulative quadrature fails,
    /// [`SeriesError::SampleRange`] if any accumulated value overflows `Z`, or
    /// [`SeriesError::InvalidTrace`] if the resulting trace is invalid.
    pub fn cumulative_integral<Z: Coordinate>(&self) -> Result<Trace<X, Z>, SeriesError>
    where
        Y: SampleValue<Step = Y>,
        Y::StepQuantity: Mul<X::StepQuantity, Output = Z>,
    {
        let (x, y): (Vec<_>, Vec<_>) = self
            .iter()
            .map(|(x, y)| (x.sample_value(), y.sample_value()))
            .unzip();
        let values = broomstick_quadrature::cumulative_trapezoid(&x, &y)?
            .into_iter()
            .enumerate()
            .map(|(i, v)| checked(i, v, Y::step_scale(), X::step_scale().inverse()))
            .collect::<Result<_, _>>()?;
        Ok(Trace::new(self.axis().to_vec(), values)?)
    }

    /// Continuous axis-weighted mean `(1 / (x_end - x_start)) ∫ y(x) dx` over the
    /// piecewise-linear curve. Unlike discrete sample averaging, this is accurate on
    /// non-uniform adaptive time grids and works for affine types such as `Temperature`.
    ///
    /// # Errors
    ///
    /// Returns [`SeriesError::SampleRange`] if the computed mean is non-finite or
    /// cannot be represented as `Y`.
    pub fn mean(&self) -> Result<Y, SeriesError> {
        let (x0, x1) = self.curve.domain();
        let span = Scaled::from(x1) - Scaled::from(x0);
        // Subtract y[0] before integrating to preserve precision on affine offsets
        // (e.g. Kelvin temperatures near 300 K) and large DC pedestals.
        let y_ref = self.values()[0].sample_value();
        let mut sum = ScaledSum::<f64>::new();
        for segment in self.curve.segments() {
            let half_width = Scaled::new(segment.width).shifted(-1);
            let [a, b] = segment.values;
            sum.add_product(half_width, Scaled::from(a) - Scaled::from(y_ref));
            sum.add_product(half_width, Scaled::from(b) - Scaled::from(y_ref));
        }
        let delta = sum.total().quotient(span).rounded();
        let mean_native = y_ref + delta;
        if !mean_native.is_finite() || !Y::Precision::from_f64(mean_native).to_f64().is_finite() {
            return Err(SeriesError::SampleRange {
                index: self.axis().len() - 1,
            });
        }
        Y::try_from_sample(mean_native).ok_or(SeriesError::SampleRange {
            index: self.axis().len() - 1,
        })
    }

    /// Continuous axis-weighted root-mean-square `√((1 / (x_end - x_start)) ∫ y(x)² dx)`
    /// over the piecewise-linear curve using the exact quadratic segment integral
    /// `∫ (a(1-t) + bt)² dt = (h / 3)(a² + ab + b²)` in extended range.
    ///
    /// # Errors
    ///
    /// Returns [`SeriesError::SampleRange`] if the computed RMS value is non-finite or
    /// overflows the precision of `Y`.
    pub fn rms(&self) -> Result<Y::StepQuantity, SeriesError>
    where
        Y: SampleValue<Step = Y>,
    {
        let (x0, x1) = self.curve.domain();
        let span = Scaled::from(x1) - Scaled::from(x0);
        let third = Scaled::new(3.0);
        let mut sum = ScaledSum::<f64>::new();
        for segment in self.curve.segments() {
            let w_third = Scaled::new(segment.width).quotient(third);
            let a = Scaled::new(segment.values[0]);
            let b = Scaled::new(segment.values[1]);
            // a² + ab + b² = a(a + b) + b² (all terms accumulated in extended range)
            sum.add_product(w_third, a * a);
            sum.add_product(w_third, a * b);
            sum.add_product(w_third, b * b);
        }
        let mean_sq = sum.total().quotient(span);
        let rms_native = mean_sq.sqrt();
        let rms_si = apply_scale(rms_native, Y::step_scale()).rounded();
        let narrowed = Y::Precision::from_f64(rms_si);
        if !rms_si.is_finite() || !narrowed.to_f64().is_finite() {
            return Err(SeriesError::SampleRange {
                index: self.axis().len() - 1,
            });
        }
        Ok(Y::StepQuantity::from_si(narrowed))
    }

    /// Three-point derivative on a possibly nonuniform grid, with one-sided
    /// secants at the two ends. Point values are differentiated as differences.
    /// The derivative uses the physical ratio even when the scales differ.
    ///
    /// # Errors
    ///
    /// Returns [`SeriesError::SampleRange`] if any slope overflows or cannot be
    /// converted to `Z`, or [`SeriesError::InvalidTrace`] if the resulting trace is invalid.
    pub fn derivative<Z: Coordinate>(&self) -> Result<Trace<X, Z>, SeriesError>
    where
        Y::StepQuantity: Div<X::StepQuantity, Output = Z>,
    {
        let values = self.map_slopes(Slope::try_quantity)?;
        Ok(Trace::new(self.axis().to_vec(), values)?)
    }

    /// One derivative per knot, in axis order. Uses the same stencil as
    /// [`derivative`](Self::derivative) and also supports unnamed quotients.
    ///
    /// # Errors
    ///
    /// Returns [`SeriesError::SampleRange`] if any knot slope is non-finite or outside
    /// the representable range of [`Slope`].
    pub fn slopes(&self) -> Result<Vec<Slope<X, Y>>, SeriesError> {
        self.map_slopes(Ok)
    }

    fn map_slopes<T>(
        &self,
        convert: impl Fn(Slope<X, Y>) -> Result<T, ReadingError>,
    ) -> Result<Vec<T>, SeriesError> {
        let x = self.axis();
        let y = self.values();
        let segment = |i: usize| {
            let width = x[i + 1].sample_value() - x[i].sample_value();
            let a = y[i].sample_value();
            let b = y[i + 1].sample_value();
            let slope = broomstick_differentiation::secant(a, b, width);
            (width, slope)
        };

        let rate_at = |index, slope| {
            Slope::try_from_scaled(slope)
                .and_then(&convert)
                .map_err(|_| SeriesError::SampleRange { index })
        };
        let mut values = Vec::with_capacity(x.len());
        let (mut width, mut slope) = segment(0);
        values.push(rate_at(0, slope)?);
        for i in 1..x.len() - 1 {
            let (next_width, next_slope) = segment(i);
            let rate =
                broomstick_differentiation::three_point(slope, next_slope, width, next_width);
            values.push(rate_at(i, rate)?);
            width = next_width;
            slope = next_slope;
        }
        values.push(rate_at(x.len() - 1, slope)?);
        Ok(values)
    }
}

impl<A: AsRef<[Frequency]>, B: AsRef<[VoltageNoiseDensity]>>
    Trace<Frequency, VoltageNoiseDensity, A, B>
{
    /// Log-log power-law integrated RMS voltage `√(∫ vₙ(f)² df)` over the frequency trace.
    /// Exact for $1/f$ flicker + white noise spectra across arbitrary decade spans.
    ///
    /// # Errors
    ///
    /// Returns [`SeriesError::Integration`] if power-law quadrature fails (for example,
    /// non-positive frequency knots or negative noise density values).
    pub fn integrated_rms(&self) -> Result<Voltage, SeriesError> {
        let f: Vec<f64> = self.axis().iter().map(|x| x.sample_value()).collect();
        let vn: Vec<f64> = self.values().iter().map(|y| y.v_per_rthz()).collect();
        let v_rms = broomstick_quadrature::integrated_rms(&f, &vn)?;
        Ok(v_rms * volt)
    }
}

impl<A: AsRef<[Frequency]>, B: AsRef<[CurrentNoiseDensity]>>
    Trace<Frequency, CurrentNoiseDensity, A, B>
{
    /// Log-log power-law integrated RMS current `√(∫ iₙ(f)² df)` over the frequency trace.
    ///
    /// # Errors
    ///
    /// Returns [`SeriesError::Integration`] if power-law quadrature fails (for example,
    /// non-positive frequency knots or negative noise density values).
    pub fn integrated_rms(&self) -> Result<Current, SeriesError> {
        let f: Vec<f64> = self.axis().iter().map(|x| x.sample_value()).collect();
        let in_: Vec<f64> = self.values().iter().map(|y| y.a_per_rthz()).collect();
        let i_rms = broomstick_quadrature::integrated_rms(&f, &in_)?;
        Ok(i_rms * ampere)
    }
}

impl<A: AsRef<[Frequency]>, B: AsRef<[VoltagePsd]>> Trace<Frequency, VoltagePsd, A, B> {
    /// Log-log power-law integrated RMS voltage `√(∫ S_v(f) df)` over the voltage PSD trace.
    ///
    /// # Errors
    ///
    /// Returns [`SeriesError::Integration`] if power-law quadrature fails (for example,
    /// non-positive frequency knots or negative PSD values).
    pub fn integrated_rms(&self) -> Result<Voltage, SeriesError> {
        let f: Vec<f64> = self.axis().iter().map(|x| x.sample_value()).collect();
        let psd: Vec<f64> = self.values().iter().map(|y| y.v2_per_hz()).collect();
        let var = broomstick_quadrature::power_law(&f, &psd)?;
        Ok(Elementary::sqrt(var) * volt)
    }
}

impl<A: AsRef<[Frequency]>, B: AsRef<[CurrentPsd]>> Trace<Frequency, CurrentPsd, A, B> {
    /// Log-log power-law integrated RMS current `√(∫ S_i(f) df)` over the current PSD trace.
    ///
    /// # Errors
    ///
    /// Returns [`SeriesError::Integration`] if power-law quadrature fails (for example,
    /// non-positive frequency knots or negative PSD values).
    pub fn integrated_rms(&self) -> Result<Current, SeriesError> {
        let f: Vec<f64> = self.axis().iter().map(|x| x.sample_value()).collect();
        let psd: Vec<f64> = self.values().iter().map(|y| y.a2_per_hz()).collect();
        let var = broomstick_quadrature::power_law(&f, &psd)?;
        Ok(Elementary::sqrt(var) * ampere)
    }
}
