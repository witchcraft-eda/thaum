#[cfg(feature = "model")]
mod space;
#[cfg(feature = "model")]
pub use space::SpaceTolerance;
#[cfg(feature = "linear")]
mod views;

use crate::Zero;
#[cfg(feature = "linear")]
use crate::scaled::Scaled;
#[cfg(feature = "linear")]
use crate::{Complex, Matrix, Vector};
use crate::{Coordinate, RealScalar};
use broomstick_core::Magnitude;

/// Assert that two values are close under an explicit [`Tolerance`] or
/// `SpaceTolerance`. Values must implement `Copy` and `Debug`.
///
/// Each argument is evaluated once. The tolerance is borrowed, so it can be
/// reused. On failure, reports the expressions, values, tolerance, and scaled
/// error (at most 1 passes). An optional message is formatted only on failure.
/// Scalars, vectors, and points accept a tolerance in their quantity or distance
/// unit. Named spaces use `SpaceTolerance` with per-coordinate limits.
/// Pass owners from `thaum-arrays` by reference (`assert_close!(&actual, &expected, tolerance)`)
/// or pass shared runtime views. Their buffers are never copied for comparison.
///
/// ```
/// # extern crate thaum_core as thaum;
/// use thaum::{assert_close, f64::*};
/// let tolerance = Tolerance::new(1.0 * millimeter, 1e-6)?;
/// assert_close!(1.0 * meter, 100.05 * centimeter, tolerance);
/// assert_close!(1.0 * meter, 100.05 * centimeter, tolerance, "length check");
/// # Ok::<(), thaum::ToleranceError>(())
/// ```
///
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::{assert_close, f64::*};
/// let tolerance = Tolerance::new(1.0 * millimeter, 1e-6).unwrap();
/// assert_close!(1.0 * meter, 1.0 * second, tolerance);
/// ```
#[macro_export]
macro_rules! assert_close {
    ($actual:expr, $expected:expr, $tolerance:expr $(,)?) => {
        $crate::assert_close!($actual, $expected, $tolerance, "")
    };
    ($actual:expr, $expected:expr, $tolerance:expr, $($message:tt)+) => {{
        match (&$actual, &$expected, &$tolerance) {
            (actual, expected, tolerance) => {
                if !tolerance.is_close(*actual, *expected) {
                    ::core::panic!(
                        "assert_close! failed: `{}` ≈ `{}`\n  actual: {:?}\nexpected: {:?}\ntolerance: {:?}\nscaled error (must be <= 1): {:?}\n{}",
                        ::core::stringify!($actual),
                        ::core::stringify!($expected),
                        actual,
                        expected,
                        tolerance,
                        tolerance.scaled_error(*actual, *expected),
                        ::core::format_args!($($message)+),
                    );
                }
            }
        }
    }};
}

/// Error returned when a tolerance component is negative or non-finite.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ToleranceError;
impl core::fmt::Display for ToleranceError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("tolerances must be finite and nonnegative")
    }
}

impl core::error::Error for ToleranceError {}

/// A typed absolute tolerance plus a dimensionless relative tolerance.
/// Uses |actual-expected| <= absolute + relative * max(|actual|, |expected|).
/// Vectors and points use Euclidean distance and the greater magnitude for the
/// relative term. Point magnitudes are measured from their frame's origin.
/// Runtime vectors accept shared views or borrowed owners; runtime matrices use
/// Frobenius distance. Different runtime shapes compare false with infinite
/// scaled error, including differently shaped empty matrices.
/// Use `SpaceTolerance` instead for independent per-coordinate limits.
/// Non-finite values never compare close. Two zero tolerances require equality.
/// Temperature comparisons use `Tolerance<TemperatureDifference>` through
/// Temperature::is_close, with relative tolerance measured from absolute zero.
///
/// ```
/// # extern crate thaum_core as thaum;
/// use thaum::f64::*;
/// let tolerance = Tolerance::new(1.0 * millimeter, 1e-6)?;
/// assert!(tolerance.is_close(1.0 * meter, 100.05 * centimeter));
/// # Ok::<(), thaum::ToleranceError>(())
/// ```
///
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::f64::*;
/// let tolerance = Tolerance::new(1.0 * millimeter, 1e-6).unwrap();
/// tolerance.is_close(1.0 * second, 1.0 * second);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tolerance<Q: Coordinate> {
    absolute: Q,
    relative: Q::Scalar,
}

impl<Q: Coordinate> Tolerance<Q>
where
    Q::Scalar: RealScalar,
{
    /// Construct a tolerance from an absolute limit and a dimensionless relative limit.
    ///
    /// # Errors
    /// Returns [`ToleranceError`] if `absolute` or `relative` is negative or non-finite.
    pub fn new(absolute: Q, relative: Q::Scalar) -> Result<Self, ToleranceError> {
        validate(absolute.into_si().to_f64(), relative.to_f64())?;

        Ok(Self { absolute, relative })
    }

    /// Use only an absolute tolerance; the relative component is zero.
    ///
    /// # Errors
    /// Returns [`ToleranceError`] if `absolute` is negative or non-finite.
    ///
    /// ```
    /// # extern crate thaum_core as thaum;
    /// use thaum::{assert_close, f64::*};
    /// assert_close!(
    ///     1.0 * meter,
    ///     1.0001 * meter,
    ///     Tolerance::from_absolute(1.0 * millimeter)?,
    /// );
    /// # Ok::<(), thaum::ToleranceError>(())
    /// ```
    pub fn from_absolute(absolute: Q) -> Result<Self, ToleranceError> {
        Self::new(absolute, Q::Scalar::zero())
    }

    /// Use only a relative tolerance; the absolute component is zero.
    ///
    /// # Errors
    /// Returns [`ToleranceError`] if `relative` is negative or non-finite.
    ///
    /// ```
    /// # extern crate thaum_core as thaum;
    /// use thaum::f64::*;
    /// let tolerance = Tolerance::<Length>::from_relative(1e-3)?;
    /// assert!(tolerance.is_close(1.0 * meter, 100.05 * centimeter));
    /// # Ok::<(), thaum::ToleranceError>(())
    /// ```
    pub fn from_relative(relative: Q::Scalar) -> Result<Self, ToleranceError> {
        Self::new(Q::from_si(Q::Scalar::zero()), relative)
    }

    /// Return the absolute tolerance component.
    pub fn absolute(self) -> Q {
        self.absolute
    }

    /// Return the dimensionless relative tolerance component.
    pub fn relative(self) -> Q::Scalar {
        self.relative
    }

    /// Error divided by the allowed error. Infinity means non-finite input or
    /// unequal values with zero tolerance. A value <= 1 passes.
    pub fn scaled_error<V: ToleranceValue<Q>>(self, actual: V, expected: V) -> Q::Scalar {
        Q::Scalar::from_f64(actual.tolerance_error(expected, self.absolute, self.relative))
    }

    /// Return `true` if `actual` and `expected` agree within this tolerance (scaled error `<= 1`).
    pub fn is_close<V: ToleranceValue<Q>>(self, actual: V, expected: V) -> bool {
        actual.tolerance_error(expected, self.absolute, self.relative) <= 1.0
    }
}

/// A value that can be compared using a tolerance in quantity `Q`.
/// Scalars use absolute differences; vectors and points use Euclidean distance.
/// Both operands must have the same type, including frame, shape and precision.
///
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::{assert_close, f64::*};
/// assert_close!(
///     [1.0, 2.0] * meter,
///     1.0 * meter,
///     Tolerance::from_absolute(1.0 * millimeter).unwrap(),
/// );
/// ```
///
///
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::{assert_close, f64::*};
/// assert_close!(
///     [1.0_f32, 2.0, 3.0] * thaum::f32::meter,
///     [1.0_f64, 2.0, 3.0] * meter,
///     Tolerance::from_absolute(1.0 * millimeter).unwrap(),
/// );
/// ```
pub trait ToleranceValue<Q: Coordinate>: Copy
where
    Q::Scalar: RealScalar,
{
    /// Error divided by `absolute + relative * max(magnitude(self), magnitude(expected))`.
    /// Return infinity for non-finite inputs or unequal values with zero tolerance.
    fn tolerance_error(self, expected: Self, absolute: Q, relative: Q::Scalar) -> f64;
}

impl<Q: Coordinate> ToleranceValue<Q> for Q
where
    Q::Scalar: RealScalar,
{
    fn tolerance_error(self, expected: Self, absolute: Q, relative: Q::Scalar) -> f64 {
        scaled_error(
            self.into_si().to_f64(),
            expected.into_si().to_f64(),
            absolute.into_si().to_f64(),
            relative.to_f64(),
        )
    }
}

#[cfg(feature = "linear")]
impl<Q: Coordinate, const N: usize, F> ToleranceValue<Q> for Vector<Q, N, F>
where
    Q::Scalar: RealScalar,
{
    fn tolerance_error(self, expected: Self, absolute: Q, relative: Q::Scalar) -> f64 {
        component_tolerance_error(
            self.into_array().into_iter().zip(expected.into_array()),
            absolute,
            relative,
        )
    }
}

#[cfg(feature = "linear")]
impl<Q: Coordinate> ToleranceValue<Q> for Complex<Q>
where
    Q::Scalar: RealScalar,
{
    fn tolerance_error(self, expected: Self, absolute: Q, relative: Q::Scalar) -> f64 {
        component_tolerance_error(
            [(self.re, expected.re), (self.im, expected.im)],
            absolute,
            relative,
        )
    }
}

#[cfg(feature = "linear")]
impl<Q: Coordinate, const R: usize, const C: usize> ToleranceValue<Q> for Matrix<Q, R, C>
where
    Q::Scalar: RealScalar,
{
    fn tolerance_error(self, expected: Self, absolute: Q, relative: Q::Scalar) -> f64 {
        component_tolerance_error(
            self.into_array()
                .into_iter()
                .flatten()
                .zip(expected.into_array().into_iter().flatten()),
            absolute,
            relative,
        )
    }
}

// Both iterators must already have matching shapes. Shared with runtime views
// so range protection and non-finite/zero-tolerance rules stay identical.
#[cfg(feature = "linear")]
pub(crate) fn component_tolerance_error<Q: Coordinate>(
    pairs: impl IntoIterator<Item = (Q, Q)>,
    absolute: Q,
    relative: Q::Scalar,
) -> f64
where
    Q::Scalar: RealScalar,
{
    let mut actual_norm = Scaled::new(0.0_f64);
    let mut expected_norm = Scaled::new(0.0_f64);
    let mut distance = Scaled::new(0.0_f64);
    let mut equal = true;

    for (a, b) in pairs {
        let a = a.into_si().to_f64();
        let b = b.into_si().to_f64();

        if !a.is_finite() || !b.is_finite() {
            return f64::INFINITY;
        }

        equal &= a == b;
        let a = Scaled::new(a);
        let b = Scaled::new(b);
        actual_norm = actual_norm.hypot(a);
        expected_norm = expected_norm.hypot(b);
        distance = distance.hypot(a.plus(b.negative()));
    }

    if equal {
        return 0.0;
    }

    let magnitude = if actual_norm.abs_greater_than(expected_norm) {
        actual_norm
    } else {
        expected_norm
    };
    let limit = Scaled::new(absolute.into_si().to_f64())
        .plus(magnitude.product(Scaled::new(relative.to_f64())));
    distance.ratio(limit)
}

fn validate(absolute: f64, relative: f64) -> Result<(), ToleranceError> {
    if absolute.is_finite() && relative.is_finite() && absolute >= 0.0 && relative >= 0.0 {
        Ok(())
    } else {
        Err(ToleranceError)
    }
}

pub(crate) fn scaled_error(a: f64, b: f64, absolute: f64, relative: f64) -> f64 {
    affine_error(a, b, absolute, relative, 0.0)
}

// Compare differences in the original coordinates. Only relative tolerance
// depends on the distance from the physical origin.
pub(crate) fn affine_error(a: f64, b: f64, absolute: f64, relative: f64, offset: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() {
        return f64::INFINITY;
    }

    if a == b {
        return 0.0;
    }

    let magnitude = if relative == 0.0 {
        Magnitude::abs(a).max(Magnitude::abs(b))
    } else {
        Magnitude::abs(a + offset).max(Magnitude::abs(b + offset))
    };
    let scale = magnitude.max(absolute);
    let limit = absolute / scale + relative * (magnitude / scale);
    // Preserve close differences before scaling, but avoid overflow for opposite signs.
    let difference = a - b;
    let difference = if difference.is_finite() {
        Magnitude::abs(difference) / scale
    } else {
        Magnitude::abs(a / scale - b / scale)
    };

    if limit == 0.0 {
        f64::INFINITY
    } else {
        difference / limit
    }
}
