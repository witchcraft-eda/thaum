#![cfg_attr(not(feature = "std"), no_std)]
#![doc = include_str!("../README.md")]
#![deny(missing_docs)]
//! # Compile-time safety
//!
//! Axis and value quantity kinds are checked at compile time:
//!
//! ```compile_fail
//! use thaum::f64::*;
//! use thaum_tables::{Axis, Boundary, Curve, Interpolation};
//!
//! let curve = Curve::new(
//!     Axis::new(vec![0.0 * second, 1.0 * second], Boundary::Clamp),
//!     vec![0.0 * volt, 5.0 * volt],
//!     Interpolation::Linear,
//! ).unwrap();
//! let _ = curve.sample(0.5 * meter);
//! ```
//!
//! ```compile_fail
//! use thaum::f64::*;
//! use thaum_tables::{Axis, Boundary, Curve, Interpolation};
//!
//! let curve = Curve::new(
//!     Axis::new(vec![0.0 * second, 1.0 * second], Boundary::Clamp),
//!     vec![0.0 * volt, 5.0 * volt],
//!     Interpolation::Linear,
//! ).unwrap();
//! let _: Current = curve.sample(0.5 * second).unwrap();
//! ```
//!
//! ```compile_fail
//! use thaum::f64::*;
//! use thaum_tables::Slope;
//!
//! let a: Slope<Time, Voltage> = Slope::try_from_si(1.0).unwrap();
//! let b: Slope<Length, Voltage> = a;
//! let _ = b;
//! ```
#![forbid(unsafe_code)]

extern crate alloc;

#[cfg(all(test, not(feature = "std")))]
extern crate std;

mod chebyshev;
mod makima;
#[cfg(feature = "serde")]
mod serde_support;

use alloc::vec::Vec;
use core::marker::PhantomData;
use core::ops::Mul;

use broomstick_core::{Elementary, Float, Scaled};
#[cfg(feature = "complex")]
pub use broomstick_interpolation::ComplexInterpolation;
use broomstick_interpolation::Samples;
pub use broomstick_interpolation::{Boundary, Cursor, Error, LogScale, SplineBoundary};
use broomstick_sum::ScaledSum;
pub use chebyshev::ChebyshevCurve;
use thaum::Coordinate;
use thaum::conversion::LinearScale;
#[cfg(feature = "autodiff")]
use thaum::differentiation::Dual;
pub use thaum::{SampleValue as Value, Slope};

/// Interpolation scheme used between adjacent knots on a 1D curve.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Interpolation {
    /// Join adjacent knots with straight line segments.
    Linear,
    /// Shape-preserving piecewise cubic Hermite interpolation (PCHIP, $C^1$).
    MonotoneCubic,
    /// Modified Akima piecewise cubic Hermite interpolation (`makima`, $C^1$),
    /// smoothly blending local secants with reduced overshoot on flat/step transitions.
    Makima,
    /// Global $C^2$ cubic spline with the requested endpoint boundary condition.
    CubicSpline(SplineBoundary),
}

impl From<broomstick_interpolation::Interpolation> for Interpolation {
    #[inline]
    fn from(kind: broomstick_interpolation::Interpolation) -> Self {
        match kind {
            broomstick_interpolation::Interpolation::Linear => Self::Linear,
            broomstick_interpolation::Interpolation::MonotoneCubic => Self::MonotoneCubic,
            broomstick_interpolation::Interpolation::Makima => Self::Makima,
            broomstick_interpolation::Interpolation::CubicSpline(boundary) => {
                Self::CubicSpline(boundary)
            }
        }
    }
}

fn physical_secant<X: Value, V: Value>(a: f64, b: f64, width: f64) -> f64 {
    let slope = broomstick_differentiation::secant(a, b, width);
    // The interpolator rejects a non-finite partial before returning it.
    Slope::<X, V>::try_from_scaled(slope).map_or(f64::NAN, Slope::per_si)
}

fn slope<X: Value, V: Value>(si: f64) -> Result<Slope<X, V>, Error> {
    Slope::try_from_si(si).map_err(|_| Error::NonFinite)
}

fn slope_from_native<X: Value, V: Value>(native: f64) -> Result<Slope<X, V>, Error> {
    Slope::try_from_scaled(Scaled::new(native)).map_err(|_| Error::NonFinite)
}

/// Reconstruct a typed value from an interpolated `f64` coordinate, distinguishing
/// precision overflow (`Error::NonFinite`, e.g. `f32` range overflow) from domain
/// violations (`Error::Outside`, e.g. negative `AbsolutePressure`).
fn reconstruct_value<V: Value>(raw: f64) -> Result<V, Error> {
    if !raw.is_finite() || !V::Precision::from_f64(raw).to_f64().is_finite() {
        return Err(Error::NonFinite);
    }
    V::try_from_sample(raw).ok_or(Error::Outside)
}

/// Typed endpoint condition for a $C^2$ cubic spline, expressing clamped endpoint
/// derivatives in physical SI [`Slope<X, V>`] rather than raw native sample coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TypedSplineBoundary<X, V> {
    /// Natural spline (`S''(x_0) = S''(x_{n-1}) = 0`).
    Natural,
    /// Not-a-knot spline reproducing cubic polynomials exactly for `n >= 4`.
    NotAKnot,
    /// Clamped spline with physical endpoint slopes `(left, right)`.
    Clamped(Slope<X, V>, Slope<X, V>),
}

impl<X: Value, V: Value> TypedSplineBoundary<X, V> {
    /// Convert into native-coordinate [`SplineBoundary`] for the backing interpolator.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] if converting a clamped endpoint slope into native
    /// sample coordinates overflows or produces a non-finite value.
    pub fn into_native(self) -> Result<SplineBoundary, Error> {
        match self {
            Self::Natural => Ok(SplineBoundary::Natural),
            Self::NotAKnot => Ok(SplineBoundary::NotAKnot),
            Self::Clamped(left, right) => {
                // dV_native / dX_native = (dV_si / dX_si) * (X_step / V_step)
                let x_scale = X::step_scale();
                let v_scale = V::step_scale();
                let l = x_scale
                    .try_convert_to(left.per_si(), v_scale)
                    .map_err(|_| Error::NonFinite)?;
                let r = x_scale
                    .try_convert_to(right.per_si(), v_scale)
                    .map_err(|_| Error::NonFinite)?;
                Ok(SplineBoundary::Clamped(l, r))
            }
        }
    }
}

/// Owned rectilinear axis pairing strictly increasing typed knots with a boundary policy.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct Axis<X> {
    /// Strictly increasing finite knot coordinates.
    pub knots: Vec<X>,
    /// Boundary policy applied outside the knot domain.
    pub boundary: Boundary,
}

impl<X: Value> Axis<X> {
    /// Create an owned axis from knot coordinates and a boundary policy; invariants are
    /// validated when constructing a curve or grid.
    pub fn new(knots: Vec<X>, boundary: Boundary) -> Self {
        Self { knots, boundary }
    }
}

/// Borrowed rectilinear axis without copying knot storage.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SliceAxis<'a, X> {
    /// Borrowed strictly increasing finite knot coordinates.
    pub knots: &'a [X],
    /// Boundary policy applied outside the knot domain.
    pub boundary: Boundary,
}

impl<'a, X: Value> SliceAxis<'a, X> {
    /// Pair borrowed knot coordinates with a boundary policy; invariants are validated
    /// when constructing a curve or grid.
    pub const fn new(knots: &'a [X], boundary: Boundary) -> Self {
        Self { knots, boundary }
    }
}

/// Serializable owned grid inputs. Loading through `TryFrom` always rechecks
/// invariants instead of trusting cached coefficients.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct Data<A, V> {
    /// Rectilinear grid axes.
    pub axes: A,
    /// Flattened sample values with the last axis varying fastest.
    pub values: Vec<V>,
}

/// Borrowed grid inputs referencing caller-owned knot and value slices.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SliceData<'a, A, V> {
    /// Borrowed rectilinear grid axes.
    pub axes: A,
    /// Borrowed flattened sample values with the last axis varying fastest.
    pub values: &'a [V],
}

/// Serializable owned 1D curve inputs.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct CurveData<X, V> {
    /// Independent coordinate axis.
    pub axis: Axis<X>,
    /// Dependent sample values aligned with `axis.knots`.
    pub values: Vec<V>,
    /// Interpolation scheme used between adjacent knots.
    pub interpolation: Interpolation,
}

/// Borrowed 1D curve inputs referencing caller-owned slices.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SliceCurveData<'a, X, V> {
    /// Borrowed independent coordinate axis.
    pub axis: SliceAxis<'a, X>,
    /// Borrowed dependent sample values aligned with `axis.knots`.
    pub values: &'a [V],
    /// Interpolation scheme used between adjacent knots.
    pub interpolation: Interpolation,
}

/// Serializable owned 2D bicubic Hermite surface inputs.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct BicubicData<X, Y, V> {
    /// Owned `(x, y)` rectilinear grid axes.
    pub axes: (Axis<X>, Axis<Y>),
    /// Flattened sample values with the `y` axis varying fastest.
    pub values: Vec<V>,
    /// Optional $C^2$ cubic spline boundary condition; `None` selects shape-preserving $C^1$ PCHIP derivatives.
    pub spline: Option<SplineBoundary>,
}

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

/// Tensor product multilinear map with the last index varying fastest.
///
/// Construct 2D and 3D tables through the [`Table2`] and [`Table3`] aliases
/// (for example `Table2::new(...)` or `Table3::from_slices(...)`) so the
/// grid dimensionality is unambiguous.
#[derive(Clone, Debug)]
pub struct Grid<A, V, const N: usize = 2, D = Data<A, V>> {
    inner: broomstick_interpolation::Grid<N, D>,
    marker: PhantomData<fn(A) -> V>,
}

/// Owned 2D bilinear lookup table with the `Y` axis varying fastest.
pub type Table2<X, Y, V> = Grid<(Axis<X>, Axis<Y>), V, 2>;
/// Owned 3D trilinear lookup table with the `Z` axis varying fastest.
pub type Table3<X, Y, Z, V> = Grid<(Axis<X>, Axis<Y>, Axis<Z>), V, 3>;
/// Zero-copy borrowed 2D bilinear lookup table over caller-owned slices.
pub type Table2Ref<'a, X, Y, V> =
    Grid<(Axis<X>, Axis<Y>), V, 2, SliceData<'a, (SliceAxis<'a, X>, SliceAxis<'a, Y>), V>>;
/// Zero-copy borrowed 3D trilinear lookup table over caller-owned slices.
pub type Table3Ref<'a, X, Y, Z, V> = Grid<
    (Axis<X>, Axis<Y>, Axis<Z>),
    V,
    3,
    SliceData<'a, (SliceAxis<'a, X>, SliceAxis<'a, Y>, SliceAxis<'a, Z>), V>,
>;

impl<A, V, const N: usize, D: PartialEq> PartialEq for Grid<A, V, N, D> {
    fn eq(&self, other: &Self) -> bool {
        self.inner.data() == other.inner.data()
    }
}

impl<A, V, const N: usize, D> Grid<A, V, N, D> {
    /// Borrow the underlying grid sample storage.
    pub fn data(&self) -> &D {
        self.inner.data()
    }
}

macro_rules! grid {
    ($n:literal, $ref_alias:ident, $($a:ident:$x:ident:$dx:ident:$i:tt),+) => {
        impl<$($a: Value,)+ V: Value> Samples<$n> for Data<($(Axis<$a>,)+), V> {
            fn count(&self, axis: usize) -> usize {
                [$(self.axes.$i.knots.len()),+][axis]
            }

            fn boundary(&self, axis: usize) -> Boundary {
                [$(self.axes.$i.boundary),+][axis]
            }

            fn knot(&self, axis: usize, index: usize) -> f64 {
                match axis {
                    $($i => self.axes.$i.knots[index].sample_value(),)+
                    _ => unreachable!("axis was checked against the grid dimension"),
                }
            }

            fn sample_count(&self) -> usize {
                self.values.len()
            }

            fn value(&self, index: usize) -> f64 {
                self.values[index].sample_value()
            }
        }

        impl<$($a: Value,)+ V: Value> Samples<$n> for SliceData<'_, ($(SliceAxis<'_, $a>,)+), V> {
            fn count(&self, axis: usize) -> usize {
                [$(self.axes.$i.knots.len()),+][axis]
            }

            fn boundary(&self, axis: usize) -> Boundary {
                [$(self.axes.$i.boundary),+][axis]
            }

            fn knot(&self, axis: usize, index: usize) -> f64 {
                match axis {
                    $($i => self.axes.$i.knots[index].sample_value(),)+
                    _ => unreachable!("axis was checked against the grid dimension"),
                }
            }

            fn sample_count(&self) -> usize {
                self.values.len()
            }

            fn value(&self, index: usize) -> f64 {
                self.values[index].sample_value()
            }
        }

        impl<$($a: Value,)+ V: Value> TryFrom<Data<($(Axis<$a>,)+), V>>
            for Grid<($(Axis<$a>,)+), V, $n>
        {
            type Error = Error;

            fn try_from(data: Data<($(Axis<$a>,)+), V>) -> Result<Self, Error> {
                Ok(Self {
                    inner: broomstick_interpolation::Grid::from_data(data)?,
                    marker: PhantomData,
                })
            }
        }

        impl<$($a: Value,)+ V: Value> Grid<($(Axis<$a>,)+), V, $n> {
            /// Supply owned samples with the final axis varying fastest.
            ///
            /// # Errors
            ///
            /// Rejects invalid axes, shape overflow, mismatched sample counts, non-finite
            /// samples, or open periodic seams.
            pub fn new($($x: Axis<$a>,)+ values: Vec<V>) -> Result<Self, Error> {
                Data { axes: ($($x,)+), values }.try_into()
            }

            /// Borrow axis knots and flattened sample values directly without copying.
            ///
            /// # Errors
            ///
            /// Rejects invalid axes, shape overflow, mismatched sample counts, non-finite
            /// samples, or open periodic seams.
            pub fn from_slices<'a>(
                $($x: SliceAxis<'a, $a>,)+
                values: &'a [V],
            ) -> Result<$ref_alias<'a, $($a,)+ V>, Error> {
                let data = SliceData { axes: ($($x,)+), values };
                Ok(Grid {
                    inner: broomstick_interpolation::Grid::from_data(data)?,
                    marker: PhantomData,
                })
            }
        }

        impl<$($a: Value,)+ V: Value, D: Samples<$n>> Grid<($(Axis<$a>,)+), V, $n, D> {
            /// Inclusive `(min, max)` knot range for each axis.
            pub fn domains(&self) -> ($(($a, $a),)+) {
                let d = self.inner.domains();
                ($(
                    (
                        $a::try_from_sample(d[$i].0).expect("validated first knot"),
                        $a::try_from_sample(d[$i].1).expect("validated last knot"),
                    ),
                )+)
            }

            /// Interpolate the grid value at the given coordinates.
            ///
            /// # Errors
            ///
            /// Returns [`Error::NonFinite`] if any coordinate or interpolated value is
            /// non-finite or overflows the precision of `V`, or [`Error::Outside`] if a
            /// coordinate lies outside its axis domain under [`Boundary::Reject`] or the
            /// value violates the domain of `V`.
            pub fn sample(&self, $($x: $a),+) -> Result<V, Error> {
                reconstruct_value(self.inner.sample([$($x.sample_value()),+])?)
            }

            /// Interpolate only the value, reusing caller-owned cell hints.
            ///
            /// # Errors
            ///
            /// Returns [`Error::NonFinite`] if any coordinate or interpolated value is
            /// non-finite or overflows the precision of `V`, or [`Error::Outside`] if a
            /// coordinate lies outside its axis domain under [`Boundary::Reject`] or the
            /// value violates the domain of `V`.
            pub fn sample_with_cursor(
                &self,
                $($x: $a,)+
                cursor: &mut Cursor<$n>,
            ) -> Result<V, Error> {
                reconstruct_value(
                    self.inner.sample_with_cursor([$($x.sample_value()),+], cursor)?,
                )
            }

            /// Interpolate a batch of typed points into `out`, reusing a single cell cursor.
            ///
            /// # Errors
            ///
            /// Returns [`Error::SampleCount`] if `points.len() != out.len()`, or any lookup
            /// error from `sample`.
            pub fn sample_many(&self, points: &[($($a,)+)], out: &mut [V]) -> Result<(), Error> {
                if points.len() != out.len() {
                    return Err(Error::SampleCount {
                        expected: points.len(),
                        actual: out.len(),
                    });
                }
                let mut cursor = Cursor::default();
                for (&($($x,)+), dst) in points.iter().zip(out.iter_mut()) {
                    *dst = self.sample_with_cursor($($x,)+ &mut cursor)?;
                }
                Ok(())
            }

            /// Return the interpolated value followed by partials in axis order.
            ///
            /// # Errors
            ///
            /// Returns [`Error::NonFinite`] if any coordinate, interpolated value, or partial
            /// derivative is non-finite or overflows, or [`Error::Outside`] if a coordinate
            /// lies outside its axis domain under [`Boundary::Reject`] or the value violates
            /// the domain of `V`.
            pub fn sample_with_gradient(
                &self, $($x: $a),+
            ) -> Result<(V, $(Slope<$a, V>),+), Error> {
                self.sample_with_gradient_and_cursor($($x,)+ &mut Cursor::default())
            }

            /// Cache each axis interval in caller-owned storage while evaluating value and gradient.
            ///
            /// # Errors
            ///
            /// Returns [`Error::NonFinite`] if any coordinate, interpolated value, or partial
            /// derivative is non-finite or overflows, or [`Error::Outside`] if a coordinate
            /// lies outside its axis domain under [`Boundary::Reject`] or the value violates
            /// the domain of `V`.
            pub fn sample_with_gradient_and_cursor(
                &self, $($x: $a,)+ cursor: &mut Cursor<$n>
            ) -> Result<(V, $(Slope<$a, V>),+), Error> {
                let (value, gradient) = self.inner.sample_with_gradient_by(
                    [$($x.sample_value()),+], cursor,
                    |axis, a, b, width| match axis {
                        $($i => physical_secant::<$a, V>(a, b, width),)+
                        _ => unreachable!("axis outside validated grid"),
                    },
                )?;
                let value = reconstruct_value(value)?;
                Ok((value, $(slope(gradient[$i])?),+))
            }

            /// Propagate physical input perturbations through the grid gradient.
            ///
            /// # Errors
            ///
            /// Returns [`Error::NonFinite`] if any coordinate, interpolated value, partial
            /// derivative, or propagated tangent is non-finite, or [`Error::Outside`] if a
            /// coordinate lies outside its axis domain under [`Boundary::Reject`] or the
            /// value violates the domain of `V`.
            #[cfg(feature = "autodiff")]
            pub fn sample_dual(
                &self, $($x: Dual<$a, $a::StepQuantity>),+
            ) -> Result<Dual<V, V::StepQuantity>, Error> {
                let (v, $($dx,)+) = self.sample_with_gradient($($x.value),+)?;
                let tangent = 0.0 $(+ $dx.per_si() * $x.tangent.into_si().to_f64())+;
                let tangent = V::Precision::from_f64(tangent);
                if !tangent.to_f64().is_finite() {
                    return Err(Error::NonFinite);
                }
                Ok(Dual::new(v, V::StepQuantity::from_si(tangent)))
            }
        }
    };
}

grid!(2, Table2Ref, X:x:dx:0, Y:y:dy:1);
grid!(3, Table3Ref, X:x:dx:0, Y:y:dy:1, Z:z:dz:2);

/// Value and analytical partial derivatives `(v, ∂v/∂x, ∂v/∂y)` of a 2D surface.
pub type SurfaceGradient<X, Y, V> = (V, Slope<X, V>, Slope<Y, V>);

/// Typed 2D tensor-product bicubic Hermite surface ($C^1$ PCHIP or $C^2$ cubic spline)
/// with analytical typed gradients.
#[derive(Clone, Debug)]
pub struct BicubicGrid<X, Y, V, D = Data<(Axis<X>, Axis<Y>), V>> {
    inner: broomstick_interpolation::BicubicGrid<D>,
    spline: Option<SplineBoundary>,
    marker: PhantomData<fn(X, Y) -> V>,
}

/// Zero-copy borrowed 2D bicubic Hermite surface over caller-owned slices.
pub type BicubicGridRef<'a, X, Y, V> =
    BicubicGrid<X, Y, V, SliceData<'a, (SliceAxis<'a, X>, SliceAxis<'a, Y>), V>>;

impl<X, Y, V, D: PartialEq> PartialEq for BicubicGrid<X, Y, V, D> {
    fn eq(&self, other: &Self) -> bool {
        self.inner.data() == other.inner.data() && self.spline == other.spline
    }
}

impl<X: Value, Y: Value, V: Value> TryFrom<BicubicData<X, Y, V>> for BicubicGrid<X, Y, V> {
    type Error = Error;

    fn try_from(data: BicubicData<X, Y, V>) -> Result<Self, Error> {
        let BicubicData {
            axes,
            values,
            spline,
        } = data;
        let raw = Data { axes, values };
        let inner = match spline {
            None => broomstick_interpolation::BicubicGrid::from_data(raw)?,
            Some(boundary) => {
                broomstick_interpolation::BicubicGrid::from_data_with_spline(raw, boundary)?
            }
        };
        Ok(Self {
            inner,
            spline,
            marker: PhantomData,
        })
    }
}

impl<X: Value, Y: Value, V: Value> BicubicGrid<X, Y, V> {
    /// Construct a $C^1$ shape-preserving bicubic Hermite surface using PCHIP derivatives.
    ///
    /// # Errors
    ///
    /// Rejects invalid axes, shape overflow, mismatched sample counts, non-finite samples
    /// or derivatives, or open periodic seams.
    pub fn new(x: Axis<X>, y: Axis<Y>, values: Vec<V>) -> Result<Self, Error> {
        BicubicData {
            axes: (x, y),
            values,
            spline: None,
        }
        .try_into()
    }

    /// Construct a $C^2$ bicubic spline surface with the given [`SplineBoundary`].
    ///
    /// # Errors
    ///
    /// Rejects invalid axes, shape overflow, mismatched sample counts, non-finite samples
    /// or derivatives, open periodic seams, or non-finite spline boundary slopes.
    pub fn with_spline(
        x: Axis<X>,
        y: Axis<Y>,
        values: Vec<V>,
        boundary: SplineBoundary,
    ) -> Result<Self, Error> {
        BicubicData {
            axes: (x, y),
            values,
            spline: Some(boundary),
        }
        .try_into()
    }

    /// Borrow axis knots and flattened sample values directly and build $C^1$ PCHIP derivatives.
    ///
    /// # Errors
    ///
    /// Rejects invalid axes, shape overflow, mismatched sample counts, non-finite samples
    /// or derivatives, or open periodic seams.
    pub fn from_slices<'a>(
        x: SliceAxis<'a, X>,
        y: SliceAxis<'a, Y>,
        values: &'a [V],
    ) -> Result<BicubicGridRef<'a, X, Y, V>, Error> {
        let data = SliceData {
            axes: (x, y),
            values,
        };
        Ok(BicubicGrid {
            inner: broomstick_interpolation::BicubicGrid::from_data(data)?,
            spline: None,
            marker: PhantomData,
        })
    }

    /// Borrow axis knots and flattened sample values directly and build $C^2$ spline derivatives.
    ///
    /// # Errors
    ///
    /// Rejects invalid axes, shape overflow, mismatched sample counts, non-finite samples
    /// or derivatives, open periodic seams, or non-finite spline boundary slopes.
    pub fn from_slices_with_spline<'a>(
        x: SliceAxis<'a, X>,
        y: SliceAxis<'a, Y>,
        values: &'a [V],
        boundary: SplineBoundary,
    ) -> Result<BicubicGridRef<'a, X, Y, V>, Error> {
        let data = SliceData {
            axes: (x, y),
            values,
        };
        Ok(BicubicGrid {
            inner: broomstick_interpolation::BicubicGrid::from_data_with_spline(data, boundary)?,
            spline: Some(boundary),
            marker: PhantomData,
        })
    }
}

impl<X: Value, Y: Value, V: Value, D: Samples<2>> BicubicGrid<X, Y, V, D> {
    /// Borrow the underlying 2D sample storage.
    pub fn data(&self) -> &D {
        self.inner.data()
    }

    /// Return the $C^2$ [`SplineBoundary`] if built as a bicubic spline, or `None` for $C^1$ PCHIP.
    pub fn spline_boundary(&self) -> Option<SplineBoundary> {
        self.spline
    }

    /// Inclusive `(min, max)` knot range for the `X` and `Y` axes.
    pub fn domains(&self) -> ((X, X), (Y, Y)) {
        let d = self.inner.domains();
        (
            (
                X::try_from_sample(d[0].0).expect("validated x0"),
                X::try_from_sample(d[0].1).expect("validated x1"),
            ),
            (
                Y::try_from_sample(d[1].0).expect("validated y0"),
                Y::try_from_sample(d[1].1).expect("validated y1"),
            ),
        )
    }

    /// Interpolate the surface value at `(x, y)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] if `x`, `y`, or the interpolated value is non-finite or
    /// overflows the precision of `V`, or [`Error::Outside`] if `(x, y)` lies outside the
    /// domain under [`Boundary::Reject`] or the value violates the domain of `V`.
    pub fn sample(&self, x: X, y: Y) -> Result<V, Error> {
        reconstruct_value(self.inner.sample([x.sample_value(), y.sample_value()])?)
    }

    /// Interpolate the surface value at `(x, y)`, reusing a 2D cell cursor.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] if `x`, `y`, or the interpolated value is non-finite or
    /// overflows the precision of `V`, or [`Error::Outside`] if `(x, y)` lies outside the
    /// domain under [`Boundary::Reject`] or the value violates the domain of `V`.
    pub fn sample_with_cursor(&self, x: X, y: Y, cursor: &mut Cursor<2>) -> Result<V, Error> {
        reconstruct_value(
            self.inner
                .sample_with_cursor([x.sample_value(), y.sample_value()], cursor)?,
        )
    }

    /// Interpolate a batch of 2D points into `out`, reusing a single 2D cell cursor.
    ///
    /// # Errors
    ///
    /// Returns [`Error::SampleCount`] if `points.len() != out.len()`, or any lookup error
    /// from [`Self::sample`].
    pub fn sample_many(&self, points: &[(X, Y)], out: &mut [V]) -> Result<(), Error> {
        if points.len() != out.len() {
            return Err(Error::SampleCount {
                expected: points.len(),
                actual: out.len(),
            });
        }
        let mut cursor = Cursor::default();
        for (&(x, y), dst) in points.iter().zip(out.iter_mut()) {
            *dst = self.sample_with_cursor(x, y, &mut cursor)?;
        }
        Ok(())
    }

    /// Interpolate the surface value and analytical physical gradient `(v, ∂v/∂x, ∂v/∂y)` at `(x, y)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] if `x`, `y`, the interpolated value, or either partial
    /// derivative is non-finite or overflows, or [`Error::Outside`] if `(x, y)` lies outside
    /// the domain under [`Boundary::Reject`] or the value violates the domain of `V`.
    pub fn sample_with_gradient(&self, x: X, y: Y) -> Result<SurfaceGradient<X, Y, V>, Error> {
        self.sample_with_gradient_and_cursor(x, y, &mut Cursor::default())
    }

    /// Interpolate the surface value and analytical physical gradient at `(x, y)`, reusing a 2D cell cursor.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] if `x`, `y`, the interpolated value, or either partial
    /// derivative is non-finite or overflows, or [`Error::Outside`] if `(x, y)` lies outside
    /// the domain under [`Boundary::Reject`] or the value violates the domain of `V`.
    pub fn sample_with_gradient_and_cursor(
        &self,
        x: X,
        y: Y,
        cursor: &mut Cursor<2>,
    ) -> Result<SurfaceGradient<X, Y, V>, Error> {
        let (v, [gx, gy]) = self
            .inner
            .sample_with_gradient_and_cursor([x.sample_value(), y.sample_value()], cursor)?;
        Ok((
            reconstruct_value(v)?,
            slope_from_native::<X, V>(gx)?,
            slope_from_native::<Y, V>(gy)?,
        ))
    }

    /// Propagate physical input perturbations through the analytical surface gradient.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] if any coordinate, interpolated value, partial
    /// derivative, or propagated tangent is non-finite, or [`Error::Outside`] if `(x, y)`
    /// lies outside the domain under [`Boundary::Reject`] or the value violates the domain of `V`.
    #[cfg(feature = "autodiff")]
    pub fn sample_dual(
        &self,
        x: Dual<X, X::StepQuantity>,
        y: Dual<Y, Y::StepQuantity>,
    ) -> Result<Dual<V, V::StepQuantity>, Error> {
        let (v, dx, dy) = self.sample_with_gradient(x.value, y.value)?;
        let tangent =
            dx.per_si() * x.tangent.into_si().to_f64() + dy.per_si() * y.tangent.into_si().to_f64();
        let tangent = V::Precision::from_f64(tangent);
        if !tangent.to_f64().is_finite() {
            return Err(Error::NonFinite);
        }
        Ok(Dual::new(v, V::StepQuantity::from_si(tangent)))
    }
}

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

#[cfg(feature = "complex")]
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
#[cfg(feature = "complex")]
#[derive(Clone, Debug)]
pub struct ComplexCurve<X, V> {
    inner: ComplexCurveInner,
    marker: PhantomData<fn(X) -> V>,
}

#[cfg(feature = "complex")]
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
