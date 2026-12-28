//! Core axis, storage, interpolation mode, and spline boundary types.

use alloc::vec::Vec;

use broomstick_core::{Float, Scaled};
use broomstick_interpolation::{Boundary, Error, SplineBoundary};

use crate::{Slope, Value};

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

pub(crate) fn physical_secant<X: Value, V: Value>(a: f64, b: f64, width: f64) -> f64 {
    let slope = broomstick_differentiation::secant(a, b, width);
    // The interpolator rejects a non-finite partial before returning it.
    Slope::<X, V>::try_from_scaled(slope).map_or(f64::NAN, Slope::per_si)
}

pub(crate) fn slope<X: Value, V: Value>(si: f64) -> Result<Slope<X, V>, Error> {
    Slope::try_from_si(si).map_err(|_| Error::NonFinite)
}

pub(crate) fn slope_from_native<X: Value, V: Value>(native: f64) -> Result<Slope<X, V>, Error> {
    Slope::try_from_scaled(Scaled::new(native)).map_err(|_| Error::NonFinite)
}

/// Reconstruct a typed value from an interpolated `f64` coordinate, distinguishing
/// precision overflow (`Error::NonFinite`, e.g. `f32` range overflow) from domain
/// violations (`Error::Outside`, e.g. negative `AbsolutePressure`).
pub(crate) fn reconstruct_value<V: Value>(raw: f64) -> Result<V, Error> {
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
