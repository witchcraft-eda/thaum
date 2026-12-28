//! Typed 2D tensor-product bicubic Hermite surfaces (`BicubicGrid`).

use alloc::vec::Vec;
use core::marker::PhantomData;

#[cfg(feature = "autodiff")]
use broomstick_core::Float;
#[cfg(doc)]
use broomstick_interpolation::Boundary;
use broomstick_interpolation::{Cursor, Error, Samples, SplineBoundary};
#[cfg(feature = "autodiff")]
use thaum::Coordinate;
#[cfg(feature = "autodiff")]
use thaum::differentiation::Dual;

use crate::types::{
    Axis, BicubicData, Data, SliceAxis, SliceData, reconstruct_value, slope_from_native,
};
use crate::{Slope, Value};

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
