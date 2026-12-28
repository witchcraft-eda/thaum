//! Tensor-product 2D and 3D multilinear lookup grids (`Table2` and `Table3`).

use alloc::vec::Vec;
use core::marker::PhantomData;

#[cfg(feature = "autodiff")]
use broomstick_core::Float;
use broomstick_interpolation::{Boundary, Cursor, Error, Samples};
#[cfg(feature = "autodiff")]
use thaum::Coordinate;
#[cfg(feature = "autodiff")]
use thaum::differentiation::Dual;

use crate::types::{Axis, Data, SliceAxis, SliceData, physical_secant, reconstruct_value, slope};
use crate::{Slope, Value};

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
