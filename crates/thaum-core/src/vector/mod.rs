mod ops;
mod products;
#[cfg(feature = "model")]
use crate::{QuantitySpace, TimeDerivative};

use crate::{Coordinate, NormalizeError, RealScalar, Unit};
use crate::{Unframed, VectorView, VectorViewMut};
use core::marker::PhantomData;
use core::ops::{Div, Index, IndexMut};

/// A fixed-size vector whose components share a quantity kind.
///
/// `new` is supplied by the precision namespace's `Vector2Constructor` or
/// `Vector3Constructor` trait. `from_array` is generic and usable in constants.
///
/// ```
/// # extern crate thaum_core as thaum;
/// use thaum::f64::*;
/// let mut position = [0.0, 1.5, 0.0] * meter;
/// let velocity = Vector3::new(3.0, 4.0, 0.0) * meter / second;
/// position += velocity * (0.1 * second);
/// assert_eq!(velocity.norm(), 5.0 * meter / second);
/// let coordinates = position.in_unit(meter);
/// assert!((coordinates - Vector3::new(0.3, 1.9, 0.0)).norm() < 1e-12);
/// let direction = velocity.try_normalized()?;
/// assert!((direction.norm() - 1.0).abs() < 1e-12);
/// # Ok::<(), thaum::NormalizeError>(())
/// ```
///
/// Dimensions and quantity kinds must agree for addition:
///
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::f64::*;
/// let invalid = [1.0, 2.0] * meter + [1.0, 2.0, 3.0] * meter;
/// ```
///
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::f64::*;
/// let invalid = [1.0, 2.0, 3.0] * meter + [1.0, 2.0, 3.0] * meter / second;
/// ```
///
/// Vector multiplication requires an explicit dot or cross product:
///
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::f64::*;
/// let invalid = Vector3::new(1.0, 2.0, 3.0) * Vector3::new(4.0, 5.0, 6.0);
/// ```
///
/// Cross products are only defined in three dimensions:
///
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::f64::*;
/// let invalid = Vector2::new(1.0, 2.0).cross(Vector2::new(3.0, 4.0));
/// ```
///
/// Units and precision remain checked at the vector boundary:
///
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::f64::*;
/// let invalid = ([1.0, 2.0, 3.0] * meter).in_unit(second);
/// ```
///
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// let single = [1.0_f32, 2.0, 3.0] * thaum::f32::meter;
/// let double = [1.0_f64, 2.0, 3.0] * thaum::f64::meter;
/// let invalid = single + double;
/// ```
#[repr(transparent)]
pub struct Vector<Q, const N: usize, F = Unframed> {
    components: [Q; N],
    frame: PhantomData<fn() -> F>,
}

/// A two-component uniform-quantity vector.
pub type Vector2<Q, F = Unframed> = Vector<Q, 2, F>;
/// A three-component uniform-quantity vector.
pub type Vector3<Q, F = Unframed> = Vector<Q, 3, F>;

/// A scalar, quantity, or unit that can scale a vector component-wise.
pub trait VectorFactor: Copy {}
impl VectorFactor for f32 {}
impl VectorFactor for f64 {}
impl<Q: Copy, S: crate::UnitSpec> VectorFactor for Unit<Q, S> {}
impl<Q: Copy, S: crate::UnitSpec> broomstick_complex::ComplexFactor for Unit<Q, S> {}

pub use products::{CrossProduct, DotProduct};

impl<Q, const N: usize, F> Vector<Q, N, F> {
    /// Assert that these components are expressed in F; no transform occurs.
    pub fn from_unframed(vector: Vector<Q, N>) -> Self {
        Self {
            components: vector.components,
            frame: PhantomData,
        }
    }

    /// Explicitly discard the frame at an adapter boundary.
    pub fn into_unframed(self) -> Vector<Q, N> {
        Vector::from_array(self.components)
    }

    pub(crate) const fn from_framed_array(components: [Q; N]) -> Self {
        Self {
            components,
            frame: PhantomData,
        }
    }

    /// Unwrap the vector into its underlying component array.
    pub fn into_array(self) -> [Q; N] {
        self.components
    }

    /// Borrow the underlying component array.
    pub fn as_array(&self) -> &[Q; N] {
        &self.components
    }

    /// Mutably borrow the underlying component array.
    pub fn as_mut_array(&mut self) -> &mut [Q; N] {
        &mut self.components
    }

    /// Apply `f` to every component, preserving length and coordinate frame.
    pub fn map<R>(self, f: impl FnMut(Q) -> R) -> Vector<R, N, F> {
        Vector::from_framed_array(self.components.map(f))
    }

    /// Left-to-right dot product using the registered physical relationship.
    /// Certified enclosures share one rounding scope for the complete reduction.
    #[inline]
    pub fn dot<R: Copy>(self, rhs: Vector<R, N, F>) -> <Q as DotProduct<R>>::Output
    where
        Q: DotProduct<R>,
    {
        Q::dot(
            crate::VectorView::from_slice(&self.components),
            crate::VectorView::from_slice(&rhs.components),
        )
    }
}

impl<Q, const N: usize> From<[Q; N]> for Vector<Q, N> {
    fn from(components: [Q; N]) -> Self {
        Self::from_framed_array(components)
    }
}

impl<Q, const N: usize, F> From<Vector<Q, N, F>> for [Q; N] {
    fn from(vector: Vector<Q, N, F>) -> Self {
        vector.components
    }
}

impl<Q: Default, const N: usize, F> Default for Vector<Q, N, F> {
    fn default() -> Self {
        Self::from_framed_array(core::array::from_fn(|_| Q::default()))
    }
}

impl<Q, const N: usize, F> Index<usize> for Vector<Q, N, F> {
    type Output = Q;

    fn index(&self, index: usize) -> &Q {
        &self.components[index]
    }
}

impl<Q, const N: usize, F> IndexMut<usize> for Vector<Q, N, F> {
    fn index_mut(&mut self, index: usize) -> &mut Q {
        &mut self.components[index]
    }
}

impl<Q: Coordinate, const N: usize, F> Vector<Q, N, F> {
    /// Extract all components in a compatible unit.
    pub fn in_unit<S: crate::UnitSpec>(self, unit: Unit<Q, S>) -> Vector<Q::Scalar, N, F>
    where
        Q: Div<Unit<Q, S>>,
        Q::Output: Into<Q::Scalar>,
    {
        self.map(|q| (q / unit).into())
    }

    /// Euclidean magnitude, calculated without squaring the component quantities.
    pub fn norm(self) -> Q {
        Q::from_si(broomstick_sum::norm2(
            || self.components.iter().map(|q| q.into_si()),
            broomstick_sum::Accuracy::Compensated,
        ))
    }

    /// Return a dimensionless unit vector in the same direction, scaling to avoid
    /// norm overflow or underflow.
    ///
    /// # Errors
    ///
    /// Returns `NormalizeError::Zero` for zero or zero-dimensional vectors, or
    /// `NormalizeError::NonFinite` if any component is `NaN` or infinite.
    pub fn try_normalized(self) -> Result<Vector<Q::Scalar, N, F>, NormalizeError> {
        broomstick_sum::normalize(self.components.map(Coordinate::into_si))
            .map(Vector::from_framed_array)
    }
}

#[cfg(feature = "model")]
impl<Q: Coordinate, const N: usize, F> QuantitySpace for Vector<Q, N, F> {
    type Scalar = Q::Scalar;
    type Array<T: Copy> = [T; N];
    const DIMENSION: usize = N;

    fn splat<T: Copy>(value: T) -> Self::Array<T> {
        [value; N]
    }

    fn into_coordinates(self) -> Self::Array<Self::Scalar> {
        self.components.map(Coordinate::into_si)
    }

    fn from_coordinates(values: Self::Array<Self::Scalar>) -> Self {
        Self::from_framed_array(values.map(Coordinate::from_si))
    }
}

#[cfg(feature = "model")]
impl<Q: TimeDerivative, const N: usize, F> TimeDerivative for Vector<Q, N, F> {
    type Rate = Vector<Q::Rate, N, F>;
    type Time = Q::Time;
}

impl<Q: Coordinate, F> Vector<Q, 3, F> {
    /// Right-handed 3D cross product using the registered physical relationship.
    pub fn cross<R: Copy>(
        self,
        rhs: Vector<R, 3, F>,
    ) -> Vector<<Q as CrossProduct<R>>::Output, 3, F>
    where
        Q: CrossProduct<R>,
    {
        Vector::from_framed_array(products::cross(self.components, rhs.components))
    }
}

impl<Q: crate::FloatClassification, const N: usize, F> Vector<Q, N, F> {
    /// Whether every component is finite. Empty shapes return true.
    pub fn is_finite(&self) -> bool {
        self.components
            .iter()
            .all(crate::FloatClassification::is_finite)
    }
}

impl<Q: Coordinate, const N: usize, F> Vector<Q, N, F>
where
    Q::Scalar: RealScalar,
{
    /// Compensated dot product with extended-exponent f64 intermediates and
    /// product-error recovery, avoiding spurious overflow/underflow before cancellation.
    pub fn dot_accurate<R: Coordinate<Scalar = Q::Scalar>>(
        self,
        rhs: Vector<R, N, F>,
    ) -> <Q as DotProduct<R>>::Output
    where
        Q: DotProduct<R>,
        <Q as DotProduct<R>>::Output: Coordinate<Scalar = Q::Scalar>,
    {
        let mut sum = broomstick_sum::ProductAccumulator::<f64>::new();

        for (a, b) in self.components.into_iter().zip(rhs.components) {
            a.accumulate_extended(b, &mut sum);
        }
        Coordinate::from_si(Q::Scalar::from_f64(sum.rounded()))
    }
}

impl<S: crate::UnitSpec, U: Copy, T: crate::UnitMul<U, S>, const N: usize, F> crate::UnitMul<U, S>
    for Vector<T, N, F>
{
    type Output = Vector<T::Output, N, F>;

    fn unit_mul(self, unit: Unit<U, S>) -> Self::Output {
        self.map(|q| unit * q)
    }
}

impl<Q, const N: usize> Vector<Q, N> {
    /// Construct an unframed vector from an array of components.
    pub const fn from_array(components: [Q; N]) -> Self {
        Self::from_framed_array(components)
    }

    /// Assert a frame at an input boundary, without changing coordinates.
    pub fn assert_frame<F>(self) -> Vector<Q, N, F> {
        Vector::from_unframed(self)
    }
}
impl<Q: Copy, const N: usize, F> Copy for Vector<Q, N, F> {}
impl<Q: Clone, const N: usize, F> Clone for Vector<Q, N, F> {
    fn clone(&self) -> Self {
        Self::from_framed_array(self.components.clone())
    }
}
impl<Q: core::fmt::Debug, const N: usize, F> core::fmt::Debug for Vector<Q, N, F> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_tuple("Vector").field(&self.components).finish()
    }
}
impl<Q: PartialEq, const N: usize, F> PartialEq for Vector<Q, N, F> {
    fn eq(&self, rhs: &Self) -> bool {
        self.components == rhs.components
    }
}

impl<Q, const N: usize> Vector<Q, N> {
    /// Borrow the vector as a strided view for use with `thaum-arrays`.
    #[inline]
    pub fn view(&self) -> VectorView<'_, Q> {
        VectorView::from_slice(self.as_array())
    }

    /// Borrow the vector as a mutable strided view for use with `thaum-arrays`.
    #[inline]
    pub fn view_mut(&mut self) -> VectorViewMut<'_, Q> {
        VectorViewMut::from_slice(self.as_mut_array())
    }
}
