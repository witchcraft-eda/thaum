//! Typed reverse-mode automatic differentiation over Wengert tapes.
//!
//! Wraps [`broomstick_differentiation::reverse`] with compile-time physical
//! quantity tracking via [`RevQuantity`] and [`TypedReverseTape`]:
//!
//! - Pure `#![no_std]` zero-allocation operation via
//!   [`TypedReverseTape::from_scratch`] and [`TypedReverseTape::vars_into`].
//! - Reusable heap-backed gradient evaluation via `ReverseWorkspace` (under
//!   `alloc`) without growing tape or adjoint capacities across warm cycles.
//! - One-shot typed helpers `gradient_reverse`, `try_gradient_reverse`,
//!   `gradient_reverse_dynamic`, and `try_gradient_reverse_dynamic` (under
//!   `alloc`) for many-input scalar objectives $\nabla f: \mathbb{R}^n \to \mathbb{R}$.

#[cfg(feature = "alloc")]
use alloc::vec;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use core::fmt;
use core::iter::FusedIterator;
use core::marker::PhantomData;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

pub use broomstick_differentiation::reverse::{
    RevVar, ReverseError, ReverseTape, TapeCheckpoint, TapeNode,
};
use thaum::{Arithmetic, Coordinate, Number, One, QuantitySpace, RealScalar, Zero};

use super::SquareRoot;
#[cfg(feature = "alloc")]
use super::{DifferentiationError as Error, LinearizationError};

/// Active reverse-mode AD variable carrying a compile-time physical quantity kind `Q`.
///
/// Wraps a lightweight canonical-SI [`RevVar`] handle and enforces registered
/// physical arithmetic at compile time.
///
/// ```
/// use thaum::f64::*;
/// use thaum_autodiff::{TapeNode, TypedReverseTape};
///
/// let mut nodes = [TapeNode::<f64>::empty(); 16];
/// let mut adjoints = [0.0_f64; 16];
/// let tape = TypedReverseTape::from_scratch(&mut nodes);
///
/// let voltage = tape.var(12.0 * volt);
/// let resistance = tape.var(4.0 * ohm);
/// let power = (voltage * voltage) / resistance;
///
/// let mut grad = [0.0_f64; 2];
/// tape.gradient_with_scratch(&[voltage.raw(), resistance.raw()], power, &mut adjoints, &mut grad)?;
///
/// assert!((power.value().in_unit(watt) - 36.0).abs() < 1e-13);
/// assert!((grad[0] - 6.0).abs() < 1e-13);
/// assert!((grad[1] + 9.0).abs() < 1e-13);
/// # Ok::<(), thaum_autodiff::ReverseError>(())
/// ```
///
/// Adding incompatible quantity kinds fails to compile:
///
/// ```compile_fail
/// use thaum::f64::*;
/// use thaum_autodiff::{TapeNode, TypedReverseTape};
///
/// let mut nodes = [TapeNode::<f64>::empty(); 16];
/// let tape = TypedReverseTape::from_scratch(&mut nodes);
/// let length = tape.var(2.0 * meter);
/// let time = tape.var(3.0 * second);
/// let _ = length + time;
/// ```
///
/// Scalar `Force * Length` cannot be assigned directly to `RevQuantity<Torque>`:
///
/// ```compile_fail
/// use thaum::f64::*;
/// use thaum_autodiff::{RevQuantity, TapeNode, TypedReverseTape};
///
/// let mut nodes = [TapeNode::<f64>::empty(); 16];
/// let tape = TypedReverseTape::from_scratch(&mut nodes);
/// let force = tape.var(4.0 * newton);
/// let arm = tape.var(0.5 * meter);
/// let _: RevQuantity<'_, '_, Torque> = force * arm;
/// ```
#[must_use]
pub struct RevQuantity<'t, 'a, Q: Coordinate> {
    raw: RevVar<'t, 'a, Q::Scalar>,
    _kind: PhantomData<fn() -> Q>,
}

impl<Q: Coordinate> Copy for RevQuantity<'_, '_, Q> {}

impl<Q: Coordinate> Clone for RevQuantity<'_, '_, Q> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<Q: Coordinate + fmt::Debug> fmt::Debug for RevQuantity<'_, '_, Q> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RevQuantity")
            .field("id", &self.raw.id())
            .field("value", &self.value())
            .finish()
    }
}

impl<'t, 'a, Q: Coordinate> RevQuantity<'t, 'a, Q> {
    /// Wrap a raw canonical-SI [`RevVar`] with quantity kind `Q`.
    #[inline]
    pub const fn from_raw(raw: RevVar<'t, 'a, Q::Scalar>) -> Self {
        Self {
            raw,
            _kind: PhantomData,
        }
    }

    /// Extract the underlying canonical-SI [`RevVar`].
    #[inline]
    #[must_use]
    pub const fn raw(self) -> RevVar<'t, 'a, Q::Scalar> {
        self.raw
    }

    /// Node index on the owning reverse tape.
    #[inline]
    #[must_use]
    pub const fn id(self) -> usize {
        self.raw.id()
    }

    /// Primal physical quantity value.
    #[inline]
    #[must_use]
    pub fn value(self) -> Q {
        Q::from_si(self.raw.value())
    }

    /// Scale by a constant dimensionless scalar factor.
    #[inline]
    pub fn scale(self, factor: Q::Scalar) -> Self {
        Self::from_raw(self.raw * factor)
    }

    /// Divide by a constant dimensionless scalar divisor.
    #[inline]
    pub fn div_scalar(self, divisor: Q::Scalar) -> Self {
        Self::from_raw(self.raw / divisor)
    }

    /// Absolute value `|self|` (subgradient `signum(self)` away from zero, `0` at zero).
    #[inline]
    pub fn abs(self) -> Self {
        Self::from_raw(self.raw.abs())
    }

    /// Overflow-safe Euclidean hypotenuse `sqrt(self^2 + other^2)` in the same quantity kind.
    #[inline]
    pub fn hypot(self, other: Self) -> Self {
        Self::from_raw(self.raw.hypot(other.raw))
    }

    /// Multiplicative inverse `1 / self`, preserving registered reciprocal kinds
    /// (for example `RevQuantity<Resistance>` -> `RevQuantity<ElectricalConductance>`).
    #[inline]
    #[allow(clippy::type_complexity)]
    pub fn recip(self) -> RevQuantity<'t, 'a, <<Q as Div<Q>>::Output as Div<Q>>::Output>
    where
        Q: Div<Q>,
        <Q as Div<Q>>::Output: One + Div<Q>,
        <<Q as Div<Q>>::Output as Div<Q>>::Output: Coordinate<Scalar = Q::Scalar>,
    {
        RevQuantity::from_raw(self.raw.recip())
    }

    /// Principal square root `sqrt(self)`, preserving registered square-root kinds
    /// via [`SquareRoot`] (for example `Area -> Length`, `Number<F> -> Number<F>`, `F -> F`).
    #[inline]
    pub fn sqrt(self) -> RevQuantity<'t, 'a, Q::Output>
    where
        Q: SquareRoot,
        Q::Output: Coordinate<Scalar = Q::Scalar>,
    {
        RevQuantity::from_raw(self.raw.sqrt())
    }
}

impl<'t, 'a, Q, R> Add<RevQuantity<'t, 'a, R>> for RevQuantity<'t, 'a, Q>
where
    Q: Coordinate + Add<R>,
    R: Coordinate<Scalar = Q::Scalar>,
    Q::Output: Coordinate<Scalar = Q::Scalar>,
{
    type Output = RevQuantity<'t, 'a, Q::Output>;

    #[inline]
    fn add(self, rhs: RevQuantity<'t, 'a, R>) -> Self::Output {
        RevQuantity::from_raw(self.raw + rhs.raw)
    }
}

impl<'t, 'a, Q, R> Sub<RevQuantity<'t, 'a, R>> for RevQuantity<'t, 'a, Q>
where
    Q: Coordinate + Sub<R>,
    R: Coordinate<Scalar = Q::Scalar>,
    Q::Output: Coordinate<Scalar = Q::Scalar>,
{
    type Output = RevQuantity<'t, 'a, Q::Output>;

    #[inline]
    fn sub(self, rhs: RevQuantity<'t, 'a, R>) -> Self::Output {
        RevQuantity::from_raw(self.raw - rhs.raw)
    }
}

impl<'t, 'a, Q, R> Mul<RevQuantity<'t, 'a, R>> for RevQuantity<'t, 'a, Q>
where
    Q: Coordinate + Mul<R>,
    R: Coordinate<Scalar = Q::Scalar>,
    Q::Output: Coordinate<Scalar = Q::Scalar>,
{
    type Output = RevQuantity<'t, 'a, Q::Output>;

    #[inline]
    fn mul(self, rhs: RevQuantity<'t, 'a, R>) -> Self::Output {
        RevQuantity::from_raw(self.raw * rhs.raw)
    }
}

impl<'t, 'a, Q, R> Div<RevQuantity<'t, 'a, R>> for RevQuantity<'t, 'a, Q>
where
    Q: Coordinate + Div<R>,
    R: Coordinate<Scalar = Q::Scalar>,
    Q::Output: Coordinate<Scalar = Q::Scalar>,
{
    type Output = RevQuantity<'t, 'a, Q::Output>;

    #[inline]
    fn div(self, rhs: RevQuantity<'t, 'a, R>) -> Self::Output {
        RevQuantity::from_raw(self.raw / rhs.raw)
    }
}

impl<'t, 'a, Q> Neg for RevQuantity<'t, 'a, Q>
where
    Q: Coordinate + Neg,
    Q::Output: Coordinate<Scalar = Q::Scalar>,
{
    type Output = RevQuantity<'t, 'a, Q::Output>;

    #[inline]
    fn neg(self) -> Self::Output {
        RevQuantity::from_raw(-self.raw)
    }
}

impl<'t, 'a, Q, R> AddAssign<RevQuantity<'t, 'a, R>> for RevQuantity<'t, 'a, Q>
where
    Q: Coordinate + Add<R, Output = Q>,
    R: Coordinate<Scalar = Q::Scalar>,
{
    #[inline]
    fn add_assign(&mut self, rhs: RevQuantity<'t, 'a, R>) {
        *self = *self + rhs;
    }
}

impl<'t, 'a, Q, R> SubAssign<RevQuantity<'t, 'a, R>> for RevQuantity<'t, 'a, Q>
where
    Q: Coordinate + Sub<R, Output = Q>,
    R: Coordinate<Scalar = Q::Scalar>,
{
    #[inline]
    fn sub_assign(&mut self, rhs: RevQuantity<'t, 'a, R>) {
        *self = *self - rhs;
    }
}

macro_rules! impl_scalar_ops {
    ($f:ty) => {
        impl<'t, 'a, Q> Mul<$f> for RevQuantity<'t, 'a, Q>
        where
            Q: Coordinate<Scalar = $f>,
        {
            type Output = Self;

            #[inline]
            fn mul(self, rhs: $f) -> Self::Output {
                RevQuantity::from_raw(self.raw * rhs)
            }
        }

        impl<'t, 'a, Q> Mul<RevQuantity<'t, 'a, Q>> for $f
        where
            Q: Coordinate<Scalar = $f>,
        {
            type Output = RevQuantity<'t, 'a, Q>;

            #[inline]
            fn mul(self, rhs: RevQuantity<'t, 'a, Q>) -> Self::Output {
                RevQuantity::from_raw(self * rhs.raw)
            }
        }

        impl<'t, 'a, Q> Div<$f> for RevQuantity<'t, 'a, Q>
        where
            Q: Coordinate<Scalar = $f>,
        {
            type Output = Self;

            #[inline]
            fn div(self, rhs: $f) -> Self::Output {
                RevQuantity::from_raw(self.raw / rhs)
            }
        }

        impl<'t, 'a, Q> MulAssign<$f> for RevQuantity<'t, 'a, Q>
        where
            Q: Coordinate<Scalar = $f>,
        {
            #[inline]
            fn mul_assign(&mut self, rhs: $f) {
                *self = *self * rhs;
            }
        }

        impl<'t, 'a, Q> DivAssign<$f> for RevQuantity<'t, 'a, Q>
        where
            Q: Coordinate<Scalar = $f>,
        {
            #[inline]
            fn div_assign(&mut self, rhs: $f) {
                *self = *self / rhs;
            }
        }
    };
}

impl_scalar_ops!(f32);
impl_scalar_ops!(f64);

macro_rules! impl_dimensionless_ops {
    ($ty:ty, $scalar:ty) => {
        impl<'t, 'a> Add<$scalar> for RevQuantity<'t, 'a, $ty> {
            type Output = Self;

            #[inline]
            fn add(self, rhs: $scalar) -> Self::Output {
                Self::from_raw(self.raw + rhs)
            }
        }

        impl<'t, 'a> Add<RevQuantity<'t, 'a, $ty>> for $scalar {
            type Output = RevQuantity<'t, 'a, $ty>;

            #[inline]
            fn add(self, rhs: RevQuantity<'t, 'a, $ty>) -> Self::Output {
                RevQuantity::from_raw(self + rhs.raw)
            }
        }

        impl<'t, 'a> Sub<$scalar> for RevQuantity<'t, 'a, $ty> {
            type Output = Self;

            #[inline]
            fn sub(self, rhs: $scalar) -> Self::Output {
                Self::from_raw(self.raw - rhs)
            }
        }

        impl<'t, 'a> Sub<RevQuantity<'t, 'a, $ty>> for $scalar {
            type Output = RevQuantity<'t, 'a, $ty>;

            #[inline]
            fn sub(self, rhs: RevQuantity<'t, 'a, $ty>) -> Self::Output {
                RevQuantity::from_raw(self - rhs.raw)
            }
        }

        impl<'t, 'a> Div<RevQuantity<'t, 'a, $ty>> for $scalar {
            type Output = RevQuantity<'t, 'a, $ty>;

            #[inline]
            fn div(self, rhs: RevQuantity<'t, 'a, $ty>) -> Self::Output {
                RevQuantity::from_raw(self / rhs.raw)
            }
        }

        impl<'t, 'a> RevQuantity<'t, 'a, $ty> {
            /// Cube root `cbrt(self)`.
            #[inline]
            pub fn cbrt(self) -> Self {
                Self::from_raw(self.raw.cbrt())
            }

            /// Integer power `self^n`.
            #[inline]
            pub fn powi(self, n: i32) -> Self {
                Self::from_raw(self.raw.powi(n))
            }

            /// Real power `self^p` for a constant exponent.
            #[inline]
            pub fn powf(self, p: $scalar) -> Self {
                Self::from_raw(self.raw.powf(p))
            }

            /// General power `self^exp` where both base and exponent are active variables.
            #[inline]
            pub fn pow_var(self, exp: Self) -> Self {
                Self::from_raw(self.raw.pow_var(exp.raw))
            }

            /// Natural exponential `exp(self)`.
            #[inline]
            pub fn exp(self) -> Self {
                Self::from_raw(self.raw.exp())
            }

            /// Base-2 exponential `2^self`.
            #[inline]
            pub fn exp2(self) -> Self {
                Self::from_raw(self.raw.exp2())
            }

            /// `exp(self) - 1`, preserving accuracy near zero.
            #[inline]
            pub fn exp_m1(self) -> Self {
                Self::from_raw(self.raw.exp_m1())
            }

            /// Natural logarithm `ln(self)`.
            #[inline]
            pub fn ln(self) -> Self {
                Self::from_raw(self.raw.ln())
            }

            /// `ln(1 + self)`, preserving accuracy near zero.
            #[inline]
            pub fn ln_1p(self) -> Self {
                Self::from_raw(self.raw.ln_1p())
            }

            /// Base-2 logarithm `log2(self)`.
            #[inline]
            pub fn log2(self) -> Self {
                Self::from_raw(self.raw.log2())
            }

            /// Base-10 logarithm `log10(self)`.
            #[inline]
            pub fn log10(self) -> Self {
                Self::from_raw(self.raw.log10())
            }

            /// Sine `sin(self)` in radians.
            #[inline]
            pub fn sin(self) -> Self {
                Self::from_raw(self.raw.sin())
            }

            /// Cosine `cos(self)` in radians.
            #[inline]
            pub fn cos(self) -> Self {
                Self::from_raw(self.raw.cos())
            }

            /// Simultaneous `(sin(self), cos(self))` in radians.
            #[inline]
            #[must_use]
            pub fn sin_cos(self) -> (Self, Self) {
                let (s, c) = self.raw.sin_cos();

                (Self::from_raw(s), Self::from_raw(c))
            }

            /// Tangent `tan(self)` in radians.
            #[inline]
            pub fn tan(self) -> Self {
                Self::from_raw(self.raw.tan())
            }

            /// Principal inverse sine `asin(self)`.
            #[inline]
            pub fn asin(self) -> Self {
                Self::from_raw(self.raw.asin())
            }

            /// Principal inverse cosine `acos(self)`.
            #[inline]
            pub fn acos(self) -> Self {
                Self::from_raw(self.raw.acos())
            }

            /// Principal inverse tangent `atan(self)`.
            #[inline]
            pub fn atan(self) -> Self {
                Self::from_raw(self.raw.atan())
            }

            /// Four-quadrant inverse tangent `atan2(self, x)`.
            #[inline]
            pub fn atan2(self, x: Self) -> Self {
                Self::from_raw(self.raw.atan2(x.raw))
            }

            /// Hyperbolic sine `sinh(self)`.
            #[inline]
            pub fn sinh(self) -> Self {
                Self::from_raw(self.raw.sinh())
            }

            /// Hyperbolic cosine `cosh(self)`.
            #[inline]
            pub fn cosh(self) -> Self {
                Self::from_raw(self.raw.cosh())
            }

            /// Hyperbolic tangent `tanh(self)`.
            #[inline]
            pub fn tanh(self) -> Self {
                Self::from_raw(self.raw.tanh())
            }

            /// Inverse hyperbolic sine `asinh(self)`.
            #[inline]
            pub fn asinh(self) -> Self {
                Self::from_raw(self.raw.asinh())
            }

            /// Inverse hyperbolic cosine `acosh(self)`.
            #[inline]
            pub fn acosh(self) -> Self {
                Self::from_raw(self.raw.acosh())
            }

            /// Inverse hyperbolic tangent `atanh(self)`.
            #[inline]
            pub fn atanh(self) -> Self {
                Self::from_raw(self.raw.atanh())
            }

            /// Error function `erf(self)`.
            #[inline]
            pub fn erf(self) -> Self {
                Self::from_raw(self.raw.erf())
            }

            /// Complementary error function `erfc(self)`.
            #[inline]
            pub fn erfc(self) -> Self {
                Self::from_raw(self.raw.erfc())
            }
        }
    };
}

impl_dimensionless_ops!(f32, f32);
impl_dimensionless_ops!(f64, f64);
impl_dimensionless_ops!(Number<f32>, f32);
impl_dimensionless_ops!(Number<f64>, f64);

macro_rules! impl_angle_trig {
    ($ns:ident, $scalar:ty) => {
        impl<'t, 'a> RevQuantity<'t, 'a, thaum::$ns::Angle> {
            /// Sine `sin(self)` returning a dimensionless [`Number`].
            #[inline]
            pub fn sin(self) -> RevQuantity<'t, 'a, Number<$scalar>> {
                RevQuantity::from_raw(self.raw.sin())
            }

            /// Cosine `cos(self)` returning a dimensionless [`Number`].
            #[inline]
            pub fn cos(self) -> RevQuantity<'t, 'a, Number<$scalar>> {
                RevQuantity::from_raw(self.raw.cos())
            }

            /// Simultaneous `(sin(self), cos(self))` returning dimensionless [`Number`] values.
            #[inline]
            #[must_use]
            pub fn sin_cos(
                self,
            ) -> (
                RevQuantity<'t, 'a, Number<$scalar>>,
                RevQuantity<'t, 'a, Number<$scalar>>,
            ) {
                let (s, c) = self.raw.sin_cos();

                (RevQuantity::from_raw(s), RevQuantity::from_raw(c))
            }

            /// Tangent `tan(self)` returning a dimensionless [`Number`].
            #[inline]
            pub fn tan(self) -> RevQuantity<'t, 'a, Number<$scalar>> {
                RevQuantity::from_raw(self.raw.tan())
            }
        }
    };
}

impl_angle_trig!(f32, f32);
impl_angle_trig!(f64, f64);

enum RevSliceStorage<'t, 'a, 's, F> {
    Borrowed(&'s [RevVar<'t, 'a, F>]),
    #[cfg(feature = "alloc")]
    Owned(Vec<RevVar<'t, 'a, F>>),
}

/// Zero-allocation typed view over a slice of active reverse-mode variables.
///
/// Indexing via [`Self::get`], [`Self::at`], and iterating via [`Self::iter`]
/// perform zero heap allocations and preserve each variable's tape node index.
pub struct RevSlice<'t, 'a, 's, X: Coordinate> {
    storage: RevSliceStorage<'t, 'a, 's, X::Scalar>,
    _kind: PhantomData<fn() -> X>,
}

impl<X: Coordinate> Clone for RevSlice<'_, '_, '_, X> {
    fn clone(&self) -> Self {
        let storage = match &self.storage {
            RevSliceStorage::Borrowed(vars) => RevSliceStorage::Borrowed(vars),
            #[cfg(feature = "alloc")]
            RevSliceStorage::Owned(vars) => RevSliceStorage::Owned(vars.clone()),
        };

        Self {
            storage,
            _kind: PhantomData,
        }
    }
}

impl<X: Coordinate> fmt::Debug for RevSlice<'_, '_, '_, X> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RevSlice")
            .field("len", &self.len())
            .finish()
    }
}

impl<'t, 'a, 's, X: Coordinate> RevSlice<'t, 'a, 's, X> {
    /// Wrap a borrowed slice of active [`RevVar`] handles with quantity kind `X`.
    #[inline]
    #[must_use]
    pub const fn from_raw_slice(vars: &'s [RevVar<'t, 'a, X::Scalar>]) -> Self {
        Self {
            storage: RevSliceStorage::Borrowed(vars),
            _kind: PhantomData,
        }
    }

    /// Borrow the underlying raw [`RevVar`] slice.
    #[inline]
    #[must_use]
    pub fn raw_vars(&self) -> &[RevVar<'t, 'a, X::Scalar>] {
        match &self.storage {
            RevSliceStorage::Borrowed(vars) => vars,
            #[cfg(feature = "alloc")]
            RevSliceStorage::Owned(vars) => vars.as_slice(),
        }
    }

    /// Number of active variables in the slice.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.raw_vars().len()
    }

    /// Whether the slice contains no variables.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Return the typed active variable at `index`, or `None` if out of bounds.
    #[inline]
    #[must_use]
    pub fn get(&self, index: usize) -> Option<RevQuantity<'t, 'a, X>> {
        self.raw_vars()
            .get(index)
            .copied()
            .map(RevQuantity::from_raw)
    }

    /// Return the typed active variable at `index`.
    ///
    /// # Panics
    ///
    /// Panics if `index >= self.len()`.
    #[inline]
    pub fn at(&self, index: usize) -> RevQuantity<'t, 'a, X> {
        RevQuantity::from_raw(self.raw_vars()[index])
    }

    /// Iterate over all typed active variables without allocating.
    #[inline]
    pub fn iter(&self) -> RevSliceIter<'t, 'a, '_, X> {
        RevSliceIter {
            inner: self.raw_vars().iter(),
            _kind: PhantomData,
        }
    }
}

impl<'t, 'a, 'b, X: Coordinate> IntoIterator for &'b RevSlice<'t, 'a, '_, X> {
    type Item = RevQuantity<'t, 'a, X>;
    type IntoIter = RevSliceIter<'t, 'a, 'b, X>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// Zero-allocation iterator over a [`RevSlice`].
pub struct RevSliceIter<'t, 'a, 'b, X: Coordinate> {
    inner: core::slice::Iter<'b, RevVar<'t, 'a, X::Scalar>>,
    _kind: PhantomData<fn() -> X>,
}

impl<X: Coordinate> Clone for RevSliceIter<'_, '_, '_, X> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            _kind: PhantomData,
        }
    }
}

impl<X: Coordinate> fmt::Debug for RevSliceIter<'_, '_, '_, X> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RevSliceIter")
            .field("remaining", &self.inner.len())
            .finish()
    }
}

impl<'t, 'a, X: Coordinate> Iterator for RevSliceIter<'t, 'a, '_, X> {
    type Item = RevQuantity<'t, 'a, X>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next().copied().map(RevQuantity::from_raw)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl<'t, 'a, X: Coordinate> DoubleEndedIterator for RevSliceIter<'t, 'a, '_, X> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        self.inner.next_back().copied().map(RevQuantity::from_raw)
    }
}

impl<X: Coordinate> ExactSizeIterator for RevSliceIter<'_, '_, '_, X> {}
impl<X: Coordinate> FusedIterator for RevSliceIter<'_, '_, '_, X> {}

/// Typed Wengert reverse-mode tape wrapping [`ReverseTape`].
///
/// Use [`Self::from_scratch`] for pure `#![no_std]` stack-backed execution with
/// zero heap allocation, or `Self::with_capacity` / `ReverseWorkspace` (under
/// `alloc`) for reusable heap-backed execution.
#[repr(transparent)]
pub struct TypedReverseTape<'a, F> {
    tape: ReverseTape<'a, F>,
}

impl<F: RealScalar> fmt::Debug for TypedReverseTape<'_, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TypedReverseTape")
            .field("len", &self.len())
            .field("capacity", &self.capacity())
            .field("overflowed", &self.overflowed())
            .finish()
    }
}

impl<'a, F: RealScalar> TypedReverseTape<'a, F> {
    /// Construct a pure `#![no_std]` zero-allocation tape backed by caller-owned node scratch.
    #[inline]
    #[must_use]
    pub fn from_scratch(nodes: &'a mut [TapeNode<F>]) -> Self {
        Self {
            tape: ReverseTape::from_scratch(nodes),
        }
    }

    /// Borrow the underlying raw [`ReverseTape`].
    #[inline]
    #[must_use]
    pub const fn raw(&self) -> &ReverseTape<'a, F> {
        &self.tape
    }

    /// Number of recorded nodes currently on the tape.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.tape.len()
    }

    /// Whether no nodes are currently recorded on the tape.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tape.is_empty()
    }

    /// Current node capacity (fixed for scratch tapes; allocated capacity for owned tapes).
    #[inline]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.tape.capacity()
    }

    /// Whether a fixed scratch tape ran out of capacity during forward recording.
    #[inline]
    #[must_use]
    pub fn overflowed(&self) -> bool {
        self.tape.overflowed()
    }

    /// Clear all recorded nodes while retaining capacity for zero-allocation reuse.
    #[inline]
    pub fn reset(&self) {
        self.tape.reset();
    }

    /// Capture a [`TapeCheckpoint`] at the current tape length.
    #[inline]
    #[must_use]
    pub fn checkpoint(&self) -> TapeCheckpoint {
        self.tape.checkpoint()
    }

    /// Rewind the tape back to a previously captured [`TapeCheckpoint`].
    #[inline]
    pub fn rewind(&self, cp: TapeCheckpoint) {
        self.tape.rewind(cp);
    }

    /// Push a typed independent variable onto the tape.
    #[inline]
    pub fn var<Q: Coordinate<Scalar = F>>(&self, value: Q) -> RevQuantity<'_, 'a, Q> {
        RevQuantity::from_raw(self.tape.var(value.into_si()))
    }

    /// Push a typed constant onto the tape.
    #[inline]
    pub fn constant<Q: Coordinate<Scalar = F>>(&self, value: Q) -> RevQuantity<'_, 'a, Q> {
        RevQuantity::from_raw(self.tape.constant(value.into_si()))
    }

    /// Push all canonical SI coordinates of a [`QuantitySpace`] onto the tape as
    /// independent variables, returning the fixed-size array of active [`RevVar`] handles.
    #[inline]
    #[must_use]
    pub fn space<S>(&self, state: S) -> S::Array<RevVar<'_, 'a, F>>
    where
        S: QuantitySpace<Scalar = F>,
    {
        let coords = state.into_coordinates();
        let slice = coords.as_ref();

        if slice.is_empty() {
            let was_overflowed = self.overflowed();
            let cp = self.checkpoint();
            let dummy = self.tape.constant(F::ZERO);

            if !was_overflowed {
                self.rewind(cp);
            }

            return S::splat(dummy);
        }

        let first = self.tape.var(slice[0]);
        let mut vars = S::splat(first);

        for (slot, &coord) in vars.as_mut().iter_mut().zip(slice).skip(1) {
            *slot = self.tape.var(coord);
        }

        vars
    }

    /// Push a fixed-size array of typed independent variables onto the tape without allocating.
    #[inline]
    #[must_use]
    pub fn vars_array<X, const N: usize>(&self, inputs: [X; N]) -> [RevQuantity<'_, 'a, X>; N]
    where
        X: Coordinate<Scalar = F>,
    {
        core::array::from_fn(|i| self.var(inputs[i]))
    }

    /// Initialize a stack scratch array of `N` placeholder [`RevVar`] handles for use with
    /// [`Self::vars_into`], pushing zero net nodes onto the tape.
    #[inline]
    #[must_use]
    pub fn var_scratch<const N: usize>(&self) -> [RevVar<'_, 'a, F>; N] {
        let was_overflowed = self.overflowed();
        let cp = self.checkpoint();
        let dummy = self.tape.constant(F::ZERO);

        if !was_overflowed {
            self.rewind(cp);
        }

        [dummy; N]
    }

    /// Push `inputs` sequentially onto the tape using caller-provided `scratch` storage
    /// and return a zero-allocation [`RevSlice`] view.
    ///
    /// # Errors
    ///
    /// Returns [`ReverseError::LengthMismatch`] if `scratch.len() < inputs.len()`.
    pub fn vars_into<'t, 's, X>(
        &'t self,
        inputs: &[X],
        scratch: &'s mut [RevVar<'t, 'a, F>],
    ) -> Result<RevSlice<'t, 'a, 's, X>, ReverseError>
    where
        X: Coordinate<Scalar = F>,
    {
        if scratch.len() < inputs.len() {
            return Err(ReverseError::LengthMismatch {
                expected: inputs.len(),
                actual: scratch.len(),
            });
        }

        for (slot, &x) in scratch.iter_mut().zip(inputs) {
            *slot = self.tape.var(x.into_si());
        }

        Ok(RevSlice::from_raw_slice(&scratch[..inputs.len()]))
    }

    /// Push `inputs` sequentially onto the tape and return an owned [`RevSlice`] view
    /// whose indexing and iteration perform zero heap allocation.
    #[cfg(feature = "alloc")]
    #[must_use]
    pub fn vars_slice<'t, X>(&'t self, inputs: &[X]) -> RevSlice<'t, 'a, 't, X>
    where
        X: Coordinate<Scalar = F>,
    {
        let mut vars = Vec::with_capacity(inputs.len());

        for &x in inputs {
            vars.push(self.tape.var(x.into_si()));
        }

        RevSlice {
            storage: RevSliceStorage::Owned(vars),
            _kind: PhantomData,
        }
    }

    /// Run a zero-allocation reverse adjoint sweep seeded at `output`, writing node
    /// adjoints into `adjoints[..self.len()]`.
    ///
    /// # Errors
    ///
    /// Returns [`ReverseError::CapacityExceeded`] if a scratch tape overflowed,
    /// [`ReverseError::InvalidVariable`] if `output` is out of bounds, or
    /// [`ReverseError::LengthMismatch`] if `adjoints.len() < self.len()`.
    #[inline]
    pub fn backward_into<Y: Coordinate<Scalar = F>>(
        &self,
        output: RevQuantity<'_, 'a, Y>,
        adjoints: &mut [F],
    ) -> Result<(), ReverseError> {
        self.tape.backward_into(output.raw(), adjoints)
    }

    /// Extract the canonical-SI gradient of `output` with respect to `inputs` into `grad`
    /// using caller-provided `adjoints` scratch with zero heap allocation.
    ///
    /// # Errors
    ///
    /// Returns [`ReverseError::CapacityExceeded`], [`ReverseError::InvalidVariable`], or
    /// [`ReverseError::LengthMismatch`] if the tape overflowed, any variable handle is out
    /// of bounds, `adjoints.len() < self.len()`, or `grad.len() != inputs.len()`.
    #[inline]
    pub fn gradient_with_scratch<Y: Coordinate<Scalar = F>>(
        &self,
        inputs: &[RevVar<'_, 'a, F>],
        output: RevQuantity<'_, 'a, Y>,
        adjoints: &mut [F],
        grad: &mut [F],
    ) -> Result<(), ReverseError> {
        self.tape
            .gradient_with_scratch(inputs, output.raw(), adjoints, grad)
    }
}

#[cfg(feature = "alloc")]
impl<F: RealScalar> TypedReverseTape<'static, F> {
    /// Construct an empty heap-backed reverse tape.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self {
            tape: ReverseTape::new(),
        }
    }

    /// Construct a heap-backed tape pre-allocated for `capacity` nodes so warm cycles
    /// perform zero tape reallocations.
    #[inline]
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            tape: ReverseTape::with_capacity(capacity),
        }
    }

    /// Compute the canonical-SI gradient of `output` with respect to `inputs` into `grad`,
    /// reusing `adjoint_scratch` across calls.
    ///
    /// # Errors
    ///
    /// Returns [`ReverseError::InvalidVariable`] if `output` or any input variable is out
    /// of bounds, or [`ReverseError::LengthMismatch`] if `grad.len() != inputs.len()`.
    #[inline]
    pub fn gradient_into<Y: Coordinate<Scalar = F>>(
        &self,
        inputs: &[RevVar<'_, 'static, F>],
        output: RevQuantity<'_, 'static, Y>,
        adjoint_scratch: &mut Vec<F>,
        grad: &mut [F],
    ) -> Result<(), ReverseError> {
        self.tape
            .gradient_into(inputs, output.raw(), adjoint_scratch, grad)
    }
}

#[cfg(feature = "alloc")]
impl<F: RealScalar> Default for TypedReverseTape<'static, F> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

/// Primal value and canonical-SI gradient for a scalar physical model over a
/// typed [`QuantitySpace`].
#[must_use]
pub struct TypedGradient<S: QuantitySpace, Y: Coordinate<Scalar = S::Scalar>> {
    /// Model output `f(state)` evaluated at the differentiation point.
    pub value: Y,
    /// Gradient vector `∇f(state)` in canonical SI coordinates.
    pub gradient_si: S::Array<S::Scalar>,
}

impl<S: QuantitySpace, Y: Coordinate<Scalar = S::Scalar>> Clone for TypedGradient<S, Y> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<S: QuantitySpace, Y: Coordinate<Scalar = S::Scalar>> Copy for TypedGradient<S, Y> {}

impl<S: QuantitySpace, Y: Coordinate<Scalar = S::Scalar> + PartialEq> PartialEq
    for TypedGradient<S, Y>
{
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value && self.gradient_si.as_ref() == other.gradient_si.as_ref()
    }
}

impl<S: QuantitySpace, Y: Coordinate<Scalar = S::Scalar> + fmt::Debug> fmt::Debug
    for TypedGradient<S, Y>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TypedGradient")
            .field("value", &self.value)
            .field("gradient_si", &self.gradient_si.as_ref())
            .finish()
    }
}

impl<S: QuantitySpace, Y: Coordinate<Scalar = S::Scalar>> TypedGradient<S, Y> {
    /// Primal output value `f(state)`.
    #[inline]
    #[must_use]
    pub fn value(&self) -> Y {
        self.value
    }

    /// Borrow the canonical-SI gradient entries as a slice.
    #[inline]
    #[must_use]
    pub fn gradient_si(&self) -> &[S::Scalar] {
        self.gradient_si.as_ref()
    }

    /// Canonical-SI partial derivative `∂f / ∂x_index`.
    #[inline]
    #[must_use]
    pub fn entry_si(&self, index: usize) -> S::Scalar {
        self.gradient_si.as_ref()[index]
    }

    /// First-order directional derivative `∇f(state) · dx`, typed as `Y`.
    #[must_use]
    pub fn directional_derivative(&self, dx: S) -> Y {
        let dx_coords = dx.into_coordinates();
        let mut sum = S::Scalar::zero();

        for (&g, &d) in self.gradient_si.as_ref().iter().zip(dx_coords.as_ref()) {
            sum += g * d;
        }

        Y::from_si(sum)
    }
}

/// Primal value and runtime-sized canonical-SI gradient for a scalar physical
/// model mapping `&[X] -> Y`.
#[cfg(feature = "alloc")]
#[must_use]
pub struct DynamicGradient<X: Coordinate, Y: Coordinate<Scalar = X::Scalar>> {
    /// Model output `f(inputs)` evaluated at the differentiation point.
    pub value: Y,
    /// Gradient vector `∇f(inputs)` in canonical SI coordinates (`Y_si / X_si`).
    pub gradient_si: Vec<X::Scalar>,
    _input: PhantomData<fn(X) -> X>,
}

#[cfg(feature = "alloc")]
impl<X: Coordinate, Y: Coordinate<Scalar = X::Scalar>> Clone for DynamicGradient<X, Y> {
    fn clone(&self) -> Self {
        Self {
            value: self.value,
            gradient_si: self.gradient_si.clone(),
            _input: PhantomData,
        }
    }
}

#[cfg(feature = "alloc")]
impl<X: Coordinate, Y: Coordinate<Scalar = X::Scalar> + PartialEq> PartialEq
    for DynamicGradient<X, Y>
{
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value && self.gradient_si == other.gradient_si
    }
}

#[cfg(feature = "alloc")]
impl<X: Coordinate, Y: Coordinate<Scalar = X::Scalar> + fmt::Debug> fmt::Debug
    for DynamicGradient<X, Y>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DynamicGradient")
            .field("value", &self.value)
            .field("gradient_si", &self.gradient_si)
            .finish()
    }
}

#[cfg(feature = "alloc")]
impl<X: Coordinate, Y: Coordinate<Scalar = X::Scalar>> DynamicGradient<X, Y> {
    /// Primal output value `f(inputs)`.
    #[inline]
    #[must_use]
    pub fn value(&self) -> Y {
        self.value
    }

    /// Borrow the canonical-SI gradient slice.
    #[inline]
    #[must_use]
    pub fn gradient_si(&self) -> &[X::Scalar] {
        &self.gradient_si
    }

    /// Number of gradient components.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.gradient_si.len()
    }

    /// Whether the gradient vector is empty.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.gradient_si.is_empty()
    }

    /// First-order directional derivative `∇f(inputs) · dx`, typed as `Y`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::DifferentiationError::InvalidStep`] if `dx.len() != self.len()`,
    /// or [`crate::DifferentiationError::NonFinite`] if any entry of `dx` or the resulting
    /// inner product is non-finite.
    pub fn directional_derivative(&self, dx: &[X]) -> Result<Y, Error> {
        if dx.len() != self.gradient_si.len() {
            return Err(Error::InvalidStep);
        }

        let mut sum = X::Scalar::zero();

        for (&g, &d) in self.gradient_si.iter().zip(dx) {
            let d_si = d.into_si();

            if !d_si.is_finite() {
                return Err(Error::NonFinite);
            }

            sum += g * d_si;
        }

        if !sum.is_finite() {
            return Err(Error::NonFinite);
        }

        Ok(Y::from_si(sum))
    }

    /// Typed partial derivative `∂f / ∂x_index` using the registered quotient kind `Y / X`,
    /// or `None` if `index >= self.len()`.
    #[inline]
    #[must_use]
    pub fn partial<D>(&self, index: usize) -> Option<D>
    where
        Y: Div<X, Output = D>,
        D: Coordinate<Scalar = X::Scalar>,
    {
        self.gradient_si.get(index).copied().map(D::from_si)
    }
}

/// Reusable heap-backed workspace holding a [`TypedReverseTape`] and adjoint
/// scratch buffer across repeated reverse-mode gradient evaluations.
#[cfg(feature = "alloc")]
pub struct ReverseWorkspace<F: 'static> {
    tape: TypedReverseTape<'static, F>,
    adjoints: Vec<F>,
}

#[cfg(feature = "alloc")]
impl<F: RealScalar> fmt::Debug for ReverseWorkspace<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReverseWorkspace")
            .field("tape_capacity", &self.tape_capacity())
            .field("adjoint_capacity", &self.adjoint_capacity())
            .finish()
    }
}

#[cfg(feature = "alloc")]
impl<F: RealScalar> Default for ReverseWorkspace<F> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "alloc")]
fn finish_space<'t, S, Y>(
    tape: &'t TypedReverseTape<'static, S::Scalar>,
    adjoints: &mut Vec<S::Scalar>,
    vars: S::Array<RevVar<'t, 'static, S::Scalar>>,
    output: RevQuantity<'t, 'static, Y>,
) -> Result<TypedGradient<S, Y>, Error>
where
    S: QuantitySpace,
    Y: Coordinate<Scalar = S::Scalar>,
{
    let primal = output.raw().value();

    if !primal.is_finite() {
        return Err(Error::NonFinite);
    }

    let needed = tape.len();

    if adjoints.len() < needed {
        adjoints.resize(needed, S::Scalar::zero());
    }

    tape.backward_into(output, adjoints)
        .map_err(|_| Error::NonFinite)?;

    let mut gradient_si = S::splat(S::Scalar::zero());

    for (slot, &var) in gradient_si.as_mut().iter_mut().zip(vars.as_ref()) {
        let id = var.id();

        if id >= needed {
            return Err(Error::NonFinite);
        }

        let g = adjoints[id];

        if !g.is_finite() {
            return Err(Error::NonFinite);
        }

        *slot = g;
    }

    Ok(TypedGradient {
        value: Y::from_si(primal),
        gradient_si,
    })
}

#[cfg(feature = "alloc")]
fn finish_contiguous_dynamic_into<X, Y>(
    tape: &TypedReverseTape<'static, X::Scalar>,
    adjoints: &mut Vec<X::Scalar>,
    output: RevQuantity<'_, 'static, Y>,
    grad_out: &mut [X::Scalar],
) -> Result<Y, Error>
where
    X: Coordinate,
    Y: Coordinate<Scalar = X::Scalar>,
{
    let primal = output.raw().value();

    if !primal.is_finite() {
        return Err(Error::NonFinite);
    }

    let needed = tape.len();
    let n = grad_out.len();

    if needed < n {
        return Err(Error::NonFinite);
    }

    if adjoints.len() < needed {
        adjoints.resize(needed, X::Scalar::zero());
    }

    tape.backward_into(output, adjoints)
        .map_err(|_| Error::NonFinite)?;

    let input_adjoints = &adjoints[..n];

    if !input_adjoints.iter().all(|g| g.is_finite()) {
        return Err(Error::NonFinite);
    }

    grad_out.copy_from_slice(input_adjoints);

    Ok(Y::from_si(primal))
}

#[cfg(feature = "alloc")]
#[inline(never)]
fn run_dynamic_stack<const CAP: usize, F, X, Y, E>(
    tape: &TypedReverseTape<'static, F>,
    adjoints: &mut Vec<F>,
    inputs: &[X],
    model: impl for<'t, 's> FnOnce(
        &'t TypedReverseTape<'static, F>,
        RevSlice<'t, 'static, 's, X>,
    ) -> Result<RevQuantity<'t, 'static, Y>, E>,
    grad_out: &mut [F],
) -> Result<Y, LinearizationError<E>>
where
    F: RealScalar,
    X: Coordinate<Scalar = F>,
    Y: Coordinate<Scalar = F>,
{
    tape.reset();

    let dummy = tape.raw().constant(F::ZERO);
    tape.reset();

    let mut vars = [dummy; CAP];
    let active = &mut vars[..inputs.len()];

    for (slot, &x) in active.iter_mut().zip(inputs) {
        *slot = tape.raw().var(x.into_si());
    }

    let slice = RevSlice::from_raw_slice(active);
    let output = model(tape, slice).map_err(LinearizationError::Model)?;

    finish_contiguous_dynamic_into::<X, Y>(tape, adjoints, output, grad_out).map_err(Into::into)
}

#[cfg(feature = "alloc")]
#[inline(never)]
fn run_dynamic_heap<F, X, Y, E>(
    tape: &TypedReverseTape<'static, F>,
    adjoints: &mut Vec<F>,
    inputs: &[X],
    model: impl for<'t, 's> FnOnce(
        &'t TypedReverseTape<'static, F>,
        RevSlice<'t, 'static, 's, X>,
    ) -> Result<RevQuantity<'t, 'static, Y>, E>,
    grad_out: &mut [F],
) -> Result<Y, LinearizationError<E>>
where
    F: RealScalar,
    X: Coordinate<Scalar = F>,
    Y: Coordinate<Scalar = F>,
{
    tape.reset();

    let mut vars = Vec::with_capacity(inputs.len());

    for &x in inputs {
        vars.push(tape.raw().var(x.into_si()));
    }

    let slice = RevSlice::from_raw_slice(&vars);
    let output = model(tape, slice).map_err(LinearizationError::Model)?;

    finish_contiguous_dynamic_into::<X, Y>(tape, adjoints, output, grad_out).map_err(Into::into)
}

#[cfg(feature = "alloc")]
impl<F: RealScalar> ReverseWorkspace<F> {
    /// Construct an empty workspace that sizes itself on first use.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self {
            tape: TypedReverseTape::new(),
            adjoints: Vec::new(),
        }
    }

    /// Construct a workspace pre-allocated for `tape_capacity` tape nodes and adjoints.
    #[inline]
    #[must_use]
    pub fn with_capacity(tape_capacity: usize) -> Self {
        Self {
            tape: TypedReverseTape::with_capacity(tape_capacity),
            adjoints: Vec::with_capacity(tape_capacity),
        }
    }

    /// Current allocated capacity of the internal Wengert tape (in nodes).
    #[inline]
    #[must_use]
    pub fn tape_capacity(&self) -> usize {
        self.tape.capacity()
    }

    /// Current allocated capacity of the internal adjoint scratch buffer.
    #[inline]
    #[must_use]
    pub fn adjoint_capacity(&self) -> usize {
        self.adjoints.capacity()
    }

    /// Evaluate the value and canonical-SI gradient of a scalar physical model over a
    /// [`QuantitySpace`] `S`, reusing the internal tape and adjoint buffers.
    ///
    /// # Errors
    ///
    /// Returns [`crate::DifferentiationError::EmptySpace`] if `S::DIMENSION == 0`, or
    /// [`crate::DifferentiationError::NonFinite`] if any input coordinate, primal output,
    /// or gradient entry is non-finite.
    pub fn gradient_space<S, Y>(
        &mut self,
        state: S,
        model: impl for<'t> FnOnce(
            &'t TypedReverseTape<'static, F>,
            S::Array<RevVar<'t, 'static, F>>,
        ) -> RevQuantity<'t, 'static, Y>,
    ) -> Result<TypedGradient<S, Y>, Error>
    where
        S: QuantitySpace<Scalar = F>,
        Y: Coordinate<Scalar = F>,
    {
        if S::DIMENSION == 0 {
            return Err(Error::EmptySpace);
        }

        let coords = state.into_coordinates();

        if !coords.as_ref().iter().all(|x| x.is_finite()) {
            return Err(Error::NonFinite);
        }

        self.tape.reset();

        let vars = self.tape.space(S::from_coordinates(coords));
        let output = model(&self.tape, vars);

        finish_space::<S, Y>(&self.tape, &mut self.adjoints, vars, output)
    }

    /// Fallible version of [`Self::gradient_space`], preserving the model's error type.
    ///
    /// # Errors
    ///
    /// Returns [`LinearizationError::Model`] if `model` returns an error, or
    /// [`LinearizationError::Differentiation`] if `S::DIMENSION == 0` or any input,
    /// primal output, or gradient entry is non-finite.
    pub fn try_gradient_space<S, Y, E>(
        &mut self,
        state: S,
        model: impl for<'t> FnOnce(
            &'t TypedReverseTape<'static, F>,
            S::Array<RevVar<'t, 'static, F>>,
        ) -> Result<RevQuantity<'t, 'static, Y>, E>,
    ) -> Result<TypedGradient<S, Y>, LinearizationError<E>>
    where
        S: QuantitySpace<Scalar = F>,
        Y: Coordinate<Scalar = F>,
    {
        if S::DIMENSION == 0 {
            return Err(Error::EmptySpace.into());
        }

        let coords = state.into_coordinates();

        if !coords.as_ref().iter().all(|x| x.is_finite()) {
            return Err(Error::NonFinite.into());
        }

        self.tape.reset();

        let vars = self.tape.space(S::from_coordinates(coords));
        let output = model(&self.tape, vars).map_err(LinearizationError::Model)?;

        finish_space::<S, Y>(&self.tape, &mut self.adjoints, vars, output).map_err(Into::into)
    }

    /// Evaluate a runtime-sized scalar physical model `&[X] -> Y` and write its canonical-SI
    /// gradient into `grad_out`, reusing the workspace tape and adjoint buffers across calls
    /// with zero heap allocation on warm cycles.
    ///
    /// `grad_out` is left untouched if validation fails or any value or derivative is non-finite.
    ///
    /// # Errors
    ///
    /// Returns [`crate::DifferentiationError::EmptySpace`] if `inputs` is empty,
    /// [`crate::DifferentiationError::InvalidStep`] if `grad_out.len() != inputs.len()`, or
    /// [`crate::DifferentiationError::NonFinite`] if any input, primal output, or gradient
    /// entry is non-finite.
    pub fn gradient_dynamic_into<X, Y>(
        &mut self,
        inputs: &[X],
        model: impl for<'t, 's> FnOnce(
            &'t TypedReverseTape<'static, F>,
            RevSlice<'t, 'static, 's, X>,
        ) -> RevQuantity<'t, 'static, Y>,
        grad_out: &mut [F],
    ) -> Result<Y, Error>
    where
        X: Coordinate<Scalar = F>,
        Y: Coordinate<Scalar = F>,
    {
        self.try_gradient_dynamic_into(
            inputs,
            |tape, vars| Ok::<_, core::convert::Infallible>(model(tape, vars)),
            grad_out,
        )
        .map_err(LinearizationError::into_differentiation)
    }

    /// Fallible version of [`Self::gradient_dynamic_into`], preserving the model's error type
    /// with zero heap allocation on warm cycles.
    ///
    /// `grad_out` is left untouched if `model` fails or any value or derivative is non-finite.
    ///
    /// # Errors
    ///
    /// Returns [`LinearizationError::Model`] if `model` returns an error, or
    /// [`LinearizationError::Differentiation`] if `inputs` is empty,
    /// `grad_out.len() != inputs.len()`, or any input, primal output, or gradient entry
    /// is non-finite.
    pub fn try_gradient_dynamic_into<X, Y, E>(
        &mut self,
        inputs: &[X],
        model: impl for<'t, 's> FnOnce(
            &'t TypedReverseTape<'static, F>,
            RevSlice<'t, 'static, 's, X>,
        ) -> Result<RevQuantity<'t, 'static, Y>, E>,
        grad_out: &mut [F],
    ) -> Result<Y, LinearizationError<E>>
    where
        X: Coordinate<Scalar = F>,
        Y: Coordinate<Scalar = F>,
    {
        if inputs.is_empty() {
            return Err(Error::EmptySpace.into());
        }

        if grad_out.len() != inputs.len() {
            return Err(Error::InvalidStep.into());
        }

        if !inputs.iter().all(|x| x.into_si().is_finite()) {
            return Err(Error::NonFinite.into());
        }

        match inputs.len() {
            1..=32 => run_dynamic_stack::<32, F, X, Y, E>(
                &self.tape,
                &mut self.adjoints,
                inputs,
                model,
                grad_out,
            ),
            33..=128 => run_dynamic_stack::<128, F, X, Y, E>(
                &self.tape,
                &mut self.adjoints,
                inputs,
                model,
                grad_out,
            ),
            129..=512 => run_dynamic_stack::<512, F, X, Y, E>(
                &self.tape,
                &mut self.adjoints,
                inputs,
                model,
                grad_out,
            ),
            513..=1024 => run_dynamic_stack::<1024, F, X, Y, E>(
                &self.tape,
                &mut self.adjoints,
                inputs,
                model,
                grad_out,
            ),
            1025..=4096 => run_dynamic_stack::<4096, F, X, Y, E>(
                &self.tape,
                &mut self.adjoints,
                inputs,
                model,
                grad_out,
            ),
            4097..=8192 => run_dynamic_stack::<8192, F, X, Y, E>(
                &self.tape,
                &mut self.adjoints,
                inputs,
                model,
                grad_out,
            ),
            _ => run_dynamic_heap(&self.tape, &mut self.adjoints, inputs, model, grad_out),
        }
    }
}

/// Compute the value and canonical-SI gradient of a scalar physical model over a
/// typed [`QuantitySpace`] in a single reverse-mode AD pass.
///
/// # Errors
///
/// Returns [`crate::DifferentiationError::EmptySpace`] if `S::DIMENSION == 0`, or
/// [`crate::DifferentiationError::NonFinite`] if any input coordinate, primal output,
/// or gradient entry is non-finite.
#[cfg(feature = "alloc")]
pub fn gradient_reverse<S, Y>(
    state: S,
    model: impl for<'t> FnOnce(
        &'t TypedReverseTape<'static, S::Scalar>,
        S::Array<RevVar<'t, 'static, S::Scalar>>,
    ) -> RevQuantity<'t, 'static, Y>,
) -> Result<TypedGradient<S, Y>, Error>
where
    S: QuantitySpace,
    Y: Coordinate<Scalar = S::Scalar>,
{
    let mut workspace = ReverseWorkspace::new();

    workspace.gradient_space(state, model)
}

/// Fallible version of [`gradient_reverse`], preserving the model's error type.
///
/// # Errors
///
/// Returns [`LinearizationError::Model`] if `model` returns an error, or
/// [`LinearizationError::Differentiation`] if `S::DIMENSION == 0` or any input,
/// primal output, or gradient entry is non-finite.
#[cfg(feature = "alloc")]
pub fn try_gradient_reverse<S, Y, E>(
    state: S,
    model: impl for<'t> FnOnce(
        &'t TypedReverseTape<'static, S::Scalar>,
        S::Array<RevVar<'t, 'static, S::Scalar>>,
    ) -> Result<RevQuantity<'t, 'static, Y>, E>,
) -> Result<TypedGradient<S, Y>, LinearizationError<E>>
where
    S: QuantitySpace,
    Y: Coordinate<Scalar = S::Scalar>,
{
    let mut workspace = ReverseWorkspace::new();

    workspace.try_gradient_space(state, model)
}

/// Compute the value and runtime-sized canonical-SI gradient of a scalar physical
/// model `&[X] -> Y` in a single reverse-mode AD pass.
///
/// # Errors
///
/// Returns [`crate::DifferentiationError::EmptySpace`] if `inputs` is empty, or
/// [`crate::DifferentiationError::NonFinite`] if any input, primal output, or
/// gradient entry is non-finite.
#[cfg(feature = "alloc")]
pub fn gradient_reverse_dynamic<X, Y>(
    inputs: &[X],
    model: impl for<'t, 's> FnOnce(
        &'t TypedReverseTape<'static, X::Scalar>,
        RevSlice<'t, 'static, 's, X>,
    ) -> RevQuantity<'t, 'static, Y>,
) -> Result<DynamicGradient<X, Y>, Error>
where
    X: Coordinate,
    Y: Coordinate<Scalar = X::Scalar>,
{
    let mut workspace = ReverseWorkspace::with_capacity(inputs.len().saturating_mul(4));
    let mut gradient_si = vec![X::Scalar::zero(); inputs.len()];
    let value = workspace.gradient_dynamic_into(inputs, model, &mut gradient_si)?;

    Ok(DynamicGradient {
        value,
        gradient_si,
        _input: PhantomData,
    })
}

/// Fallible version of [`gradient_reverse_dynamic`], preserving the model's error type.
///
/// # Errors
///
/// Returns [`LinearizationError::Model`] if `model` returns an error, or
/// [`LinearizationError::Differentiation`] if `inputs` is empty or any input,
/// primal output, or gradient entry is non-finite.
#[cfg(feature = "alloc")]
pub fn try_gradient_reverse_dynamic<X, Y, E>(
    inputs: &[X],
    model: impl for<'t, 's> FnOnce(
        &'t TypedReverseTape<'static, X::Scalar>,
        RevSlice<'t, 'static, 's, X>,
    ) -> Result<RevQuantity<'t, 'static, Y>, E>,
) -> Result<DynamicGradient<X, Y>, LinearizationError<E>>
where
    X: Coordinate,
    Y: Coordinate<Scalar = X::Scalar>,
{
    let mut workspace = ReverseWorkspace::with_capacity(inputs.len().saturating_mul(4));
    let mut gradient_si = vec![X::Scalar::zero(); inputs.len()];
    let value = workspace.try_gradient_dynamic_into(inputs, model, &mut gradient_si)?;

    Ok(DynamicGradient {
        value,
        gradient_si,
        _input: PhantomData,
    })
}
