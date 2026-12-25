//! Bulk operations over existing enclosure storage. Each call owns one private
//! rounding scope. Shapes and division domains are checked before any writes.
//!
//! ```
//! use thaum_arrays::f64::*;
//! use thaum_interval::{self as enclosure, Enclosure};
//! let a = [Enclosure::from_bounds(1.0, 2.0)?; 64];
//! let b = [Enclosure::from_bounds(3.0, 4.0)?; 64];
//! let mut output = [Enclosure::empty(); 64];
//! enclosure::mul_into(&a, &b, &mut output)?;
//! assert!(enclosure::sum(&output).contains(256.0));
//! let force = [Enclosure::point(2.0 * newton)?; 3];
//! let distance = [Enclosure::point(3.0 * meter)?; 3];
//! let energy: Enclosure<Energy> = enclosure::dot(&force, &distance)?;
//! assert!(energy.contains(18.0 * joule));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
use super::{Enclosure, EnclosureError, EnclosureValue, Interval};
use std::ops::{Add, Div, Mul, Sub};
use thaum::Zero;
use thaum::{DotProduct, ShapeError};
use thaum_arrays::{GemmProduct, MatrixView, MatrixViewMut, VectorView, VectorViewMut};

/// A failed checked bulk operation. Shape and domain failures leave output intact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BatchError {
    Shape(ShapeError),
    Element {
        index: usize,
        source: EnclosureError,
    },
}
impl std::fmt::Display for BatchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Shape(e) => e.fmt(f),
            Self::Element { index, source } => write!(f, "enclosure at index {index}: {source}"),
        }
    }
}
impl std::error::Error for BatchError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(match self {
            Self::Shape(e) => e,
            Self::Element { source, .. } => source,
        })
    }
}
impl From<ShapeError> for BatchError {
    fn from(e: ShapeError) -> Self {
        Self::Shape(e)
    }
}

impl From<broomstick_interval::BatchError> for BatchError {
    fn from(e: broomstick_interval::BatchError) -> Self {
        match e {
            broomstick_interval::BatchError::Shape(e) => Self::Shape(e),
            broomstick_interval::BatchError::Element { index, source } => Self::Element {
                index,
                source: source.into(),
            },
        }
    }
}

// SAFETY: Enclosure<Q> is transparent over Interval<Q::Scalar>. The quantity
// marker is zero-sized and imposes no extra validity constraints. Each cast
// preserves the lifetime, uniqueness, length and strides of its source.
#[allow(unsafe_code)]
mod storage {
    use super::*;
    pub(super) fn slice<Q: EnclosureValue>(s: &[Enclosure<Q>]) -> &[Interval<Q::Scalar>] {
        unsafe { std::slice::from_raw_parts(s.as_ptr().cast(), s.len()) }
    }
    pub(super) fn slice_mut<Q: EnclosureValue>(
        s: &mut [Enclosure<Q>],
    ) -> &mut [Interval<Q::Scalar>] {
        unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr().cast(), s.len()) }
    }
    pub(super) fn vector<Q: EnclosureValue>(
        v: VectorView<'_, Enclosure<Q>>,
    ) -> VectorView<'_, Interval<Q::Scalar>> {
        unsafe { v.cast() }
    }
    pub(super) fn matrix<Q: EnclosureValue>(
        v: MatrixView<'_, Enclosure<Q>>,
    ) -> MatrixView<'_, Interval<Q::Scalar>> {
        unsafe { v.cast() }
    }
    pub(super) fn matrix_mut<Q: EnclosureValue>(
        v: MatrixViewMut<'_, Enclosure<Q>>,
    ) -> MatrixViewMut<'_, Interval<Q::Scalar>> {
        unsafe { v.cast() }
    }
}
use storage::{matrix, matrix_mut, slice, slice_mut, vector};
macro_rules! elementwise {
    ($name:ident,$trait:ident,$doc:literal) => {
        #[doc=$doc]
        /// No allocations. Length errors leave the output unchanged. Each call
        /// uses one hardware rounding scope where supported, otherwise integers.
        pub fn $name<Q, R>(
            left: &[Enclosure<Q>],
            right: &[Enclosure<R>],
            output: &mut [Enclosure<Q::Output>],
        ) -> Result<(), ShapeError>
        where
            Q: EnclosureValue + $trait<R>,
            R: EnclosureValue<Scalar = Q::Scalar>,
            Q::Output: EnclosureValue<Scalar = Q::Scalar>,
        {
            broomstick_interval::$name(slice(left), slice(right), slice_mut(output))
        }
    };
}
elementwise!(
    add_into,
    Add,
    "Elementwise enclosing addition into existing storage."
);
elementwise!(
    sub_into,
    Sub,
    "Elementwise enclosing subtraction into existing storage."
);
elementwise!(
    mul_into,
    Mul,
    "Elementwise enclosing multiplication into existing storage."
);

/// Elementwise checked division. Empty operands propagate before the zero-domain
/// check. All lengths and domains are checked before any output is written.
/// The first nonempty pair whose divisor contains zero reports its logical index.
pub fn checked_div_into<Q, R>(
    left: &[Enclosure<Q>],
    right: &[Enclosure<R>],
    output: &mut [Enclosure<Q::Output>],
) -> Result<(), BatchError>
where
    Q: EnclosureValue + Div<R>,
    R: EnclosureValue<Scalar = Q::Scalar>,
    Q::Output: EnclosureValue<Scalar = Q::Scalar>,
{
    broomstick_interval::checked_div_into(slice(left), slice(right), slice_mut(output))
        .map_err(Into::into)
}
impl<Q: EnclosureValue + Add<Output = Q>> Zero for Enclosure<Q> {
    const ZERO: Self = Self {
        inner: Interval::ZERO,
        marker: std::marker::PhantomData,
    };
    fn is_zero(&self) -> bool {
        self.inner == Interval::ZERO
    }
}
/// Left-to-right enclosing sum in one rounding scope. An empty slice sums to the
/// point zero; an empty enclosure annihilates the sum. Affine points cannot sum.
/// ```compile_fail
/// use thaum_arrays::f64::*;
/// use thaum_interval::{self as enclosure, Enclosure};
/// let points = [Enclosure::point(celsius.at(20.0)).unwrap(); 2];
/// let _ = enclosure::sum(&points);
/// ```
pub fn sum<Q: EnclosureValue + Add<Output = Q>>(values: &[Enclosure<Q>]) -> Enclosure<Q> {
    Enclosure::wrap(broomstick_interval::sum(slice(values)))
}
/// Enclosing dot product using the registered `DotProduct` quantity relationship,
/// e.g. force dot length produces energy. The relationship must represent a
/// product of canonical SI coordinates. Terms are multiplied then added in input
/// order; the complete reduction shares one rounding scope and allocates nothing.
/// Empty slices produce point zero; an empty operand makes the result empty.
pub fn dot<Q, R>(
    left: &[Enclosure<Q>],
    right: &[Enclosure<R>],
) -> Result<Enclosure<<Q as DotProduct<R>>::Output>, ShapeError>
where
    Q: EnclosureValue + DotProduct<R>,
    R: EnclosureValue<Scalar = <Q as EnclosureValue>::Scalar>,
    <Q as DotProduct<R>>::Output: EnclosureValue<Scalar = <Q as EnclosureValue>::Scalar>
        + Add<Output = <Q as DotProduct<R>>::Output>,
{
    broomstick_interval::dot(slice(left), slice(right)).map(Enclosure::wrap)
}
impl<Q, R> DotProduct<Enclosure<R>> for Enclosure<Q>
where
    Q: EnclosureValue + DotProduct<R>,
    R: EnclosureValue<Scalar = Q::Scalar>,
    <Q as DotProduct<R>>::Output:
        EnclosureValue<Scalar = Q::Scalar> + Add<Output = <Q as DotProduct<R>>::Output>,
{
    type Output = Enclosure<<Q as DotProduct<R>>::Output>;

    fn dot_component(self, rhs: Enclosure<R>) -> Self::Output {
        Enclosure::wrap(self.inner * rhs.inner)
    }
    fn dot(left: VectorView<'_, Self>, right: VectorView<'_, Enclosure<R>>) -> Self::Output {
        Enclosure::wrap(
            broomstick_interval::dot_view(vector(left), vector(right))
                .expect("dot dimensions must agree"),
        )
    }
}
impl<Q, R> GemmProduct<Enclosure<R>> for Enclosure<Q>
where
    Q: EnclosureValue + Mul<R>,
    R: EnclosureValue<Scalar = Q::Scalar>,
    Q::Output: EnclosureValue<Scalar = Q::Scalar> + Add<Output = Q::Output>,
{
    fn gemm(
        left: MatrixView<'_, Self>,
        right: MatrixView<'_, Enclosure<R>>,
        output: MatrixViewMut<'_, Self::Output>,
    ) {
        broomstick_interval::gemm(matrix(left), matrix(right), matrix_mut(output))
            .expect("matrix product dimensions must agree")
    }
    fn apply(
        left: MatrixView<'_, Self>,
        right: VectorView<'_, Enclosure<R>>,
        output: VectorViewMut<'_, Self::Output>,
    ) {
        Self::gemm(left, right.as_matrix(), output.into_matrix())
    }
}
