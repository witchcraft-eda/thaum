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
use core::ops::{Add, Div, Mul, Sub};
use thaum::Zero;
use thaum::{DotProduct, ShapeError};
use thaum_arrays::{GemmProduct, MatrixView, MatrixViewMut, VectorView, VectorViewMut};

/// A failed checked bulk operation. Shape and domain failures leave output intact.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum BatchError {
    /// Input or output slice lengths did not match.
    #[error("{0}")]
    Shape(#[from] ShapeError),
    /// An elementwise domain or arithmetic check failed at a specific index.
    #[error("enclosure at index {index}: {source}")]
    Element {
        /// Logical index of the first failing element.
        index: usize,
        /// Underlying enclosure failure at `index`.
        #[source]
        source: EnclosureError,
    },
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

#[allow(unsafe_code)]
#[deny(unsafe_op_in_unsafe_fn)]
mod storage {
    use super::*;

    #[inline(always)]
    const fn assert_enclosure_layout<Q: EnclosureValue>() {
        assert!(
            core::mem::size_of::<Enclosure<Q>>() == core::mem::size_of::<Interval<Q::Scalar>>()
                && core::mem::align_of::<Enclosure<Q>>()
                    == core::mem::align_of::<Interval<Q::Scalar>>()
        );
    }

    pub(super) fn slice<Q: EnclosureValue>(s: &[Enclosure<Q>]) -> &[Interval<Q::Scalar>] {
        const { assert_enclosure_layout::<Q>() };

        // SAFETY: `Enclosure<Q>` is `#[repr(transparent)]` over `Interval<Q::Scalar>` with
        // identical size, alignment, and validity; lifetime and length are preserved.
        unsafe { core::slice::from_raw_parts(s.as_ptr().cast(), s.len()) }
    }

    pub(super) fn slice_mut<Q: EnclosureValue>(
        s: &mut [Enclosure<Q>],
    ) -> &mut [Interval<Q::Scalar>] {
        const { assert_enclosure_layout::<Q>() };

        // SAFETY: `Enclosure<Q>` is `#[repr(transparent)]` over `Interval<Q::Scalar>` with
        // identical size, alignment, and bidirectional validity; exclusive borrow is preserved.
        unsafe { core::slice::from_raw_parts_mut(s.as_mut_ptr().cast(), s.len()) }
    }

    pub(super) fn vector<Q: EnclosureValue>(
        v: VectorView<'_, Enclosure<Q>>,
    ) -> VectorView<'_, Interval<Q::Scalar>> {
        const { assert_enclosure_layout::<Q>() };

        // SAFETY: `Enclosure<Q>` has identical layout to `Interval<Q::Scalar>`, preserving strides.
        unsafe { v.cast() }
    }

    pub(super) fn matrix<Q: EnclosureValue>(
        v: MatrixView<'_, Enclosure<Q>>,
    ) -> MatrixView<'_, Interval<Q::Scalar>> {
        const { assert_enclosure_layout::<Q>() };

        // SAFETY: `Enclosure<Q>` has identical layout to `Interval<Q::Scalar>`, preserving strides.
        unsafe { v.cast() }
    }

    pub(super) fn matrix_mut<Q: EnclosureValue>(
        v: MatrixViewMut<'_, Enclosure<Q>>,
    ) -> MatrixViewMut<'_, Interval<Q::Scalar>> {
        const { assert_enclosure_layout::<Q>() };

        // SAFETY: `Enclosure<Q>` has identical bidirectional layout to `Interval<Q::Scalar>`.
        unsafe { v.cast() }
    }
}
use storage::{matrix, matrix_mut, slice, slice_mut, vector};
macro_rules! elementwise {
    ($name:ident,$trait:ident,$doc:literal) => {
        #[doc=$doc]
        /// No allocations. Length errors leave the output unchanged. Each call
        /// uses one hardware rounding scope where supported, otherwise integers.
        ///
        /// # Errors
        ///
        /// Returns [`ShapeError::LengthMismatch`] if `left`, `right`, and `output` do not have
        /// identical lengths.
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
///
/// # Errors
///
/// Returns [`BatchError::Shape`] if `left`, `right`, and `output` do not have identical
/// lengths, or [`BatchError::Element`] for the first nonempty pair whose division fails
/// (such as [`EnclosureError::DivisionByZero`] or [`EnclosureError::Indeterminate`]).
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
        marker: core::marker::PhantomData,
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
///
/// # Errors
///
/// Returns [`ShapeError::LengthMismatch`] if `left` and `right` have different lengths.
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

#[cfg(test)]
mod storage_miri_tests {
    use super::storage;
    use super::*;
    use thaum::f32 as q32;
    use thaum::f64 as q64;

    #[test]
    fn slice_casts_preserve_layout_and_empty_slices() {
        let mut values = [
            Enclosure::point(1.5 * q64::meter).unwrap(),
            Enclosure::from_bounds(-2.0 * q64::meter, 3.0 * q64::meter).unwrap(),
            Enclosure::empty(),
        ];
        let ptr = values.as_ptr() as usize;

        let ro = storage::slice(&values);
        assert_eq!(ro.as_ptr() as usize, ptr);
        assert_eq!(ro.len(), 3);
        assert_eq!(ro[0].bounds(), Some((1.5, 1.5)));
        assert_eq!(ro[1].bounds(), Some((-2.0, 3.0)));
        assert_eq!(ro[2].bounds(), None);

        let rw = storage::slice_mut(&mut values);
        rw[2] = Interval::point(4.0).unwrap();

        assert_eq!(
            values[2].bounds(),
            Some((4.0 * q64::meter, 4.0 * q64::meter))
        );

        let empty: [Enclosure<q32::Length>; 0] = [];
        assert!(storage::slice(&empty).is_empty());

        let mut empty_mut: [Enclosure<q32::Temperature>; 0] = [];
        assert!(storage::slice_mut(&mut empty_mut).is_empty());
    }

    #[test]
    fn view_casts_preserve_strides_and_f32_layout() {
        let mut mat_vals = [
            Enclosure::point(1.0 * q32::volt).unwrap(),
            Enclosure::point(2.0 * q32::volt).unwrap(),
            Enclosure::point(3.0 * q32::volt).unwrap(),
            Enclosure::point(4.0 * q32::volt).unwrap(),
            Enclosure::point(5.0 * q32::volt).unwrap(),
            Enclosure::point(6.0 * q32::volt).unwrap(),
        ];

        let mut view_mut = MatrixViewMut::from_row_major(&mut mat_vals, 2, 3).unwrap();
        storage::matrix_mut(view_mut.transpose_mut())[(2, 0)] = Interval::point(9.0_f32).unwrap();

        let view_ro = MatrixView::from_row_major(&mat_vals, 2, 3).unwrap();
        assert_eq!(
            storage::matrix(view_ro)[(0, 2)].bounds(),
            Some((9.0_f32, 9.0_f32))
        );

        let vec_ro = VectorView::from_slice(&mat_vals);
        assert_eq!(
            storage::vector(vec_ro)[2].bounds(),
            Some((9.0_f32, 9.0_f32))
        );
        assert_eq!(
            storage::vector(vec_ro)[5].bounds(),
            Some((6.0_f32, 6.0_f32))
        );
    }
}
