//! Typed product dispatch and reusable GEMM stages.
mod fallback;
#[cfg(feature = "linalg")]
mod native;

use crate::{MatrixView, MatrixViewMut, VectorView, VectorViewMut};
use core::ops::Mul;
use thaum::{Complex, Coordinate, Zero};
#[cfg(feature = "model")]
use thaum::{QuantitySpace, TimeDerivative, differentiation::PerSecond};

/// Component products for matrix and vector views.
///
/// Built-in products use native scalar kernels when available. Evaluation
/// order and fusion can vary across kernels and targets. Certified enclosures
/// supply a separate kernel for directed arithmetic.
///
/// Give a custom product an empty implementation to use its `Mul` operation,
/// including for non-bilinear products. Its output must support addition and
/// an additive zero.
///
/// ```
/// #[derive(Clone, Copy)]
/// struct Gain(f64);
/// impl std::ops::Mul<f64> for Gain {
///     type Output = f64;
///     fn mul(self, x: f64) -> f64 { self.0 * x }
/// }
/// impl thaum_arrays::GemmProduct<f64> for Gain {}
/// ```
pub trait GemmProduct<Rhs: Copy>: Copy + Mul<Rhs>
where
    Self::Output: Copy + Zero,
{
    /// Internal kernel customization. Inputs must have compatible shapes;
    /// mismatches panic before writing. Use `QuantityMatrixViewExt::matmul_into` for
    /// checked, fallible multiplication.
    #[doc(hidden)]
    #[inline]
    fn gemm(
        left: MatrixView<'_, Self>,
        right: MatrixView<'_, Rhs>,
        output: MatrixViewMut<'_, Self::Output>,
    ) {
        assert_eq!(left.ncols(), right.nrows());
        assert_eq!(output.shape(), (left.nrows(), right.ncols()));
        fallback::multiply(left, right, output);
    }

    /// Workspace for the registered product. Custom products keep their own kernel.
    #[cfg(feature = "linalg")]
    #[doc(hidden)]
    fn gemm_scratch_req(
        _rows: usize,
        _depth: usize,
        _cols: usize,
        _exec: gemmstone_core::Executor<'_>,
    ) -> gemmstone_core::StackReq {
        gemmstone_core::StackReq::EMPTY
    }

    #[cfg(feature = "linalg")]
    #[doc(hidden)]
    fn gemm_with_scratch(
        left: MatrixView<'_, Self>,
        right: MatrixView<'_, Rhs>,
        output: MatrixViewMut<'_, Self::Output>,
        _exec: gemmstone_core::Executor<'_>,
        _stack: &mut gemmstone_core::MemStack,
    ) {
        Self::gemm(left, right, output);
    }

    /// Internal matrix-vector kernel customization. Shapes must be compatible.
    #[doc(hidden)]
    // Preserve fixed dimensions through the shared view adapter.
    #[inline(always)]
    fn apply(
        left: MatrixView<'_, Self>,
        right: VectorView<'_, Rhs>,
        mut output: VectorViewMut<'_, Self::Output>,
    ) {
        assert_eq!(left.ncols(), right.len());
        assert_eq!(left.nrows(), output.len());
        if left.ncols() != 0
            && let (Some(matrix), Some(input), Some(output)) = (
                left.as_row_major_slice(),
                right.as_slice(),
                output.as_mut_slice(),
            )
        {
            for (row, out) in matrix.chunks_exact(left.ncols()).zip(output) {
                *out = row
                    .iter()
                    .zip(input)
                    .fold(Self::Output::zero(), |sum, (&a, &b)| sum + a * b);
            }
            return;
        }
        for r in 0..left.nrows() {
            let mut sum = Self::Output::zero();
            for k in 0..left.ncols() {
                sum = sum + left[(r, k)] * right[k];
            }
            output[r] = sum;
        }
    }
}

impl<'a, Q: ?Sized, T: Copy> GemmProduct<T> for &'a Q
where
    &'a Q: Mul<T>,
    <&'a Q as Mul<T>>::Output: Copy + Zero,
{
}

impl GemmProduct<&f32> for f32 {}
impl GemmProduct<&f64> for f64 {}

impl<U, S: thaum::UnitSpec, T: Copy> GemmProduct<T> for thaum::Unit<U, S>
where
    thaum::Unit<U, S>: Copy + Mul<T>,
    <thaum::Unit<U, S> as Mul<T>>::Output: Copy + Zero,
{
}

macro_rules! unit_product {
    ($scalar:ty) => {
        impl<U, S: thaum::UnitSpec> GemmProduct<thaum::Unit<U, S>> for $scalar
        where
            thaum::Unit<U, S>: Copy,
            $scalar: Mul<thaum::Unit<U, S>>,
            <$scalar as Mul<thaum::Unit<U, S>>>::Output: Copy + Zero,
        {
        }
    };
}
unit_product!(f32);
unit_product!(f64);

impl<R, U, S: thaum::UnitSpec> GemmProduct<thaum::Unit<U, S>> for thaum::Number<R>
where
    thaum::Unit<U, S>: Copy,
    thaum::Number<R>: Copy + Mul<thaum::Unit<U, S>>,
    <thaum::Number<R> as Mul<thaum::Unit<U, S>>>::Output: Copy + Zero,
{
}

// Same-precision complex products dispatch directly to `gemmstone-kernels` when `linalg` is enabled.
#[cfg(feature = "linalg")]
trait ComplexFieldScalar: thaum::RealScalar {
    type Field: gemmstone_kernels::GemmScalar;
}
#[cfg(feature = "linalg")]
impl ComplexFieldScalar for f32 {
    type Field = Complex<f32>;
}
#[cfg(feature = "linalg")]
impl ComplexFieldScalar for f64 {
    type Field = Complex<f64>;
}

#[cfg(feature = "linalg")]
impl<Q, R> GemmProduct<Complex<R>> for Complex<Q>
where
    Q: Coordinate + Mul<R>,
    R: Coordinate<Scalar = Q::Scalar>,
    Q::Output: Coordinate<Scalar = Q::Scalar> + Zero,
    Q::Scalar: ComplexFieldScalar,
    Complex<Q>: thaum::ScalarStorage<<Q::Scalar as ComplexFieldScalar>::Field>,
    Complex<R>: thaum::ScalarStorage<<Q::Scalar as ComplexFieldScalar>::Field>,
    Complex<Q::Output>: thaum::ScalarStorage<<Q::Scalar as ComplexFieldScalar>::Field>,
{
    #[inline(always)]
    fn gemm(
        left: MatrixView<'_, Self>,
        right: MatrixView<'_, Complex<R>>,
        output: MatrixViewMut<'_, Self::Output>,
    ) {
        native::complex_multiply::<<Q::Scalar as ComplexFieldScalar>::Field, Q, R>(
            left, right, output,
        );
    }

    fn gemm_scratch_req(
        rows: usize,
        depth: usize,
        cols: usize,
        exec: gemmstone_core::Executor<'_>,
    ) -> gemmstone_core::StackReq {
        gemmstone_kernels::gemm_scratch_req::<<Q::Scalar as ComplexFieldScalar>::Field>(
            rows, depth, cols, exec,
        )
    }

    fn gemm_with_scratch(
        left: MatrixView<'_, Self>,
        right: MatrixView<'_, Complex<R>>,
        output: MatrixViewMut<'_, Self::Output>,
        exec: gemmstone_core::Executor<'_>,
        stack: &mut gemmstone_core::MemStack,
    ) {
        native::complex_multiply_with_scratch::<<Q::Scalar as ComplexFieldScalar>::Field, Q, R>(
            left, right, output, exec, stack,
        );
    }

    #[inline(always)]
    fn apply(
        left: MatrixView<'_, Self>,
        right: VectorView<'_, Complex<R>>,
        output: VectorViewMut<'_, Self::Output>,
    ) {
        native::complex_apply::<<Q::Scalar as ComplexFieldScalar>::Field, Q, R>(
            left, right, output,
        );
    }
}

#[cfg(not(feature = "linalg"))]
impl<Q, R> GemmProduct<Complex<R>> for Complex<Q>
where
    Q: Coordinate + Mul<R>,
    R: Coordinate<Scalar = Q::Scalar>,
    Q::Output: Coordinate<Scalar = Q::Scalar> + Zero,
{
}

// Mixed real-complex products use the safe portable fallback.
impl<Q, K: thaum::LinearKind, R: Copy> GemmProduct<thaum::Quantity<K, R>> for Complex<Q>
where
    Q: Copy + Mul<thaum::Quantity<K, R>>,
    Q::Output: Copy + Zero,
{
}

impl<Q, R: Copy> GemmProduct<thaum::Number<R>> for Complex<Q>
where
    Q: Copy + Mul<thaum::Number<R>>,
    Q::Output: Copy + Zero,
{
}

impl<Q> GemmProduct<f32> for Complex<Q>
where
    Q: Copy + Mul<f32>,
    Q::Output: Copy + Zero,
{
}

impl<Q> GemmProduct<f64> for Complex<Q>
where
    Q: Copy + Mul<f64>,
    Q::Output: Copy + Zero,
{
}

impl<K: thaum::LinearKind, R: Copy, Q: Copy> GemmProduct<Complex<Q>> for thaum::Quantity<K, R>
where
    Self: Mul<Q>,
    <Self as Mul<Q>>::Output: Copy + Zero,
{
}

impl<Q: Copy> GemmProduct<Complex<Q>> for f32
where
    f32: Mul<Q>,
    <f32 as Mul<Q>>::Output: Copy + Zero,
{
}

impl<Q: Copy> GemmProduct<Complex<Q>> for f64
where
    f64: Mul<Q>,
    <f64 as Mul<Q>>::Output: Copy + Zero,
{
}

// Register only Mul implementations that multiply canonical SI scalars in the
// output precision. Private layout witnesses permit logical scalar loads/stores;
// output kind and precision still come from Mul.
macro_rules! native_product {
    ($left:ty, $right:ty) => {
        impl GemmProduct<$right> for $left {
            #[cfg(feature = "linalg")]
            #[inline(always)]
            fn gemm(
                left: MatrixView<'_, Self>,
                right: MatrixView<'_, $right>,
                output: MatrixViewMut<'_, Self::Output>,
            ) {
                native::multiply(left, right, output);
            }

            #[cfg(feature = "linalg")]
            fn gemm_scratch_req(
                rows: usize,
                depth: usize,
                cols: usize,
                exec: gemmstone_core::Executor<'_>,
            ) -> gemmstone_core::StackReq {
                gemmstone_kernels::gemm_mixed_scratch_req::<<Self::Output as Coordinate>::Scalar>(
                    rows, depth, cols, exec,
                )
            }

            #[cfg(feature = "linalg")]
            fn gemm_with_scratch(
                left: MatrixView<'_, Self>,
                right: MatrixView<'_, $right>,
                output: MatrixViewMut<'_, Self::Output>,
                exec: gemmstone_core::Executor<'_>,
                stack: &mut gemmstone_core::MemStack,
            ) {
                native::multiply_with_scratch(
                    left,
                    right,
                    output,
                    gemmstone_kernels::Accum::Replace,
                    <<Self::Output as Coordinate>::Scalar as gemmstone_core::One>::ONE,
                    exec,
                    stack,
                );
            }

            #[cfg(feature = "linalg")]
            #[inline(always)]
            fn apply(
                left: MatrixView<'_, Self>,
                right: VectorView<'_, $right>,
                output: VectorViewMut<'_, Self::Output>,
            ) {
                native::apply(left, right, output);
            }
        }
    };
}

// Cross-precision scalar products (e.g. `Number<f32> * f64`) use `gemm_mixed` for GEMM
// and retain the scalar slice loop for GEMV.
macro_rules! native_mixed_product {
    ($left:ty, $right:ty) => {
        impl GemmProduct<$right> for $left {
            #[cfg(feature = "linalg")]
            #[inline(always)]
            fn gemm(
                left: MatrixView<'_, Self>,
                right: MatrixView<'_, $right>,
                output: MatrixViewMut<'_, Self::Output>,
            ) {
                native::multiply(left, right, output);
            }

            #[cfg(feature = "linalg")]
            fn gemm_scratch_req(
                rows: usize,
                depth: usize,
                cols: usize,
                exec: gemmstone_core::Executor<'_>,
            ) -> gemmstone_core::StackReq {
                gemmstone_kernels::gemm_mixed_scratch_req::<<Self::Output as Coordinate>::Scalar>(
                    rows, depth, cols, exec,
                )
            }

            #[cfg(feature = "linalg")]
            fn gemm_with_scratch(
                left: MatrixView<'_, Self>,
                right: MatrixView<'_, $right>,
                output: MatrixViewMut<'_, Self::Output>,
                exec: gemmstone_core::Executor<'_>,
                stack: &mut gemmstone_core::MemStack,
            ) {
                native::multiply_with_scratch(
                    left,
                    right,
                    output,
                    gemmstone_kernels::Accum::Replace,
                    <<Self::Output as Coordinate>::Scalar as gemmstone_core::One>::ONE,
                    exec,
                    stack,
                );
            }
        }
    };
}

macro_rules! scalar_products {
    ($kind:ty, $scalar:ty) => {
        native_product!($kind, $scalar);
        native_product!($scalar, $kind);
        native_product!($kind, thaum::Number<$scalar>);
        native_product!(thaum::Number<$scalar>, $kind);
    };
}

macro_rules! register_products {
    ($scalar:ident) => {
        native_product!($scalar, $scalar);
        native_product!(thaum::Number<$scalar>, thaum::Number<$scalar>);
        native_mixed_product!(thaum::Number<$scalar>, f64);
        native_mixed_product!(f64, thaum::Number<$scalar>);
        native_product!(thaum::$scalar::Temperature, thaum::$scalar::Temperature);
        thaum::__thaum_linear_kinds!($scalar, scalar_products);
        thaum::__thaum_products!($scalar, native_product);

        #[cfg(feature = "model")]
        impl<S: QuantitySpace<Scalar = $scalar> + Coordinate<Scalar = $scalar> + thaum::Zero>
            GemmProduct<$scalar> for PerSecond<S>
        {
        }
        #[cfg(feature = "model")]
        impl<S: QuantitySpace<Scalar = $scalar> + Coordinate<Scalar = $scalar> + thaum::Zero>
            GemmProduct<PerSecond<S>> for $scalar
        {
        }
        #[cfg(feature = "model")]
        impl<S> GemmProduct<thaum::$scalar::Time> for PerSecond<S> where
            S: QuantitySpace<Scalar = $scalar>
                + Coordinate<Scalar = $scalar>
                + thaum::Zero
                + TimeDerivative<Time = thaum::$scalar::Time>
        {
        }
        #[cfg(feature = "model")]
        impl<S> GemmProduct<PerSecond<S>> for thaum::$scalar::Time where
            S: QuantitySpace<Scalar = $scalar>
                + Coordinate<Scalar = $scalar>
                + thaum::Zero
                + TimeDerivative<Time = Self>
        {
        }
    };
}
register_products!(f32);
register_products!(f64);
