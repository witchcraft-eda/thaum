//! Quantity-specific extension traits over shared `gemmstone-core` types.
//!
//! All pointer operations and aliasing invariants live in `gemmstone-core`; this
//! module is strictly `#![forbid(unsafe_code)]`.
//!
//! Exclusive view aliasing and split guarantees remain enforced at compile time:
//! ```compile_fail
//! use thaum_arrays::f64::*;
//! let mut a = DynamicMatrix::from_rows(vec![vec![1.0; 2]; 2]).unwrap();
//! let mut view = a.view_mut();
//! let mut left = view.slice_mut(0..2, 0..1).unwrap();
//! let mut right = view.slice_mut(0..2, 0..1).unwrap();
//! left[(0, 0)] = 2.0;
//! right[(0, 0)] = 3.0;
//! ```
//!
//! Disjoint column splits consume the parent without copying or allocating:
//! ```
//! use thaum_arrays::f64::*;
//! let mut a = DynamicMatrix::from_rows(vec![vec![1.0, 2.0], vec![3.0, 4.0]])?;
//! let (mut left, mut right) = a.view_mut().split_at_columns(1)?;
//! left[(1, 0)] = 10.0;
//! right[(1, 0)] = 20.0;
//! assert_eq!(a.view().row(1)?.iter().copied().collect::<Vec<_>>(), [10.0, 20.0]);
//! # Ok::<(), thaum_arrays::ShapeError>(())
//! ```
//!
//! Mutable iterators retain the parent borrow:
//! ```compile_fail
//! use thaum_arrays::f64::*;
//! let mut values = DynamicVector::from_vec(vec![1.0, 2.0]);
//! let first = values.view_mut().into_iter().next().unwrap();
//! values[0] = 3.0;
//! *first = 4.0;
//! ```
//!
//! Dot products preserve quantity kinds:
//! ```compile_fail
//! use thaum_arrays::f64::*;
//! let length = DynamicVector::from_vec(vec![1.0 * meter]);
//! let time = DynamicVector::from_vec(vec![1.0 * second]);
//! let invalid = length.view().dot(time.view());
//! ```
//!
//! Copy checks quantity kinds at compile time:
//! ```compile_fail
//! use thaum_arrays::f64::*;
//! let source = DynamicMatrix::try_from_fn(2, 2, |_, _| 1.0 * second).unwrap();
//! let mut target = DynamicMatrix::<Length>::try_zeros(2, 2).unwrap();
//! target.view_mut().copy_from(source.view()).unwrap();
//! ```
#![forbid(unsafe_code)]

use super::{
    DynamicMatrix, DynamicVector, GemmProduct, MatrixView, MatrixViewMut, ShapeError, VectorView,
    VectorViewMut, shape,
};
use alloc::vec::Vec;
use core::ops::{Div, Mul};
use thaum::Zero;
use thaum::{
    Complex, Coordinate, DotProduct, FloatClassification, Matrix, NormalizeError, RawSampleSlice,
    RealScalar, SumAlgorithm, Unit, Vector,
};
#[cfg(feature = "model")]
use thaum::{QuantityFamily, family::FamilyConstant};

fn check_lengths(expected: usize, actual: usize) -> Result<(), ShapeError> {
    if expected == actual {
        Ok(())
    } else {
        Err(ShapeError::LengthMismatch { expected, actual })
    }
}

/// Quantity-aware operations on [`MatrixView`] and [`MatrixViewMut`].
///
/// Re-exported in `thaum_arrays::f32::*`, `thaum_arrays::f64::*`, and `thaum_arrays::prelude::*`.
pub trait QuantityMatrixViewExt<Q>: Sized {
    /// Copy the components into the selected quantity family, preserving the shape.
    #[cfg(feature = "model")]
    fn lift<F: QuantityFamily>(&self) -> DynamicMatrix<<Q as FamilyConstant<F>>::Output>
    where
        Q: Copy + FamilyConstant<F>;

    /// Materialize logical entries in column-major order into a [`DynamicMatrix`].
    fn to_owned(self) -> DynamicMatrix<Q>
    where
        Q: Clone;

    /// Copy into a fixed-size [`Matrix`] if the runtime shape matches `(R, C)`.
    ///
    /// # Errors
    ///
    /// Returns a [`ShapeError`] if `self.shape() != (R, C)`.
    fn try_to_fixed<const R: usize, const C: usize>(&self) -> Result<Matrix<Q, R, C>, ShapeError>
    where
        Q: Copy;

    /// Extract every component into a dimensionless [`DynamicMatrix`] in `unit`.
    fn in_unit<S: thaum::UnitSpec>(
        &self,
        unit: Unit<Q, S>,
    ) -> DynamicMatrix<<Q as Coordinate>::Scalar>
    where
        Q: Coordinate + Div<Unit<Q, S>>,
        <Q as Div<Unit<Q, S>>>::Output: Into<<Q as Coordinate>::Scalar>;

    /// Matrix-vector product into existing storage with shape validation before writes.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::LengthMismatch`] if `rhs.len() != self.ncols()` or
    /// `output.len() != self.nrows()`.
    fn apply_into<T: Copy>(
        &self,
        rhs: VectorView<'_, T>,
        output: VectorViewMut<'_, <Q as Mul<T>>::Output>,
    ) -> Result<(), ShapeError>
    where
        Q: Copy + GemmProduct<T>,
        <Q as Mul<T>>::Output: Copy + Zero;

    /// Matrix-matrix product into existing storage with shape validation before writes.
    ///
    /// # Errors
    ///
    /// Returns a [`ShapeError`] if `self.ncols() != rhs.nrows()` or
    /// `output.shape() != (self.nrows(), rhs.ncols())`.
    fn matmul_into<T: Copy>(
        &self,
        rhs: MatrixView<'_, T>,
        output: MatrixViewMut<'_, <Q as Mul<T>>::Output>,
    ) -> Result<(), ShapeError>
    where
        Q: Copy + GemmProduct<T>,
        <Q as Mul<T>>::Output: Copy + Zero;

    /// Workspace for a typed product with the given executor.
    ///
    /// # Errors
    ///
    /// Returns a [`ShapeError`] if `self.ncols() != rhs.nrows()`.
    #[cfg(feature = "linalg")]
    fn matmul_scratch_req<T: Copy>(
        &self,
        rhs: MatrixView<'_, T>,
        exec: gemmstone_core::Executor<'_>,
    ) -> Result<gemmstone_core::StackReq, ShapeError>
    where
        Q: Copy + GemmProduct<T>,
        <Q as Mul<T>>::Output: Copy + Zero;

    /// Compute into existing storage using caller workspace. Use
    /// [`Self::matmul_scratch_req`] for the full kernel workspace.
    /// Custom products retain their own arithmetic and dispatch.
    ///
    /// # Errors
    ///
    /// Returns a [`ShapeError`] if `self.ncols() != rhs.nrows()` or
    /// `output.shape() != (self.nrows(), rhs.ncols())`.
    #[cfg(feature = "linalg")]
    fn matmul_into_with_scratch<T: Copy>(
        &self,
        rhs: MatrixView<'_, T>,
        output: MatrixViewMut<'_, <Q as Mul<T>>::Output>,
        exec: gemmstone_core::Executor<'_>,
        stack: &mut gemmstone_core::MemStack,
    ) -> Result<(), ShapeError>
    where
        Q: Copy + GemmProduct<T>,
        <Q as Mul<T>>::Output: Copy + Zero;

    /// Allocate output once and compute `self * rhs`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::LengthMismatch`] if `rhs.len() != self.ncols()`.
    fn apply<T: Copy>(
        &self,
        rhs: VectorView<'_, T>,
    ) -> Result<DynamicVector<<Q as Mul<T>>::Output>, ShapeError>
    where
        Q: Copy + GemmProduct<T>,
        <Q as Mul<T>>::Output: Copy + Zero;

    /// Allocate output once and compute `self * rhs`.
    ///
    /// # Errors
    ///
    /// Returns a [`ShapeError`] if `self.ncols() != rhs.nrows()` or output allocation fails.
    fn matmul<T: Copy>(
        &self,
        rhs: MatrixView<'_, T>,
    ) -> Result<DynamicMatrix<<Q as Mul<T>>::Output>, ShapeError>
    where
        Q: Copy + GemmProduct<T>,
        <Q as Mul<T>>::Output: Copy + Zero;

    /// Euclidean magnitude of all entries (the Frobenius norm), in logical order.
    fn frobenius_norm(&self) -> Q
    where
        Q: Coordinate;

    /// Whether every logical component is finite. Empty shapes return `true`.
    fn is_finite(&self) -> bool
    where
        Q: FloatClassification;
}

impl<Q> QuantityMatrixViewExt<Q> for MatrixView<'_, Q> {
    #[cfg(feature = "model")]
    fn lift<F: QuantityFamily>(&self) -> DynamicMatrix<<Q as FamilyConstant<F>>::Output>
    where
        Q: Copy + FamilyConstant<F>,
    {
        DynamicMatrix::try_from_fn(self.nrows(), self.ncols(), |r, c| F::constant(self[(r, c)]))
            .expect("validated shape")
    }

    fn to_owned(self) -> DynamicMatrix<Q>
    where
        Q: Clone,
    {
        if let Some(data) = self.as_col_major_slice() {
            return DynamicMatrix::from_col_major_vec(self.nrows(), self.ncols(), data.to_vec())
                .expect("validated shape");
        }
        DynamicMatrix::try_from_fn(self.nrows(), self.ncols(), |r, c| self[(r, c)].clone())
            .expect("validated shape")
    }

    fn try_to_fixed<const R: usize, const C: usize>(&self) -> Result<Matrix<Q, R, C>, ShapeError>
    where
        Q: Copy,
    {
        shape((R, C), self.shape())?;
        Ok(Matrix::from_array(core::array::from_fn(|r| {
            core::array::from_fn(|c| self[(r, c)])
        })))
    }

    fn in_unit<S: thaum::UnitSpec>(
        &self,
        unit: Unit<Q, S>,
    ) -> DynamicMatrix<<Q as Coordinate>::Scalar>
    where
        Q: Coordinate + Div<Unit<Q, S>>,
        <Q as Div<Unit<Q, S>>>::Output: Into<<Q as Coordinate>::Scalar>,
    {
        DynamicMatrix::try_from_fn(self.nrows(), self.ncols(), |r, c| {
            (self[(r, c)] / unit).into()
        })
        .expect("validated shape")
    }

    fn apply_into<T: Copy>(
        &self,
        rhs: VectorView<'_, T>,
        output: VectorViewMut<'_, <Q as Mul<T>>::Output>,
    ) -> Result<(), ShapeError>
    where
        Q: Copy + GemmProduct<T>,
        <Q as Mul<T>>::Output: Copy + Zero,
    {
        if rhs.len() != self.ncols() {
            return Err(ShapeError::LengthMismatch {
                expected: self.ncols(),
                actual: rhs.len(),
            });
        }
        if output.len() != self.nrows() {
            return Err(ShapeError::LengthMismatch {
                expected: self.nrows(),
                actual: output.len(),
            });
        }
        Q::apply(*self, rhs, output);
        Ok(())
    }

    fn matmul_into<T: Copy>(
        &self,
        rhs: MatrixView<'_, T>,
        output: MatrixViewMut<'_, <Q as Mul<T>>::Output>,
    ) -> Result<(), ShapeError>
    where
        Q: Copy + GemmProduct<T>,
        <Q as Mul<T>>::Output: Copy + Zero,
    {
        shape((self.ncols(), rhs.ncols()), rhs.shape())?;
        shape((self.nrows(), rhs.ncols()), output.shape())?;
        if output.is_empty() {
            return Ok(());
        }
        Q::gemm(*self, rhs, output);
        Ok(())
    }

    #[cfg(feature = "linalg")]
    fn matmul_scratch_req<T: Copy>(
        &self,
        rhs: MatrixView<'_, T>,
        exec: gemmstone_core::Executor<'_>,
    ) -> Result<gemmstone_core::StackReq, ShapeError>
    where
        Q: Copy + GemmProduct<T>,
        <Q as Mul<T>>::Output: Copy + Zero,
    {
        shape((self.ncols(), rhs.ncols()), rhs.shape())?;
        Ok(Q::gemm_scratch_req(
            self.nrows(),
            self.ncols(),
            rhs.ncols(),
            exec,
        ))
    }

    #[cfg(feature = "linalg")]
    fn matmul_into_with_scratch<T: Copy>(
        &self,
        rhs: MatrixView<'_, T>,
        output: MatrixViewMut<'_, <Q as Mul<T>>::Output>,
        exec: gemmstone_core::Executor<'_>,
        stack: &mut gemmstone_core::MemStack,
    ) -> Result<(), ShapeError>
    where
        Q: Copy + GemmProduct<T>,
        <Q as Mul<T>>::Output: Copy + Zero,
    {
        shape((self.ncols(), rhs.ncols()), rhs.shape())?;
        shape((self.nrows(), rhs.ncols()), output.shape())?;
        if !output.is_empty() {
            Q::gemm_with_scratch(*self, rhs, output, exec, stack);
        }
        Ok(())
    }

    fn apply<T: Copy>(
        &self,
        rhs: VectorView<'_, T>,
    ) -> Result<DynamicVector<<Q as Mul<T>>::Output>, ShapeError>
    where
        Q: Copy + GemmProduct<T>,
        <Q as Mul<T>>::Output: Copy + Zero,
    {
        if rhs.len() != self.ncols() {
            return Err(ShapeError::LengthMismatch {
                expected: self.ncols(),
                actual: rhs.len(),
            });
        }
        let mut output = DynamicVector::from_fn(self.nrows(), |_| <Q as Mul<T>>::Output::zero());
        self.apply_into(rhs, output.view_mut())?;
        Ok(output)
    }

    fn matmul<T: Copy>(
        &self,
        rhs: MatrixView<'_, T>,
    ) -> Result<DynamicMatrix<<Q as Mul<T>>::Output>, ShapeError>
    where
        Q: Copy + GemmProduct<T>,
        <Q as Mul<T>>::Output: Copy + Zero,
    {
        shape((self.ncols(), rhs.ncols()), rhs.shape())?;
        let mut output = DynamicMatrix::try_from_fn(self.nrows(), rhs.ncols(), |_, _| {
            <Q as Mul<T>>::Output::zero()
        })?;
        self.matmul_into(rhs, output.view_mut())?;
        Ok(output)
    }

    fn frobenius_norm(&self) -> Q
    where
        Q: Coordinate,
    {
        if let Some(slice) = self.as_col_major_slice()
            && let Some(raw) = Q::raw_coordinate_slice(slice)
        {
            return match raw {
                RawSampleSlice::F64(s) => {
                    Q::from_si(<Q as Coordinate>::Scalar::from_f64(thaum_simd::norm_l2(s)))
                }
                RawSampleSlice::F32(s) => Q::from_si(<Q as Coordinate>::Scalar::from_f64(
                    f64::from(thaum_simd::norm2(s)),
                )),
            };
        }

        Q::from_si(broomstick_sum::norm2(
            || self.iter().map(|q| q.into_si()),
            broomstick_sum::Accuracy::Compensated,
        ))
    }

    fn is_finite(&self) -> bool
    where
        Q: FloatClassification,
    {
        self.iter().all(FloatClassification::is_finite)
    }
}

impl<Q> QuantityMatrixViewExt<Q> for MatrixViewMut<'_, Q> {
    #[cfg(feature = "model")]
    fn lift<F: QuantityFamily>(&self) -> DynamicMatrix<<Q as FamilyConstant<F>>::Output>
    where
        Q: Copy + FamilyConstant<F>,
    {
        self.as_view().lift::<F>()
    }

    fn to_owned(self) -> DynamicMatrix<Q>
    where
        Q: Clone,
    {
        self.as_view().to_owned()
    }

    fn try_to_fixed<const R: usize, const C: usize>(&self) -> Result<Matrix<Q, R, C>, ShapeError>
    where
        Q: Copy,
    {
        self.as_view().try_to_fixed()
    }

    fn in_unit<S: thaum::UnitSpec>(
        &self,
        unit: Unit<Q, S>,
    ) -> DynamicMatrix<<Q as Coordinate>::Scalar>
    where
        Q: Coordinate + Div<Unit<Q, S>>,
        <Q as Div<Unit<Q, S>>>::Output: Into<<Q as Coordinate>::Scalar>,
    {
        self.as_view().in_unit(unit)
    }

    fn apply_into<T: Copy>(
        &self,
        rhs: VectorView<'_, T>,
        output: VectorViewMut<'_, <Q as Mul<T>>::Output>,
    ) -> Result<(), ShapeError>
    where
        Q: Copy + GemmProduct<T>,
        <Q as Mul<T>>::Output: Copy + Zero,
    {
        self.as_view().apply_into(rhs, output)
    }

    fn matmul_into<T: Copy>(
        &self,
        rhs: MatrixView<'_, T>,
        output: MatrixViewMut<'_, <Q as Mul<T>>::Output>,
    ) -> Result<(), ShapeError>
    where
        Q: Copy + GemmProduct<T>,
        <Q as Mul<T>>::Output: Copy + Zero,
    {
        self.as_view().matmul_into(rhs, output)
    }

    #[cfg(feature = "linalg")]
    fn matmul_scratch_req<T: Copy>(
        &self,
        rhs: MatrixView<'_, T>,
        exec: gemmstone_core::Executor<'_>,
    ) -> Result<gemmstone_core::StackReq, ShapeError>
    where
        Q: Copy + GemmProduct<T>,
        <Q as Mul<T>>::Output: Copy + Zero,
    {
        self.as_view().matmul_scratch_req(rhs, exec)
    }

    #[cfg(feature = "linalg")]
    fn matmul_into_with_scratch<T: Copy>(
        &self,
        rhs: MatrixView<'_, T>,
        output: MatrixViewMut<'_, <Q as Mul<T>>::Output>,
        exec: gemmstone_core::Executor<'_>,
        stack: &mut gemmstone_core::MemStack,
    ) -> Result<(), ShapeError>
    where
        Q: Copy + GemmProduct<T>,
        <Q as Mul<T>>::Output: Copy + Zero,
    {
        self.as_view()
            .matmul_into_with_scratch(rhs, output, exec, stack)
    }

    fn apply<T: Copy>(
        &self,
        rhs: VectorView<'_, T>,
    ) -> Result<DynamicVector<<Q as Mul<T>>::Output>, ShapeError>
    where
        Q: Copy + GemmProduct<T>,
        <Q as Mul<T>>::Output: Copy + Zero,
    {
        self.as_view().apply(rhs)
    }

    fn matmul<T: Copy>(
        &self,
        rhs: MatrixView<'_, T>,
    ) -> Result<DynamicMatrix<<Q as Mul<T>>::Output>, ShapeError>
    where
        Q: Copy + GemmProduct<T>,
        <Q as Mul<T>>::Output: Copy + Zero,
    {
        self.as_view().matmul(rhs)
    }

    fn frobenius_norm(&self) -> Q
    where
        Q: Coordinate,
    {
        self.as_view().frobenius_norm()
    }

    fn is_finite(&self) -> bool
    where
        Q: FloatClassification,
    {
        self.as_view().is_finite()
    }
}

/// Quantity-aware operations on [`VectorView`] and [`VectorViewMut`].
///
/// Re-exported in `thaum_arrays::f32::*`, `thaum_arrays::f64::*`, and `thaum_arrays::prelude::*`.
pub trait QuantityVectorViewExt<Q>: Sized {
    /// Copy the components into the selected quantity family, preserving the shape.
    #[cfg(feature = "model")]
    fn lift<F: QuantityFamily>(&self) -> DynamicVector<<Q as FamilyConstant<F>>::Output>
    where
        Q: Copy + FamilyConstant<F>;

    /// Materialize logical entries into a [`DynamicVector`].
    fn to_owned(self) -> DynamicVector<Q>
    where
        Q: Clone;

    /// Copy into a fixed-size [`Vector`] if the runtime length matches `N`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::LengthMismatch`] if `self.len() != N`.
    fn try_to_fixed<const N: usize>(&self) -> Result<Vector<Q, N>, ShapeError>
    where
        Q: Copy;

    /// Extract every component into a dimensionless [`DynamicVector`] in `unit`.
    fn in_unit<S: thaum::UnitSpec>(
        &self,
        unit: Unit<Q, S>,
    ) -> DynamicVector<<Q as Coordinate>::Scalar>
    where
        Q: Coordinate + Div<Unit<Q, S>>,
        <Q as Div<Unit<Q, S>>>::Output: Into<<Q as Coordinate>::Scalar>;

    /// Ordinary left-to-right dot product using the registered [`DotProduct`] kind.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::LengthMismatch`] if `self.len() != rhs.len()`.
    fn dot<R: Copy>(
        &self,
        rhs: VectorView<'_, R>,
    ) -> Result<<Q as DotProduct<R>>::Output, ShapeError>
    where
        Q: Copy + DotProduct<R>;

    /// Euclidean magnitude using repeated `hypot`, matching fixed vectors.
    fn norm(&self) -> Q
    where
        Q: Coordinate;

    /// Allocate a dimensionless unit vector without intermediate norm overflow.
    ///
    /// # Errors
    ///
    /// Returns a [`NormalizeError`] if the vector has zero norm or non-finite components.
    fn try_normalized(&self) -> Result<DynamicVector<<Q as Coordinate>::Scalar>, NormalizeError>
    where
        Q: Coordinate;

    /// Compensated dot product of products rounded in the input precision.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::LengthMismatch`] if `self.len() != rhs.len()`.
    fn dot_with<A: SumAlgorithm, R: Copy>(
        &self,
        rhs: VectorView<'_, R>,
    ) -> Result<<Q as DotProduct<R>>::Output, ShapeError>
    where
        Q: Coordinate + DotProduct<R>,
        <Q as DotProduct<R>>::Output: Coordinate<Scalar = <Q as Coordinate>::Scalar>,
        <Q as Coordinate>::Scalar: RealScalar;

    /// Compensated `f64` working products with product-error recovery.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::LengthMismatch`] if `self.len() != rhs.len()`.
    fn dot_accurate<R: Coordinate<Scalar = <Q as Coordinate>::Scalar>>(
        &self,
        rhs: VectorView<'_, R>,
    ) -> Result<<Q as DotProduct<R>>::Output, ShapeError>
    where
        Q: Coordinate + DotProduct<R>,
        <Q as DotProduct<R>>::Output: Coordinate<Scalar = <Q as Coordinate>::Scalar>,
        <Q as Coordinate>::Scalar: RealScalar;

    /// SIMD-accelerated compensated dot product via `thaum-simd` for contiguous views,
    /// falling back to compensated accumulation for strided views.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::LengthMismatch`] if `self.len() != rhs.len()`.
    fn dot_simd<R>(
        &self,
        rhs: VectorView<'_, R>,
    ) -> Result<<Q as DotProduct<R>>::Output, ShapeError>
    where
        Q: Coordinate + DotProduct<R> + thaum_simd::SimdElement<Scalar = <Q as Coordinate>::Scalar>,
        R: Coordinate<Scalar = <Q as Coordinate>::Scalar>
            + thaum_simd::SimdElement<Scalar = <Q as Coordinate>::Scalar>,
        <Q as DotProduct<R>>::Output: Coordinate<Scalar = <Q as Coordinate>::Scalar>,
        <Q as Coordinate>::Scalar: RealScalar + thaum_simd::SimdScalar;

    /// Whether every logical component is finite. Empty shapes return `true`.
    fn is_finite(&self) -> bool
    where
        Q: FloatClassification;
}

impl<Q> QuantityVectorViewExt<Q> for VectorView<'_, Q> {
    #[cfg(feature = "model")]
    fn lift<F: QuantityFamily>(&self) -> DynamicVector<<Q as FamilyConstant<F>>::Output>
    where
        Q: Copy + FamilyConstant<F>,
    {
        self.iter().copied().map(F::constant).collect()
    }

    fn to_owned(self) -> DynamicVector<Q>
    where
        Q: Clone,
    {
        DynamicVector::from((0..self.len()).map(|i| self[i].clone()).collect::<Vec<_>>())
    }

    fn try_to_fixed<const N: usize>(&self) -> Result<Vector<Q, N>, ShapeError>
    where
        Q: Copy,
    {
        if N != self.len() {
            return Err(ShapeError::LengthMismatch {
                expected: N,
                actual: self.len(),
            });
        }
        Ok(Vector::from_array(core::array::from_fn(|i| self[i])))
    }

    fn in_unit<S: thaum::UnitSpec>(
        &self,
        unit: Unit<Q, S>,
    ) -> DynamicVector<<Q as Coordinate>::Scalar>
    where
        Q: Coordinate + Div<Unit<Q, S>>,
        <Q as Div<Unit<Q, S>>>::Output: Into<<Q as Coordinate>::Scalar>,
    {
        DynamicVector::from(
            (0..self.len())
                .map(|i| (self[i] / unit).into())
                .collect::<Vec<_>>(),
        )
    }

    fn dot<R: Copy>(
        &self,
        rhs: VectorView<'_, R>,
    ) -> Result<<Q as DotProduct<R>>::Output, ShapeError>
    where
        Q: Copy + DotProduct<R>,
    {
        check_lengths(self.len(), rhs.len())?;
        Ok(Q::dot(*self, rhs))
    }

    fn norm(&self) -> Q
    where
        Q: Coordinate,
    {
        if let Some(slice) = self.as_slice()
            && let Some(raw) = Q::raw_coordinate_slice(slice)
        {
            return match raw {
                RawSampleSlice::F64(s) => {
                    Q::from_si(<Q as Coordinate>::Scalar::from_f64(thaum_simd::norm_l2(s)))
                }
                RawSampleSlice::F32(s) => Q::from_si(<Q as Coordinate>::Scalar::from_f64(
                    f64::from(thaum_simd::norm2(s)),
                )),
            };
        }

        Q::from_si(broomstick_sum::norm2(
            || self.iter().map(|q| q.into_si()),
            broomstick_sum::Accuracy::Compensated,
        ))
    }

    fn try_normalized(&self) -> Result<DynamicVector<<Q as Coordinate>::Scalar>, NormalizeError>
    where
        Q: Coordinate,
    {
        let (scale, norm) =
            broomstick_sum::normalization_factors(self.iter().map(|q| q.into_si()))?;
        Ok(self.iter().map(|q| (q.into_si() / scale) / norm).collect())
    }

    fn dot_with<A: SumAlgorithm, R: Copy>(
        &self,
        rhs: VectorView<'_, R>,
    ) -> Result<<Q as DotProduct<R>>::Output, ShapeError>
    where
        Q: Coordinate + DotProduct<R>,
        <Q as DotProduct<R>>::Output: Coordinate<Scalar = <Q as Coordinate>::Scalar>,
        <Q as Coordinate>::Scalar: RealScalar,
    {
        check_lengths(self.len(), rhs.len())?;
        let mut state = A::start::<<Q as Coordinate>::Scalar>();
        for (&a, &b) in self.iter().zip(rhs.iter()) {
            A::add(&mut state, a.dot_component(b).into_si());
        }
        Ok(Coordinate::from_si(A::total(state)))
    }

    fn dot_accurate<R: Coordinate<Scalar = <Q as Coordinate>::Scalar>>(
        &self,
        rhs: VectorView<'_, R>,
    ) -> Result<<Q as DotProduct<R>>::Output, ShapeError>
    where
        Q: Coordinate + DotProduct<R>,
        <Q as DotProduct<R>>::Output: Coordinate<Scalar = <Q as Coordinate>::Scalar>,
        <Q as Coordinate>::Scalar: RealScalar,
    {
        check_lengths(self.len(), rhs.len())?;
        let mut sum = broomstick_sum::ProductAccumulator::<f64>::new();
        for (&a, &b) in self.iter().zip(rhs.iter()) {
            a.accumulate_extended(b, &mut sum);
        }
        Ok(Coordinate::from_si(<Q as Coordinate>::Scalar::from_f64(
            sum.rounded(),
        )))
    }

    fn dot_simd<R>(
        &self,
        rhs: VectorView<'_, R>,
    ) -> Result<<Q as DotProduct<R>>::Output, ShapeError>
    where
        Q: Coordinate + DotProduct<R> + thaum_simd::SimdElement<Scalar = <Q as Coordinate>::Scalar>,
        R: Coordinate<Scalar = <Q as Coordinate>::Scalar>
            + thaum_simd::SimdElement<Scalar = <Q as Coordinate>::Scalar>,
        <Q as DotProduct<R>>::Output: Coordinate<Scalar = <Q as Coordinate>::Scalar>,
        <Q as Coordinate>::Scalar: RealScalar + thaum_simd::SimdScalar,
    {
        check_lengths(self.len(), rhs.len())?;

        if let (Some(a), Some(b)) = (self.as_slice(), rhs.as_slice()) {
            return thaum_simd::dot_blocked_neumaier(a, b);
        }

        self.dot_accurate(rhs)
    }

    fn is_finite(&self) -> bool
    where
        Q: FloatClassification,
    {
        self.iter().all(FloatClassification::is_finite)
    }
}

impl<Q> QuantityVectorViewExt<Q> for VectorViewMut<'_, Q> {
    #[cfg(feature = "model")]
    fn lift<F: QuantityFamily>(&self) -> DynamicVector<<Q as FamilyConstant<F>>::Output>
    where
        Q: Copy + FamilyConstant<F>,
    {
        self.as_view().lift::<F>()
    }

    fn to_owned(self) -> DynamicVector<Q>
    where
        Q: Clone,
    {
        self.as_view().to_owned()
    }

    fn try_to_fixed<const N: usize>(&self) -> Result<Vector<Q, N>, ShapeError>
    where
        Q: Copy,
    {
        self.as_view().try_to_fixed()
    }

    fn in_unit<S: thaum::UnitSpec>(
        &self,
        unit: Unit<Q, S>,
    ) -> DynamicVector<<Q as Coordinate>::Scalar>
    where
        Q: Coordinate + Div<Unit<Q, S>>,
        <Q as Div<Unit<Q, S>>>::Output: Into<<Q as Coordinate>::Scalar>,
    {
        self.as_view().in_unit(unit)
    }

    fn dot<R: Copy>(
        &self,
        rhs: VectorView<'_, R>,
    ) -> Result<<Q as DotProduct<R>>::Output, ShapeError>
    where
        Q: Copy + DotProduct<R>,
    {
        self.as_view().dot(rhs)
    }

    fn norm(&self) -> Q
    where
        Q: Coordinate,
    {
        self.as_view().norm()
    }

    fn try_normalized(&self) -> Result<DynamicVector<<Q as Coordinate>::Scalar>, NormalizeError>
    where
        Q: Coordinate,
    {
        self.as_view().try_normalized()
    }

    fn dot_with<A: SumAlgorithm, R: Copy>(
        &self,
        rhs: VectorView<'_, R>,
    ) -> Result<<Q as DotProduct<R>>::Output, ShapeError>
    where
        Q: Coordinate + DotProduct<R>,
        <Q as DotProduct<R>>::Output: Coordinate<Scalar = <Q as Coordinate>::Scalar>,
        <Q as Coordinate>::Scalar: RealScalar,
    {
        self.as_view().dot_with::<A, R>(rhs)
    }

    fn dot_accurate<R: Coordinate<Scalar = <Q as Coordinate>::Scalar>>(
        &self,
        rhs: VectorView<'_, R>,
    ) -> Result<<Q as DotProduct<R>>::Output, ShapeError>
    where
        Q: Coordinate + DotProduct<R>,
        <Q as DotProduct<R>>::Output: Coordinate<Scalar = <Q as Coordinate>::Scalar>,
        <Q as Coordinate>::Scalar: RealScalar,
    {
        self.as_view().dot_accurate(rhs)
    }

    fn dot_simd<R>(
        &self,
        rhs: VectorView<'_, R>,
    ) -> Result<<Q as DotProduct<R>>::Output, ShapeError>
    where
        Q: Coordinate + DotProduct<R> + thaum_simd::SimdElement<Scalar = <Q as Coordinate>::Scalar>,
        R: Coordinate<Scalar = <Q as Coordinate>::Scalar>
            + thaum_simd::SimdElement<Scalar = <Q as Coordinate>::Scalar>,
        <Q as DotProduct<R>>::Output: Coordinate<Scalar = <Q as Coordinate>::Scalar>,
        <Q as Coordinate>::Scalar: RealScalar + thaum_simd::SimdScalar,
    {
        self.as_view().dot_simd(rhs)
    }

    fn is_finite(&self) -> bool
    where
        Q: FloatClassification,
    {
        self.as_view().is_finite()
    }
}

/// Complex quantity operations on [`VectorView`] and [`VectorViewMut`] of [`Complex<Q>`].
///
/// Re-exported in `thaum_arrays::f32::*`, `thaum_arrays::f64::*`, and `thaum_arrays::prelude::*`.
pub trait ComplexVectorViewExt<Q: Coordinate>: Sized {
    /// Euclidean 2-norm `sqrt(sum |z_i|^2)` computed with compensated overflow-safe scaling.
    fn complex_norm(&self) -> Q;

    /// Hermitian inner product `sum conj(self[i]) * rhs[i]` computed with extended-range
    /// compensated accumulation.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::LengthMismatch`] if `self.len() != rhs.len()`.
    fn hermitian_dot<R: Coordinate<Scalar = Q::Scalar>>(
        &self,
        rhs: VectorView<'_, Complex<R>>,
    ) -> Result<Complex<<Q as Mul<R>>::Output>, ShapeError>
    where
        Q: Mul<R>,
        <Q as Mul<R>>::Output: Coordinate<Scalar = Q::Scalar>,
        Q::Scalar: RealScalar;

    /// Extract every complex entry into dimensionless `Complex<Scalar>` values in `unit`.
    fn in_unit_complex<S: thaum::UnitSpec>(
        &self,
        unit: Unit<Q, S>,
    ) -> DynamicVector<Complex<Q::Scalar>>
    where
        Q: Div<Unit<Q, S>>,
        <Q as Div<Unit<Q, S>>>::Output: Into<Q::Scalar>;
}

impl<Q: Coordinate> ComplexVectorViewExt<Q> for VectorView<'_, Complex<Q>> {
    fn complex_norm(&self) -> Q {
        Q::from_si(broomstick_sum::norm2(
            || self.iter().flat_map(|z| [z.re.into_si(), z.im.into_si()]),
            broomstick_sum::Accuracy::Compensated,
        ))
    }

    fn hermitian_dot<R: Coordinate<Scalar = Q::Scalar>>(
        &self,
        rhs: VectorView<'_, Complex<R>>,
    ) -> Result<Complex<<Q as Mul<R>>::Output>, ShapeError>
    where
        Q: Mul<R>,
        <Q as Mul<R>>::Output: Coordinate<Scalar = Q::Scalar>,
        Q::Scalar: RealScalar,
    {
        check_lengths(self.len(), rhs.len())?;
        let mut sum = broomstick_sum::ProductAccumulator::<Complex<f64>>::new();
        for (&a, &b) in self.iter().zip(rhs.iter()) {
            let conj_a = Complex::new(a.re.into_si().to_f64(), -a.im.into_si().to_f64());
            let bv = Complex::new(b.re.into_si().to_f64(), b.im.into_si().to_f64());
            sum.add_product(conj_a, bv);
        }
        let total = sum.rounded();
        Ok(Complex::new(
            Coordinate::from_si(Q::Scalar::from_f64(total.re)),
            Coordinate::from_si(Q::Scalar::from_f64(total.im)),
        ))
    }

    fn in_unit_complex<S: thaum::UnitSpec>(
        &self,
        unit: Unit<Q, S>,
    ) -> DynamicVector<Complex<Q::Scalar>>
    where
        Q: Div<Unit<Q, S>>,
        <Q as Div<Unit<Q, S>>>::Output: Into<Q::Scalar>,
    {
        DynamicVector::from(
            (0..self.len())
                .map(|i| {
                    let z = self[i];
                    Complex::new((z.re / unit).into(), (z.im / unit).into())
                })
                .collect::<Vec<_>>(),
        )
    }
}

impl<Q: Coordinate> ComplexVectorViewExt<Q> for VectorViewMut<'_, Complex<Q>> {
    fn complex_norm(&self) -> Q {
        self.as_view().complex_norm()
    }

    fn hermitian_dot<R: Coordinate<Scalar = Q::Scalar>>(
        &self,
        rhs: VectorView<'_, Complex<R>>,
    ) -> Result<Complex<<Q as Mul<R>>::Output>, ShapeError>
    where
        Q: Mul<R>,
        <Q as Mul<R>>::Output: Coordinate<Scalar = Q::Scalar>,
        Q::Scalar: RealScalar,
    {
        self.as_view().hermitian_dot(rhs)
    }

    fn in_unit_complex<S: thaum::UnitSpec>(
        &self,
        unit: Unit<Q, S>,
    ) -> DynamicVector<Complex<Q::Scalar>>
    where
        Q: Div<Unit<Q, S>>,
        <Q as Div<Unit<Q, S>>>::Output: Into<Q::Scalar>,
    {
        self.as_view().in_unit_complex(unit)
    }
}

/// Complex quantity operations on [`MatrixView`] and [`MatrixViewMut`] of [`Complex<Q>`].
///
/// Re-exported in `thaum_arrays::f32::*`, `thaum_arrays::f64::*`, and `thaum_arrays::prelude::*`.
pub trait ComplexMatrixViewExt<Q: Coordinate>: Sized {
    /// Frobenius norm `sqrt(sum |z_{ij}|^2)` computed with compensated overflow-safe scaling.
    fn complex_frobenius_norm(&self) -> Q;

    /// Extract every complex entry into dimensionless `Complex<Scalar>` values in `unit`.
    fn in_unit_complex<S: thaum::UnitSpec>(
        &self,
        unit: Unit<Q, S>,
    ) -> DynamicMatrix<Complex<Q::Scalar>>
    where
        Q: Div<Unit<Q, S>>,
        <Q as Div<Unit<Q, S>>>::Output: Into<Q::Scalar>;
}

impl<Q: Coordinate> ComplexMatrixViewExt<Q> for MatrixView<'_, Complex<Q>> {
    fn complex_frobenius_norm(&self) -> Q {
        Q::from_si(broomstick_sum::norm2(
            || self.iter().flat_map(|z| [z.re.into_si(), z.im.into_si()]),
            broomstick_sum::Accuracy::Compensated,
        ))
    }

    fn in_unit_complex<S: thaum::UnitSpec>(
        &self,
        unit: Unit<Q, S>,
    ) -> DynamicMatrix<Complex<Q::Scalar>>
    where
        Q: Div<Unit<Q, S>>,
        <Q as Div<Unit<Q, S>>>::Output: Into<Q::Scalar>,
    {
        DynamicMatrix::try_from_fn(self.nrows(), self.ncols(), |r, c| {
            let z = self[(r, c)];
            Complex::new((z.re / unit).into(), (z.im / unit).into())
        })
        .expect("validated shape")
    }
}

impl<Q: Coordinate> ComplexMatrixViewExt<Q> for MatrixViewMut<'_, Complex<Q>> {
    fn complex_frobenius_norm(&self) -> Q {
        self.as_view().complex_frobenius_norm()
    }

    fn in_unit_complex<S: thaum::UnitSpec>(
        &self,
        unit: Unit<Q, S>,
    ) -> DynamicMatrix<Complex<Q::Scalar>>
    where
        Q: Div<Unit<Q, S>>,
        <Q as Div<Unit<Q, S>>>::Output: Into<Q::Scalar>,
    {
        self.as_view().in_unit_complex(unit)
    }
}
