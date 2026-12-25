use gemmstone::Mat;
use gemmstone_core::KernelScalar;
use thaum::{ScalarStorage, ShapeError};
use thaum_arrays::DynamicMatrix;

/// Transfer a quantity matrix to its scalar representation in canonical SI units.
pub trait IntoSiMatrix<T> {
    /// Preserve the backing allocation, strides, offset and padding.
    ///
    /// # Errors
    ///
    /// Returns a [`ShapeError`] if the underlying matrix layout is invalid for the scalar buffer.
    fn into_si_matrix(self) -> Result<Mat<T>, ShapeError>;
}

impl<T: KernelScalar, Q: ScalarStorage<T>> IntoSiMatrix<T> for DynamicMatrix<Q> {
    fn into_si_matrix(self) -> Result<Mat<T>, ShapeError> {
        let (layout, data) = self.into_parts();
        Mat::from_parts(layout, Q::into_scalar_box(data))
    }
}

/// Interpret a dense matrix as physical quantities in canonical SI units.
pub trait IntoQuantityMatrix<T: KernelScalar> {
    /// Preserve the layout, including padding. Excess vector capacity may be released.
    /// The caller chooses the physical kind and is responsible for the SI convention.
    ///
    /// # Errors
    ///
    /// Returns a [`ShapeError`] if the underlying matrix layout is invalid for the quantity buffer.
    fn into_quantity_matrix<Q: ScalarStorage<T>>(self) -> Result<DynamicMatrix<Q>, ShapeError>;
}

impl<T: KernelScalar> IntoQuantityMatrix<T> for Mat<T> {
    fn into_quantity_matrix<Q: ScalarStorage<T>>(self) -> Result<DynamicMatrix<Q>, ShapeError> {
        let (layout, data) = self.into_parts();
        DynamicMatrix::from_parts(layout, Q::from_scalar_box(data))
    }
}
