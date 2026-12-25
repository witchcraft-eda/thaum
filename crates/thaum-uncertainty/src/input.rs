//! Validation and extraction of caller-provided covariance storage.
use super::{DynamicMatrix, Matrix, MatrixView, UncertaintyError};

pub(super) fn covariance_buffer(dimension: usize) -> Result<Vec<f64>, UncertaintyError> {
    let count = dimension
        .checked_mul(dimension)
        .ok_or(UncertaintyError::CovarianceAllocation { dimension })?;
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(count)
        .map_err(|_| UncertaintyError::CovarianceAllocation { dimension })?;
    Ok(buffer)
}

/// Square covariance matrix inputs accepted by [`crate::UncertaintyModel::correlated_group`]
/// and [`crate::UncertaintyModel::correlated_sources`].
pub trait CovarianceInput {
    #[doc(hidden)]
    fn extract_flat_si(&self, expected_dim: usize) -> Result<Vec<f64>, UncertaintyError>;
}

impl CovarianceInput for [f64] {
    fn extract_flat_si(&self, expected_dim: usize) -> Result<Vec<f64>, UncertaintyError> {
        if self.len()
            != expected_dim
                .checked_mul(expected_dim)
                .ok_or(UncertaintyError::DimensionMismatch)?
        {
            return Err(UncertaintyError::DimensionMismatch);
        }
        let mut flat = covariance_buffer(expected_dim)?;
        flat.extend_from_slice(self);
        Ok(flat)
    }
}

impl CovarianceInput for Vec<f64> {
    fn extract_flat_si(&self, expected_dim: usize) -> Result<Vec<f64>, UncertaintyError> {
        self.as_slice().extract_flat_si(expected_dim)
    }
}

impl<const M: usize> CovarianceInput for [f64; M] {
    fn extract_flat_si(&self, expected_dim: usize) -> Result<Vec<f64>, UncertaintyError> {
        self.as_slice().extract_flat_si(expected_dim)
    }
}

fn flatten_rows<R: AsRef<[f64]>>(
    rows: &[R],
    dimension: usize,
) -> Result<Vec<f64>, UncertaintyError> {
    if rows.len() != dimension || rows.iter().any(|row| row.as_ref().len() != dimension) {
        return Err(UncertaintyError::DimensionMismatch);
    }

    let mut flat = covariance_buffer(dimension)?;
    for row in rows {
        flat.extend_from_slice(row.as_ref());
    }
    Ok(flat)
}

impl<const N: usize> CovarianceInput for [[f64; N]; N] {
    fn extract_flat_si(&self, expected_dim: usize) -> Result<Vec<f64>, UncertaintyError> {
        flatten_rows(self, expected_dim)
    }
}

impl CovarianceInput for [&[f64]] {
    fn extract_flat_si(&self, expected_dim: usize) -> Result<Vec<f64>, UncertaintyError> {
        flatten_rows(self, expected_dim)
    }
}

impl CovarianceInput for Vec<Vec<f64>> {
    fn extract_flat_si(&self, expected_dim: usize) -> Result<Vec<f64>, UncertaintyError> {
        flatten_rows(self, expected_dim)
    }
}

impl<const N: usize> CovarianceInput for Matrix<f64, N, N> {
    fn extract_flat_si(&self, expected_dim: usize) -> Result<Vec<f64>, UncertaintyError> {
        self.as_array().extract_flat_si(expected_dim)
    }
}

impl CovarianceInput for MatrixView<'_, f64> {
    fn extract_flat_si(&self, expected_dim: usize) -> Result<Vec<f64>, UncertaintyError> {
        if self.shape() != (expected_dim, expected_dim) {
            return Err(UncertaintyError::DimensionMismatch);
        }
        let mut flat = covariance_buffer(expected_dim)?;
        for r in 0..expected_dim {
            for c in 0..expected_dim {
                flat.push(self[(r, c)]);
            }
        }
        Ok(flat)
    }
}

impl CovarianceInput for DynamicMatrix<f64> {
    fn extract_flat_si(&self, expected_dim: usize) -> Result<Vec<f64>, UncertaintyError> {
        self.view().extract_flat_si(expected_dim)
    }
}

impl<C: CovarianceInput + ?Sized> CovarianceInput for &C {
    fn extract_flat_si(&self, expected_dim: usize) -> Result<Vec<f64>, UncertaintyError> {
        (**self).extract_flat_si(expected_dim)
    }
}
