//! Unit- and frame-preserving discrete differential operators on tetrahedral, triangular,
//! simplicial DEC, and 3D staggered Yee-grid discretizations.

mod element;
#[cfg(feature = "serde")]
mod serde_impl;
mod simplicial;
mod staggered_fields;
mod staggered_ops;

use thaum::{Coordinate, Vector};

use crate::mesh::MeshError;

pub use element::{curl_tetrahedral, div_tetrahedral, grad_tetrahedral, grad_triangular};
pub use simplicial::SimplicialComplex;
pub use staggered_fields::{
    CellScalarField, NodalScalarField, StaggeredEdgeField, StaggeredFaceField,
};

#[inline]
pub(super) const fn idx3(i: usize, j: usize, k: usize, nx: usize, ny: usize) -> usize {
    (k * ny + j) * nx + i
}

pub(super) fn check_scalar_slice<Q: Coordinate<Scalar = f64>>(
    values: &[Q],
    expected: usize,
) -> Result<(), MeshError> {
    if values.len() != expected {
        return Err(MeshError::FieldLengthMismatch {
            expected,
            actual: values.len(),
        });
    }

    if values.iter().any(|v| !v.into_si().is_finite()) {
        return Err(MeshError::NonFiniteCoordinate);
    }

    Ok(())
}

pub(super) fn check_vector_slice<Q: Coordinate<Scalar = f64>, F>(
    values: &[Vector<Q, 3, F>],
    expected: usize,
) -> Result<(), MeshError> {
    if values.len() != expected {
        return Err(MeshError::FieldLengthMismatch {
            expected,
            actual: values.len(),
        });
    }

    if values
        .iter()
        .any(|v| v.as_array().iter().any(|c| !c.into_si().is_finite()))
    {
        return Err(MeshError::NonFiniteCoordinate);
    }

    Ok(())
}
