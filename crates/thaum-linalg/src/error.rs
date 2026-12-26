/// Physical layout, scaling and solver errors, including the original backend diagnostics.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum SolveError {
    /// Error propagated from the underlying `gemmstone` solver backend.
    #[error("{0}")]
    Backend(#[from] gemmstone_core::SolveError),
    /// Error propagated from a fixed-size `thaum` linear solve.
    #[error("{0}")]
    Fixed(#[from] thaum::SolveError),
    /// Error propagated from a partitioned space or typed operator operation.
    #[error(transparent)]
    Operator(#[from] crate::OperatorError),
    /// A square matrix was required, but the supplied operator had unequal row and column counts.
    #[error("linear solve requires a square matrix, got {rows} × {cols}")]
    NonSquare {
        /// Number of rows in the matrix.
        rows: usize,
        /// Number of columns in the matrix.
        cols: usize,
    },
    /// An operand's dimensions did not match the expected shape.
    #[error("expected {expected:?} for {operand}, got {actual:?}")]
    DimensionMismatch {
        /// Name of the mismatched operand.
        operand: &'static str,
        /// Expected `(rows, cols)` shape.
        expected: (usize, usize),
        /// Actual `(rows, cols)` shape.
        actual: (usize, usize),
    },
    /// Operands belonged to incompatible [`PartitionedSpace`](crate::PartitionedSpace) instances.
    #[error("incompatible physical vector spaces")]
    SpaceMismatch,
    /// A diagonal scaling factor was non-finite, non-positive, or violated congruence.
    #[error("{axis} scale {index} must be positive and finite")]
    InvalidScale {
        /// Axis or scaling constraint that failed validation.
        axis: &'static str,
        /// Zero-based coordinate index of the invalid scale entry.
        index: usize,
    },
    /// The matrix sparsity pattern did not match the symbolic analysis.
    #[error("incompatible sparse pattern or symbolic analysis")]
    InvalidPattern,
    /// Caller-supplied scratch memory was smaller than required.
    #[error("linear solve needs {required_bytes} aligned scratch bytes, got {available_bytes}")]
    InsufficientScratch {
        /// Minimum aligned scratch size required, in bytes.
        required_bytes: usize,
        /// Scratch capacity provided by the caller, in bytes.
        available_bytes: usize,
    },
    /// A non-finite floating-point value was encountered during scaling or solving.
    #[error("linear solve encountered a non-finite value")]
    NonFinite,
    /// An intermediate or output value overflowed the representable numeric range.
    #[error("linear solve exceeded the representable numeric range")]
    OutOfRange,
    /// The physical iterate failed the post-solve residual or backward-error check.
    #[error("linear solve failed its componentwise backward-error check")]
    Inaccurate,
}

impl From<gemmstone_core::StructureError> for SolveError {
    fn from(error: gemmstone_core::StructureError) -> Self {
        Self::Backend(error.into())
    }
}

impl From<cauldrun::ScratchError> for SolveError {
    fn from(error: cauldrun::ScratchError) -> Self {
        Self::Backend(error.into())
    }
}

impl From<cauldrun::Cancelled> for SolveError {
    fn from(error: cauldrun::Cancelled) -> Self {
        Self::Backend(error.into())
    }
}

#[test]
fn backend_error_preserves_diagnostics_and_source() {
    use gemmstone_core::SolveError as Backend;
    use std::error::Error;

    for cause in [
        Backend::not_positive_definite(3),
        Backend::rank_deficient(2, 4),
        Backend::Operator("device unavailable".into()),
    ] {
        let error = SolveError::from(cause.clone());
        assert_eq!(error, SolveError::Backend(cause.clone()));
        assert_eq!(
            error.source().unwrap().downcast_ref::<Backend>(),
            Some(&cause)
        );
    }
}
