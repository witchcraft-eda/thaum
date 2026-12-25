/// Physical layout, scaling and solver errors, including the original backend diagnostics.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum SolveError {
    #[error("{0}")]
    Backend(#[from] gemmstone_core::SolveError),
    #[error("{0}")]
    Fixed(#[from] thaum::SolveError),
    #[error(transparent)]
    Operator(#[from] crate::OperatorError),
    #[error("linear solve requires a square matrix, got {rows} × {cols}")]
    NonSquare { rows: usize, cols: usize },
    #[error("expected {expected:?} for {operand}, got {actual:?}")]
    DimensionMismatch {
        operand: &'static str,
        expected: (usize, usize),
        actual: (usize, usize),
    },
    #[error("incompatible physical vector spaces")]
    SpaceMismatch,
    #[error("{axis} scale {index} must be positive and finite")]
    InvalidScale { axis: &'static str, index: usize },
    #[error("incompatible sparse pattern or symbolic analysis")]
    InvalidPattern,
    #[error("linear solve needs {required_bytes} aligned scratch bytes, got {available_bytes}")]
    InsufficientScratch {
        required_bytes: usize,
        available_bytes: usize,
    },
    #[error("linear solve encountered a non-finite value")]
    NonFinite,
    #[error("linear solve exceeded the representable numeric range")]
    OutOfRange,
    #[error("linear solve failed its componentwise backward-error check")]
    Inaccurate,
}

impl From<gemmstone_core::StructureError> for SolveError {
    fn from(error: gemmstone_core::StructureError) -> Self {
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
