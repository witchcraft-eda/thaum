//! Solve homogeneous and block-structured physical systems.
//!
//! Import [`prelude`] and [`f64`](mod@f64) or [`f32`](mod@f32) to get started.
//! `DynamicSolve` infers the units of a dense solution. `LinearMapExt`
//! adds physical scaling to fixed maps. Use [`PartitionedSpace`], `TypedCoo`
//! and `TypedSparseLuWorkspace` for heterogeneous sparse systems.
#![deny(missing_docs)]
#![forbid(unsafe_code)]

#[cfg(feature = "dense")]
mod dynamic;
mod error;
#[cfg(feature = "dense")]
mod least_squares;
#[cfg(feature = "dense")]
mod linear_map;
pub mod operator;
pub mod solver;
mod storage;

/// Solver extensions and the types used to assemble and factor physical systems.
pub mod prelude {
    #[cfg(feature = "dense")]
    pub use crate::{
        DynamicLeastSquares, DynamicQr, DynamicSolve, DynamicSvd, LeastSquaresReport, LinearMapExt,
        LinearMapFactorizationExt, MapScales,
    };
    pub use crate::{
        IntoQuantityMatrix, IntoSiMatrix, LinearMap, Operator, PartitionedSpace, ScaleDescriptor,
    };
    #[cfg(feature = "sparse")]
    pub use crate::{TypedCoo, TypedSparseLuWorkspace};
}

#[cfg(feature = "dense")]
pub use dynamic::{DynamicLu, DynamicSolve};
pub use error::SolveError;
#[cfg(feature = "dense")]
pub use least_squares::{DynamicLeastSquares, DynamicQr, DynamicSvd, LeastSquaresReport};
#[cfg(feature = "dense")]
pub use linear_map::{
    DenseLuOptions, LinearMapExt, LinearMapFactorizationExt, MapScales, NormalizedLinearMapLu,
};
pub use storage::{IntoQuantityMatrix, IntoSiMatrix};
pub use thaum::{LinearMap, LinearMapFactorization, PhysicalQuantity, QuantitySpace};
pub use thaum_arrays::{f32, f64};

pub use gemmstone::Mat;
#[cfg(feature = "scheduler")]
pub use gemmstone::execution::{CancelToken, SchedulerPolicy, WorkScheduler};
pub use gemmstone::iterative::{IterativeOptions, TerminationReason};
#[cfg(feature = "sparse")]
pub use gemmstone::sparse::{
    AmgPreconditioner, CholeskyOptions, Ic0Preconditioner, Ilu0Preconditioner, IlutOptions,
    IlutPreconditioner, LuOptions as SparseLuOptions, MixedPcgPreconditioner, NumericLuOptions,
    Ordering, RefactorStatus, SymbolicLuOptions,
};
pub use gemmstone_core::{
    ConjTrans, Executor, IdentityPreconditioner, MemBuffer, MemStack, RefinementReport, Scratch,
    SolveError as BackendError, StackReq,
};

pub use operator::{
    BlockId, ComposedDynamicOperator, DualVector, DynamicSpace, FixedSpace, MatrixFreeOperator,
    Operator, OperatorError, Partitioned, PartitionedSpace, PartitionedSpaceBuilder,
    PartitionedVector, PartitionedVectorView, PartitionedVectorViewMut, ResidualSpace, SpaceBlock,
    VectorSpace,
};
#[cfg(feature = "sparse")]
pub use operator::{TypedCompressedMat, TypedCoo, TypedStampMap, TypedStampSlot, TypedTriplet};
pub use solver::{
    BlockResidual, DynamicIterativeSolvePlan, ErrorMeasure, IterativeSolveError,
    IterativeSolvePlan, KrylovMethod, NormalizedDynamicLinOp, NormalizedPartitionedLinOp,
    ResidualNorm, ScaleDescriptor, ScaleDescriptorBuilder, SolveReport,
    iterative_solve_scratch_req, solve_dynamic_iterative, solve_partitioned_iterative,
};
#[cfg(feature = "sparse")]
pub use solver::{
    PreparedSparseSolvePlan, PreparedTypedMixedPcg, TypedBandLu, TypedBandLuWorkspace,
    TypedIlu0Workspace, TypedIlutWorkspace, TypedKronRef, TypedKronWorkspace,
    TypedMixedPcgWorkspace, TypedSparseCholeskyRef, TypedSparseCholeskyWorkspace,
    TypedSparseLdltRef, TypedSparseLdltWorkspace, TypedSparseLu, TypedSparseLuRef,
    TypedSparseLuWorkspace, TypedSymbolicLu, normalized_jacobi_preconditioner,
};

#[cfg(all(doctest, feature = "dense", feature = "sparse"))]
#[doc = include_str!("../README.md")]
mod readme {}
