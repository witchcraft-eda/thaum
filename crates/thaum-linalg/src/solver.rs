//! `gemmstone`-backed `D_x` / `D_b` normalization, `SolveReport` diagnostics,
//! `NormalizedLinOp`, and dense/sparse/Krylov solver wrappers.

use super::SolveError;
#[cfg(feature = "sparse")]
use crate::operator::TypedCompressedMat;
use crate::operator::{
    BlockId, DynamicSpace, Operator, OperatorError, Partitioned, PartitionedSpace,
    PartitionedVectorView, PartitionedVectorViewMut, PhysicalQuantity, SpaceBlock,
};
use gemmstone::iterative::{IterativeOptions, IterativeOutcome, TerminationReason};
#[cfg(feature = "sparse")]
use gemmstone::sparse::{
    CompressedView, JacobiPreconditioner, LuOptions, NumericLuOptions, RefactorStatus, SparseIndex,
    SparseLu, SymbolicLu, SymbolicLuOptions, lu::sparse_backward_error_with_residuals,
    sparse_componentwise_backward_error_scratch_req,
};
use gemmstone_core::Arithmetic;
use gemmstone_core::Float;
use gemmstone_core::{
    Accum, Executor, KernelReal, KernelScalar, LANE_ALIGN, LinOp, MemStack, One, Preconditioner,
    ProductAccumulator, Scaled, StackReq, VectorView, VectorViewMut,
};
#[cfg(feature = "sparse")]
use gemmstone_core::{ConjTrans, RefinementReport};
use std::marker::PhantomData;
use thaum::Zero;

#[cfg(any(feature = "dense", feature = "sparse"))]
pub(crate) fn check_scratch(stack: &MemStack, required: StackReq) -> Result<(), SolveError> {
    if !stack.can_hold(required) {
        return Err(SolveError::InsufficientScratch {
            required_bytes: required.size_bytes(),
            available_bytes: stack.len_bytes(),
        });
    }
    Ok(())
}

#[cfg(feature = "sparse")]
mod banded;
#[cfg(feature = "sparse")]
mod direct;
mod iterative;
#[cfg(feature = "sparse")]
mod kron;
mod operator;
#[cfg(feature = "sparse")]
mod precond;
mod report;
mod scaling;
#[cfg(feature = "sparse")]
mod symmetric;

#[cfg(feature = "sparse")]
pub use banded::*;
#[cfg(feature = "sparse")]
pub use direct::*;
pub use iterative::*;
#[cfg(feature = "sparse")]
pub use kron::*;
pub use operator::*;
#[cfg(feature = "sparse")]
pub use precond::*;
use report::ResidualSummary;
pub use report::*;
pub use scaling::*;
#[cfg(feature = "sparse")]
pub use symmetric::*;
