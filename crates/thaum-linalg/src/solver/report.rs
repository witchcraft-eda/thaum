use super::*;

/// Per-block physical residual summary (homogeneous within each physical quantity kind).
#[derive(Clone, Debug, PartialEq)]
pub struct BlockResidual<R: KernelReal> {
    pub name: &'static str,
    pub kind_name: &'static str,
    /// Maximum absolute residual in canonical SI units within this block.
    pub max_abs_si: R,
    /// Euclidean 2-norm residual in canonical SI units within this block.
    pub l2_si: R,
}

/// Norm used in a relative residual.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidualNorm {
    /// Euclidean norm.
    L2,
    /// Largest absolute entry.
    Infinity,
}

/// A measured error and its mathematical meaning, kept together.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ErrorMeasure<R> {
    /// Maximum component of `|b − Ax| / (|A| |x| + |b|)`.
    ComponentwiseBackward(R),
    /// Relative residual. Matrix-free solves use `‖r‖₂ / (‖Ax‖₂ + ‖b‖₂)`
    /// in scaled coordinates. Rail solves use the physical KCL infinity norm.
    RelativeResidual { norm: ResidualNorm, value: R },
    /// Diagnostics could not be evaluated at the last iterate.
    Unavailable,
}

impl<R: Copy> ErrorMeasure<R> {
    /// Extract only a componentwise backward error for a tolerance check.
    pub fn componentwise_backward(self) -> Option<R> {
        match self {
            Self::ComponentwiseBackward(value) => Some(value),
            _ => None,
        }
    }

    /// Extract a residual only if it was computed in the requested norm.
    pub fn relative_residual(self, requested: ResidualNorm) -> Option<R> {
        match self {
            Self::RelativeResidual { norm, value } if norm == requested => Some(value),
            _ => None,
        }
    }
}

/// Physical residuals, measured error and solver status. When diagnostics are
/// unavailable the block list is empty and the normalized residual is absent.
#[derive(Clone, Debug, PartialEq)]
pub struct SolveReport<R: KernelReal> {
    pub physical_residuals: Vec<BlockResidual<R>>,
    /// Scaled residual `‖D_b⁻¹ (Ax − b)‖₂ / max(1, ‖D_b⁻¹ b‖₂)` for typed systems.
    pub normalized_residual: Option<R>,
    pub error: ErrorMeasure<R>,
    pub condition_estimate: Option<R>,
    #[cfg(feature = "sparse")]
    pub refactor_status: Option<RefactorStatus>,
    pub iterations: Option<usize>,
    pub termination_reason: Option<TerminationReason>,
}

/// Error returned when an iterative typed solve fails to converge (never disguised as `Ok`).
#[derive(Clone, Debug, PartialEq)]
pub enum IterativeSolveError<R: KernelReal> {
    /// Size the workspace with the same plan and executor as the solve.
    InsufficientScratch {
        required_bytes: usize,
        available_bytes: usize,
    },
    NotConverged {
        reason: TerminationReason,
        /// Absolute residual from the Krylov solver in normalized coordinates.
        last_residual: R,
        report: SolveReport<R>,
    },
    Operator(OperatorError),
    Solve(SolveError),
}

impl<R: KernelReal> From<OperatorError> for IterativeSolveError<R> {
    fn from(err: OperatorError) -> Self {
        Self::Operator(err)
    }
}

impl<R: KernelReal> From<SolveError> for IterativeSolveError<R> {
    fn from(err: SolveError) -> Self {
        Self::Solve(err)
    }
}

impl<R: KernelReal> std::fmt::Display for IterativeSolveError<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InsufficientScratch {
                required_bytes,
                available_bytes,
            } => write!(
                f,
                "iterative solve needs {required_bytes} aligned scratch bytes, got {available_bytes}"
            ),
            Self::NotConverged {
                reason,
                last_residual,
                ..
            } => write!(
                f,
                "iterative solve did not converge ({reason:?}, last_residual={last_residual:?})"
            ),
            Self::Operator(err) => write!(f, "{err}"),
            Self::Solve(err) => write!(f, "{err}"),
        }
    }
}

impl<R: KernelReal> std::error::Error for IterativeSolveError<R> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Solve(e) => Some(e),
            Self::Operator(e) => Some(e),
            _ => None,
        }
    }
}

pub(crate) fn scaled_norm<'a, T: KernelScalar>(
    values: impl IntoIterator<Item = &'a T>,
    scales: &[T::Real],
) -> Scaled<T::Real> {
    broomstick_sum::scaled_norm(values.into_iter().copied().zip(scales.iter().copied()))
}

pub(crate) fn normalized_residual<R: KernelReal>(r: Scaled<R>, b: Scaled<R>) -> R {
    let one = Scaled::new(R::ONE);
    r.ratio(if b.abs_greater_than(one) { b } else { one })
}

// Accumulate row diagnostics in arbitrary row order. Keep each block's L2
// norm and the overall scaled norm in extended range until their final rounding.
pub(super) struct ResidualSummary<'a, R: KernelReal> {
    blocks: &'a [SpaceBlock],
    scales: &'a [R],
    pub(super) physical: Vec<BlockResidual<R>>,
    block: usize,
    block_norms: Vec<Scaled<R>>,
    pub(super) scaled_norm: Scaled<R>,
}

impl<'a, R: KernelReal> ResidualSummary<'a, R> {
    pub(super) fn new(blocks: &'a [SpaceBlock], scales: &'a [R]) -> Self {
        Self {
            blocks,
            scales,
            physical: blocks
                .iter()
                .map(|block| BlockResidual {
                    name: block.name,
                    kind_name: block.kind_name,
                    max_abs_si: R::ZERO,
                    l2_si: R::ZERO,
                })
                .collect(),
            block: 0,
            block_norms: vec![Scaled::new(R::ZERO); blocks.len()],
            scaled_norm: Scaled::new(R::ZERO),
        }
    }

    pub(super) fn add(&mut self, row: usize, residual: Scaled<R>) {
        if self.block >= self.blocks.len() || !self.blocks[self.block].range.contains(&row) {
            if self.block < self.blocks.len() && row >= self.blocks[self.block].range.end {
                while self.block < self.blocks.len() && self.blocks[self.block].range.end <= row {
                    self.block += 1;
                }
            } else {
                self.block = self.blocks.partition_point(|b| b.range.end <= row);
            }
        }
        let block = &mut self.physical[self.block];
        let magnitude = residual.rounded();
        if magnitude.is_nan() || block.max_abs_si.is_nan() {
            block.max_abs_si = R::NAN;
        } else if magnitude > block.max_abs_si {
            block.max_abs_si = magnitude;
        }
        self.block_norms[self.block] = self.block_norms[self.block].hypot(residual);
        block.l2_si = self.block_norms[self.block].rounded();
        self.scaled_norm = self
            .scaled_norm
            .hypot(residual.quotient(Scaled::new(self.scales[row])));
    }
}
