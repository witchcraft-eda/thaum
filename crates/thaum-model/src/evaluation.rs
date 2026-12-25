//! Common failure and acceptance semantics for physical models.
use core::fmt;

/// A domain failure may be resolved by shortening a trial. Fatal failures
/// (configuration, unavailable data) stop evaluation immediately.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvaluationError<E> {
    /// Domain failure that may succeed with a smaller step or adjusted trial.
    Retryable(E),
    /// Unrecoverable error that must abort evaluation immediately.
    Fatal(E),
}

/// Preserve the original model error and time even after retries are exhausted.
#[derive(Debug)]
pub enum StepError<E, S> {
    /// Model evaluation failed at a specific simulation time.
    Model {
        /// Simulation time in seconds at which evaluation failed.
        time_si: f64,
        /// Underlying retryable or fatal model error.
        cause: EvaluationError<E>,
    },
    /// Numerical solver or integrator failure.
    Solver(S),
}
impl<E, S> From<S> for StepError<E, S> {
    fn from(s: S) -> Self {
        Self::Solver(s)
    }
}
impl<E: fmt::Display, S: fmt::Display> fmt::Display for StepError<E, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Model { time_si, cause } => {
                let (kind, e) = match cause {
                    EvaluationError::Retryable(e) => ("domain", e),
                    EvaluationError::Fatal(e) => ("fatal", e),
                };
                write!(f, "{kind} error at {time_si} s: {e}")
            }
            Self::Solver(e) => e.fmt(f),
        }
    }
}
impl<E: core::error::Error + 'static, S: core::error::Error + 'static> core::error::Error
    for StepError<E, S>
{
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Model {
                cause: EvaluationError::Retryable(e) | EvaluationError::Fatal(e),
                ..
            } => Some(e),
            Self::Solver(e) => Some(e),
        }
    }
}
impl<S> StepError<core::convert::Infallible, S> {
    /// Unwrap the solver error when the model cannot fail.
    pub fn into_solver(self) -> S {
        match self {
            Self::Solver(s) => s,
            Self::Model {
                cause: EvaluationError::Fatal(e) | EvaluationError::Retryable(e),
                ..
            } => match e {},
        }
    }
}

/// A proposed update to state and associated history. Dropping or rejecting a
/// trial leaves accepted values alone. Stage external effects until acceptance.
/// Clone must produce independent state (shared mutable handles are unsuitable).
#[must_use]
pub struct Trial<'a, T> {
    accepted: &'a mut T,
    /// Speculative working copy mutated during the trial.
    pub proposed: T,
}
impl<'a, T: Clone> Trial<'a, T> {
    /// Start a speculative trial cloned from `accepted`.
    pub fn begin(accepted: &'a mut T) -> Self {
        Self {
            proposed: accepted.clone(),
            accepted,
        }
    }
    /// Commit `proposed` back into the accepted state.
    pub fn accept(self) {
        *self.accepted = self.proposed;
    }
    /// Discard the speculative state without modifying the accepted value.
    pub fn reject(self) {}
}

/// A stateful model with side-effect-free speculative evaluations.
/// Integrators call `accept` once for a successful endpoint. Internal stages,
/// Jacobian probes and rejected trials only receive a shared reference.
/// Keep mutable history and event accounting in `accept`.
pub trait Model {
    /// Model input state or query type.
    type Input;
    /// Model output or residual type.
    type Output;
    /// Error type reported when evaluation fails.
    type Error;
    /// Evaluate the model speculatively without mutating accepted history.
    ///
    /// # Errors
    ///
    /// Returns [`EvaluationError::Retryable`] for domain violations or
    /// [`EvaluationError::Fatal`] for unrecoverable failures.
    fn evaluate(&self, input: Self::Input) -> Result<Self::Output, EvaluationError<Self::Error>>;
    /// Commit an accepted step endpoint to any mutable history or event state.
    fn accept(&mut self, _endpoint: Self::Input) {}
}

/// Absolute residual tolerances in equation order and a correction budget.
/// An initial guess may converge even when the budget is zero.
#[derive(Clone, Copy, Debug)]
pub struct NewtonOptions<R> {
    /// Component-wise absolute residual tolerances.
    pub tolerance: R,
    /// Maximum number of Newton correction steps.
    pub max_iterations: usize,
}

impl<R: crate::QuantitySpace<Scalar = f64> + Copy> NewtonOptions<R> {
    /// Set a tolerance for each residual component.
    pub fn new(tolerance: R) -> Self {
        Self {
            tolerance,
            max_iterations: 16,
        }
    }

    /// Check the scales before any model evaluations.
    pub fn is_valid(&self) -> bool {
        self.tolerance
            .into_coordinates()
            .as_ref()
            .iter()
            .all(|&x| x.is_finite() && x > 0.0)
    }
}

/// Work performed to reach an accepted nonlinear solution.
#[derive(Clone, Copy, Debug, Default)]
pub struct NewtonReport {
    /// Completed corrections, excluding the initial evaluation.
    pub iterations: usize,
    /// Residual evaluations, including finite-difference probes.
    pub evaluations: usize,
    /// Maximum absolute residual divided by its component tolerance.
    pub scaled_residual: f64,
}
